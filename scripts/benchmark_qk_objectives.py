#!/usr/bin/env python
"""Matched saved-checkpoint Q/K experiment, with a separate validation-selection step.

Every profile, refinement and evaluation is a fresh subprocess. ``profile``
measures layer 0 and freezes a common block/budget plan. ``run`` consumes that
plan, refines three copies of the SAME checkpoint, evaluates validation only,
freezes selections (including the starting checkpoint), then evaluates test.

``--acceptance`` (default ``scalar``: every committed code strictly lowers the
exact loss) is passed explicitly to every profile and refinement command and
checked in each child's JSON. Block sizes are profiled under that acceptance
mode: the block sets how many columns share one g/H, never how codes are
accepted unless ``--acceptance block`` is requested. ``--min-gain-eps`` (the
relative minimum decrease, default 0) is passed to both full objectives, and
``--kl-scoring`` / ``--q-moment-order`` to ``attention_kl`` (cached scoring
by default with scalar acceptance; ``attention_prob_mse`` always scores
directly); the children's JSON must report the same choices.
The independent arm uses the unchanged ReQuant sweep; its work unit differs
from attention blocks, so only sweep/radius and calibration are shared with it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auto_quant.calibration.qk_refinement import checkpoint_sha256, load_quantizers, token_windows_sha256

OBJECTIVES = ("attention_kl", "attention_prob_mse")
ARMS = ("start", "independent", *OBJECTIVES)
SELECTION_RULE = "KL/MSE: lowest validation PPL, then output relative squared error, then KL; ties retain start. Independent is the unselected original control."


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_child(argv, out, tag):
    """No shell, isolated process, saved exact command and complete stdout/stderr."""
    log = out / (tag + ".log")
    with (out / "commands.jsonl").open("a") as f:
        f.write(json.dumps(dict(tag=tag, argv=argv, cwd=str(ROOT))) + "\n")
    print(f"{tag}: {' '.join(str(a) for a in argv)}", flush=True)
    with log.open("w") as f:
        subprocess.run([str(a) for a in argv], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def wait_for_existing_gpu_work(pid):
    """Also wait for a pre-existing refinement's follow-on evaluator."""
    print(f"Waiting for GPU process {pid} and any follow-on quantization/evaluation jobs.", flush=True)
    quiet_checks = 0
    last = None
    while quiet_checks < 3:
        try:
            os.kill(pid, 0)
            target_alive = True
        except ProcessLookupError:
            target_alive = False
        jobs = subprocess.run(["pgrep", "-fl", r"(refine_qk_checkpoint|eval_qk_checkpoint|run_quantization)\.py"],
                              capture_output=True, text=True)
        if jobs.returncode not in (0, 1):
            raise RuntimeError(f"cannot verify GPU jobs are idle: {jobs.stderr}")
        active = jobs.stdout.strip()
        quiet_checks = 0 if target_alive or active else quiet_checks + 1
        if active != last:
            print(active or "No existing GPU jobs; checking for follow-on evaluations.", flush=True)
            last = active
        time.sleep(5)


def non_qk_hash(path):
    """Tensor-content hash: serialization/sharding details do not affect it."""
    from safetensors import safe_open
    digest = hashlib.sha256()
    for shard in sorted(Path(path).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in sorted(f.keys()):
                if key.endswith(("q_proj.weight", "k_proj.weight")):
                    continue
                t = f.get_tensor(key).contiguous()
                digest.update(key.encode())
                digest.update(str((tuple(t.shape), t.dtype)).encode())
                digest.update(t.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _tokens(args, split):
    seqlen = args.seq_len if split == "calibration" else args.eval_seq_len
    specified = getattr(args, split + "_file")
    if specified:
        tokens = torch.load(specified, map_location="cpu", weights_only=True)
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
        if split == "calibration":
            from auto_quant.calibration.data import get_calibration_batches
            tokens = torch.cat(get_calibration_batches(tokenizer, nsamples=args.n_samples,
                seqlen=args.seq_len, seed=args.seed, dataset="wikitext2", dataset_root=args.dataset_root))
        else:
            from datasets import load_dataset
            from auto_quant.calibration.data import resolve_data_root, resolve_datasets_dir
            root = resolve_datasets_dir(resolve_data_root(args.dataset_root))
            wiki = root / "wikitext" if root else None
            data = load_dataset(str(wiki) if wiki and wiki.is_dir() else "Salesforce/wikitext",
                                "wikitext-2-raw-v1", split=split)
            ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids.flatten()
            limit = (ids.numel() // seqlen) * seqlen
            tokens = ids[:limit].reshape(-1, seqlen)
    if not torch.is_tensor(tokens) or tokens.ndim != 2 or tokens.shape[1] != seqlen:
        raise ValueError(f"{split} tokens must be a [windows, {seqlen}] tensor")
    if tokens.is_floating_point() or tokens.shape[0] < 2:
        raise ValueError(f"{split} requires at least two integer token windows")
    if split == "calibration" and tokens.shape[0] != args.n_samples:
        raise ValueError("calibration-file row count must match --n-samples")
    return tokens.to(torch.int64)


def _scoring(args, objective):
    """``(scoring, q_moment_order)`` of a full-objective arm."""
    if objective != "attention_kl":
        return "direct", None
    scoring = args.kl_scoring or ("cached" if args.acceptance == "scalar" else "direct")
    return scoring, args.q_moment_order if scoring == "cached" else None


def _joint_options(args, objective):
    if objective == "independent":
        return []
    scoring, order = _scoring(args, objective)
    options = ["--objective", objective, "--acceptance", args.acceptance, "--scoring", scoring,
               "--qk-min-gain-eps", str(args.min_gain_eps)]
    return options + (["--q-moment-order", str(order)] if order is not None else [])


def _refine_command(args, output, objective, *, block, proposal_budget, exact_budget, profile=False):
    joint = _joint_options(args, objective)
    command = [sys.executable, str(ROOT / "scripts/refine_qk_checkpoint.py"),
               "--fp-model", args.fp_model, "--checkpoint", args.checkpoint, "--device", args.device,
               "--mode", "independent" if objective == "independent" else "alternating", *joint,
               "--rounds", "1" if profile else str(args.rounds), "--radius", str(args.radius),
               "--block", str(block), "--tile", str(args.tile), "--max-displacement", str(args.max_displacement),
               "--proposal-budget", str(proposal_budget), "--exact-budget", str(exact_budget),
               "--near-zero", str(args.near_zero), "--accept-atol", str(args.accept_atol),
               "--diagnostic-limit", str(args.profile_probes if profile else 0), "--no-guard",
               "--n-samples", str(args.n_samples), "--seq-len", str(args.seq_len), "--seed", str(args.seed),
               "--calibration-file", str(args.output / "calibration.pt"), "--json", str(output)]
    if profile:
        command += ["--max-layers", "1"]
    else:
        command += ["--output-dir", str(args.output / objective)]
    return command


def check_acceptance(result, acceptance, tag, **expected):
    """The child must have run the requested acceptance mode (and ``expected`` options), never a silent default."""
    options = result.get("objective_options") or {}
    for key, value in dict(acceptance=acceptance, **expected).items():
        used = {options.get(key)} | {layer.get(key) for layer in result.get("per_layer", ())}
        if used != {value}:
            name = "acceptance" if key == "acceptance" else key
            raise ValueError(f"{tag} ran {name} {sorted(map(str, used))}, expected {value!r}")


def _expected(args, objective):
    scoring, order = _scoring(args, objective)
    return dict(scoring=scoring, q_moment_order=order, min_gain_eps=float(args.min_gain_eps))


def _evaluate(args, checkpoint, split, tag):
    path = args.output / (tag + ".json")
    run_child([sys.executable, str(ROOT / "scripts/eval_qk_checkpoint.py"),
               "--checkpoint", str(checkpoint), "--fp-model", args.fp_model, "--device", args.device,
               "--seq-len", str(args.eval_seq_len), "--split", split,
               "--windows-file", str(args.output / (split + ".pt")),
               "--logit-windows", str(args.metric_windows), "--tile", str(args.tile), "--output", str(path)],
              args.output, tag)
    result = json.loads(path.read_text())
    for key in ("wikitext2_ppl", "heldout_attention_kl", "heldout_attention_output_relative_squared_error"):
        if not math.isfinite(result[key]):
            raise ValueError(f"nonfinite {key} in {tag}")
    return result


def selection_key(metrics):
    return (metrics["wikitext2_ppl"], metrics["heldout_attention_output_relative_squared_error"],
            metrics["heldout_attention_kl"])


def table(rows):
    text = ["| Arm (selected checkpoint) | Test PPL | Held-out KL | Relative squared output error after WO | Refinement s | Peak accelerator GiB |",
            "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        peak = row["peak_allocated_bytes"]
        memory = "N/A" if peak is None else f"{peak / 2**30:.3f}"
        text.append(f"| {row['arm']} ({row['selected']}) | {row['test_ppl']:.6f} | {row['attention_kl']:.6g} | "
                    f"{row['output_relative_squared_error']:.6g} | {row['refinement_wall_s']:.3f} | {memory} |")
    return "\n".join(text) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fp-model", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--stage", choices=("profile", "run", "all"), default="all")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset-root")
    p.add_argument("--calibration-file")
    p.add_argument("--validation-file")
    p.add_argument("--test-file")
    p.add_argument("--data-label", default="WikiText-2 raw v1", help="must identify synthetic smoke data explicitly")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--eval-seq-len", type=int, default=None, help="PPL/held-out context length; default calibration length")
    p.add_argument("--metric-windows", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--max-displacement", type=int, default=2)
    p.add_argument("--tile", type=int, default=32)
    p.add_argument("--acceptance", choices=("scalar", "block"), default="scalar",
                   help="acceptance mode of both full objectives, in profiling and refinement (scalar: strict "
                        "descent at every committed code; block: one endpoint check per proposed block)")
    p.add_argument("--min-gain-eps", type=float, default=0.0,
                   help="relative minimum decrease of both full objectives: accept only decreases above "
                        "max(--accept-atol, eps * L_A / (head_dim * in_features))")
    p.add_argument("--kl-scoring", choices=("cached", "direct"), default=None,
                   help="attention_kl scorer (default: cached with scalar acceptance, direct with block)")
    p.add_argument("--q-moment-order", type=int, choices=(4, 6), default=4,
                   help="cached scoring: order of the Q central-moment bracket")
    p.add_argument("--profile-blocks", default="4,8,16")
    p.add_argument("--profile-proposals", type=int, default=8)
    p.add_argument("--profile-exact-budget", type=int, default=256)
    p.add_argument("--profile-probes", type=int, default=16)
    p.add_argument("--seconds-per-layer", type=float, default=60,
                   help="estimate a common proposal budget from the slower layer-0 objective")
    p.add_argument("--proposal-budget", type=int, default=None, help="override the profile-derived budget for both objectives")
    p.add_argument("--exact-budget", type=int, default=None)
    p.add_argument("--near-zero", type=float, default=1e-10)
    p.add_argument("--accept-atol", type=float, default=1e-12)
    p.add_argument("--wait-for-pid", type=int, default=None, help="wait for an existing GPU job before profiling/timing")
    args = p.parse_args()
    args.output = args.output.resolve()
    args.eval_seq_len = args.eval_seq_len or args.seq_len
    args.checkpoint = str(Path(args.checkpoint).resolve())
    args.fp_model = str(Path(args.fp_model).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.n_samples < 2 or args.metric_windows < 2:
        p.error("use multiple calibration and held-out windows")
    if args.kl_scoring == "cached" and args.acceptance != "scalar":
        p.error("--kl-scoring cached needs --acceptance scalar")
    if not (args.min_gain_eps >= 0 and args.min_gain_eps < float("inf")):
        p.error("--min-gain-eps must be finite and >= 0")
    quantizers = load_quantizers(args.checkpoint)
    if any(int(q.bits) != 4 for q in quantizers.values()):
        p.error("matched benchmark requires a W4 checkpoint")
    spec = {key: value for key, value in vars(args).items() if key not in ("output", "stage", "wait_for_pid")}
    spec["source_sha256"] = checkpoint_sha256(args.checkpoint)
    plan_path = args.output / "plan.json"
    if args.wait_for_pid:
        wait_for_existing_gpu_work(args.wait_for_pid)
    if args.stage in ("profile", "all"):
        if plan_path.exists():
            raise FileExistsError("plan.json already exists; use a new output directory or --stage run")
        calibration = _tokens(args, "calibration")
        torch.save(calibration, args.output / "calibration.pt")
        spec["calibration_sha256"] = token_windows_sha256(list(calibration.split(1)))
        profiles = []
        for block in [int(x) for x in args.profile_blocks.split(",")]:
            for objective in OBJECTIVES:
                tag = f"profile_{objective}_block{block}"
                path = args.output / (tag + ".json")
                run_child(_refine_command(args, path, objective, block=block,
                    proposal_budget=args.profile_proposals, exact_budget=args.profile_exact_budget, profile=True), args.output, tag)
                result = json.loads(path.read_text())
                check_acceptance(result, args.acceptance, tag, **_expected(args, objective))
                layer = result["per_layer"][0]
                profiles.append(dict(objective=objective, block=block, acceptance=args.acceptance,
                    refinement_wall_s=result["refinement_wall_s"],
                    peak_allocated_bytes=result["peak_allocated_bytes"], kernel_time=layer["kernel_time"],
                    counts=layer["counts"], proxy_accuracy=layer["proxy_accuracy"]))
        # Common block, chosen on calibration cost only; both methods contribute.
        cost = {}
        for profile in profiles:
            per_weight = profile["refinement_wall_s"] / max(profile["counts"]["root_weight_coordinates"], 1)
            cost[profile["block"]] = max(cost.get(profile["block"], 0), per_weight)
        block = min(cost, key=cost.get)
        slow_root = max(r["refinement_wall_s"] / max(r["counts"]["attempted_root_blocks"], 1)
                        for r in profiles if r["block"] == block)
        proposals = args.proposal_budget
        if proposals is None:
            proposals = max(1, min(256, int(args.seconds_per_layer / (2 * args.rounds * slow_root))))
        exact = args.exact_budget
        if exact is None:
            exact = proposals * block * (4 * args.radius + 2)
        plan = dict(spec=spec, block=block, acceptance=args.acceptance, proposal_budget=proposals,
                    exact_budget=exact, profiles=profiles,
                    block_selection="minimize worst-objective layer-0 seconds per scheduled weight coordinate, "
                                    f"profiled with {args.acceptance} acceptance",
                    selection_rule=SELECTION_RULE, non_qk_sha256=non_qk_hash(args.checkpoint))
        write_json(plan_path, plan)
    else:
        plan = json.loads(plan_path.read_text())
        for key, value in spec.items():
            if plan["spec"].get(key) != value:
                raise ValueError(f"profile/run mismatch for {key}; preserve the profiled settings")
    if args.stage == "profile":
        print(f"Profile complete: {plan_path}", flush=True)
        return
    if (args.output / "selection.json").exists():
        raise FileExistsError("selection.json exists; do not reuse test results for development")
    frozen_calibration = torch.load(args.output / "calibration.pt", weights_only=True)
    if token_windows_sha256(list(frozen_calibration.split(1))) != plan["spec"]["calibration_sha256"]:
        raise ValueError("calibration tokens changed since profiling")
    refinements = {}
    for arm in ARMS[1:]:
        path = args.output / (arm + "_refine.json")
        run_child(_refine_command(args, path, arm, block=plan["block"], proposal_budget=plan["proposal_budget"],
                                  exact_budget=plan["exact_budget"]), args.output, arm + "_refine")
        refinements[arm] = json.loads(path.read_text())
        if arm != "independent":
            check_acceptance(refinements[arm], args.acceptance, arm + "_refine",  # spec check: = plan
                             **_expected(args, arm))
        if refinements[arm]["source_sha256"] != spec["source_sha256"]:
            raise ValueError("refinement source checkpoint changed")
        if refinements[arm]["calibration_sha256"] != plan["spec"]["calibration_sha256"]:
            raise ValueError("calibration windows differ between arms")
        if non_qk_hash(args.output / arm) != plan["non_qk_sha256"]:
            raise ValueError(f"non-Q/K weights changed in {arm}")
    torch.save(_tokens(args, "validation"), args.output / "validation.pt")
    validation = {"start": _evaluate(args, args.checkpoint, "validation", "start_validation")}
    selected = {"start": "start"}
    for arm in ARMS[1:]:
        validation[arm] = _evaluate(args, args.output / arm, "validation", arm + "_validation")
        selected[arm] = arm if arm == "independent" or selection_key(validation[arm]) < selection_key(validation["start"]) else "start"
    write_json(args.output / "selection.json", dict(rule=SELECTION_RULE, selected=selected, validation=validation))
    # No test inference occurs until the common selection rule has been applied
    # and the selected checkpoints are durably recorded.
    torch.save(_tokens(args, "test"), args.output / "test.pt")
    tests = {}
    rows = []
    for arm in ARMS:
        chosen = selected[arm]
        if chosen not in tests:
            checkpoint = args.checkpoint if chosen == "start" else args.output / chosen
            tests[chosen] = _evaluate(args, checkpoint, "test", chosen + "_test")
        m, r = tests[chosen], refinements.get(arm, {})
        rows.append(dict(arm=arm, selected=chosen, test_ppl=m["wikitext2_ppl"],
                         attention_kl=m["heldout_attention_kl"],
                         output_relative_squared_error=m["heldout_attention_output_relative_squared_error"],
                         refinement_wall_s=r.get("refinement_wall_s", 0.0),
                         peak_allocated_bytes=r.get("peak_allocated_bytes"), peak_method=r.get("peak_method", "no refinement"),
                         checkpoint_sha256=m["sha256"]))
    write_json(args.output / "results.json", dict(spec=plan["spec"], plan=plan, selection=selected, rows=rows,
        test=tests, timing="refinement includes statistics, proposals, exact verification and forward propagation; "
                          "excludes checkpoint loading/saving, raw-logit diagnostics, validation/test and profiling",
        memory="allocator peak over refinement including statistics and verification; see each arm's peak_method"))
    (args.output / "results.md").write_text(f"Data: {args.data_label}\n\n" + table(rows))
    print(table(rows), flush=True)


if __name__ == "__main__":
    main()
