#!/usr/bin/env python
"""One acceptance run of the calibration-order changes on a real model.

Experiment A (GPTQ family): ``--order registration`` solves a block's groups in
module registration order, as releases before the fix did (the forward-order
check is switched off for that arm); ``--order dependency`` is the current
behaviour. Nothing else differs between the two arms.

Experiment B (RTN + ReQuant): ``--schedule single_pass`` (default, historical)
against ``--schedule dependency_aware``.

Every run loads the checkpoint from disk, draws the same disjoint calibration
windows (WikiText-2 train, seeded), evaluates perplexity on disjoint held-out
windows (WikiText-2 test), writes nothing but ``result.json`` (no model
export), and refuses an output directory that exists. ``result.json`` records
the token hashes, the effective Phase-2 objective and solver, the dependency
stages, wall time, peak GPU memory, a digest of the quantized weights and the
residual diagnostics of ``--diagnose-windows`` calibration windows per block
(``auto_quant/calibration/residual_diagnostics.py``).

Example (dense control, small smoke)::

    CUDA_VISIBLE_DEVICES=0 python scripts/acceptance/calibration_order_run.py \\
        --model /share/models/Qwen3-0.6B --algorithm rtn --schedule dependency_aware \\
        --requant-beta 1 --n-samples 16 --seq-len 256 --eval-windows 16 --out /tmp/smoke/b1_dep
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Checkpoint directory (loaded fresh).")
    p.add_argument("--out", required=True, help="New output directory (must not exist).")
    p.add_argument("--algorithm", choices=("rtn", "gptq", "gptaq"), required=True)
    p.add_argument("--order", choices=("dependency", "registration"), default="dependency",
                   help="GPTQ family: 'registration' reproduces the order before the fix.")
    p.add_argument("--schedule", choices=("single_pass", "dependency_aware"), default="single_pass",
                   help="RTN + ReQuant statistics schedule.")
    p.add_argument("--requant-beta", default="none",
                   help="'none' disables ReQuant; a number enables it with that beta (0 is enabled, H-only).")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--alpha", type=float, default=0.25, help="GPTAQ alpha (fixed at 0.25 in the plan).")
    p.add_argument("--damp-percent", type=float, default=0.01)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-samples", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-windows", type=int, default=0, help="Held-out windows (0: every full window).")
    p.add_argument("--eval-seq-len", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--dataset-root", default="/home/mayongge/dataset")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--device-map", default=None, help="e.g. '0,cpu' to stream blocks of a model that exceeds one GPU.")
    p.add_argument("--acts-device", default="auto")
    p.add_argument("--hessian-device", default="auto")
    p.add_argument("--solve-intra-parallel", type=int, default=1)
    p.add_argument("--eval-device-map", default=None,
                   help="GPU indices to spread the model over for evaluation, e.g. '0,1,2,3' (default: --device).")
    p.add_argument("--diagnose-windows", type=int, default=4,
                   help="Calibration windows per block for the residual diagnostics (0: off).")
    p.add_argument("--max-layers", type=int, default=0,
                   help="Smoke only: stop after this many blocks (no evaluation, no weight digest).")
    p.add_argument("--dry-run", action="store_true", help="Print the plan and the dependency stages; quantize nothing.")
    return p.parse_args()


def sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def split_tokens(tokenizer, dataset_root: str, split: str) -> torch.Tensor:
    from datasets import load_dataset

    local = Path(dataset_root) / "wikitext"
    source = str(local) if local.is_dir() else "Salesforce/wikitext"
    data = load_dataset(source, "wikitext-2-raw-v1", split=split)
    return tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids[0].to(torch.long)


def disjoint_windows(ids: torch.Tensor, seqlen: int, count: int, seed: int | None) -> torch.Tensor:
    """``count`` non-overlapping ``seqlen`` windows of ``ids`` (seeded choice; ``seed=None``: the first ones)."""
    available = ids.numel() // seqlen
    if count <= 0:
        count = available
    if count > available:
        raise SystemExit(f"only {available} disjoint windows of {seqlen} tokens are available, {count} requested")
    windows = ids[: available * seqlen].reshape(available, seqlen)
    if seed is None:
        return windows[:count].clone()
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(available, generator=generator)[:count].sort().values
    return windows[chosen].clone()


def build_config(args):
    from auto_quant import GPTAQConfig, GPTQConfig, RTNConfig
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.config import ReQuantHParams

    use_requant = args.requant_beta.lower() != "none"
    requant = ReQuantHParams(
        num_sweeps=4, num_candidates=2, beta=float(args.requant_beta) if use_requant else 0.25,
        mismatch="paired", min_gain_eps=0.2, lambda_anchor=0.0, threshold="exact", strategy="parallel_greedy",
        rtn_calibration_schedule=args.schedule if args.algorithm == "rtn" else "single_pass",
    )
    common = dict(
        bits=args.bits, sym=True, group_size=args.group_size, clip_scale_search=False, a_bits=16,
        use_requant=use_requant, requant=requant, rotation=RotationConfig(enabled=False),
    )
    if args.algorithm == "rtn":
        return RTNConfig(**common)
    family = dict(act_order=True, damp_percent=args.damp_percent, block_size=args.block_size)
    if args.algorithm == "gptq":
        return GPTQConfig(**common, **family)
    return GPTAQConfig(**common, **family, alpha=args.alpha)


def load_model(path: str, load_device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from auto_quant.modeling.moe_unfuse import patch_fused_moe_loading, prepare_fused_moe_after_load

    patched = patch_fused_moe_loading(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map=load_device, trust_remote_code=True)
    prepare_fused_moe_after_load(model, patched)
    model.eval().requires_grad_(False)
    return model, AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def stage_structure(model, config, legacy_order: bool) -> dict:
    """Groups and dependency stages of the first block of every layer type."""
    from auto_quant.calibration import driver
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from auto_quant.modeling.dependency import dependency_stages

    analyzer = ModelAnalyzer(model)
    layers = analyzer.get_layers()
    types = list(getattr(getattr(model, "config", None), "layer_types", None) or ["block"] * len(layers))
    structure = {}
    for index, block in enumerate(layers):
        kind = types[index] if index < len(types) else "block"
        if kind in structure:
            continue
        registration = driver._filtered_groups(analyzer.get_registration_groups(block), config)
        dependency = driver._filtered_groups(analyzer.get_sequential_groups(block), config)
        moved = [names for a, names in zip(registration, dependency) if a != names]
        stages = dependency_stages(dependency)
        structure[kind] = {
            "first_layer": index,
            "groups": len(dependency),
            "order_differs_from_registration": registration != dependency,
            "first_registration_groups": registration[:6],
            "first_dependency_groups": dependency[:6],
            "groups_at_a_different_position": len(moved),
            "stages": [len(stage) for stage in stages],
            "stage_heads": [[names[0] for names in stage[:3]] for stage in stages],
        }
    return {
        "layers": len(layers),
        "layer_types": structure,
        "calibration_order_identity": None if legacy_order else driver._calibration_order_identity(analyzer, config),
    }


@torch.no_grad()
def perplexity(model, windows: torch.Tensor, device, batch_size: int) -> dict:
    total, tokens = 0.0, 0
    for start in range(0, windows.shape[0], batch_size):
        batch = windows[start : start + batch_size].to(device)
        logits = model(batch).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1).to(logits.device), reduction="sum"
        )
        total += float(loss.double())
        tokens += batch[:, 1:].numel()
    return {"nll": total / tokens, "ppl": math.exp(total / tokens), "tokens": tokens, "windows": int(windows.shape[0])}


def weights_digest(model, quantizers) -> dict:
    """SHA-256 over every quantized linear, in key order, and whether all of them are finite."""
    from auto_quant.modeling.analyzer import ModelAnalyzer

    analyzer = ModelAnalyzer(model)
    digest, finite, count = hashlib.sha256(), True, 0
    blocks = analyzer.get_layers()
    for key in sorted(quantizers):
        _, _, index, name = key.split(".", 3)
        weight = blocks[int(index)].get_submodule(name).weight.detach()
        finite = finite and bool(torch.isfinite(weight).all())
        digest.update(key.encode())
        digest.update(weight.cpu().contiguous().view(torch.int16 if weight.dtype != torch.float32 else torch.int32).numpy().tobytes())
        count += 1
    return {"sha256": digest.hexdigest(), "finite": finite, "linears": count}


class _Stop(Exception):
    pass


def staleness_summary(diagnostics) -> dict:
    """GPTQ family: statistics inputs against the finished block's inputs, over all blocks."""
    rows = [dict(row, layer=entry["layer"]) for entry in diagnostics for row in entry.get("collected_inputs", [])]
    gaps = sorted(row["statistics_gap"] for row in rows if row["statistics_gap"] is not None)
    losses = sorted(row["loss_gap"] for row in rows if row["loss_gap"] is not None)
    stale = [row for row in rows if (row["statistics_gap"] or 0.0) > 1e-6]

    def median(values):
        return values[len(values) // 2] if values else None

    worst = sorted(stale, key=lambda row: -row["statistics_gap"])[:20]
    return {
        "projections": len(rows),
        "stale": len(stale),
        "stale_names": sorted({row["name"].split(".", 1)[-1] if row["name"][:1].isdigit() else row["name"]
                               for row in stale})[:50],
        "statistics_gap_median": median(gaps),
        "statistics_gap_max": gaps[-1] if gaps else None,
        "loss_gap_median": median(losses),
        "loss_gap_max": losses[-1] if losses else None,
        "stale_statistics_gap_median": median(sorted(row["statistics_gap"] for row in stale)),
        "stale_loss_gap_median": median(sorted(row["loss_gap"] for row in stale if row["loss_gap"] is not None)),
        "worst": worst,
    }


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists: every acceptance run writes to a new directory")
    if args.algorithm == "rtn" and args.order != "dependency":
        raise SystemExit("--order applies to gptq / gptaq (Experiment A)")
    if args.algorithm != "rtn" and args.schedule != "single_pass":
        raise SystemExit("--schedule applies to rtn (Experiment B)")
    legacy = args.order == "registration"
    if legacy:
        os.environ["AUTOQUANT_FORWARD_ORDER_CHECK"] = "0"

    from auto_quant import AutoQuant, CalibrationConfig
    from auto_quant.calibration import driver
    from auto_quant.calibration.residual_diagnostics import observe_blocks
    from auto_quant.config import resolve_requant_policy
    from auto_quant.modeling.analyzer import ModelAnalyzer

    if legacy:
        # Experiment A, "original" arm: the group order of releases before the fix.
        ModelAnalyzer.get_sequential_groups = ModelAnalyzer.get_registration_groups

    config = build_config(args)
    policy = resolve_requant_policy(config)
    policy.check_supported(config)
    load_device = "cpu" if args.device_map else args.device
    started = time.time()
    model, tokenizer = load_model(args.model, load_device)
    load_seconds = time.time() - started

    train = split_tokens(tokenizer, args.dataset_root, "train")
    test = split_tokens(tokenizer, args.dataset_root, "test")
    calibration = disjoint_windows(train, args.seq_len, args.n_samples, args.seed)
    held_out = disjoint_windows(test, args.eval_seq_len, args.eval_windows, None)
    result = {
        "argv": sys.argv,
        "model": str(Path(args.model).resolve()),
        "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "dirty": bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                                     capture_output=True, text=True).stdout.strip()),
        "versions": {"torch": torch.__version__, "cuda": torch.version.cuda,
                     "transformers": __import__("transformers").__version__},
        "experiment": "B: RTN statistics schedule" if args.algorithm == "rtn" else "A: GPTQ-family group order",
        "algorithm": args.algorithm,
        "order": None if args.algorithm == "rtn" else args.order,
        "schedule": policy.rtn_calibration_schedule if args.algorithm == "rtn" else None,
        "requant": policy.summary(),
        "solver": {"strategy": str(config.requant.strategy), "num_sweeps": config.requant.num_sweeps,
                   "num_candidates": config.requant.num_candidates, "min_gain_eps": config.requant.min_gain_eps,
                   "lambda_anchor": config.requant.lambda_anchor},
        "grid": {"bits": args.bits, "sym": True, "group_size": args.group_size, "a_bits": 16,
                 "act_order": args.algorithm != "rtn", "damp_percent": args.damp_percent,
                 "block_size": args.block_size, "alpha": args.alpha if args.algorithm == "gptaq" else None,
                 "rotation": False, "clip_scale_search": False, "dtype": "bfloat16"},
        "calibration": {"dataset": "wikitext-2-raw-v1/train", "windows": int(calibration.shape[0]),
                        "seq_len": args.seq_len, "seed": args.seed, "disjoint": True, "sha256": sha256(calibration)},
        "held_out": {"dataset": "wikitext-2-raw-v1/test", "windows": int(held_out.shape[0]),
                     "seq_len": args.eval_seq_len, "sha256": sha256(held_out)},
        "structure": stage_structure(model, config, legacy),
        "load_seconds": load_seconds,
    }
    print(json.dumps({k: result[k] for k in ("experiment", "algorithm", "order", "schedule", "structure")}, indent=2))
    if args.dry_run:
        return
    out.mkdir(parents=True)

    batches = [calibration[i : i + args.batch_size] for i in range(0, calibration.shape[0], args.batch_size)]
    quant = AutoQuant(
        model, quant_config=config,
        calibration_config=CalibrationConfig(nsamples=args.n_samples, seqlen=args.seq_len,
                                             batch_size=args.batch_size, seed=args.seed),
        tokenizer=tokenizer, calib_data=batches, device=args.device, device_map=args.device_map,
        acts_device=args.acts_device, hessian_device=args.hessian_device,
        solve_intra_parallel=args.solve_intra_parallel,
    )
    blocks_done = []
    real_persist = driver._persist_block

    def persist(session, block, *a, **k):
        value = real_persist(session, block, *a, **k)
        blocks_done.append(block.index)
        if args.max_layers and len(blocks_done) >= args.max_layers:
            raise _Stop
        return value

    driver._persist_block = persist
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)
    diagnostics: list = []
    stopped = False
    started = time.time()
    try:
        if args.diagnose_windows > 0:
            with observe_blocks(windows=args.diagnose_windows, sink=diagnostics):
                quantizers = quant.quantize()
        else:
            quantizers = quant.quantize()
    except _Stop:
        stopped, quantizers = True, {}
    finally:
        driver._persist_block = real_persist
    seconds = time.time() - started
    result.update(
        quantize_seconds=seconds,
        diagnostics_seconds=sum(entry["seconds"] for entry in diagnostics),
        diagnostics_raised_peak=any(entry["raised_peak"] for entry in diagnostics),
        blocks=len(blocks_done),
        stopped_after_max_layers=stopped,
        peak_memory_mib={
            f"cuda:{index}": {"allocated": torch.cuda.max_memory_allocated(index) / 2**20,
                              "reserved": torch.cuda.max_memory_reserved(index) / 2**20}
            for index in range(torch.cuda.device_count())
        },
        residual=[{k: v for k, v in entry.items() if k not in ("losses", "collected_inputs")} for entry in diagnostics],
        input_staleness=staleness_summary(diagnostics),
        reversals=sum(entry["reversals"] for entry in diagnostics),
        projections_diagnosed=sum(entry["projections"] for entry in diagnostics),
        blocks_increment_more_accurate=sum(entry["residual"]["increment_more_accurate"] for entry in diagnostics),
        blocks_output_less_accurate=sum(entry["residual"]["output_less_accurate"] for entry in diagnostics),
    )
    (out / "projection_losses.json").write_text(
        json.dumps([
            {"layer": entry["layer"], "losses": entry["losses"], "collected_inputs": entry.get("collected_inputs", [])}
            for entry in diagnostics
        ]),
        encoding="utf-8",
    )
    if not stopped:
        result["weights"] = weights_digest(model, quantizers)
        if not result["weights"]["finite"]:
            raise SystemExit("non-finite quantized weights")
        if args.eval_device_map:
            from accelerate import dispatch_model
            from accelerate.utils import infer_auto_device_map

            gpus = [int(x) for x in args.eval_device_map.split(",")]
            limits = {i: ("22GiB" if i in gpus else "0GiB") for i in range(torch.cuda.device_count())}
            model = dispatch_model(model, device_map=infer_auto_device_map(
                model, max_memory=limits, no_split_module_classes=[type(ModelAnalyzer(model).get_layers()[0]).__name__]))
            eval_device = f"cuda:{gpus[0]}"
        else:
            model = model.to(args.device)
            eval_device = args.device
        started = time.time()
        result["held_out"].update(perplexity(model, held_out, eval_device, args.eval_batch_size))
        result["eval_seconds"] = time.time() - started
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    brief = {k: result.get(k) for k in ("algorithm", "order", "schedule", "quantize_seconds", "blocks", "reversals",
                                        "projections_diagnosed", "blocks_output_less_accurate", "input_staleness")}
    brief["ppl"] = result["held_out"].get("ppl")
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
