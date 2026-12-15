#!/usr/bin/env python
"""Phase-2 on a frozen prefix: reconstruction target x search rule x acceptance margin.

Matched arms on sampled query-projection rows of a local Qwen3 checkpoint.
Within one block, calibration draw and initialiser every arm starts from the
same codes, scales, zero points, column order and statistics, sees the same
calibration and held-out activations of the same frozen prefix, and gets the
same radius and sweep budget. Only these differ:

    beta       0 (shared-input target, w U), 0.25, 1 (reference-output target, w X)
    strategy   cyclic, parallel_greedy
    margin     zero        min_gain_eps=0
               surrogate   min_gain_eps=EPS, requant.threshold=surrogate (historical)
               exact       min_gain_eps=EPS, requant.threshold=exact

``beta=0`` is a *shared-input, CDQuant-style objective* solved by AutoQuant's
kernels from AutoQuant's initialisers. It is not a reproduction of published
CDQuant: its clipping, regularisation, block solver, budgets and models are
outside this comparison.

Reported per arm (float64, from the samples, original column order):

    objective      L_beta(Q) = (2/n) ||W [U + beta (X - U)] - Q U||^2, start and end
    reference      L_1(Q)    = (2/n) ||W X - Q U||^2 on the calibration draw
    held-out       100 ||W Xv - Q Uv||^2 / ||W Xv||^2 on windows never calibrated on
    accepted       code changes
    floor rows     rows whose tracked loss is at the 1e-12 floor of the margin, at
                   the start and at the end. The historical rule tracks
                   S = L_beta - K (K = beta^2 (2/n) ||w (X - U)||^2 does not depend
                   on Q); S <= 0 puts a row on the floor, where the margin vanishes.
    seconds        solver wall time (best of --repeats)

These are local reconstruction errors of 64 rows per block. They say nothing
about perplexity. The script performs no downloads.

    python scripts/study_requant_target_and_margin.py \\
        --model /path/to/Qwen3-0.6B --data /path/to/wikitext-2-raw-v1 --output study.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from auto_quant.kernels import hessian, requant  # noqa: E402
from auto_quant.kernels.quant_primitives import WeightQuantizer  # noqa: E402

BETAS = (0.0, 0.25, 1.0)
STRATEGIES = ("cyclic", "parallel_greedy")
FLOOR = 1e-12  # the kernel's clamp of the tracked row loss


def _windows(root: Path, tokenizer, split: str, count: int, length: int, seed: int):
    import pyarrow.parquet as pq

    table = pq.read_table(root / f"{split}-00000-of-00001.parquet", columns=["text"])
    encoded = tokenizer.encode("\n\n".join(table["text"].to_pylist()), add_special_tokens=False)
    ids = torch.tensor(encoded.ids, dtype=torch.long)
    pool = ids[:len(ids) // length * length].view(-1, length)
    index = np.random.default_rng(seed).choice(len(pool), count, replace=False)
    return pool[index], index.tolist()


def _rtn_grid(w: torch.Tensor):
    """Asymmetric per-row W4 min/max grid, no clipping: codes, scale, zero point."""
    lo = w.amin(1, keepdim=True).clamp_max(0)
    hi = w.amax(1, keepdim=True).clamp_min(0)
    scale = ((hi - lo) / 15).clamp_min(1e-12)
    zero = (-lo / scale).round().clamp(0, 15)
    codes = ((w / scale).round() + zero).clamp(0, 15)
    return codes, scale.expand_as(w).contiguous(), zero.expand_as(w).contiguous()


def _propagate(layer, hidden, position_embeddings, mask):
    out = []
    for batch in hidden.split(4):
        result = layer(batch, attention_mask=mask, position_embeddings=position_embeddings, use_cache=False)
        out.append(result[0] if isinstance(result, tuple) else result)
    out = torch.cat(out)
    if not torch.isfinite(out).all():
        raise FloatingPointError("non-finite prefix activations")
    return out


def _row_losses(w, q, x, u, beta):
    """Per-row ``L_beta`` and its ``Q``-independent part ``K`` (float64, columns are tokens)."""
    factor = 2.0 / u.shape[1]
    mismatch = w @ (x - u)
    residual = (w - q) @ u
    return factor * (residual + beta * mismatch).square().sum(1), factor * beta * beta * mismatch.square().sum(1)


def _initial_states(w, x, u):
    """Starting point of each initialiser: tensors in its own column order, plus ``invperm``."""
    rows, cols = w.shape
    # -- GPTQ: the deferred job of AutoQuant's wrapper (symmetric W4, clip search, activation order).
    mod = torch.nn.Linear(cols, rows, bias=False)
    mod.weight.copy_(w.float())
    wrapper = requant.GPTQReQuant(mod, use_dxxt=True, use_phase1_dxxt=False, use_phase2_dxxt=True)
    wrapper.track_row_energy([wrapper])
    wrapper.fp_inp = [x.float()]
    wrapper.add_batch(u.T.float(), None)
    wrapper.quantizer = WeightQuantizer()
    wrapper.quantizer.configure(4, perchannel=True, sym=True, clip_scale_search=True, weight_groupsize=-1)
    wrapper.fasterquant(actorder=True, requant_beta=0.25, defer_requant=True)
    job = wrapper.take_pending_requant_job()
    assert job.dXXT is not None and job.invperm is not None and job.row_energy is not None
    torch.testing.assert_close(job.W_orig[:, job.invperm].double(), w)
    gptq = dict(
        W=job.W_orig, Q=job.Q_w, Z=job.W_int, scale=job.scale, zero=job.zero, H=job.H_orig, C=job.dXXT,
        min_int=job.min_int, max_int=job.max_int, invperm=job.invperm, energy=job.row_energy.float(),
    )
    # -- RTN: asymmetric per-row min/max codes in the natural column order.
    codes, scale, zero = (t.float() for t in _rtn_grid(w))
    factor = 2.0 / u.shape[1]
    rtn = dict(
        W=w.float(), Q=(codes - zero) * scale, Z=codes, scale=scale, zero=zero,  # decoded in the solve dtype
        H=(factor * (u @ u.T)).float(), C=(factor * ((x - u) @ u.T)).float(), min_int=0, max_int=15, invperm=None,
        energy=None,
    )
    # One statistic for both: the kernel's streamed row energy, checked against the samples.
    direct = factor * (w @ (x - u)).square().sum(1)
    energy_error = float(((gptq["energy"].double() - direct).abs() / direct.clamp_min(1e-300)).max())
    rtn["energy"] = gptq["energy"]
    return {"gptq": gptq, "rtn": rtn}, energy_error


def _solve(state, cfg, repeats):
    best, result = float("inf"), None
    for _ in range(repeats):
        started = time.perf_counter()
        result = requant.requant_from_config(
            state["W"], state["Q"].clone(), state["Z"].clone(), state["scale"], state["zero"], state["H"],
            state["C"], state["min_int"], state["max_int"], cfg,
            row_energy=state["energy"] if cfg.threshold == "exact" else None,
        )
        best = min(best, time.perf_counter() - started)
    return (*result, best)


def _job(state, cfg):
    return requant._RequantJob(
        name="row-sample", mod=None, W_orig=state["W"], Q_w=state["Q"], W_int=state["Z"], scale=state["scale"],
        zero=state["zero"], H_orig=state["H"], dXXT=state["C"], min_int=state["min_int"], max_int=state["max_int"],
        cfg=cfg, weight_dtype=state["W"].dtype, invperm=state["invperm"],
        row_energy=state["energy"] if cfg.threshold == "exact" else None,
    )


def measure(w, train, validation, args):
    x, u = train
    xv, uv = validation
    states, energy_error = _initial_states(w, x, u)
    reference_val = (w @ xv).square().sum()
    out = []

    def original(state, q):
        q = q.double()
        return q if state["invperm"] is None else q[:, state["invperm"]]

    for init, state in states.items():
        q0 = original(state, state["Q"])
        start = {}
        for beta in BETAS:
            loss, constant = _row_losses(w, q0, x, u, beta)
            start[beta] = (loss, constant)
        out.append(dict(
            init=init, strategy="initial", beta=None, margin=None, accepted=0,
            reference_loss=float(start[1.0][0].sum()), shared_loss=float(start[0.0][0].sum()),
            validation_error_pct=float(100 * (w @ xv - q0 @ uv).square().sum() / reference_val),
            row_energy_relative_error=energy_error,
        ))
        for strategy in STRATEGIES:
            for beta in BETAS:
                loss0, constant = start[beta]
                codes = {}
                for margin, (threshold, eps) in args.margin_rules.items():
                    cfg = requant.ReQuantConfig(
                        num_sweeps=args.sweeps, num_candidates=args.candidates, beta=beta, min_gain_eps=eps,
                        lambda_anchor=0.0, strategy=strategy, threshold=threshold, quiet=True,
                    )
                    q, z, count, seconds = _solve(state, cfg, args.repeats)
                    assert torch.isfinite(q).all() and torch.equal(q, (z - state["zero"]) * state["scale"])
                    assert ((z >= state["min_int"]) & (z <= state["max_int"])).all()
                    codes[margin] = z
                    q1 = original(state, q)
                    loss1, _ = _row_losses(w, q1, x, u, beta)
                    reference1, _ = _row_losses(w, q1, x, u, 1.0)
                    tracked0 = loss0 if threshold == "exact" else loss0 - constant
                    tracked1 = loss1 if threshold == "exact" else loss1 - constant
                    increase = (loss1 - loss0) / loss0.clamp_min(1e-300)
                    out.append(dict(
                        init=init, strategy=strategy, beta=beta, margin=margin, threshold=threshold,
                        min_gain_eps=eps, accepted=int(count), seconds=seconds,
                        objective_initial=float(loss0.sum()), objective_final=float(loss1.sum()),
                        reference_loss=float(reference1.sum()),
                        validation_error_pct=float(100 * (w @ xv - q1 @ uv).square().sum() / reference_val),
                        floor_rows_initial=float((tracked0 <= FLOOR).double().mean()),
                        floor_rows_final=float((tracked1 <= FLOOR).double().mean()),
                        # How much of the complete loss the historical rule leaves out of its margin.
                        constant_share_initial=float((constant / loss0.clamp_min(1e-300)).median()),
                        rows_with_higher_objective=int((increase > 1e-6).sum()),
                        largest_relative_row_increase=float(increase.max()),
                        solver_bytes_estimate=requant._chunk_peak_bytes([_job(state, cfg)]),
                        effective_config=dataclasses.asdict(cfg),
                    ))
                # No margin, or no move-independent term: the two relative rules are one rule.
                if "exact" in codes and "surrogate" in codes and (beta == 0.0 or args.eps == 0.0):
                    assert torch.equal(codes["exact"], codes["surrogate"])
    return out


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*command) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), *command], capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def summarize(measurements, blocks):
    """Mean over draws of every arm, per block: held-out error, accepted moves, floor rows, seconds."""
    table = {}
    for item in measurements:
        key = (item["init"], item["strategy"], item["margin"], item["beta"], item["block"])
        table.setdefault(key, []).append(item)
    summary = []
    for (init, strategy, margin, beta, block), items in table.items():
        row = dict(init=init, strategy=strategy, margin=margin, beta=beta, block=block, draws=len(items))
        for field in ("validation_error_pct", "reference_loss", "accepted", "seconds", "objective_initial",
                      "objective_final", "floor_rows_initial", "floor_rows_final", "constant_share_initial",
                      "rows_with_higher_objective"):
            values = [item[field] for item in items if field in item]
            if values:
                row[field] = statistics.fmean(values)
        summary.append(row)
    return summary


def report(summary, blocks, eps) -> str:
    index = {(r["init"], r["strategy"], r["margin"], r["beta"], r["block"]): r for r in summary}
    lines = [f"Held-out reference-output error (%), mean over draws; margins use min_gain_eps={eps:g}."]
    for init in ("gptq", "rtn"):
        lines.append(f"[{init} start]")
        lines.append("  block  start    " + "  ".join(
            f"{strategy[:6]}/{margin[:5]}/b{beta:g}".rjust(18)
            for strategy in STRATEGIES for margin in ("zero", "surrogate", "exact") for beta in BETAS
            if (init, strategy, margin, beta, blocks[0]) in index
        ))
        for block in blocks:
            cells = [
                f"{index[init, strategy, margin, beta, block]['validation_error_pct']:18.4f}"
                for strategy in STRATEGIES for margin in ("zero", "surrogate", "exact") for beta in BETAS
                if (init, strategy, margin, beta, block) in index
            ]
            lines.append(f"  {block:>5}  {index[init, 'initial', None, None, block]['validation_error_pct']:7.4f}  "
                         + "  ".join(cells))
        lines.append("  accepted moves / rows on the margin floor at the start (fraction) / solver seconds:")
        for strategy in STRATEGIES:
            for margin in ("zero", "surrogate", "exact"):
                for beta in BETAS:
                    rows = [index[k] for k in index if k[:4] == (init, strategy, margin, beta)]
                    if not rows:
                        continue
                    lines.append(
                        f"    {strategy:<16} {margin:<9} beta={beta:<5g} "
                        f"accepted={statistics.fmean(r['accepted'] for r in rows):9.1f}  "
                        f"floor={statistics.fmean(r['floor_rows_initial'] for r in rows):.3f}"
                        f"->{statistics.fmean(r['floor_rows_final'] for r in rows):.3f}  "
                        f"K/L={statistics.fmean(r['constant_share_initial'] for r in rows):.3f}  "
                        f"objective {statistics.fmean(r['objective_initial'] for r in rows):.4g}"
                        f"->{statistics.fmean(r['objective_final'] for r in rows):.4g}  "
                        f"{statistics.fmean(r['seconds'] for r in rows) * 1e3:7.1f} ms"
                    )
    return "\n".join(lines)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3 checkpoint directory.")
    parser.add_argument("--data", type=Path, required=True, help="Directory of the WikiText-2 raw Parquet files.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, nargs="+", default=[0, 1, 2, 4, 8])
    parser.add_argument("--draws", type=int, default=3, help="Disjoint calibration draws.")
    parser.add_argument("--windows", type=int, default=16, help="Windows per draw (and held out).")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--rows", type=int, default=64, help="Sampled query-projection rows per block.")
    parser.add_argument("--eps", type=float, default=0.2, help="min_gain_eps of the two relative margins.")
    parser.add_argument("--sweeps", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3, help="Timing repeats per arm (best is kept).")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.margin_rules = {"zero": ("surrogate", 0.0), "surrogate": ("surrogate", args.eps), "exact": ("exact", args.eps)}

    import transformers
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3DecoderLayer, Qwen3RotaryEmbedding

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    config = Qwen3Config.from_pretrained(str(args.model), local_files_only=True)
    config._attn_implementation = "eager"
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    train, train_index = _windows(args.data, tokenizer, "train", args.draws * args.windows, args.length, 0)
    held, held_index = _windows(args.data, tokenizer, "validation", args.windows, args.length, 1)
    ids = torch.cat([train, held])
    assert len({bytes(row.numpy()) for row in ids}) == ids.shape[0]
    rows = np.random.default_rng(0).choice(config.num_attention_heads * config.head_dim, args.rows, replace=False)
    mask = torch.full((1, 1, args.length, args.length), -torch.inf).triu(1)
    blocks = sorted(args.blocks)
    out = dict(
        experiment="requant_target_and_margin",
        scope="shared-input CDQuant-style objective (beta=0) and mismatch-aware targets, AutoQuant kernels; "
              "local reconstruction of sampled query rows on a frozen W4 RTN prefix; not published CDQuant",
        args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        torch=str(torch.__version__), transformers=transformers.__version__, python=platform.python_version(),
        kernel_sha256={name: _sha256(module.__file__) for name, module in (("requant", requant), ("hessian", hessian))},
        git_head=_git("rev-parse", "HEAD"), git_dirty=bool(_git("status", "--porcelain")),
        model_sha256=_sha256(args.model / "model.safetensors"),
        blocks=blocks, rows=rows.tolist(), train_indices=train_index, validation_indices=held_index,
        tokens_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(), measurements=[],
    )
    started = time.time()
    with safe_open(str(args.model / "model.safetensors"), framework="pt") as weights:
        reference = weights.get_tensor("model.embed_tokens.weight")[ids].float()
        quantized = reference.clone()
        positions = Qwen3RotaryEmbedding(config).eval()(reference[:1], torch.arange(args.length).view(1, -1))
        for i in range(blocks[-1] + 1):
            layer = Qwen3DecoderLayer(config, layer_idx=i).float().eval()
            prefix = f"model.layers.{i}."
            layer.load_state_dict({key: weights.get_tensor(prefix + key).float() for key in layer.state_dict()})
            if i in blocks:
                w = layer.self_attn.q_proj.weight[rows].double()

                def capture(hidden):  # projection inputs, one [features, tokens] matrix per draw
                    return [part.flatten(0, 1).T.contiguous().double()
                            for part in layer.input_layernorm(hidden).split(args.windows)]

                pairs = list(zip(capture(reference), capture(quantized)))
                for draw, pair in enumerate(pairs[:-1]):
                    items = measure(w, pair, pairs[-1], args)
                    out["measurements"].extend(dict(block=i, draw=draw, **item) for item in items)
                    print(f"block {i} draw {draw}: {len(items)} arms", flush=True)
            if i < blocks[-1]:
                reference = _propagate(layer, reference, positions, mask)
                for module in layer.modules():
                    if isinstance(module, torch.nn.Linear):
                        codes, scale, zero = _rtn_grid(module.weight)
                        module.weight.copy_((codes - zero) * scale)
                quantized = _propagate(layer, quantized, positions, mask)
    out["summary"] = summarize(out["measurements"], blocks)
    out["seconds"] = time.time() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["process_peak_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
    print(report(out["summary"], blocks, args.eps))
    print(f"\n{out['seconds']:.0f}s, process peak RSS {out['process_peak_rss_bytes'] / 2**20:.0f} MiB")
    args.output.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
