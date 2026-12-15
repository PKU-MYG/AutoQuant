#!/usr/bin/env python
"""Benchmark ReQuant Phase-2 strategies: cyclic sweeps vs parallel greedy.

Every case solves real Phase-2 inputs. A synthetic LLM-like linear
(heavy-tailed weights; correlated activations with lognormal channel scales
and outlier channels; a small upstream-quantization residual for ``dXXT``) is
quantized by GPTQ Phase-1 through :class:`GPTQReQuant` with deferred
ReQuant, and the parked job (FP weight, Phase-1 codes, fixed scale / zero,
undamped ``H``, ``dXXT``) is solved by each strategy on each device:

  cyclic-1 / cyclic-4   ``num_sweeps`` column sweeps (4 is the default)
  cyclic-conv           cyclic until a sweep makes no update (reference optimum)
  greedy                ``strategy="parallel_greedy"``, ``num_sweeps=4`` budget

Reported: median wall time (device synchronized, one warm-up run), the exact
float64 objective reduction against the Phase-1 start, accepted updates and
greedy steps. Phase-1 inputs must sit on their quantization grid and no row's
objective may rise; a run that breaks either check is flagged and exits 1. ``moe`` cases stack routed experts (H-only, as in the
pipeline) and solve them with the shape-batched entry points.

  python scripts/bench_requant_strategies.py --devices cpu mps \\
      --dense 1024x1024 2048x2048 4096x4096 --moe 32x768x2048 --output results.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.config import DEFAULT_REQUANT_BETA  # noqa: E402
from auto_quant.kernels.hessian import accumulate_hessian_  # noqa: E402
from auto_quant.kernels.quant_primitives import WeightQuantizer  # noqa: E402
from auto_quant.kernels.requant import (  # noqa: E402
    GPTQReQuant,
    ReQuantConfig,
    _requant_parallel_greedy,
    _requant_parallel_greedy_batched,
    requant_from_config,
    requant_from_config_batched,
    requant_objective,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _statistics(d: int, tokens: int, seed: int):
    """``H`` / ``dXXT`` exactly as the pipeline accumulates them (``2/N`` scaling)."""
    g = torch.Generator().manual_seed(seed)
    scale = torch.exp(0.5 * torch.randn(d, 1, generator=g))
    scale[torch.randperm(d, generator=g)[: max(1, d // 256)]] *= 20.0
    rank = max(8, d // 32)
    shared = torch.randn(d, rank, generator=g) @ torch.randn(rank, tokens, generator=g) / rank**0.5
    X_fp = scale * (torch.randn(d, tokens, generator=g) + shared)
    X_q = X_fp + 0.03 * scale * torch.randn(d, tokens, generator=g)
    H = torch.zeros(d, d)
    dXXT = torch.zeros(d, d)
    accumulate_hessian_(H, 0, X_q.t(), dXXT=dXXT, fp_inp=X_fp)
    return H, dXXT, tokens


def _weight(n: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + 1)
    W = torch.randn(n, d, generator=g) * torch.exp(0.3 * torch.randn(n, 1, generator=g)) * 0.02
    outliers = torch.rand(n, d, generator=g) < 1e-3
    return torch.where(outliers, 6.0 * W, W)


def _phase2_job(n, d, *, seed, bits, group, sym, with_dxxt=True):
    """GPTQ Phase-1 through ``GPTQReQuant``; returns the parked Phase-2 job."""
    H, dXXT, tokens = _statistics(d, 2 * d, seed)
    linear = nn.Linear(d, n, bias=False)
    linear.weight.data.copy_(_weight(n, d, seed))
    wrapper = GPTQReQuant(linear, use_dxxt=with_dxxt, use_phase1_dxxt=False, use_phase2_dxxt=with_dxxt)
    wrapper.H, wrapper.nsamples = H, tokens
    wrapper.dXXT = dXXT if with_dxxt else None
    quantizer = WeightQuantizer()
    quantizer.configure(bits, perchannel=True, sym=sym, clip_scale_search=False, weight_groupsize=group)
    wrapper.quantizer = quantizer
    wrapper.fasterquant(groupsize=group, requant_sweeps=1, defer_requant=True, linear_name=f"bench{seed}")
    return wrapper.take_pending_requant_job()


def _strategies(conv_sweeps: int):
    return [  # cyclic-4 first: it is the speedup baseline
        ("cyclic-4", "cyclic", 4),
        ("cyclic-1", "cyclic", 1),
        ("greedy", "parallel_greedy", 4),
        ("cyclic-conv", "cyclic", conv_sweeps),
    ]


def _run_dense(job, device, cfg, repeats):
    base = {
        k: getattr(job, k).to(device)
        for k in ("W_orig", "Q_w", "W_int", "scale", "zero", "H_orig")
    }
    dXXT = None if job.dXXT is None else job.dXXT.to(device)
    stats: dict = {}

    def once():
        Q, W_int = base["Q_w"].clone(), base["W_int"].clone()
        _sync(device)
        start = time.perf_counter()
        if cfg.strategy == "parallel_greedy":
            out = _requant_parallel_greedy(
                base["W_orig"], Q, W_int, base["scale"], base["zero"], base["H_orig"], dXXT,
                job.min_int, job.max_int, cfg, stats=stats,
            )
        else:
            out = requant_from_config(
                base["W_orig"], Q, W_int, base["scale"], base["zero"], base["H_orig"], dXXT,
                job.min_int, job.max_int, cfg,
            )
        _sync(device)
        return out, time.perf_counter() - start

    once()  # warm-up (kernel compilation, allocator)
    times, out = [], None
    for _ in range(repeats):
        out, elapsed = once()
        times.append(elapsed)
    Q, _, n_upd = out
    return Q.cpu(), int(n_upd), statistics.median(times), stats.get("steps")


def _run_moe(jobs, device, cfg, repeats):
    stack = {
        k: torch.stack([getattr(j, k) for j in jobs]).to(device)
        for k in ("W_orig", "Q_w", "W_int", "scale", "zero", "H_orig")
    }
    stats: dict = {}

    def once():
        Q, W_int = stack["Q_w"].clone(), stack["W_int"].clone()
        _sync(device)
        start = time.perf_counter()
        fn = _requant_parallel_greedy_batched if cfg.strategy == "parallel_greedy" else requant_from_config_batched
        kwargs = {"stats": stats} if cfg.strategy == "parallel_greedy" else {}
        out = fn(
            stack["W_orig"], Q, W_int, stack["scale"], stack["zero"], stack["H_orig"], None,
            jobs[0].min_int, jobs[0].max_int, cfg, **kwargs,
        )
        _sync(device)
        return out, time.perf_counter() - start

    once()
    times, out = [], None
    for _ in range(repeats):
        out, elapsed = once()
        times.append(elapsed)
    Q, _, n_upd = out
    return Q.cpu(), int(n_upd.sum()), statistics.median(times), stats.get("steps")


def _row_objectives(payload, Q, beta):
    """Exact float64 objective of every output row (all experts concatenated)."""
    if isinstance(payload, list):
        return torch.cat([
            requant_objective(j.W_orig, Q[b], j.H_orig, None, beta) for b, j in enumerate(payload)
        ])
    return requant_objective(payload.W_orig, Q, payload.H_orig, payload.dXXT, beta)


def _off_grid_jobs(payload):
    """Indices of jobs whose Phase-1 ``Q_w`` is not ``(W_int - zero) * scale``.

    Both strategies move codes from ``W_int`` and assume ``Q_w`` sits on that
    grid; an inconsistent job (seen only from memory corruption on an unstable
    host) would make every strategy's numbers meaningless.
    """
    jobs = payload if isinstance(payload, list) else [payload]
    return [i for i, j in enumerate(jobs) if not torch.equal(j.Q_w, (j.W_int - j.zero) * j.scale)]


def _parse_shape(text, parts):
    values = tuple(int(v) for v in text.lower().split("x"))
    if len(values) != parts:
        raise argparse.ArgumentTypeError(f"expected {parts} 'x'-separated ints, got {text!r}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (
        ["mps"] if torch.backends.mps.is_available() else []
    )
    parser.add_argument("--devices", nargs="+", default=default_devices)
    parser.add_argument("--dense", nargs="*", default=["1024x1024", "2048x2048"], help="OUTxIN dense linears")
    parser.add_argument("--moe", nargs="*", default=["16x512x1024"], help="EXPERTSxOUTxIN stacked experts")
    parser.add_argument("--group-size", type=int, default=-1)
    parser.add_argument("--sym", action="store_true")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--beta", type=float, default=DEFAULT_REQUANT_BETA,
                        help="the run default (0.25); this benchmark used 0.3 before")
    parser.add_argument("--min-gain-eps", type=float, default=0.2)
    parser.add_argument("--conv-sweeps", type=int, default=100, help="sweep cap of the cyclic-conv reference")
    parser.add_argument("--skip-conv-on", nargs="*", default=["cpu"], help="devices without cyclic-conv runs")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default=None, help="write the results as JSON here")
    args = parser.parse_args()

    cases = []
    for text in args.dense:
        n, d = _parse_shape(text, 2)
        cases.append(("dense", f"{n}x{d}", _phase2_job(n, d, seed=n + d, bits=args.bits, group=args.group_size, sym=args.sym)))
    for text in args.moe:
        e, n, d = _parse_shape(text, 3)
        jobs = [
            _phase2_job(n, d, seed=1000 + i, bits=args.bits, group=args.group_size, sym=args.sym, with_dxxt=False)
            for i in range(e)
        ]
        cases.append(("moe", f"{e}x{n}x{d}", jobs))
    for kind, shape, payload in cases:
        bad = _off_grid_jobs(payload)
        if bad:
            raise SystemExit(f"{kind} {shape}: Phase-1 job(s) {bad} have Q_w off the "
                             "(W_int - zero) * scale grid; the inputs are corrupt, rerun the benchmark")

    rows = []
    print(f"torch {torch.__version__} on {platform.platform()}; group_size={args.group_size} "
          f"sym={args.sym} K={args.candidates} beta={args.beta} min_gain_eps={args.min_gain_eps}")
    header = f"{'case':>18} {'device':>6} {'strategy':>12} {'time_s':>9} {'speedup':>8} {'obj_red%':>9} {'updates':>9} {'steps':>6}"
    print(header)
    print("-" * len(header))
    for kind, shape, payload in cases:
        start_Q = torch.stack([j.Q_w for j in payload]) if kind == "moe" else payload.Q_w
        L0_rows = _row_objectives(payload, start_Q, args.beta)
        L0 = float(L0_rows.sum())
        for device_name in args.devices:
            device = torch.device(device_name)
            baseline = None
            for label, strategy, sweeps in _strategies(args.conv_sweeps):
                if label == "cyclic-conv" and device_name in args.skip_conv_on:
                    continue
                cfg = ReQuantConfig(
                    num_sweeps=sweeps, num_candidates=args.candidates, beta=args.beta,
                    min_gain_eps=args.min_gain_eps, strategy=strategy, quiet=True,
                )
                runner = _run_moe if kind == "moe" else _run_dense
                repeats = 1 if label == "cyclic-conv" else args.repeats
                Q, n_upd, seconds, steps = runner(payload, device, cfg, repeats)
                L_rows = _row_objectives(payload, Q, args.beta)
                L = float(L_rows.sum())
                reduction = 100.0 * (L0 - L) / abs(L0)
                # Both strategies only accept moves that lower their row's objective.
                rows_worse = int((L_rows > L0_rows + 1e-5 * L0_rows.abs() + 1e-12).sum())
                if label == "cyclic-4":
                    baseline = seconds
                speedup = baseline / seconds if baseline else float("nan")
                row = dict(
                    case=f"{kind} {shape}", device=device_name, strategy=label, seconds=seconds,
                    speedup_vs_cyclic4=speedup, objective_start=L0, objective=L,
                    objective_reduction_pct=reduction, updates=n_upd, steps=steps,
                    rows_worse=rows_worse, valid=rows_worse == 0,
                )
                rows.append(row)
                print(f"{row['case']:>18} {device_name:>6} {label:>12} {seconds:9.3f} "
                      f"{speedup:8.2f} {reduction:9.4f} {n_upd:9d} {steps if steps is not None else '':>6}"
                      f"{'' if rows_worse == 0 else f'  INVALID: {rows_worse} rows got worse'}",
                      flush=True)
    if args.output:
        meta = dict(torch=torch.__version__, platform=platform.platform(), args=vars(args))
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "results": rows}, f, indent=2)
        print(f"wrote {args.output}", flush=True)
    invalid = [f"{r['case']} {r['device']} {r['strategy']}" for r in rows if not r["valid"]]
    if invalid:
        print(f"WARNING: objective increased on some rows (corrupt run): {invalid}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
