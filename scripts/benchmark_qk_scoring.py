#!/usr/bin/env python
"""Kernel benchmark of scalar attention-KL scoring: pre-cache baseline vs direct vs cached.

Times :func:`auto_quant.kernels.qk_attention.refine_attention` alone (no model,
no checkpoint I/O) on a synthetic layer with real attention shapes:

* ``baseline``: ``qk_attention.py`` of ``--baseline-rev`` (loaded from git), the
  solver before cached scoring;
* ``direct``: this tree, ``scoring="direct"``;
* ``cached``: this tree, ``scoring="cached"``;
* ``cached_nopairs`` (``--with-fallback``): ``scoring="cached"`` with a pair-cache
  limit of ~0 MiB, the memory fallback: K scores directly, Q keeps the moment
  bracket and scores inconclusive moves directly.

Every arm starts from the same codes and inputs, with the same dtype, threads,
seed, rounds, block, tile and proposal/exact budgets. Each case (dtype, block)
runs ``--warmup`` unrecorded repetitions, then ``--repeats`` recorded ones, the
arm order alternating (forward, reversed, ...). Accelerator work is
synchronized before and after every timed call. The report gives per-arm
median / min / max / IQR, per-repetition speedups, the solver timers
(``prepare``, ``solve_and_verify``, ``cache_build``, ``cache_score``), proposal,
exact-evaluation and accepted-update counts, cache fallbacks, and whether codes
and the proposal decision sequence equal the baseline's. ``--memory`` measures
peak memory once per arm in a fresh subprocess (CUDA: ``max_memory_allocated``
increase; CPU/MPS: process RSS increase sampled every millisecond).

``--audit`` scores every proposal of a cached run three ways at the same state:
the cached decision, the direct scorer in the run dtype, and the direct scorer
in FP64 (oracle). It reports how often each disagrees with the oracle and the
proposals inside the scorers' error band around ``-tau``; it also runs the
direct and cached trajectories to the end and compares their codes and FP64
objectives.

  python scripts/benchmark_qk_scoring.py --dtypes float64 float32 --blocks 4 16 64 \\
      --repeats 7 --memory --with-fallback --audit --output bench.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from auto_quant.kernels import qk_attention, qk_kl_cache  # noqa: E402
from auto_quant.kernels.qk_refine import QKCalibration, QKSide, project_dense  # noqa: E402

ARMS = ("baseline", "direct", "cached")
DTYPES = {"float64": torch.float64, "float32": torch.float32}
STORAGE = {"auto": None, "none": None, "bfloat16": torch.bfloat16, "float16": torch.float16}
"""``auto``: the captured layer's storage dtype (``--problem``), none for the synthetic layer."""


# -- problem ---------------------------------------------------------------------------------------


def _rope(T, h, theta, dtype):
    inv = 1.0 / theta ** (torch.arange(0, h, 2, dtype=torch.float64) / h)
    freqs = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), -1)
    return emb.cos()[None].to(dtype), emb.sin()[None].to(dtype)


def make_problem(args):
    """FP64 master tensors on CPU: inputs, teacher vectors, RTN start codes and grids.

    With ``--problem FILE``: a captured real layer, ``{"q": QKSide, "k": QKSide, "calib":
    QKCalibration, "min_int", "max_int"}`` (start codes, CPU tensors), as saved from a refinement run.
    """
    if args.problem:
        blob = torch.load(args.problem, map_location="cpu", weights_only=False)
        with open(args.problem, "rb") as f:
            blob["sha256"] = hashlib.sha256(f.read()).hexdigest()
        return dict(captured=blob)
    g = torch.Generator().manual_seed(args.seed)
    S, T, d, h, Hq, Hk = args.samples, args.tokens, args.width, args.head_dim, args.q_heads, args.kv_heads
    X = torch.randn(S, T, d, generator=g, dtype=torch.float64)
    X_teacher = X + args.input_noise * torch.randn(S, T, d, generator=g, dtype=torch.float64)
    maxq = 2 ** args.bits - 1
    cos, sin = _rope(T, h, args.rope_theta, torch.float64)
    out = dict(X=X, cos=cos, sin=sin, maxq=maxq)
    for name, heads in (("q", Hq), ("k", Hk)):
        W = args.weight_gain * d ** -0.5 * torch.randn(heads * h, d, generator=g, dtype=torch.float64)
        bias = args.bias_std * torch.randn(heads * h, generator=g, dtype=torch.float64)
        scale, zero = torch.empty_like(W), torch.empty_like(W)
        group = min(args.group, d)
        for c in range(0, d, group):
            blk = W[:, c:c + group]
            s = ((blk.amax(1) - blk.amin(1)) / maxq).clamp_min(1e-8)
            scale[:, c:c + group] = s[:, None]
            zero[:, c:c + group] = torch.round(-blk.amin(1) / s)[:, None]
        codes = torch.clamp(torch.round(W / scale) + zero, 0, maxq)
        y, _ = project_dense(X_teacher, W, bias, heads, h, cos, sin, torch.float64)
        out[name] = dict(codes=codes, scale=scale, zero=zero, bias=bias, heads=heads, ref=y.permute(1, 2, 0, 3))
    return out


def code_bounds(problem, args):
    if "captured" in problem:
        return problem["captured"]["min_int"], problem["captured"]["max_int"]
    return 0, 2 ** args.bits - 1


def start_codes(problem, name):
    return (problem["captured"][name].W_int if "captured" in problem else problem[name]["codes"]).cpu()


def fresh(problem, args, dtype, device):
    """Sides and calibration in the run dtype/device, codes reset to the start."""
    if "captured" in problem:
        blob = problem["captured"]

        def move(obj, cast):
            values = {}
            for f in dataclasses.fields(obj):
                v = getattr(obj, f.name)
                if torch.is_tensor(v):
                    v = v.clone().to(device) if f.name == "W_int" else v.to(device)
                    if cast and v.is_floating_point():
                        v = v.to(dtype)
                values[f.name] = v
            return dataclasses.replace(obj, **values)

        q, k = move(blob["q"], False), move(blob["k"], False)
        if args.storage_dtype != "auto":
            q.storage_dtype = k.storage_dtype = STORAGE[args.storage_dtype]
        return q, k, move(blob["calib"], True)
    storage = STORAGE[args.storage_dtype]

    def side(name):
        p = problem[name]
        return QKSide(p["codes"].clone().to(device), p["scale"].to(device), p["zero"].to(device), p["heads"],
                      args.head_dim, bias=p["bias"].to(device), storage_dtype=storage)

    calib = QKCalibration(problem["X"].to(device).to(dtype), problem["q"]["ref"].to(device).to(dtype),
                          problem["k"]["ref"].to(device).to(dtype), problem["cos"].to(device).to(dtype),
                          problem["sin"].to(device).to(dtype))
    return side("q"), side("k"), calib


def load_baseline(rev):
    """``qk_attention.py`` at ``rev`` as a module inside ``auto_quant.kernels`` (its relative imports resolve)."""
    sha = subprocess.check_output(["git", "rev-parse", rev], cwd=ROOT, text=True).strip()
    source = subprocess.check_output(["git", "show", f"{sha}:auto_quant/kernels/qk_attention.py"], cwd=ROOT)
    name = "auto_quant.kernels._qk_attention_baseline"
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = f"<git {sha}>/auto_quant/kernels/qk_attention.py"
    module.__package__ = "auto_quant.kernels"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, sha, hashlib.sha256(source).hexdigest()


# -- runs ------------------------------------------------------------------------------------------


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def arm_call(arm, baseline):
    if arm == "baseline":
        return baseline.refine_attention, {}
    if arm == "direct":
        return qk_attention.refine_attention, dict(scoring="direct")
    if arm == "cached":
        return qk_attention.refine_attention, dict(scoring="cached")
    if arm == "cached_nopairs":
        return qk_attention.refine_attention, dict(scoring="cached", cache_mb=1e-9)
    raise ValueError(arm)


def solver_options(args, block, dtype, bounds):
    return dict(objective="attention_kl", min_int=bounds[0], max_int=bounds[1], radius=args.radius,
                rounds=args.rounds, block=block, dtype=dtype, tile=args.tile, max_displacement=args.max_displacement,
                proposal_budget=args.proposal_budget, exact_budget=args.exact_budget, proposal_seed=args.seed,
                diagnostic_limit=0, accept_atol=args.accept_atol, acceptance="scalar")


def run_arm(arm, problem, args, block, dtype, device, baseline):
    q, k, calib = fresh(problem, args, dtype, device)
    fn, extra = arm_call(arm, baseline)
    sync(device)
    start = time.perf_counter()
    with torch.no_grad():
        res = fn(q, k, calib, **solver_options(args, block, dtype, code_bounds(problem, args)), **extra)
    sync(device)
    seconds = time.perf_counter() - start
    decisions = [(r["side"], r["row"], tuple(r["columns"]), tuple(r["code_offsets"] or ()), bool(r["accepted"]))
                 for r in res["proposal_diagnostics"]]
    counts = res["counts"]
    summary = dict(
        seconds=seconds, timers=res["timers"],
        proposals=counts["accepted_scalar_commits"] + counts["rejected_scalar_proposals"],
        accepted_updates=counts["accepted_scalar_commits"], rejected_proposals=counts["rejected_scalar_proposals"],
        exact_evaluations=counts["exact_evaluations"], statistics_blocks=counts["statistics_blocks"],
        scalar_no_proposal=counts["scalar_no_proposal"], cache=res.get("cache"),
        objective_before=res["objective_before"], objective_after=res["objective_after"],
        accounting_error=res["committed_updates"].get("accounting_error"),
        accounting_tolerance=res["committed_updates"].get("accounting_tolerance"),
        code_sha256=hashlib.sha256(torch.cat((q.W_int.flatten(), k.W_int.flatten())).cpu().double()
                                   .numpy().tobytes()).hexdigest())
    return summary, decisions, (q.W_int.clone(), k.W_int.clone())


def _stats(values):
    v = sorted(values)
    q1, _, q3 = statistics.quantiles(v, n=4, method="inclusive") if len(v) > 1 else (v[0], v[0], v[0])
    med = statistics.median(v)
    return dict(median=med, min=v[0], max=v[-1], iqr=q3 - q1, mean=statistics.fmean(v),
                stdev=statistics.stdev(v) if len(v) > 1 else 0.0, n=len(v), samples=values)


def time_case(problem, args, block, dtype_name, device, baseline, arms):
    dtype = DTYPES[dtype_name]
    samples = {arm: [] for arm in arms}
    last, equal, first_divergence = {}, {}, {}
    reference = None
    for rep in range(-args.warmup, args.repeats):
        order = list(arms) if rep % 2 == 0 else list(reversed(arms))
        for arm in order:
            summary, decisions, codes = run_arm(arm, problem, args, block, dtype, device, baseline)
            if arm == "baseline" and reference is None:
                reference = (codes, decisions)
            if reference is not None and arm != "baseline":
                same = (torch.equal(codes[0], reference[0][0]) and torch.equal(codes[1], reference[0][1])
                        and decisions == reference[1])
                equal[arm] = equal.get(arm, True) and same
                if not same and arm not in first_divergence:
                    idx = next((i for i, (a, b) in enumerate(zip(decisions, reference[1])) if a != b),
                               min(len(decisions), len(reference[1])))
                    first_divergence[arm] = dict(
                        proposal_index=idx, proposals=len(decisions), baseline_proposals=len(reference[1]),
                        codes_differing=int((codes[0] != reference[0][0]).sum() + (codes[1] != reference[0][1]).sum()))
            if rep >= 0:
                samples[arm].append(summary["seconds"])
                last[arm] = summary
            print(json.dumps(dict(event="sample", dtype=dtype_name, block=block, arm=arm, repetition=rep,
                                  seconds=round(summary["seconds"], 4))), flush=True)
    stats = {arm: _stats(v) for arm, v in samples.items()}
    ratios = {}
    for arm in arms:
        if arm == "baseline":
            continue
        per_rep = [b / a for b, a in zip(samples["baseline"], samples[arm])]
        ratios[f"baseline_over_{arm}"] = dict(of_medians=stats["baseline"]["median"] / stats[arm]["median"],
                                              per_repetition=_stats(per_rep))
    if "direct" in arms and "cached" in arms:
        per_rep = [d / c for d, c in zip(samples["direct"], samples["cached"])]
        ratios["direct_over_cached"] = dict(of_medians=stats["direct"]["median"] / stats["cached"]["median"],
                                            per_repetition=_stats(per_rep))
    return dict(dtype=dtype_name, block=block, seconds=stats, speedup=ratios,
                same_codes_and_decisions_as_baseline=equal, first_divergence=first_divergence, last_run=last)


# -- memory ----------------------------------------------------------------------------------------


def single_arm_memory(args, problem, baseline, device):
    """One run in this (fresh) process; peak memory increase over the pre-run level."""
    dtype = DTYPES[args.single_dtype]
    peak = {"rss": 0}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
    import psutil
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak["rss"] = max(peak["rss"], proc.memory_info().rss)
            time.sleep(0.001)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    summary, _, _ = run_arm(args.single_arm, problem, args, args.single_block, dtype, device, baseline)
    stop.set()
    thread.join()
    peak["rss"] = max(peak["rss"], proc.memory_info().rss)
    out = dict(arm=args.single_arm, block=args.single_block, dtype=args.single_dtype, seconds=summary["seconds"],
               rss_before_bytes=rss0, peak_rss_increase_bytes=peak["rss"] - rss0,
               max_pair_cache_mb=(summary["cache"] or {}).get("max_pair_cache_mb"))
    if device.type == "cuda":
        out["peak_allocated_increase_bytes"] = torch.cuda.max_memory_allocated(device) - before
    print("MEMORY_JSON " + json.dumps(out), flush=True)


def measure_memory(argv, cases, arms):
    results = []
    for dtype_name, block in cases:
        for arm in arms:
            cmd = [sys.executable, os.path.abspath(__file__), *argv, "--single-arm", arm,
                   "--single-block", str(block), "--single-dtype", dtype_name]
            out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            line = next((ln for ln in out.stdout.splitlines() if ln.startswith("MEMORY_JSON ")), None)
            record = json.loads(line[len("MEMORY_JSON "):]) if line else dict(
                arm=arm, block=block, dtype=dtype_name, error=out.stderr[-2000:], returncode=out.returncode)
            results.append(record)
            print(json.dumps(dict(event="memory", **record)), flush=True)
    return results


# -- audit -----------------------------------------------------------------------------------------


def audit(problem, args, block, dtype_name, device, storage):
    """Per-proposal scorer agreement on a cached trajectory, and both trajectories' end states."""
    dtype = DTYPES[dtype_name]
    old_storage, args.storage_dtype = args.storage_dtype, storage
    try:
        q, k, calib = fresh(problem, args, dtype, device)
        q64, k64, calib64 = fresh(problem, args, torch.float64, device)
        # The oracle shares the run's sides (codes) but projects and scores in FP64.
        oracle = qk_attention.AttentionState(q, k, calib64, "attention_kl", dtype=torch.float64, tile=args.tile)
        last, rows = {}, []
        stored_step, decide = qk_attention.AttentionState.stored_step, qk_kl_cache.ChannelCache.decide

        def spy_step(self, name, row, col, old, new):
            last.update(name=name, row=row, col=col, new=new.clone())
            return stored_step(self, name, row, col, old, new)

        def spy_decide(self, x, a, tau_of, direct):
            _, step_run, _ = direct()  # direct scorer, run dtype, same state
            oracle.refresh()
            cand = oracle.candidate(last["name"], last["row"], [last["col"]], last["new"])
            step64 = oracle.delta(last["name"], last["row"], cand[0])
            decision = decide(self, x, a, tau_of, direct)
            rows.append(dict(side=last["name"], tau=decision.tau, oracle=step64, direct=step_run,
                             cached_exact=decision.exact, lower=decision.lower, upper=decision.upper,
                             decided_by=decision.decided_by, cached_accept=decision.accepted))
            return decision

        qk_attention.AttentionState.stored_step = spy_step
        qk_kl_cache.ChannelCache.decide = spy_decide
        try:
            with torch.no_grad():
                qk_attention.refine_attention(q, k, calib, **solver_options(args, block, dtype, code_bounds(problem, args)), scoring="cached")
        finally:
            qk_attention.AttentionState.stored_step = stored_step
            qk_kl_cache.ChannelCache.decide = decide

        def accept(step, tau):
            return math.isfinite(step) and step < -tau

        def disagree(key):
            return sum(accept(r[key], r["tau"]) != accept(r["oracle"], r["tau"]) for r in rows)

        err_direct = [abs(r["direct"] - r["oracle"]) for r in rows]
        exact_rows = [r for r in rows if r["cached_exact"] is not None and math.isfinite(r["cached_exact"])]
        err_cached = [abs(r["cached_exact"] - r["oracle"]) for r in exact_rows]
        interval_rows = [r for r in rows if r["lower"] is not None]
        band = max(err_direct + err_cached + [0.0])
        near = [r for r in rows if abs(r["oracle"] + r["tau"]) <= band]

        def dist(values):
            if not values:
                return None
            v = sorted(values)
            return dict(n=len(v), median=v[len(v) // 2], p99=v[min(len(v) - 1, int(0.99 * len(v)))], max=v[-1])

        per_proposal = dict(
            proposals=len(rows), oracle_accepts=sum(accept(r["oracle"], r["tau"]) for r in rows),
            cached_disagrees_with_oracle=sum(r["cached_accept"] != accept(r["oracle"], r["tau"]) for r in rows),
            direct_disagrees_with_oracle=disagree("direct"),
            cached_disagrees_with_direct=sum(r["cached_accept"] != accept(r["direct"], r["tau"]) for r in rows),
            decided_by={key: sum(r["decided_by"] == key for r in rows) for key in ("interval", "cached_exact", "direct")},
            abs_error_direct_vs_oracle=dist(err_direct), abs_error_cached_exact_vs_oracle=dist(err_cached),
            interval_holds_oracle=sum(r["lower"] - 1e-300 <= r["oracle"] <= r["upper"] for r in interval_rows),
            interval_decisions=len(interval_rows),
            interval_width=dist([r["upper"] - r["lower"] for r in interval_rows]),
            error_band=band, proposals_within_error_band_of_threshold=len(near),
            near_threshold_examples=near[:10])

        # Full trajectories, each scorer deciding for itself; end states scored in FP64.
        ends = {}
        for scoring in ("direct", "cached"):
            q, k, calib = fresh(problem, args, dtype, device)
            with torch.no_grad():
                res = qk_attention.refine_attention(q, k, calib, **solver_options(args, block, dtype, code_bounds(problem, args)), scoring=scoring)
            q64.W_int.copy_(q.W_int)
            k64.W_int.copy_(k.W_int)
            state = qk_attention.AttentionState(q64, k64, calib64, "attention_kl", dtype=torch.float64, tile=args.tile)
            ends[scoring] = dict(codes=(q.W_int.clone(), k.W_int.clone()), objective_fp64=state.initial["attention_kl"],
                                 objective_run_dtype=res["objective_after"],
                                 accepted=res["counts"]["accepted_scalar_commits"],
                                 proposals=res["counts"]["accepted_scalar_commits"]
                                 + res["counts"]["rejected_scalar_proposals"])
        q64.W_int.copy_(start_codes(problem, "q"))
        k64.W_int.copy_(start_codes(problem, "k"))
        start = qk_attention.AttentionState(q64, k64, calib64, "attention_kl", dtype=torch.float64, tile=args.tile)
        trajectories = dict(
            objective_start_fp64=start.initial["attention_kl"],
            codes_differing=int((ends["direct"]["codes"][0] != ends["cached"]["codes"][0]).sum()
                                + (ends["direct"]["codes"][1] != ends["cached"]["codes"][1]).sum()),
            **{s: {key: v for key, v in e.items() if key != "codes"} for s, e in ends.items()})
        return dict(dtype=dtype_name, block=block, storage_dtype=storage, per_proposal=per_proposal,
                    trajectories=trajectories)
    finally:
        args.storage_dtype = old_storage


# -- main ------------------------------------------------------------------------------------------


def environment(device, args):
    def git(*cmd):
        try:
            return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()
        except Exception:  # noqa: BLE001
            return None

    files = ["auto_quant/kernels/qk_attention.py", "auto_quant/kernels/qk_kl_cache.py",
             "auto_quant/kernels/qk_refine.py", "scripts/benchmark_qk_scoring.py"]
    cpu = None
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:  # noqa: BLE001
        cpu = platform.processor()
    env = dict(platform=platform.platform(), python=sys.version.split()[0], torch=torch.__version__, cpu=cpu,
               device=str(device), threads=torch.get_num_threads(), git_head=git("rev-parse", "HEAD"),
               git_dirty_files=(git("status", "--porcelain") or "").splitlines(),
               file_sha256={f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest() for f in files})
    if device.type == "cuda":
        env.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-rev", default="0c83915")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--dtypes", nargs="+", choices=tuple(DTYPES), default=["float64", "float32"])
    parser.add_argument("--blocks", type=int, nargs="+", default=[4, 16, 64], help="64 is the production default")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--width", type=int, default=1536, help="Qwen2.5-1.5B: 1536")
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--q-heads", type=int, default=12)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group", type=int, default=128)
    parser.add_argument("--weight-gain", type=float, default=2.0, help="FP weight std * sqrt(width)")
    parser.add_argument("--bias-std", type=float, default=1.0)
    parser.add_argument("--input-noise", type=float, default=0.1, help="teacher input = student input + noise")
    parser.add_argument("--rope-theta", type=float, default=1e6)
    parser.add_argument("--storage-dtype", choices=tuple(STORAGE), default="auto")
    parser.add_argument("--problem", default=None, help="captured real layer (.pt) instead of the synthetic one")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--tile", type=int, default=32)
    parser.add_argument("--max-displacement", type=int, default=None)
    parser.add_argument("--proposal-budget", type=int, default=4, help="statistics blocks per side and round")
    parser.add_argument("--exact-budget", type=int, default=0)
    parser.add_argument("--accept-atol", type=float, default=1e-12)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--with-fallback", action="store_true", help="add the cached_nopairs (memory fallback) arm")
    parser.add_argument("--memory", action="store_true", help="peak memory per arm in fresh subprocesses")
    parser.add_argument("--audit", action="store_true", help="per-proposal scorer agreement vs an FP64 oracle")
    parser.add_argument("--audit-blocks", type=int, nargs="+", default=[16])
    parser.add_argument("--audit-storage", nargs="+", choices=tuple(STORAGE), default=["auto"])
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--single-arm", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--single-block", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--single-dtype", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    baseline, baseline_sha, baseline_hash = load_baseline(args.baseline_rev)
    problem = make_problem(args)
    if args.single_arm:
        single_arm_memory(args, problem, baseline, device)
        return
    arms = list(ARMS) + (["cached_nopairs"] if args.with_fallback else [])
    report = dict(scope="refine_attention kernel only (synthetic layer); no model, I/O, propagation or evaluation",
                  environment=environment(device, args), baseline=dict(rev=args.baseline_rev, sha=baseline_sha,
                                                                       qk_attention_sha256=baseline_hash),
                  configuration={key: v for key, v in vars(args).items() if not key.startswith("single_")},
                  arms=arms, pair_cache_mb={}, cases=[], memory=None, audit=[],
                  problem=None if "captured" not in problem else dict(
                      file=args.problem, sha256=problem["captured"]["sha256"],
                      layer=problem["captured"].get("layer"), min_int=problem["captured"]["min_int"],
                      max_int=problem["captured"]["max_int"],
                      shape=list(problem["captured"]["calib"].X.shape),
                      storage_dtype=str(problem["captured"]["q"].storage_dtype)))
    # Pair-cache size of one channel at this shape (K: every query head of the KV head); shapes only,
    # so on the CPU (MPS has no FP64).
    q, k, calib = fresh(problem, args, torch.float64, torch.device("cpu"))
    state = qk_attention.AttentionState(q, k, calib, "attention_kl", dtype=torch.float64, tile=args.tile)
    report["pair_cache_mb"] = {name: qk_kl_cache.pair_bytes(state, name, 0) / 2 ** 20 for name in ("q", "k")}
    del state

    def save():
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=str)

    cases = [(dt, b) for dt in args.dtypes for b in args.blocks]
    if not args.skip_timing:
        for dtype_name, block in cases:
            report["cases"].append(time_case(problem, args, block, dtype_name, device, baseline, arms))
            c = report["cases"][-1]
            print(json.dumps(dict(event="case", dtype=dtype_name, block=block,
                                  median={a: round(s["median"], 4) for a, s in c["seconds"].items()},
                                  speedup={k: round(v["of_medians"], 3) for k, v in c["speedup"].items()},
                                  equal=c["same_codes_and_decisions_as_baseline"])), flush=True)
            save()
    if args.memory:
        argv = [a for a in sys.argv[1:]]
        for flag in ("--memory", "--audit", "--with-fallback", "--skip-timing"):
            while flag in argv:
                argv.remove(flag)
        if "--output" in argv:
            i = argv.index("--output")
            del argv[i:i + 2]
        report["memory"] = measure_memory(argv, cases, arms)
        save()
    if args.audit:
        for dtype_name in args.dtypes:
            for block in args.audit_blocks:
                for storage in args.audit_storage:
                    report["audit"].append(audit(problem, args, block, dtype_name, device, storage))
                    a = report["audit"][-1]
                    print(json.dumps(dict(event="audit", dtype=dtype_name, block=block, storage=storage,
                                          **{key: a["per_proposal"][key] for key in (
                                              "proposals", "cached_disagrees_with_oracle",
                                              "direct_disagrees_with_oracle", "cached_disagrees_with_direct",
                                              "proposals_within_error_band_of_threshold")},
                                          codes_differing=a["trajectories"]["codes_differing"])), flush=True)
                    save()
    save()


if __name__ == "__main__":
    main()
