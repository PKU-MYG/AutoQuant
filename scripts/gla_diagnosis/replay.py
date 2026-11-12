"""Replay ``gla_readout_mse`` visits on real activations and score every legal code by a direct forward.

1. Capture (``--device``): layer L's calibration problem exactly as the refined arm (``--arm``, default
   ``gla``) built it - AutoQuant's checkpoint refinement on that checkpoint with its own settings, so layer
   L's student input is propagated through its refined layers 0..L-1 - with layer L's q/k codes reset to
   the GPTQ start (``--start``).
2. Kernel traces: (a) float32 on the device with the arm's verification / block settings (its codes are
   checked against the arm's checkpoint), (b) float64 on the CPU with ``verify="none"`` (Eq. 4 in exact
   arithmetic up to float64 rounding).
3. Exhaustive scoring (CPU, float64): sampled visits of each trace (``--random`` uniform plus ``--extreme``
   each of the largest / smallest accepted gains and the rejections closest to the threshold) are replayed
   from the start codes, applying every earlier committed move in visit order; at each sampled visit every
   legal code is scored by a direct forward (projection of the stored weights + chunked GLA readout of the
   affected heads, float64) of the calibration readout MSE, with the current opposite projection.
   Independent ReQuant's choice at the same state (its per-projection objective, strict descent, same
   candidates) is scored the same way.

usage: python replay.py --layer L [--device cuda:0] [--random 200] [--extreme 40]   -> $GLA_OUT/replay/layerL.json
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

from common import DATA, FP, arm_dir, default_device, dump, load_json, load_tensors, qk_key

import auto_quant.calibration.gla_refinement as gr
from auto_quant.kernels.gla_readout import GLAReadoutData, gla_chunk_readout, gla_readout_refine
from auto_quant.kernels.qk_refine import QKSide

F64 = torch.float64


class _Captured(Exception):
    pass


class _NoMem:
    """Stand-in for the refinement's memory sampler (the capture stops the refinement early)."""

    def __init__(self, *a, **k):
        self.peak = self.start_bytes = 0

    def start(self):
        pass

    def stop(self):
        pass

    def probe(self):
        pass


def arm_settings(arm: str) -> dict:
    record = load_json(os.path.join(arm_dir(arm), "gla_qk_refinement.json"))
    if record is None or record["settings"].get("mode") != "gla_readout_mse":
        raise SystemExit(f"{arm_dir(arm)} has no gla_readout_mse refinement JSON")
    if record["settings"].get("budget"):
        raise SystemExit(f"{arm}: budgeted arms (per-layer tau search) are not replayed; use an unbudgeted arm")
    return record["settings"]


def capture(layer, device, arm, start_arm):
    """Layer ``layer``'s solver inputs as the arm's refinement built them, q/k codes reset to the start's."""
    start_t = load_tensors(start_arm)
    s = arm_settings(arm)
    box = {}

    def solver(q_side, k_side, data, **kw):
        li = solver.li = getattr(solver, "li", -1) + 1
        if li < layer:  # the arm's refined codes stay; nothing moves
            return dict(timers={}, stats={}, sides=[], audit=dict(rows=0, max_error=0.0, exceed=0,
                                                                   max_error_over_eps=0.0), audit_rows=[])
        for side, sd in (("q", q_side), ("k", k_side)):
            W0 = start_t[qk_key(li, side)].to(sd.scale.device)
            codes = torch.round(W0.float() / sd.scale.float() + sd.zero.float()).clamp(kw["min_int"], kw["max_int"])
            sd.W_int.copy_(codes.to(sd.W_int))
            back = sd.dequant(torch.float32).to(W0.dtype)
            if not torch.equal(back, W0):
                raise RuntimeError(f"start codes of layer {li} {side} do not reproduce the start weight")
        box.update(q=q_side, k=k_side, data=data, kw=kw)
        raise _Captured

    peak_memory = gr.PeakMemory
    gr.gla_readout_refine, gr.PeakMemory = solver, _NoMem
    settings = gr.GLARefineSettings(mode="gla_readout_mse", radius=s["radius"], block=s["block"], order=s["order"],
                                    tau=s["tau"], verify=s["verify"], bound_factor=s["bound_factor"],
                                    chunk=s["chunk"], compare=True, weighting=s.get("weighting", "none"),
                                    nsamples=s["nsamples"], seqlen=s["seqlen"],
                                    seed=s["seed"], dataset=s["dataset"], dataset_root=DATA,
                                    calibration_file=s.get("calibration_file"))
    try:
        gr.refine_gla_checkpoint(FP, arm_dir(arm), None, settings, device, max_layers=layer + 1)
    except _Captured:
        pass
    finally:
        gr.gla_readout_refine, gr.PeakMemory = gla_readout_refine, peak_memory
    if "data" not in box:
        raise RuntimeError(f"layer {layer} was not reached")
    return box, s


def side_copy(sd, device):
    return QKSide(sd.W_int.clone().to(device), sd.scale.to(device), sd.zero.to(device), sd.n_heads, sd.head_dim,
                  bias=None if sd.bias is None else sd.bias.to(device), storage_dtype=sd.storage_dtype)


def data_to(data, device, dtype):
    return GLAReadoutData(*(t.to(device).to(dtype) for t in (data.X, data.v, data.glog, data.target)), data.scale,
                          None if data.mu is None else data.mu.to(device).to(dtype))


class Direct:
    """Calibration readout MSE (``mu``-weighted when the arm is) of the heads a row feeds, by a direct float64 forward."""

    def __init__(self, data, q, k):
        self.d = data_to(data, "cpu", F64)
        self.S, self.T, self.D = self.d.X.shape
        self.H, self.dk, self.dv = q.n_heads, q.head_dim, self.d.v.shape[-1]
        self.g = self.H // k.n_heads
        mu = self.d.mu if self.d.mu is not None else torch.ones(self.S, self.T, dtype=F64)
        self.mu = (mu if mu.dim() == 3 else mu.unsqueeze(-1).expand(self.S, self.T, self.H)).unsqueeze(-1)
        self.C = float(self.mu.sum()) * self.dv  # the kernel's normalization (weighted when the arm is)
        self.q, self.k = q, k
        self.Xf = self.d.X.reshape(-1, self.D)

    def stored_rows(self, sd, rows, override=None):
        W_int = sd.W_int[rows].clone()
        if override is not None:
            r, c, code = override
            if r in rows:
                W_int[rows.index(r), c] = code
        W = (W_int.to(F64) - sd.zero[rows].to(F64)) * sd.scale[rows].to(F64)
        if sd.storage_dtype is not None:
            W = W.to(sd.storage_dtype).to(F64)
        out = self.Xf @ W.t()
        if sd.bias is not None:
            out = out + sd.bias[rows].to(F64)
        return out.view(self.S, self.T, 1, len(rows))

    def head_loss(self, side, p, override=None):
        """Loss contribution of the query heads fed by row block ``p`` (Q: head p; K: KV head p's group)."""
        heads = [p] if side == "q" else list(range(p * self.g, (p + 1) * self.g))
        kv = heads[0] // self.g
        k = self.stored_rows(self.k, [kv * self.dk + c for c in range(self.dk)], override if side == "k" else None)
        total = 0.0
        for h in heads:
            q = self.stored_rows(self.q, [h * self.dk + c for c in range(self.dk)], override if side == "q" else None)
            o = gla_chunk_readout(q, k, self.d.v[:, :, kv:kv + 1], self.d.glog[:, :, kv:kv + 1], self.d.scale)
            total += float((self.mu[:, :, h:h + 1] * (self.d.target[:, :, h:h + 1] - o) ** 2).sum())
        return total / self.C


def requant_step(cmp, sd, side, row, col, ks, min_int, max_int):
    """Independent ReQuant's choice at the current state (per-projection objective, strict descent)."""
    W = (cmp.W_q if side == "q" else cmp.W_k)[row]
    n0 = int(sd.W_int[row, col])

    def stored(n):
        w = torch.tensor((n - float(sd.zero[row, col])) * float(sd.scale[row, col]), dtype=F64)
        return float(w.to(sd.storage_dtype).to(F64)) if sd.storage_dtype is not None else float(w)

    w_row = (sd.W_int[row].to(F64) - sd.zero[row].to(F64)) * sd.scale[row].to(F64)
    if sd.storage_dtype is not None:
        w_row = w_row.to(sd.storage_dtype).to(F64)
    e = W - w_row.numpy()
    G = float(e @ cmp.H[:, col])
    if cmp.dXXT is not None and cmp.beta:
        G += cmp.beta * float(W @ cmp.dXXT[:, col])
    h = float(cmp.H[col, col])
    best, best_d = 0, 0.0
    for s in ks:
        if not (min_int <= n0 + s <= max_int) or h <= 0:
            continue
        a = stored(n0 + s) - stored(n0)
        d = a * a * h - 2.0 * a * G
        if d < best_d:
            best, best_d = s, d
    return best


def select(trace, side, n_random, n_extreme, seed):
    idx = [i for i, r in enumerate(trace) if r["side"] == side and r["candidates"]]
    gen = np.random.default_rng(seed)
    picks = {int(i): "random" for i in gen.choice(idx, size=min(n_random, len(idx)), replace=False)}
    acc = sorted((i for i in idx if trace[i]["accepted"]), key=lambda i: trace[i]["gain"])
    rej = sorted((i for i in idx if not trace[i]["accepted"]), key=lambda i: min(trace[i]["candidates"].values()))
    for i in acc[:n_extreme]:
        picks.setdefault(i, "largest_gain")
    for i in acc[-n_extreme:]:
        picks.setdefault(i, "smallest_gain")
    for i in rej[:n_extreme]:
        picks.setdefault(i, "rejected_near_threshold")
    return dict(sorted(picks.items()))


def score(trace, start, direct, cmp, picks, ks, min_int, max_int, tau=0.0):
    """Replay ``trace`` from ``start`` codes; exhaustive scoring at the picked visits."""
    q, k = direct.q, direct.k
    q.W_int.copy_(start[0])
    k.W_int.copy_(start[1])
    rows = []
    for i, rec in enumerate(trace):
        sd = q if rec["side"] == "q" else k
        if i in picks:
            row, col, p = rec["row"], rec["col"], rec["head"]
            n0 = int(sd.W_int[row, col])
            if n0 != rec["code"]:
                raise RuntimeError(f"visit {i}: replayed code {n0} differs from the kernel's {rec['code']}")
            base = direct.head_loss(rec["side"], p)
            exact = {}
            for s in ks:
                if min_int <= n0 + s <= max_int:
                    exact[s] = direct.head_loss(rec["side"], p, (row, col, n0 + s)) - base
            opt = min(exact, key=lambda s: (exact[s], ks.index(s))) if exact else None
            opt_step = opt if opt is not None and exact[opt] < -tau else 0
            f_step = rec["step"] if rec["accepted"] else 0
            r_step = requant_step(cmp, sd, rec["side"], row, col, ks, min_int, max_int)
            best_val = min(0.0, exact[opt]) if exact else 0.0

            def val(s):
                return 0.0 if s == 0 else exact[s]
            model_err = [abs(rec["candidates"][s] - exact[s]) for s in exact if s in rec["candidates"]]
            rows.append(dict(visit=i, kind=picks[i], side=rec["side"], head=p, row=row, col=col, code=n0,
                             exact=exact, model=rec["candidates"], formula_step=f_step, optimum_step=opt_step,
                             requant_step=r_step, formula_excess=val(f_step) - best_val,
                             requant_excess=val(r_step) - best_val, optimum_gain=best_val,
                             max_model_error=max(model_err, default=0.0)))
        if rec["accepted"]:
            sd.W_int[rec["row"], rec["col"]] = rec["code"] + rec["step"]
    return rows


def summarize(rows):
    out = {}
    for side in "qk":
        rs = [r for r in rows if r["side"] == side]
        if not rs:
            continue
        rel = [r["max_model_error"] / max(abs(r["optimum_gain"]), 1e-300) for r in rs if r["optimum_gain"] < 0]
        out[side] = dict(
            visits=len(rs), by_kind={k: sum(r["kind"] == k for r in rs) for k in sorted({r["kind"] for r in rs})},
            formula_vs_optimum_choice_disagree=sum(r["formula_step"] != r["optimum_step"] for r in rs),
            formula_vs_optimum_acceptance_disagree=sum((r["formula_step"] != 0) != (r["optimum_step"] != 0) for r in rs),
            formula_max_excess=max(r["formula_excess"] for r in rs),
            requant_vs_optimum_choice_disagree=sum(r["requant_step"] != r["optimum_step"] for r in rs),
            requant_vs_optimum_acceptance_disagree=sum((r["requant_step"] != 0) != (r["optimum_step"] != 0) for r in rs),
            requant_max_excess=max(r["requant_excess"] for r in rs),
            requant_mean_excess=float(np.mean([r["requant_excess"] for r in rs])),
            mean_optimum_gain=float(np.mean([r["optimum_gain"] for r in rs])),
            max_abs_model_minus_direct=max(r["max_model_error"] for r in rs),
            max_rel_model_error_vs_gain=max(rel, default=0.0),
            requant_moves=sum(r["requant_step"] != 0 for r in rs),
            optimum_moves=sum(r["optimum_step"] != 0 for r in rs))
        first = [r for r in rs if r["formula_step"] != r["optimum_step"]]
        out[side]["first_disagreement"] = first[0] if first else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--random", type=int, default=200)
    ap.add_argument("--extreme", type=int, default=40)
    ap.add_argument("--arm", default="gla")
    ap.add_argument("--start", default="start")
    args = ap.parse_args()
    layer = args.layer
    t0 = time.perf_counter()
    box, s = capture(layer, args.device, args.arm, args.start)
    kw, cmp = box["kw"], box["kw"]["compare"]
    min_int, max_int = kw["min_int"], kw["max_int"]
    start = (box["q"].W_int.clone().cpu(), box["k"].W_int.clone().cpu())
    ks = [k for k in range(-s["radius"], s["radius"] + 1) if k]
    result = dict(layer=layer, arm=args.arm, arm_settings=s, capture_s=time.perf_counter() - t0,
                  calibration=dict(S=box["data"].X.shape[0], T=box["data"].X.shape[1]), runs={})
    arm_t = load_tensors(args.arm)
    finals = {}
    for name, dev, dtype, verify in (("float32_device", args.device, torch.float32, s["verify"]),
                                     ("float64_cpu_none", "cpu", F64, "none")):
        t1 = time.perf_counter()
        q, k = side_copy(box["q"], dev), side_copy(box["k"], dev)
        q.W_int.copy_(start[0])
        k.W_int.copy_(start[1])
        res = gla_readout_refine(q, k, data_to(box["data"], dev, dtype), min_int=min_int, max_int=max_int,
                                 radius=s["radius"], block=s["block"], order=s["order"], tau=s["tau"],
                                 verify=verify, bound_factor=s["bound_factor"], chunk=s["chunk"], dtype=dtype,
                                 trace=True)
        trace = res["trace"]
        match = None
        if name == "float32_device":
            match = {side: bool(torch.equal(sd.dequant(torch.float32).cpu().to(arm_t[qk_key(layer, side)].dtype),
                                            arm_t[qk_key(layer, side)])) for side, sd in (("q", q), ("k", k))}
        finals[name] = (q.W_int.cpu().clone(), k.W_int.cpu().clone())
        kernel_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        direct = Direct(box["data"], side_copy(box["q"], "cpu"), side_copy(box["k"], "cpu"))
        rows = []
        for side in "qk":
            picks = select(trace, side, args.random, args.extreme, seed=layer * 10 + (side == "k"))
            rows += score(trace, start, direct, cmp, picks, ks, min_int, max_int, tau=s["tau"])
        result["runs"][name] = dict(
            verify=verify, kernel_s=kernel_s, scoring_s=time.perf_counter() - t2,
            rollbacks=sum(res["stats"][side]["block_rollbacks"] for side in "qk"),
            accepted={side: res["stats"][side]["accepted"] for side in "qk"}, loss_before=res["loss_before"],
            loss_after=res["loss_after"], codes_match_arm_checkpoint=match, summary=summarize(rows), rows=rows)
        print(f"{name}: kernel {kernel_s:.0f}s, scoring {time.perf_counter() - t2:.0f}s", file=sys.stderr, flush=True)
        del trace, res
    (q32, k32), (q64, k64) = finals["float32_device"], finals["float64_cpu_none"]
    result["float32_vs_float64_code_differences"] = {"q": int((q32 != q64).sum()), "k": int((k32 != k64).sum())}
    print(dump(os.path.join("replay", f"layer{layer}.json"), result))


if __name__ == "__main__":
    main()
