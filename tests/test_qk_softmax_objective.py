"""Softmax-aware Q/K objective, projection term and sweep guard against direct FP64 recomputation.

The objective is re-implemented here from its definition (teacher softmax
weights, per-query weighted centring, HF RoPE / repeat_kv) and every move the
kernel takes is replayed on the integer codes:

* Q sweeps are exact: each scanned coordinate's move is the brute-force best
  legal offset and its predicted change equals the recomputed change;
* K sweeps use a majorizer: every accepted move lowers the recomputed
  objective by at least its prediction.

Also covers the regression this objective fixes: on a layer whose logits are
dominated by a per-query constant (large q/k biases, as in Qwen2.5 layer 0)
the raw-logit solver lowers its objective while the attention distribution
and output get worse; the softmax objective (with the guard) does not.
"""

from __future__ import annotations

import pytest
import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, rotate_half

from auto_quant.kernels.qk_refine import (
    QKCalibration,
    QKSide,
    _rotary_directions,
    alternating_qk_refine,
    normalize_qk_objective,
)
from test_qk_refine import DT, _CASES, _direct_vectors, _logits, _make_problem, _mask, _sides


def _teacher_probs(P):
    z = (P.teacher_logits * P.h ** -0.5).masked_fill(~_mask(P), float("-inf"))
    top = z.amax(-1, keepdim=True)
    top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
    p = torch.exp(z - top)
    return p / p.sum(-1, keepdim=True).clamp_min(1e-300)  # [S, Hq, T, T]; empty rows stay 0


def _soft_F(P, q_codes, k_codes, p):
    q, k = _direct_vectors(P, q_codes, k_codes)
    d = _logits(q, k, P.Hq, P.Hk) - P.teacher_logits
    dbar = (p * d).sum(-1, keepdim=True) / p.sum(-1, keepdim=True).clamp_min(1e-300)
    return float((p * (d - dbar).square()).sum()) / P.h


def _unrope(x, P):
    """Pre-RoPE vectors from post-RoPE ``[S, H, T, h]`` ones."""
    if P.cos is None:
        return x
    return x * P.cos.unsqueeze(1) - rotate_half(x) * P.sin.unsqueeze(1)


def _raw(P, side, codes):
    """Pre-RoPE projection ``[S, H, T, h]`` of the student inputs."""
    q, k = _direct_vectors(P, codes if side == "q" else P.q_codes, codes if side == "k" else P.k_codes)
    return _unrope(q if side == "q" else k, P)


def _directions(P, i):
    """``d_t`` of raw row ``i`` at every position, ``[T, h]``."""
    e = torch.zeros(P.h, dtype=DT)
    e[i] = 1.0
    if P.cos is None:
        return e.expand(P.T, P.h)
    return apply_rotary_pos_emb(e.view(1, 1, 1, P.h).expand(1, 1, P.T, P.h),
                                e.view(1, 1, 1, P.h).expand(1, 1, P.T, P.h), P.cos, P.sin)[0][0, 0]


def _kappas(P, side, q_codes, k_codes, p, mu, objective):
    """``mu * kappa`` per (curvature row, raw dim) as the kernel defines it, from the frozen side."""
    q, k = _direct_vectors(P, q_codes, k_codes)  # [S, H, T, h]
    rep = P.Hq // P.Hk
    valid = torch.ones(P.S, P.T, dtype=torch.bool) if P.valid is None else P.valid
    m = _mask(P)[:, 0]  # [S, T, T]
    out = {}
    for i in range(P.h):
        D = _directions(P, i)  # [T, h]
        if side == "q":
            dk = torch.einsum("th,sguh->sgtu", D, k)  # d_t . k_u per key head
            if objective == "softmax":
                dk = dk.repeat_interleave(rep, 1)  # per query head
                w = p
                mean = (w * dk).sum(-1, keepdim=True) / w.sum(-1, keepdim=True).clamp_min(1e-300)
                om = (w * (dk - mean).square()).sum(-1) / P.h  # [S, Hq, T]
            else:
                om = (dk.square() * m.unsqueeze(1)).sum(-1)  # [S, Hk, T]
        else:
            qd = torch.einsum("uh,sath->satu", D, q)  # q_t . d_u, [S, Hq, T(query), T(key)]
            if objective == "softmax":
                om = (p * qd.square()).sum(2) / P.h  # summed over queries -> [S, Hq, T(key)]
            else:
                om = (qd.square() * m.unsqueeze(1)).sum(2)
            om = om.view(P.S, P.Hk, rep, P.T).sum(2)
        om = om * valid.unsqueeze(1)
        out[i] = mu * om.sum((0, 2)) / valid.sum()  # one per curvature row
    return out


def _sweep_F(P, side, q_codes, k_codes, p, kappas, objective, raw_ref):
    """The objective a sweep of ``side`` minimizes (attention term + projection term of that side)."""
    if objective == "softmax":
        F = _soft_F(P, q_codes, k_codes, p)
    else:
        q, k = _direct_vectors(P, q_codes, k_codes)
        F = float(((_logits(q, k, P.Hq, P.Hk) - P.teacher_logits).square() * _mask(P)).sum())
    if kappas is None:
        return F
    raw = _raw(P, side, q_codes if side == "q" else k_codes)  # [S, H, T, h]
    sq = (raw - raw_ref[side]).square()
    if P.valid is not None:
        sq = sq * P.valid[:, None, :, None]
    per = sq.sum((0, 2))  # [H, h]
    H = per.shape[0]
    for i, kap in kappas.items():
        rows = kap.numel()
        F += float((kap.repeat_interleave(H // rows) * per[:, i]).sum())
    return F


def _replay(P, trace, rounds_out, *, objective, mu, p):
    """Replay the kernel's trace on the codes; check each move against direct recomputation."""
    raw_ref = {s: _unrope(ref.transpose(1, 2), P) for s, ref in (("q", P.q_ref), ("k", P.k_ref))}
    codes = {"q": P.q_codes.clone(), "k": P.k_codes.clone()}
    heads = {"q": P.Hq, "k": P.Hk}
    pos = 0
    n_acc = {"q": 0, "k": 0}
    for r in rounds_out:
        for side in ("q", "k"):
            if r.get(f"{side}_rejected") is None and r.get(f"{side}_moves") == 0 and pos >= len(trace):
                continue
            n = heads[side] * P.h * P.d
            sweep = trace[pos:pos + n]
            if not sweep:
                continue
            assert all(e[0] == side for e in sweep)
            pos += n
            kap = _kappas(P, side, codes["q"], codes["k"], p, mu, objective) if mu else None
            F = lambda c: _sweep_F(P, side, c["q"], c["k"], p, kap, objective, raw_ref)  # noqa: E731
            pred_sum, F_start = 0.0, F(codes)
            scale = max(1.0, abs(F_start))
            for _, row, col, m, dF, acc in sweep:
                z = float(codes[side][row, col])
                if side == "q":  # exact: brute-force best legal move
                    lo, hi = max(-2, P.min_int - z), min(2, P.max_int - z)
                    F0, best_m, best = F(codes), 0, float("inf")
                    for cand in range(int(lo), int(hi) + 1):
                        if cand == 0:
                            continue
                        codes[side][row, col] = z + cand
                        val = F(codes) - F0
                        codes[side][row, col] = z
                        if val < best:
                            best_m, best = cand, val
                    assert acc == (best < -1e-9 * scale) or abs(best) <= 1e-9 * scale, (row, col, dF, best)
                    if acc:
                        assert m == best_m and abs(dF - best) <= 1e-8 * scale, (row, col, m, best_m, dF, best)
                if acc:
                    codes[side][row, col] = z + m
                    pred_sum += dF
                    assert dF < 0
                    # Q: exact (checked above). K: the majorizer anchored at each row start bounds the
                    # objective from above, so the change since the sweep start is at most the predictions.
                    assert F(codes) - F_start <= pred_sum + 1e-8 * scale, (side, row, col, dF)
                    n_acc[side] += 1
            if r.get(f"{side}_rejected"):
                codes[side] = codes[side]  # the kernel restored them; replay keeps going from its codes
            assert F(codes) <= F_start + pred_sum + 1e-8 * scale
    return codes, n_acc


@pytest.mark.parametrize("case", ["qwen2_gqa_rope_bias", "padding_and_window", "mha_no_rope"])
@pytest.mark.parametrize("mu", [0.0, 0.7])
def test_softmax_moves_match_direct_recomputation(case, mu):
    P = _make_problem(seed=11, **_CASES[case])
    p = _teacher_probs(P)
    q, k, calib = _sides(P)
    trace = []
    out = alternating_qk_refine(q, k, calib, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=2,
                                block=2, dtype=DT, trace=trace, objective="teacher_topk_kl_surrogate", topk=P.T,
                                proj_weight=mu)
    codes, n_acc = _replay(P, trace, out["rounds"], objective="softmax", mu=mu, p=p)
    assert n_acc["q"] > 0 and n_acc["k"] > 0
    assert torch.equal(codes["q"], q.W_int) and torch.equal(codes["k"], k.W_int)
    assert out["teacher_mass"] == pytest.approx(1.0)
    assert _soft_F(P, q.W_int, k.W_int, p) < _soft_F(P, P.q_codes, P.k_codes, p) or mu > 0


def test_projection_term_is_exact_on_the_logit_objective():
    P = _make_problem(seed=3, **_CASES["qwen2_gqa_rope_bias"])
    q, k, calib = _sides(P)
    trace = []
    out = alternating_qk_refine(q, k, calib, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=2,
                                block=2, dtype=DT, trace=trace, proj_weight=0.5, objective="logit")
    codes, n_acc = _replay(P, trace, out["rounds"], objective="logit", mu=0.5, p=None)
    assert n_acc["q"] > 0
    assert torch.equal(codes["q"], q.W_int) and torch.equal(codes["k"], k.W_int)


def test_topk_keeps_each_querys_largest_teacher_probabilities():
    from auto_quant.kernels.qk_refine import _softmax_pairs

    P = _make_problem(seed=4, S=2, T=7, Hq=4, Hk=2)
    p = _teacher_probs(P)  # [S, Hq, T, T]
    pairs = _softmax_pairs(P.q_ref.permute(2, 0, 1, 3), P.k_ref.permute(2, 0, 1, 3), topk=3, temperature=1.0,
                           valid=None, window=None, h=P.h)
    ref_vals, ref_idx = p.permute(1, 0, 2, 3).reshape(P.Hq, P.S * P.T, P.T).topk(3, dim=-1)
    torch.testing.assert_close(pairs.w, ref_vals)
    seq = torch.arange(P.S).repeat_interleave(P.T).view(1, -1, 1) * P.T
    assert torch.equal(torch.sort(pairs.idx - seq, -1).values, torch.sort(ref_idx, -1).values)
    assert pairs.mass == pytest.approx(float(ref_vals.sum()) / (P.Hq * P.S * P.T))
    flat = _softmax_pairs(P.q_ref.permute(2, 0, 1, 3), P.k_ref.permute(2, 0, 1, 3), topk=3,
                          temperature=float("inf"), valid=None, window=None, h=P.h)
    torch.testing.assert_close(flat.wsum, pairs.wsum)  # same per-query mass, flattened within the top-k
    first = flat.w[:, P.T - 1]  # last query of sequence 0 sees 7 keys: three equal weights
    torch.testing.assert_close(first, first[:, :1].expand_as(first))


def test_guard_rolls_back_rejected_sweeps_and_stops():
    P = _make_problem(seed=11)
    q, k, calib = _sides(P)
    seen = []
    out = alternating_qk_refine(q, k, calib, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=4,
                                block=2, dtype=DT, objective="teacher_topk_kl_surrogate", topk=P.T, guard=lambda s: seen.append(s))
    assert torch.equal(q.W_int, P.q_codes) and torch.equal(k.W_int, P.k_codes)
    assert seen == ["q", "k"]  # both rejected once, then nothing changed: no more sweeps
    assert out["rounds"][0]["q_rejected"] and out["rounds"][0]["k_rejected"]
    assert len(out["rounds"]) == 1

    keep = alternating_qk_refine(*_sides(P)[:2], calib, min_int=P.min_int, max_int=P.max_int, radius=2,
                                 rounds=2, block=2, dtype=DT, objective="teacher_topk_kl_surrogate", topk=P.T, guard=lambda s: True)
    q2, k2, _ = _sides(P)
    plain = alternating_qk_refine(q2, k2, calib, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=2,
                                  block=2, dtype=DT, objective="teacher_topk_kl_surrogate", topk=P.T)
    assert [r["q_moves"] for r in keep["rounds"]] == [r["q_moves"] for r in plain["rounds"]]

    q3, k3, _ = _sides(P)
    only_q = alternating_qk_refine(q3, k3, calib, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=3,
                                   block=2, dtype=DT, objective="teacher_topk_kl_surrogate", topk=P.T, guard=lambda s: s == "q")
    assert torch.equal(k3.W_int, P.k_codes) and not torch.equal(q3.W_int, P.q_codes)
    assert all(r["k_moves"] == 0 for r in only_q["rounds"])


def test_objective_names_and_norm_restriction():
    assert normalize_qk_objective(None) == "attention_kl"
    assert normalize_qk_objective("teacher_topk_kl_surrogate") == "teacher_topk_kl_surrogate"
    with pytest.raises(ValueError, match="ambiguous legacy alias"):
        normalize_qk_objective("softmax")  # never silently reinterpreted
    with pytest.raises(ValueError, match="unknown Q/K objective"):
        normalize_qk_objective("kl")
    P = _make_problem(seed=2, norm=True)
    q, k, calib = _sides(P)
    with pytest.raises(NotImplementedError, match="RMSNorm"):
        alternating_qk_refine(q, k, calib, min_int=P.min_int, max_int=P.max_int, radius=1, rounds=1,
                              dtype=DT, objective="teacher_topk_kl_surrogate")


# -- the failure the softmax objective fixes ------------------------------------------------


def _biased_layer(seed=1, S=4, T=32, d=16, h=8, Hq=4, Hk=2, bias=100.0, wscale=2.0, levels=63, shared=1.5):
    """Attention whose logits are dominated by a per-query constant: large biases in a low-frequency
    RoPE pair (nearly position-independent) and a shared input component, like Qwen2.5's first
    layer. Symmetric ``2 * (levels + 1)``-level grid (absmax / levels), codes in [-levels-1, levels]."""
    from test_qk_refine import _rope

    g = torch.Generator().manual_seed(seed)
    X = torch.randn(S, T, d, generator=g, dtype=DT) + shared * torch.randn(1, 1, d, generator=g, dtype=DT)
    Wq = torch.randn(Hq * h, d, generator=g, dtype=DT) * wscale
    Wk = torch.randn(Hk * h, d, generator=g, dtype=DT) * wscale
    bq = torch.zeros(Hq * h, dtype=DT)
    bk = torch.zeros(Hk * h, dtype=DT)
    slow = h // 2 - 1  # lowest RoPE frequency
    bq[slow::h] = bias
    bk[slow::h] = bias
    cos, sin = _rope(T, h)

    def grid(M):
        s = (M.abs().amax(1, keepdim=True) / levels).expand_as(M).contiguous()
        return torch.clamp(torch.round(M / s), -levels - 1, levels), s, torch.zeros_like(M)

    qc, qs, qz = grid(Wq)
    kc, ks, kz = grid(Wk)
    q = QKSide(qc.clone(), qs, qz, Hq, h, bias=bq)
    k = QKSide(kc.clone(), ks, kz, Hk, h, bias=bk)

    def vectors(Wq_, Wk_):
        qv = (X @ Wq_.t() + bq).view(S, T, Hq, h).transpose(1, 2)
        kv = (X @ Wk_.t() + bk).view(S, T, Hk, h).transpose(1, 2)
        return apply_rotary_pos_emb(qv, kv, cos, sin)

    qt, kt = vectors(Wq, Wk)
    calib = QKCalibration(X, qt.transpose(1, 2).contiguous(), kt.transpose(1, 2).contiguous(), cos, sin)
    V = torch.randn(S, Hq, T, h, generator=g, dtype=DT)
    cfg = dict(S=S, T=T, Hq=Hq, Hk=Hk, h=h, min_int=-levels - 1, max_int=levels)
    return q, k, calib, vectors, (qt, kt), V, cfg


def _attention_metrics(vectors, teacher, side_q, side_k, cfg, V):
    """Mean KL(p* || p) per query and relative attention-output error (fixed values ``V``)."""
    q, k = vectors(side_q.dequant(DT), side_k.dequant(DT))
    qt, kt = teacher
    rep = cfg["Hq"] // cfg["Hk"]
    T = cfg["T"]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    scale = cfg["h"] ** -0.5

    def probs(qq, kk):
        z = (qq @ kk.repeat_interleave(rep, 1).transpose(-1, -2)) * scale
        return z.masked_fill(~causal, float("-inf")).log_softmax(-1)

    lp, lt = probs(q, k), probs(qt, kt)
    kl = float(torch.where(causal, lt.exp() * (lt - lp), torch.zeros_like(lt)).sum(-1).mean())
    out, ref = lp.exp() @ V, lt.exp() @ V
    raw_logit = float((((q @ k.repeat_interleave(rep, 1).transpose(-1, -2))
                        - (qt @ kt.repeat_interleave(rep, 1).transpose(-1, -2))) * scale).square()[..., causal].mean())
    return kl, float((out - ref).square().sum() / ref.square().sum()), raw_logit


def test_raw_logit_objective_failure_is_fixed_by_the_softmax_objective():
    q, k, calib, vectors, teacher, V, cfg = _biased_layer()
    start = _attention_metrics(vectors, teacher, q, k, cfg, V)  # (KL, attention-output error, raw logit MSE)
    q0, k0 = q.W_int.clone(), k.W_int.clone()
    kw = dict(min_int=cfg["min_int"], max_int=cfg["max_int"], radius=2, rounds=4, block=4, dtype=DT)

    def reset():
        q.W_int.copy_(q0)
        k.W_int.copy_(k0)

    alternating_qk_refine(q, k, calib, objective="logit", **kw)  # original raw-logit objective
    raw = _attention_metrics(vectors, teacher, q, k, cfg, V)
    assert raw[2] < 0.5 * start[2]  # it lowers the raw logit error ...
    assert raw[0] > 2 * start[0] and raw[1] > start[1]  # ... while KL and attention output get worse

    reset()
    alternating_qk_refine(q, k, calib, objective="teacher_topk_kl_surrogate", topk=cfg["T"], **kw)
    soft = _attention_metrics(vectors, teacher, q, k, cfg, V)
    assert soft[0] < 0.5 * start[0] and soft[1] < 0.5 * start[1]
    assert soft[2] > start[2]  # better attention with a larger raw logit error: the proxies disagree

    reset()

    def guard(_side):
        err = _attention_metrics(vectors, teacher, q, k, cfg, V)[1]
        keep = err <= guard.best
        if keep:
            guard.best = err
        return keep

    guard.best = start[1]
    out = alternating_qk_refine(q, k, calib, objective="teacher_topk_kl_surrogate", topk=cfg["T"], proj_weight=0.1,
                                guard=guard, **kw)
    guarded = _attention_metrics(vectors, teacher, q, k, cfg, V)
    assert guarded[0] < 0.5 * start[0] and guarded[1] < 0.5 * start[1]
    assert guarded[1] == pytest.approx(guard.best, rel=1e-12)  # ends at the best kept sweep
    assert any(r["q_rejected"] for r in out["rounds"])  # a sweep was rolled back
    for side, c0 in ((q, q0), (k, k0)):  # integer codes on the same grid, within the code range
        assert torch.equal(side.W_int, side.W_int.round()) and side.W_int.shape == c0.shape
        assert int(side.W_int.min()) >= cfg["min_int"] and int(side.W_int.max()) <= cfg["max_int"]


def test_rotary_directions_match_hf_rope():
    P = _make_problem(seed=1)
    dirs = _rotary_directions(P.h, P.cos, P.sin, DT, "cpu")  # tables [1, T, h], as the kernel gets them
    for i in range(P.h):
        support, coef = dirs[i]
        dense = torch.zeros(P.T, P.h, dtype=DT)
        dense[:, support] = coef.reshape(P.T, -1)
        torch.testing.assert_close(dense, _directions(P, i))
