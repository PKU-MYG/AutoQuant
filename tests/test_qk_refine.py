"""Alternating Q/K refinement against a brute-force FP64 oracle.

The oracle is independent of ``auto_quant.kernels.qk_refine``: it rebuilds
the student logits with transformers' own ``apply_rotary_pos_emb`` /
``repeat_kv`` (and an explicit per-head RMSNorm), masks them explicitly, and
scores every legal integer move by recomputing the full masked logit loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pytest
import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, apply_rotary_pos_emb, repeat_kv

from auto_quant.kernels.qk_refine import (
    QKCalibration,
    QKSide,
    _rotary_directions,
    _row_order,
    alternating_qk_refine,
    normalize_qk_mode,
    project_side,
    qk_logit_loss,
)

DT = torch.float64


@dataclass
class _Problem:
    S: int
    T: int
    d: int
    h: int
    Hq: int
    Hk: int
    min_int: int
    max_int: int
    X: torch.Tensor  # student inputs
    q_codes: torch.Tensor
    k_codes: torch.Tensor
    q_scale: torch.Tensor
    k_scale: torch.Tensor
    q_zero: torch.Tensor
    k_zero: torch.Tensor
    bq: Optional[torch.Tensor]
    bk: Optional[torch.Tensor]
    gq: Optional[torch.Tensor]
    gk: Optional[torch.Tensor]
    cos: Optional[torch.Tensor]
    sin: Optional[torch.Tensor]
    valid: Optional[torch.Tensor]
    window: Optional[int]
    teacher_logits: torch.Tensor
    q_ref: torch.Tensor
    k_ref: torch.Tensor


def _rope(T, h, dtype=DT):
    cfg = Qwen2Config(hidden_size=2 * h, num_attention_heads=2, num_key_value_heads=1, vocab_size=8,
                      intermediate_size=4, num_hidden_layers=1, max_position_embeddings=64)
    cos, sin = Qwen2RotaryEmbedding(cfg)(torch.zeros(1, T, 2 * h), torch.arange(T).unsqueeze(0))
    return cos.to(dtype), sin.to(dtype)


def _rms(x, g, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g


def _vectors(Wq, bq, Wk, bk, X, p, gq=None, gk=None):
    """HF-style ``(q, k)`` as they enter the dot product, ``[S, heads, T, h]``."""
    S, T, _ = X.shape
    q = X @ Wq.t() + (0 if bq is None else bq)
    k = X @ Wk.t() + (0 if bk is None else bk)
    q = q.view(S, T, p["Hq"], p["h"])
    k = k.view(S, T, p["Hk"], p["h"])
    if gq is not None:
        q, k = _rms(q, gq), _rms(k, gk)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    if p["cos"] is not None:
        q, k = apply_rotary_pos_emb(q, k, p["cos"], p["sin"])
    return q, k


def _logits(q, k, Hq, Hk):
    return q @ repeat_kv(k, Hq // Hk).transpose(-1, -2)


def _mask(P: _Problem):
    t = torch.arange(P.T)
    m = (t.unsqueeze(1) >= t.unsqueeze(0)).expand(P.S, P.T, P.T).clone()
    if P.window is not None:
        m &= (t.unsqueeze(1) - t.unsqueeze(0)) < P.window
    if P.valid is not None:
        m &= P.valid.unsqueeze(2) & P.valid.unsqueeze(1)
    return m.unsqueeze(1)  # [S, 1, T, T]


def _make_problem(seed, *, S=2, T=6, d=5, h=4, Hq=4, Hk=2, bits=3, rope=True, bias=True, norm=False,
                  valid=None, window=None, group=2, perturb=1):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(S, T, d, generator=g, dtype=DT)
    X_teacher = X + 0.3 * torch.randn(S, T, d, generator=g, dtype=DT)  # unequal inputs
    Wq_fp = torch.randn(Hq * h, d, generator=g, dtype=DT)
    Wk_fp = torch.randn(Hk * h, d, generator=g, dtype=DT)
    bq = 0.3 * torch.randn(Hq * h, generator=g, dtype=DT) if bias else None
    bk = 0.3 * torch.randn(Hk * h, generator=g, dtype=DT) if bias else None
    gq = (1 + 0.2 * torch.randn(h, generator=g, dtype=DT)) if norm else None
    gk = (1 + 0.2 * torch.randn(h, generator=g, dtype=DT)) if norm else None
    max_int = 2**bits - 1

    def grid(W):
        rows = W.shape[0]
        scale = torch.empty_like(W)
        zero = torch.empty_like(W)
        for c0 in range(0, d, group):
            blk = W[:, c0:c0 + group]
            s = ((blk.amax(1) - blk.amin(1)) / max_int).clamp_min(1e-3)
            z = torch.round(-blk.amin(1) / s)
            scale[:, c0:c0 + group] = s.unsqueeze(1)
            zero[:, c0:c0 + group] = z.unsqueeze(1)
        codes = torch.clamp(torch.round(W / scale) + zero, 0, max_int)
        codes = torch.clamp(codes + torch.randint(-perturb, perturb + 1, codes.shape, generator=g), 0, max_int)
        codes[0, 0] = max_int  # codes sitting on both bounds
        codes[min(1, rows - 1), min(2, d - 1)] = 0
        return codes.to(DT), scale, zero

    q_codes, q_scale, q_zero = grid(Wq_fp)
    k_codes, k_scale, k_zero = grid(Wk_fp)
    cos, sin = _rope(T, h) if rope else (None, None)
    p = dict(Hq=Hq, Hk=Hk, h=h, cos=cos, sin=sin)
    qt, kt = _vectors(Wq_fp, bq, Wk_fp, bk, X_teacher, p, gq, gk)
    return _Problem(S, T, d, h, Hq, Hk, 0, max_int, X, q_codes, k_codes, q_scale, k_scale, q_zero, k_zero,
                    bq, bk, gq, gk, cos, sin, valid, window, _logits(qt, kt, Hq, Hk),
                    qt.transpose(1, 2).contiguous(), kt.transpose(1, 2).contiguous())


def _p(P):
    return dict(Hq=P.Hq, Hk=P.Hk, h=P.h, cos=P.cos, sin=P.sin)


def _direct_vectors(P, q_codes, k_codes):
    Wq = (q_codes - P.q_zero) * P.q_scale
    Wk = (k_codes - P.k_zero) * P.k_scale
    return _vectors(Wq, P.bq, Wk, P.bk, P.X, _p(P), P.gq, P.gk)


def _direct_F(P, q_codes, k_codes):
    q, k = _direct_vectors(P, q_codes, k_codes)
    diff = _logits(q, k, P.Hq, P.Hk) - P.teacher_logits
    return float((diff.square() * _mask(P)).sum())


def _oracle(P, *, radius, rounds):
    """Sequential coordinate descent scoring each legal move by direct recomputation."""
    codes = {"q": P.q_codes.clone(), "k": P.k_codes.clone()}
    heads = {"q": P.Hq, "k": P.Hk}
    trace, sweep_F, rounds_done = [], [], 0
    for _ in range(rounds):
        moved = 0
        for side in ("q", "k"):
            for i in _row_order(_rotary_directions(P.h, P.cos, P.sin, DT, "cpu")):
                for a in range(heads[side]):
                    row = a * P.h + i
                    for j in range(P.d):
                        F0 = _direct_F(P, codes["q"], codes["k"])
                        z = float(codes[side][row, j])
                        lo, hi = max(-radius, P.min_int - z), min(radius, P.max_int - z)
                        best_m, best_dF = 0, float("inf")
                        for m in range(int(lo), int(hi) + 1):
                            if m == 0:
                                continue
                            codes[side][row, j] = z + m
                            dF = _direct_F(P, codes["q"], codes["k"]) - F0
                            codes[side][row, j] = z
                            if dF < best_dF:
                                best_m, best_dF = m, dF
                        accepted = best_dF < 0
                        trace.append((side, row, j, best_m if accepted else 0, best_dF, accepted))
                        if accepted:
                            codes[side][row, j] = z + best_m
                            moved += 1
            sweep_F.append(_direct_F(P, codes["q"], codes["k"]))
        rounds_done += 1
        if moved == 0:
            break
    return codes, trace, sweep_F, rounds_done


class _Recorder:
    """Checks row-end activations against direct projection; records sweep-end loss."""

    def __init__(self, P, q_side, k_side):
        self.P, self.q, self.k = P, q_side, k_side
        self.sweep_F = []
        self.max_row_err = 0.0
        self.state = None

    def __call__(self, event, side, row):
        q_dir, k_dir = _direct_vectors(self.P, self.q.W_int, self.k.W_int)
        if event == "sweep":
            self.sweep_F.append(_direct_F(self.P, self.q.W_int, self.k.W_int))
            return
        live = self.state[0] if side == "q" else self.state[1]  # [heads, S, T, h]
        ref = (q_dir if side == "q" else k_dir).transpose(0, 1)
        self.max_row_err = max(self.max_row_err, float((live - ref).abs().max()))


def _sides(P, dtype=DT):
    q = QKSide(P.q_codes.clone(), P.q_scale, P.q_zero, P.Hq, P.h, bias=P.bq, norm_weight=P.gq)
    k = QKSide(P.k_codes.clone(), P.k_scale, P.k_zero, P.Hk, P.h, bias=P.bk, norm_weight=P.gk)
    calib = QKCalibration(P.X.to(dtype), P.q_ref.to(dtype), P.k_ref.to(dtype),
                          None if P.cos is None else P.cos.to(dtype), None if P.sin is None else P.sin.to(dtype),
                          P.valid, P.window)
    return q, k, calib


def _split_trace(trace, P, n_sweeps):
    sizes = [(P.Hq if i % 2 == 0 else P.Hk) * P.h * P.d for i in range(n_sweeps)]
    out, pos = [], 0
    for sweep, n in enumerate(sizes):
        out.extend((sweep,) + e for e in trace[pos:pos + n])
        pos += n
    assert pos == len(trace)
    return out


_CASES = {
    "qwen2_gqa_rope_bias": dict(),
    "padding_and_window": dict(valid=torch.tensor([[1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 1, 1]], dtype=torch.bool),
                               window=3),
    "mha_no_rope": dict(Hq=2, Hk=2, rope=False, bias=False),
    "qwen3_qk_norm": dict(norm=True),
}


@pytest.mark.parametrize("case", list(_CASES))
def test_every_move_matches_direct_qk_recomputation(case):
    P = _make_problem(seed=11, **_CASES[case])
    radius, rounds = 2, 2
    o_codes, o_trace, o_sweep_F, o_rounds = _oracle(P, radius=radius, rounds=rounds)
    assert o_rounds == 2, "the problem must exercise a side switch into a second round"

    q, k, calib = _sides(P)
    trace = []
    rec = _Recorder(P, q, k)
    out = alternating_qk_refine(q, k, calib, min_int=P.min_int, max_int=P.max_int, radius=radius,
                                rounds=rounds, block=2, dtype=DT, trace=trace, callback=rec, objective="logit")
    assert len(out["rounds"]) == o_rounds
    impl = _split_trace(trace, P, 2 * o_rounds)
    oracle = {e[:4]: e[4:] for e in _split_trace(o_trace, P, 2 * o_rounds)}
    assert len(impl) == len(oracle)
    scale = max(1.0, _direct_F(P, P.q_codes, P.k_codes))
    n_accepted = 0
    for sweep, side, row, col, m, dF, acc in impl:
        o_m, o_dF, o_acc = oracle[(sweep, side, row, col)]
        assert acc == o_acc, (sweep, side, row, col, dF, o_dF)
        if acc:
            n_accepted += 1
            assert m == o_m, (sweep, side, row, col)
            assert abs(dF - o_dF) <= 1e-9 * scale, (sweep, side, row, col, dF, o_dF)
        else:
            assert o_dF >= -1e-9 * scale
    assert n_accepted > 0
    assert torch.equal(q.W_int, o_codes["q"]) and torch.equal(k.W_int, o_codes["k"])
    assert rec.max_row_err <= 1e-10
    assert rec.sweep_F == pytest.approx(o_sweep_F, rel=1e-10, abs=1e-12)
    # the predicted change of each sweep is the exact change of F
    F = _direct_F(P, P.q_codes, P.k_codes)
    preds = [v for r in out["rounds"] for v in (r["q_pred_dF"], r["k_pred_dF"])]
    for pred, after in zip(preds, rec.sweep_F):
        assert F + pred == pytest.approx(after, rel=1e-9, abs=1e-12)
        F = after


def test_hand_checked_sign_restores_all_visible_logits():
    """h=1, X = X* = [1, -1], W_Q* = W_K* = 1, W_Q = 1, W_K = 0.8: Q move +0.25 has dF = -0.12."""
    X = torch.tensor([[[1.0], [-1.0]]], dtype=DT)
    one = torch.ones(1, 1, dtype=DT)
    q = QKSide(torch.full((1, 1), 4.0, dtype=DT), 0.25 * one, 0 * one, 1, 1)
    k = QKSide(torch.full((1, 1), 4.0, dtype=DT), 0.2 * one, 0 * one, 1, 1)
    ref = X.view(1, 2, 1, 1)
    trace = []
    alternating_qk_refine(q, k, QKCalibration(X, ref, ref), min_int=0, max_int=15, radius=2, rounds=2,
                          dtype=DT, trace=trace, objective="logit")
    side, row, col, m, dF, acc = trace[0]
    assert (side, m, acc) == ("q", 1, True)
    assert dF == pytest.approx(-0.12, abs=1e-12)
    assert float(q.W_int) == 5.0 and float(k.W_int) == 4.0  # W_Q = 1.25, W_K = 0.8 => logits restored
    yq, _ = project_side(q, X, None, None, DT)
    yk, _ = project_side(k, X, None, None, DT)
    assert qk_logit_loss(yq, yk, ref.permute(2, 0, 1, 3), ref.permute(2, 0, 1, 3), dtype=DT)[0] == pytest.approx(0, abs=1e-24)


def test_production_precision_tracks_the_fp64_objective():
    P = _make_problem(seed=5, S=3, T=10, d=12, h=8, Hq=4, Hk=2, bits=4, group=4)
    q64, k64, c64 = _sides(P)
    out64 = alternating_qk_refine(q64, k64, c64, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=3, dtype=DT,
                                  objective="logit")
    q32, k32, c32 = _sides(P, torch.float32)
    rec = _Recorder(P, q32, k32)
    out32 = alternating_qk_refine(q32, k32, c32, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=3,
                                  dtype=torch.float32, callback=rec, objective="logit")
    F0 = _direct_F(P, P.q_codes, P.k_codes)
    Fs = [F0] + rec.sweep_F
    preds = [v for r in out32["rounds"] for v in (r["q_pred_dF"], r["k_pred_dF"])]
    for before, after, pred in zip(Fs, Fs[1:], preds):
        assert after <= before * (1 + 1e-6)
        assert abs((after - before) - pred) <= 1e-4 * F0
    F64 = _direct_F(P, q64.W_int, k64.W_int)
    assert abs(Fs[-1] - F64) <= 1e-3 * F0
    assert out64["rounds"][0]["q_moves"] > 0


_ACCEL = [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())) if ok]


@pytest.mark.skipif(not _ACCEL, reason="needs a CUDA or MPS device")
@pytest.mark.parametrize("case", ["qwen2_gqa_rope_bias", "qwen3_qk_norm"])
def test_accelerator_matches_cpu_in_production_precision(case):
    P = _make_problem(seed=3, S=2, T=12, d=10, h=8, bits=4, group=5, **{"norm": case == "qwen3_qk_norm"})
    finals = {}
    for dev in ("cpu", _ACCEL[0]):
        q, k, calib = _sides(P, torch.float32)
        mv = lambda t: None if t is None else t.to(torch.float32).to(dev)  # noqa: E731
        for side in (q, k):
            side.W_int, side.scale, side.zero = mv(side.W_int), mv(side.scale), mv(side.zero)
            side.bias, side.norm_weight = mv(side.bias), mv(side.norm_weight)
        calib = QKCalibration(mv(calib.X), mv(calib.q_ref), mv(calib.k_ref), mv(calib.cos), mv(calib.sin))
        alternating_qk_refine(q, k, calib, min_int=P.min_int, max_int=P.max_int, radius=2, rounds=2,
                              dtype=torch.float32, objective="logit")
        finals[dev] = _direct_F(P, q.W_int.cpu().double(), k.W_int.cpu().double())
    F0 = _direct_F(P, P.q_codes, P.k_codes)
    assert finals[_ACCEL[0]] < F0
    assert abs(finals[_ACCEL[0]] - finals["cpu"]) <= 1e-3 * F0


def test_mode_names_are_validated():
    assert normalize_qk_mode("alternating") == "alternating"
    with pytest.raises(ValueError):
        normalize_qk_mode("joint")
