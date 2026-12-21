"""Verify chunked and exact symmetric-union clip-scale searches stay bit-exact with nested oracle.

Checks:
  1) chunk=1 / 4 / 16 / full-grid are ``torch.equal`` on scale/zero
  2) ``symmetric_union_exact`` and ``cartesian`` match the nested ``(i, j)`` oracle
     on ties, zeros, all-positive/all-negative one-sided groups, outliers,
     W2/W3/W4, BF16/FP32/FP16, per-channel and group-wise, and maxshrink=0.5/0.8
  3) asymmetric and non-finite inputs fall back cleanly to the Cartesian oracle
  4) reachable-only scoring skips unreachable candidates
  5) optional: CUDA bf16/fp32 parity when available
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from auto_quant.kernels.quant_primitives import (
    WeightQuantizer,
    _symmetric_union_candidates_and_first_keys,
    asym_quant_dequant,
    compute_rtn_quant_stats,
    sym_quant_dequant,
)
from _hardware import requires_cuda

_ORIG_QP = Path("/home/mayongge/AutoQuant-main-orig/auto_quant/kernels/quant_primitives.py")


def _fit(
    w: torch.Tensor,
    *,
    chunk: int,
    sym: bool = True,
    groupsize: int = -1,
    bits: int = 4,
    grid: int = 50,
    maxshrink: float = 0.5,
    norm: float = 2.4,
    clip_search_impl: str = "auto",
) -> WeightQuantizer:
    q = WeightQuantizer()
    q.configure(
        bits,
        perchannel=True,
        sym=sym,
        clip_scale_search=True,
        norm=norm,
        weight_groupsize=groupsize,
        clip_scale_search_chunk=chunk,
        grid=grid,
        maxshrink=maxshrink,
        clip_search_impl=clip_search_impl,
    )
    q.find_params(w)
    return q


def _nested_search_perchannel(q: WeightQuantizer, x: torch.Tensor, xmin, xmax) -> None:
    """Original nested ``(i, j)`` body (QuaRot / pre-chunk AutoQuant)."""
    best = torch.full([x.shape[0]], float("inf"), device=x.device)
    for i in range(int(q.maxshrink * q.grid)):
        for j in range(int(q.maxshrink * q.grid)):
            xmin1 = (1 - i / q.grid) * xmin
            xmax1 = (1 - j / q.grid) * xmax
            if q.sym:
                scale1 = torch.maximum(torch.abs(xmin1), xmax1).clamp(min=1e-5) / q.maxq
                zero1 = torch.zeros_like(scale1)
                qq = sym_quant_dequant(x, scale1.unsqueeze(1), q.maxq)
            else:
                scale1 = (xmax1 - xmin1) / q.maxq
                zero1 = torch.round(-xmin1 / scale1)
                qq = asym_quant_dequant(
                    x, scale1.unsqueeze(1), zero1.unsqueeze(1), q.maxq
                )
            qq = qq - x
            qq.abs_()
            qq.pow_(q.norm)
            err = torch.sum(qq, 1)
            improved = err < best
            if torch.any(improved):
                best[improved] = err[improved]
                q.scale[improved] = scale1[improved]
                q.zero[improved] = zero1[improved]


def _nested_search_groupwise(q: WeightQuantizer, x: torch.Tensor, xmin, xmax) -> None:
    best = torch.full(
        [x.shape[0], x.shape[1]], float("inf"), device=x.device
    ).type_as(x)
    for i in range(int(q.maxshrink * q.grid)):
        for j in range(int(q.maxshrink * q.grid)):
            xmin1 = (1 - i / q.grid) * xmin
            xmax1 = (1 - j / q.grid) * xmax
            if q.sym:
                scale1 = torch.maximum(torch.abs(xmin1), xmax1).clamp(min=1e-5) / q.maxq
                zero1 = torch.zeros_like(scale1)
            else:
                scale1 = (xmax1 - xmin1) / q.maxq
                zero1 = torch.round(-xmin1 / scale1)
            scale_full = scale1.repeat(1, 1, q.weight_groupsize)
            zero_full = zero1.repeat(1, 1, q.weight_groupsize)
            if q.sym:
                qq = sym_quant_dequant(x, scale_full, q.maxq)
            else:
                qq = asym_quant_dequant(x, scale_full, zero_full, q.maxq)
            qq = qq - x
            qq.abs_()
            qq.pow_(q.norm)
            err = torch.sum(qq, -1)
            improved = err < best
            if torch.any(improved):
                best[improved] = err[improved]
                q.scale[improved] = scale_full[improved]
                q.zero[improved] = zero_full[improved]


def _ref_from_nested(
    w: torch.Tensor,
    *,
    sym: bool = True,
    groupsize: int = -1,
    bits: int = 4,
    grid: int = 50,
    maxshrink: float = 0.5,
    norm: float = 2.4,
) -> WeightQuantizer:
    """Run ``find_params`` with the exact nested ``(i, j)`` search."""
    q = WeightQuantizer()
    q.configure(
        bits,
        perchannel=True,
        sym=sym,
        clip_scale_search=False,
        norm=norm,
        weight_groupsize=groupsize,
        grid=grid,
        maxshrink=maxshrink,
    )
    q.maxq = q.maxq.to(w.device)
    if groupsize > 0:
        init_shape = w.shape
        x = w.reshape(w.shape[-2], w.shape[-1] // groupsize, groupsize)
        xmax = torch.amax(x, dim=-1, keepdim=True)
        xmin = torch.amin(x, dim=-1, keepdim=True)
        if sym:
            q.scale = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5) / q.maxq
            q.zero = torch.zeros_like(q.scale)
        else:
            empty = (xmin == 0) & (xmax == 0)
            xmin[empty] = -1
            xmax[empty] = +1
            q.scale = (xmax - xmin).clamp(min=1e-5) / q.maxq
            q.zero = torch.round(-xmin / q.scale)
        q.scale = q.scale.repeat(1, 1, groupsize)
        q.zero = q.zero.repeat(1, 1, groupsize)
        _nested_search_groupwise(q, x, xmin, xmax)
        q.scale = q.scale.reshape(init_shape)
        q.zero = q.zero.reshape(init_shape)
        return q

    x = w.flatten(1)
    zero_ref = torch.zeros(x.shape[0], device=w.device)
    xmin = torch.minimum(x.min(1)[0], zero_ref)
    xmax = torch.maximum(x.max(1)[0], zero_ref)
    if sym:
        q.scale = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5) / q.maxq
        q.zero = torch.zeros_like(q.scale)
    else:
        empty = (xmin == 0) & (xmax == 0)
        xmin[empty] = -1
        xmax[empty] = +1
        q.scale = (xmax - xmin).clamp(min=1e-5) / q.maxq
        q.zero = torch.round(-xmin / q.scale)
    _nested_search_perchannel(q, x, xmin, xmax)
    shape = [-1] + [1] * (len(w.shape) - 1)
    q.scale = q.scale.reshape(shape)
    q.zero = q.zero.reshape(shape)
    return q


def _load_orig_quantizer_cls():
    if not _ORIG_QP.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_orig_quant_primitives", _ORIG_QP)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.WeightQuantizer


def _assert_equal(a: torch.Tensor, b: torch.Tensor, msg: str) -> None:
    assert a.dtype == b.dtype, f"{msg}: dtype {a.dtype} vs {b.dtype}"
    assert a.shape == b.shape, f"{msg}: shape {a.shape} vs {b.shape}"
    assert torch.equal(a, b), (
        f"{msg}: max_diff={(a.float() - b.float()).abs().max().item()}, "
        f"mismatches={(a != b).sum().item()}/{a.numel()}"
    )


def _edge_matrix(rows: int = 16, cols: int = 128, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    g = torch.Generator().manual_seed(123)
    w = torch.randn(rows, cols, generator=g)
    w[0] = 0.0  # all-zero
    w[1] = w[1].abs() + 0.05  # all-positive one-sided
    w[2] = -(w[2].abs() + 0.05)  # all-negative one-sided
    w[3] = torch.cat([torch.ones(cols // 2), -torch.ones(cols // 2)])  # symmetric ties
    w[4] = torch.linspace(-1.0, 1.0, cols)  # exact min/max ties
    w[5, 0] = 64.0  # extreme positive outlier
    w[6, 0] = -64.0  # extreme negative outlier
    w[7] = 1e-8  # clamp floor 1e-5
    w[8] = -1e-8  # negative clamp floor
    w[9, : cols // 2] = 0.0  # half zero + half positive
    w[9, cols // 2 :] = 0.25
    return w.to(dtype)


@torch.no_grad()
def test_chunk_sizes_bitexact_bf16():
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    for impl in ("cartesian", "symmetric_union_exact"):
        ref = _fit(w, chunk=1, clip_search_impl=impl)
        for ch in (4, 16, 64, 1000):
            got = _fit(w, chunk=ch, clip_search_impl=impl)
            _assert_equal(got.scale, ref.scale, f"scale impl={impl} chunk={ch} vs 1")
            _assert_equal(got.zero, ref.zero, f"zero impl={impl} chunk={ch} vs 1")


@torch.no_grad()
def test_matches_nested_reference_sym_bf16():
    torch.manual_seed(1)
    w = torch.randn(24, 48, dtype=torch.bfloat16)
    q = _fit(w, chunk=16, sym=True)
    q_ref = _ref_from_nested(w, sym=True)
    _assert_equal(q.scale, q_ref.scale, "scale vs nested ref (sym bf16)")
    _assert_equal(q.zero, q_ref.zero, "zero vs nested ref (sym bf16)")
    fq, c, _ = q.fake_quantize(w)
    fq_ref, c_ref, _ = q_ref.fake_quantize(w)
    assert fq is not None and fq_ref is not None
    _assert_equal(c, c_ref, "codes vs nested ref (sym bf16)")
    _assert_equal(fq, fq_ref, "fake_quant vs nested ref (sym bf16)")


@torch.no_grad()
def test_matches_nested_reference_asym_fp16():
    torch.manual_seed(2)
    w = torch.randn(16, 32, dtype=torch.float16)
    q = _fit(w, chunk=8, sym=False)
    assert q.last_clip_search_impl == "cartesian"
    q_ref = _ref_from_nested(w, sym=False)
    _assert_equal(q.scale, q_ref.scale, "scale vs nested ref (asym fp16)")
    _assert_equal(q.zero, q_ref.zero, "zero vs nested ref (asym fp16)")


@torch.no_grad()
def test_groupwise_matches_nested_reference():
    torch.manual_seed(3)
    gs = 8
    w = torch.randn(16, 64, dtype=torch.bfloat16)
    q = _fit(w, chunk=16, groupsize=gs)
    q_ref = _ref_from_nested(w, groupsize=gs)
    assert q.last_clip_search_impl == "symmetric_union_exact"
    assert tuple(q.scale.shape) == (w.shape[0], w.shape[1] // gs)
    scale, zero = q.expanded_params(w.shape[-1])
    _assert_equal(scale, q_ref.scale, "scale vs nested ref (groupwise)")
    _assert_equal(zero, q_ref.zero, "zero vs nested ref (groupwise)")
    fq, c, _ = q.fake_quantize(w)
    fq_ref, c_ref, _ = q_ref.fake_quantize(w)
    _assert_equal(c, c_ref, "codes vs nested ref (groupwise)")
    _assert_equal(fq, fq_ref, "fake_quant vs nested ref (groupwise)")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("groupsize", [-1, 32])
@pytest.mark.parametrize("maxshrink", [0.5, 0.8])
@torch.no_grad()
def test_symmetric_union_edge_cases_bitexact(dtype, bits, groupsize, maxshrink):
    w = _edge_matrix(16, 64, dtype=dtype)
    q_ref = _ref_from_nested(w, sym=True, groupsize=groupsize, bits=bits, maxshrink=maxshrink)
    for chunk in (1, 4, 16):
        q_u = _fit(
            w,
            chunk=chunk,
            sym=True,
            groupsize=groupsize,
            bits=bits,
            maxshrink=maxshrink,
            clip_search_impl="symmetric_union_exact",
        )
        assert q_u.last_clip_search_impl == "symmetric_union_exact"
        sc_u, zp_u = q_u.expanded_params(w.shape[-1])
        tag = f"dtype={dtype} W{bits} gs={groupsize} ms={maxshrink} ch={chunk}"
        _assert_equal(sc_u, q_ref.scale, f"scale ({tag})")
        _assert_equal(zp_u, q_ref.zero, f"zero ({tag})")
        fq_u, c_u, _ = q_u.fake_quantize(w)
        fq_r, c_r, _ = q_ref.fake_quantize(w)
        _assert_equal(c_u, c_r, f"codes ({tag})")
        _assert_equal(fq_u, fq_r, f"decoded ({tag})")
        if bits == 2:
            assert int(c_u.min().item()) >= -2 and int(c_u.max().item()) <= 1


@torch.no_grad()
def test_symmetric_union_fallbacks_and_reachability():
    # Asymmetric always falls back to cartesian oracle.
    w = _edge_matrix(12, 64, dtype=torch.bfloat16)
    q_asym = _fit(w, chunk=4, sym=False, groupsize=32, bits=3, clip_search_impl="auto")
    assert q_asym.last_clip_search_impl == "cartesian"
    q_asym_ref = _ref_from_nested(w, sym=False, groupsize=32, bits=3)
    sc, zp = q_asym.expanded_params(w.shape[-1])
    _assert_equal(sc, q_asym_ref.scale, "asym fallback scale")
    _assert_equal(zp, q_asym_ref.zero, "asym fallback zero")

    # Non-finite input falls back cleanly to cartesian without crashing.
    w_nan = w.float().clone()
    w_nan[0, 0] = float("nan")
    q_nan = _fit(w_nan, chunk=4, sym=True, groupsize=32, bits=2, clip_search_impl="symmetric_union_exact")
    assert q_nan.last_clip_search_impl == "cartesian"

    # Reachability check: one-sided all-negative lanes have 0 reachable positive candidates.
    xmin = torch.tensor([-2.0, 0.5, -1.0], dtype=torch.float32)
    xmax = torch.tensor([-0.5, 2.0, 1.0], dtype=torch.float32)
    cands, keys = _symmetric_union_candidates_and_first_keys(xmin, xmax, grid=50, candidate_count=25)
    sentinel = 25 * 25
    assert cands.shape == (50, 3)
    # Lane 0 (all negative): all 25 negative candidates reachable at j=0, 0 positive reachable.
    assert int((keys[:25, 0] < sentinel).sum().item()) == 25
    assert int((keys[25:, 0] < sentinel).sum().item()) == 0
    # Lane 1 (all positive with xmin=0.5, xmax=2.0): smallest pos = 0.52*2 = 1.04 > max neg = 0.5
    assert int((keys[:25, 1] < sentinel).sum().item()) == 0
    assert int((keys[25:, 1] < sentinel).sum().item()) == 25

    # RTN diagnostics helper checks floor-hit counts and code histograms.
    q2 = _fit(w, chunk=16, sym=True, groupsize=32, bits=2, maxshrink=0.5)
    fq, codes, _ = q2.fake_quantize(w)
    st = compute_rtn_quant_stats(w, fq, codes, q2)
    assert st["total_weights"] == w.numel()
    assert st["total_groups"] == q2.scale.numel()
    assert sum(st["code_histogram"].values()) == w.numel()
    assert set(st["code_histogram"].keys()) == {"-2", "-1", "0", "1"}
    assert st["clip_search_backend"] == "symmetric_union_exact"


@pytest.mark.skipif(not _ORIG_QP.is_file(), reason=f"historical checkout {_ORIG_QP} not present")
@torch.no_grad()
def test_matches_autoquant_main_orig_if_present():
    """Bit-exact against the historical nested implementation in AutoQuant-main-orig."""
    OrigWQ = _load_orig_quantizer_cls()
    if OrigWQ is None:
        return

    torch.manual_seed(7)
    cases = [
        (torch.randn(20, 40, dtype=torch.bfloat16), True, -1),
        (torch.randn(12, 32, dtype=torch.float16), False, -1),
        (torch.randn(8, 64, dtype=torch.bfloat16), True, 16),
    ]
    for w, sym, gs in cases:
        q_new = _fit(w, chunk=16, sym=sym, groupsize=gs)
        q_old = OrigWQ()
        try:
            q_old.configure(
                4,
                perchannel=True,
                sym=sym,
                clip_scale_search=True,
                weight_groupsize=gs,
                grid=50,
                maxshrink=0.5,
            )
        except TypeError:
            q_old.configure(
                4,
                perchannel=True,
                sym=sym,
                w_clip=True,
                weight_groupsize=gs,
                grid=50,
                maxshrink=0.5,
            )
        q_old.find_params(w)
        tag = f"sym={sym} gs={gs} dtype={w.dtype}"
        scale, zero = q_new.expanded_params(w.shape[-1])
        _assert_equal(scale, q_old.scale, f"scale vs AutoQuant-main-orig ({tag})")
        _assert_equal(zero, q_old.zero, f"zero vs AutoQuant-main-orig ({tag})")


@requires_cuda
@torch.no_grad()
def test_cuda_bf16_chunk_vs_nested():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(0)
    for dt in (torch.bfloat16, torch.float32):
        w = _edge_matrix(32, 128, dtype=dt).cuda()
        for gs in (-1, 32):
            for bits in (2, 3, 4):
                q = _fit(w, chunk=16, groupsize=gs, bits=bits, clip_search_impl="symmetric_union_exact")
                q_ref = _ref_from_nested(w, sym=True, groupsize=gs, bits=bits)
                assert q.last_clip_search_impl == "symmetric_union_exact"
                sc, zp = q.expanded_params(w.shape[-1])
                _assert_equal(sc, q_ref.scale, f"cuda scale {dt} W{bits} gs={gs}")
                _assert_equal(zp, q_ref.zero, f"cuda zero {dt} W{bits} gs={gs}")
                fq, c, _ = q.fake_quantize(w)
                fq_r, c_r, _ = q_ref.fake_quantize(w)
                _assert_equal(c, c_r, f"cuda codes {dt} W{bits} gs={gs}")
                _assert_equal(fq, fq_r, f"cuda decoded {dt} W{bits} gs={gs}")


if __name__ == "__main__":
    test_chunk_sizes_bitexact_bf16()
    test_matches_nested_reference_sym_bf16()
    test_matches_nested_reference_asym_fp16()
    test_groupwise_matches_nested_reference()
    for dt in (torch.float32, torch.bfloat16):
        for b in (2, 3, 4):
            for gs in (-1, 32):
                for ms in (0.5, 0.8):
                    test_symmetric_union_edge_cases_bitexact(dt, b, gs, ms)
    test_symmetric_union_fallbacks_and_reachability()
    test_matches_autoquant_main_orig_if_present()
    test_cuda_bf16_chunk_vs_nested()
    print("ALL CLIP SCALE SEARCH TESTS PASSED")
