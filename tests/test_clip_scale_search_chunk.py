"""Verify chunked clip-scale search stays bit-exact with the original nested path.

Checks:
  1) chunk=1 / 16 / full-grid are ``torch.equal`` on scale/zero
  2) current ``find_params`` matches an inlined nested ``(i, j)`` reference
  3) optional: match ``/home/mayongge/AutoQuant-main-orig`` WeightQuantizer
  4) CUDA bf16 when available

Run::

    cd /home/mayongge/AutoQuant-MoE
    PYTHONPATH=$PWD python tests/test_clip_scale_search_chunk.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from auto_quant.kernels.quant_primitives import (
    WeightQuantizer,
    asym_quant_dequant,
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
) -> WeightQuantizer:
    q = WeightQuantizer()
    q.configure(
        bits,
        perchannel=True,
        sym=sym,
        clip_scale_search=True,
        weight_groupsize=groupsize,
        clip_scale_search_chunk=chunk,
        grid=grid,
        maxshrink=maxshrink,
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
                scale1 = scale1.repeat(1, 1, q.weight_groupsize)
                zero1 = zero1.repeat(1, 1, q.weight_groupsize)
                qq = sym_quant_dequant(x, scale1, q.maxq)
            else:
                scale1 = (xmax1 - xmin1) / q.maxq
                zero1 = torch.round(-xmin1 / scale1)
                scale1 = scale1.repeat(1, 1, q.weight_groupsize)
                zero1 = zero1.repeat(1, 1, q.weight_groupsize)
                qq = asym_quant_dequant(x, scale1, zero1, q.maxq)
            qq = qq - x
            qq.abs_()
            qq.pow_(q.norm)
            err = torch.sum(qq, -1)
            improved = err < best
            if torch.any(improved):
                best[improved] = err[improved]
                q.scale[improved] = scale1[improved]
                q.zero[improved] = zero1[improved]


def _assert_equal(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    if torch.equal(a, b):
        return
    diff = (a.float() - b.float()).abs()
    raise AssertionError(
        f"{what} not bit-exact: max_abs_diff={float(diff.max())} "
        f"numel_diff={(diff != 0).sum().item()}/{diff.numel()} "
        f"dtype={a.dtype}/{b.dtype} shape={tuple(a.shape)}"
    )


def _ref_from_nested(
    w: torch.Tensor, *, sym: bool = True, groupsize: int = -1
) -> WeightQuantizer:
    """Initial abs-max scale/zero, then pure nested clip search + reshape."""
    q = WeightQuantizer()
    q.configure(
        4,
        perchannel=True,
        sym=sym,
        clip_scale_search=True,
        weight_groupsize=groupsize,
        clip_scale_search_chunk=1,
        grid=50,
        maxshrink=0.5,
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
            xmin = xmin.clone()
            xmax = xmax.clone()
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
    zero_ref = torch.zeros(x.shape[0], device=x.device)
    xmin = torch.minimum(x.min(1)[0], zero_ref)
    xmax = torch.maximum(x.max(1)[0], zero_ref)
    if sym:
        q.scale = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5) / q.maxq
        q.zero = torch.zeros_like(q.scale)
    else:
        empty = (xmin == 0) & (xmax == 0)
        xmin = xmin.clone()
        xmax = xmax.clone()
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
    name = "autoquant_orig_quant_primitives"
    spec = importlib.util.spec_from_file_location(name, _ORIG_QP)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.WeightQuantizer


@torch.no_grad()
def test_chunk_sizes_bitexact_bf16():
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    q1 = _fit(w, chunk=1)
    q16 = _fit(w, chunk=16)
    q_all = _fit(w, chunk=10_000)
    _assert_equal(q1.scale, q16.scale, "scale chunk1 vs chunk16")
    _assert_equal(q1.zero, q16.zero, "zero chunk1 vs chunk16")
    _assert_equal(q1.scale, q_all.scale, "scale chunk1 vs chunk_all")
    _assert_equal(q1.zero, q_all.zero, "zero chunk1 vs chunk_all")


@torch.no_grad()
def test_matches_nested_reference_sym_bf16():
    torch.manual_seed(1)
    w = torch.randn(24, 48, dtype=torch.bfloat16)
    q = _fit(w, chunk=16)
    q_ref = _ref_from_nested(w, sym=True)
    _assert_equal(q.scale, q_ref.scale, "scale vs nested ref (sym bf16)")
    _assert_equal(q.zero, q_ref.zero, "zero vs nested ref (sym bf16)")
    # Fake-quant weights must match as well.
    fq, _, _ = q.fake_quantize(w)
    fq_ref, _, _ = q_ref.fake_quantize(w)
    assert fq is not None and fq_ref is not None
    _assert_equal(fq, fq_ref, "fake_quant vs nested ref (sym bf16)")


@torch.no_grad()
def test_matches_nested_reference_asym_fp16():
    torch.manual_seed(2)
    w = torch.randn(16, 32, dtype=torch.float16)
    q = _fit(w, chunk=8, sym=False)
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
    # Group-wise quantizers store one (scale, zero) per group; the per-column
    # expansion is bit-exact with the historical per-element reference.
    assert tuple(q.scale.shape) == (w.shape[0], w.shape[1] // gs)
    scale, zero = q.expanded_params(w.shape[-1])
    _assert_equal(scale, q_ref.scale, "scale vs nested ref (groupwise)")
    _assert_equal(zero, q_ref.zero, "zero vs nested ref (groupwise)")
    fq, _, _ = q.fake_quantize(w)
    fq_ref, _, _ = q_ref.fake_quantize(w)
    _assert_equal(fq, fq_ref, "fake_quant vs nested ref (groupwise)")


@pytest.mark.skipif(not _ORIG_QP.is_file(), reason=f"historical checkout {_ORIG_QP} not present")
@torch.no_grad()
def test_matches_autoquant_main_orig_if_present():
    """Bit-exact against the historical nested implementation in AutoQuant-main-orig."""
    OrigWQ = _load_orig_quantizer_cls()
    if OrigWQ is None:
        print("skip orig baseline: AutoQuant-main-orig not found")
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
        # Orig configure API: clip_scale_search or w_clip depending on checkout.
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
        print("skip cuda")
        return
    torch.manual_seed(0)
    w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    q = _fit(w, chunk=16)
    q_ref = _ref_from_nested(w, sym=True)
    _assert_equal(q.scale, q_ref.scale, "cuda scale vs nested")
    _assert_equal(q.zero, q_ref.zero, "cuda zero vs nested")


if __name__ == "__main__":
    test_chunk_sizes_bitexact_bf16()
    print("ok: chunk sizes")
    test_matches_nested_reference_sym_bf16()
    print("ok: nested ref sym bf16")
    test_matches_nested_reference_asym_fp16()
    print("ok: nested ref asym fp16")
    test_groupwise_matches_nested_reference()
    print("ok: nested ref groupwise")
    test_matches_autoquant_main_orig_if_present()
    print("ok: AutoQuant-main-orig (or skipped)")
    test_cuda_bf16_chunk_vs_nested()
    print("ok: cuda (or skipped)")
    print("ALL VERIFY PASSED")
