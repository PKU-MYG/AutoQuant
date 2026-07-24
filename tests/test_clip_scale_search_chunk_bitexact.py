"""Bit-exact: ``clip_scale_search_chunk`` must not change clip-search numerics.

Any mismatch (including a single float bit) fails. Chunk is config/CLI-only and
must be ignored by the legacy nested ``(i, j)`` search path.
"""

from __future__ import annotations

import copy

import torch

from auto_quant.kernels.quant_primitives import WeightQuantizer


def _fit(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    sym: bool = True,
    perchannel: bool = True,
    weight_groupsize: int = -1,
    clip_scale_search_chunk: int | None = None,
    grid: int = 50,
    maxshrink: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = WeightQuantizer()
    kwargs = dict(
        bits=bits,
        perchannel=perchannel,
        sym=sym,
        clip_scale_search=True,
        grid=grid,
        maxshrink=maxshrink,
        weight_groupsize=weight_groupsize,
    )
    if clip_scale_search_chunk is not None:
        kwargs["clip_scale_search_chunk"] = clip_scale_search_chunk
    q.configure(**kwargs)
    q.find_params(weight)
    fake, _, _ = q.fake_quantize(weight)
    return q.scale.detach().clone(), q.zero.detach().clone(), fake.detach().clone()


def _assert_bit_exact(
    a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    label: str,
) -> None:
    scale_a, zero_a, fake_a = a
    scale_b, zero_b, fake_b = b
    assert scale_a.dtype == scale_b.dtype and zero_a.dtype == zero_b.dtype
    assert fake_a.dtype == fake_b.dtype
    assert torch.equal(scale_a, scale_b), f"{label}: scale mismatch"
    assert torch.equal(zero_a, zero_b), f"{label}: zero mismatch"
    assert torch.equal(fake_a, fake_b), f"{label}: fake_quantize mismatch"


def _make_weight(rows: int, cols: int, seed: int, dtype=torch.float32, device="cpu"):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    w = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    # Mix scales / outliers so clip search actually moves xmin/xmax.
    w[:, : cols // 4] *= 3.0
    w[0, 0] = 12.0
    w[-1, -1] = -9.5
    return w.to(device=device, dtype=dtype)


def test_chunk_ignored_perchannel_sym_cpu():
    w = _make_weight(64, 128, seed=0)
    ref = _fit(w, sym=True, clip_scale_search_chunk=None)
    for chunk in (1, 2, 8, 16, 32, 64, 128, 999):
        got = _fit(w, sym=True, clip_scale_search_chunk=chunk)
        _assert_bit_exact(ref, got, label=f"perchannel sym chunk={chunk}")


def test_chunk_ignored_perchannel_asym_cpu():
    w = _make_weight(48, 96, seed=1)
    ref = _fit(w, sym=False, clip_scale_search_chunk=1)
    for chunk in (1, 16, 64, 512):
        got = _fit(w, sym=False, clip_scale_search_chunk=chunk)
        _assert_bit_exact(ref, got, label=f"perchannel asym chunk={chunk}")


def test_chunk_ignored_groupwise_sym_cpu():
    rows, cols, gs = 32, 128, 32
    w = _make_weight(rows, cols, seed=2)
    ref = _fit(w, sym=True, weight_groupsize=gs, clip_scale_search_chunk=None)
    for chunk in (1, 16, 128):
        got = _fit(w, sym=True, weight_groupsize=gs, clip_scale_search_chunk=chunk)
        _assert_bit_exact(ref, got, label=f"groupwise sym chunk={chunk}")


def test_chunk_ignored_groupwise_asym_cpu():
    rows, cols, gs = 24, 96, 16
    w = _make_weight(rows, cols, seed=3)
    ref = _fit(w, sym=False, weight_groupsize=gs, clip_scale_search_chunk=8)
    for chunk in (1, 8, 64):
        got = _fit(w, sym=False, weight_groupsize=gs, clip_scale_search_chunk=chunk)
        _assert_bit_exact(ref, got, label=f"groupwise asym chunk={chunk}")


def test_chunk_ignored_bf16_weight_cpu():
    w = _make_weight(40, 80, seed=4, dtype=torch.bfloat16)
    ref = _fit(w, sym=True, clip_scale_search_chunk=16)
    for chunk in (1, 16, 256):
        got = _fit(w, sym=True, clip_scale_search_chunk=chunk)
        _assert_bit_exact(ref, got, label=f"bf16 weight chunk={chunk}")


def test_chunk_ignored_cuda_if_available():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda:0")
    w = _make_weight(56, 112, seed=5, device=device)
    ref = _fit(w, sym=True, clip_scale_search_chunk=None)
    for chunk in (1, 16, 128):
        got = _fit(w, sym=True, clip_scale_search_chunk=chunk)
        _assert_bit_exact(ref, got, label=f"cuda sym chunk={chunk}")
    w_a = _make_weight(56, 112, seed=6, device=device)
    ref_a = _fit(w_a, sym=False, clip_scale_search_chunk=1)
    got_a = _fit(w_a, sym=False, clip_scale_search_chunk=64)
    _assert_bit_exact(ref_a, got_a, label="cuda asym chunk=1 vs 64")


def test_configure_stores_chunk_but_search_is_invariant():
    """Chunk is retained for CLI compat, but must not enter the search math."""
    w = _make_weight(16, 64, seed=7)
    q = WeightQuantizer()
    q.configure(4, perchannel=True, sym=True, clip_scale_search=True, clip_scale_search_chunk=7)
    assert q.clip_scale_search_chunk == 7
    q.find_params(w)
    scale_a = q.scale.clone()
    # Mutate stored chunk after configure; re-fit must still match (unused).
    q2 = WeightQuantizer()
    q2.configure(4, perchannel=True, sym=True, clip_scale_search=True, clip_scale_search_chunk=7)
    q2.clip_scale_search_chunk = 777
    q2.find_params(w)
    assert torch.equal(scale_a, q2.scale)


def test_reference_deepcopy_unchanged_by_chunk_kwarg():
    w = _make_weight(20, 40, seed=8)
    a = _fit(w, clip_scale_search_chunk=None)
    b = _fit(copy.deepcopy(w), clip_scale_search_chunk=16)
    _assert_bit_exact(a, b, label="deepcopy weight omit vs chunk=16")


if __name__ == "__main__":
    test_chunk_ignored_perchannel_sym_cpu()
    test_chunk_ignored_perchannel_asym_cpu()
    test_chunk_ignored_groupwise_sym_cpu()
    test_chunk_ignored_groupwise_asym_cpu()
    test_chunk_ignored_bf16_weight_cpu()
    test_chunk_ignored_cuda_if_available()
    test_configure_stores_chunk_but_search_is_invariant()
    test_reference_deepcopy_unchanged_by_chunk_kwarg()
    print("clip_scale_search_chunk bit-exact tests: OK")
