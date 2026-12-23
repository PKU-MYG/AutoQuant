"""ReQuant's parallel-greedy row descent as one GPU kernel.

:func:`~auto_quant.kernels.requant._parallel_greedy_rows` advances all rows of a solve together: every step is a
dozen tensor passes over the whole working set plus two host synchronisations. Rows never interact, so on CUDA
each row can run its own descent to the end inside one Triton program. A step is then a single pass over the
row that applies the previous move to the gradient and scores the next one, and the host waits only once.

The arithmetic is the one of the tensor solver, operation by operation: the same dtype, every product and sum
rounded on its own (the kernel is compiled without fused multiply-add), candidates in the same order and ties to
the first of equal gains. Moves, codes and weights are therefore the same bits. This is checked
at run time: the first solve of each kind also runs a sample of its rows through the tensor solver, and any
difference (or a compile error) switches that kind back to the tensor solver with a warning.
"""

from __future__ import annotations

import logging
import os
import warnings
from typing import Callable, Dict, Optional, Tuple

import torch

try:  # part of PyTorch's Linux CUDA wheels
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only installations, macOS
    triton = tl = None

logger = logging.getLogger(__name__)

BACKENDS = ("auto", "torch", "triton")
_STORES = {None: 0, torch.bfloat16: 1, torch.float16: 2, torch.float32: 3}
_TILE = 1024
_WARPS = 8
_CHECK_ROWS = 64

#: Outcome of the run-time check per kind of solve: ``None`` passed, else why the tensor solver is used.
_CHECKED: Dict[tuple, Optional[str]] = {}


def backend() -> str:
    """``AQ_GREEDY_BACKEND``: ``auto`` (default), ``torch`` or ``triton`` (no fallback)."""
    value = os.environ.get("AQ_GREEDY_BACKEND", "auto").strip().lower() or "auto"
    if value not in BACKENDS:
        raise ValueError(f"AQ_GREEDY_BACKEND must be one of {BACKENDS}; got {value!r}")
    return value


def usable(
    device: torch.device, dtype: torch.dtype, store: Optional[torch.dtype], min_int: int, max_int: int, K: int,
) -> bool:
    """Whether the kernel can run this solve (codes travel as int16, candidates are unrolled)."""
    return (
        triton is not None and device.type == "cuda" and backend() != "torch"
        and dtype in (torch.float32, torch.float64) and store in _STORES
        and -(1 << 14) <= min_int <= max_int <= (1 << 14) and 1 <= K <= 16
    )


if triton is not None:

    @triton.jit
    def _as_stored(x, STORE: tl.constexpr):
        """``x`` as a weight of the stored dtype holds it; PyTorch reaches the narrow types through float32."""
        y = x.to(tl.float32)
        if STORE == 1:  # bfloat16: nearest, ties to even
            bits = y.to(tl.int32, bitcast=True)
            bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
            y = bits.to(tl.float32, bitcast=True)
        if STORE == 2:
            y = y.to(tl.float16).to(tl.float32)
        return y.to(x.dtype)

    @triton.jit
    def _descend(
        g_ptr, h_ptr, curv_ptr, which_ptr, q_ptr, z_ptr, s_ptr, zero_ptr, loss_ptr, ref_ptr, moves_ptr, change_ptr,
        const_ptr, d, budget, min_int, max_int,
        K: tl.constexpr, STORE: tl.constexpr, SHARED: tl.constexpr, REF: tl.constexpr,
        TILE: tl.constexpr, DOUBLE: tl.constexpr,
    ):
        """One program: the whole descent of one row."""
        r = tl.program_id(0).to(tl.int64)
        g_row = g_ptr + r * d
        q_row = q_ptr + r * d
        z_row = z_ptr + r * d
        s_row = s_ptr + r * d
        zero_row = zero_ptr + r * d
        h_mat = h_ptr
        curv = curv_ptr
        if not SHARED:
            which = tl.load(which_ptr + r)
            h_mat = h_ptr + which * d * d
            curv = curv_ptr + which * d
        eps = tl.load(const_ptr)
        inv_d = tl.load(const_ptr + 1)
        floor = tl.load(const_ptr + 2)
        inf = tl.load(const_ptr + 3)
        nearest = tl.load(const_ptr + 4)
        dq = tl.load(const_ptr + 5)  # 0: no move yet
        loss = tl.load(loss_ptr + r)
        ref = loss
        if REF > 0:
            ref = tl.load(ref_ptr + r)
        change = tl.load(change_ptr + r)
        n = tl.load(moves_ptr + r)  # 0
        col = n * 0
        go = n < budget
        while go:
            best = inf
            at = n * 0
            started = n > 0
            for start in range(0, d, TILE):
                j = start + tl.arange(0, TILE)
                inside = j < d
                moved = inside & started
                g = tl.load(g_row + j, mask=inside, other=0.0)
                h = tl.load(h_mat + col.to(tl.int64) * d + j, mask=moved, other=0.0)
                g = g - h * dq  # the previous move
                tl.store(g_row + j, g, mask=moved)
                z = tl.load(z_row + j, mask=inside, other=0).to(tl.int32)
                s = tl.load(s_row + j, mask=inside, other=1.0)
                c = tl.load(curv + j, mask=inside, other=1.0)
                if STORE == 0:
                    # Every step moves the weight by k * scale: the best k is the clamped rounded quotient.
                    lo = tl.maximum(min_int - z, -K)
                    hi = tl.minimum(max_int - z, K)
                    none = lo > hi
                    lo = tl.where(none, 0, lo).to(g.dtype)
                    hi = tl.where(none, 0, hi).to(g.dtype)
                    num = g * s
                    den = (s * s) * c
                    end = tl.where(num > 0, K + 1.0, tl.where(num < 0, -K - 1.0, 0.0)).to(g.dtype)
                    safe = tl.where(den > 0, den, 1.0)
                    if DOUBLE:
                        k = num / safe
                    else:
                        k = tl.div_rn(num, safe)  # plain division is approximate in float32
                    k = tl.where(den > 0, k, end)
                    k = tl.minimum(tl.maximum(k, -K - 1.0), K + 1.0)
                    k = (k + nearest) - nearest  # nearest integer, ties to even
                    k = tl.minimum(tl.maximum(k, lo), hi)
                    gain = (k * den - 2.0 * num) * k
                    pick = k.to(tl.int32) + K
                else:
                    # Every legal step is decoded as it would be written.
                    q = tl.load(q_row + j, mask=inside, other=0.0)
                    code = z.to(g.dtype) - tl.load(zero_row + j, mask=inside, other=0.0)
                    gain = tl.where(inside, inf, inf)
                    pick = z * 0
                    for i in tl.static_range(0, 2 * K):
                        k = i - K if i < K else i - K + 1
                        shift = _as_stored((code + k) * s, STORE) - q
                        value = (shift * c - 2.0 * g) * shift
                        value = tl.where((z + k >= min_int) & (z + k <= max_int), value, inf)
                        better = value < gain
                        gain = tl.where(better, value, gain)
                        pick = tl.where(better, k + K, pick)
                gain = tl.where(inside, gain, inf)
                low = tl.min(gain, axis=0)
                first = tl.min(tl.where(gain == low, j * (2 * K + 1) + pick, 2147483647), axis=0)
                lower = low < best
                at = tl.where(lower, first, at)
                best = tl.where(lower, low, best)
            limit = loss
            if REF > 0:
                limit = ref
            accept = best < -(eps * (limit * inv_d))
            if accept:
                col = at // (2 * K + 1)
                k1 = at % (2 * K + 1) - K
                z1 = tl.load(z_row + col).to(tl.int32) + k1
                s1 = tl.load(s_row + col)
                q1 = (z1.to(s1.dtype) - tl.load(zero_row + col)) * s1
                if STORE == 0:
                    dq = k1.to(s1.dtype) * s1
                else:
                    q1 = _as_stored(q1, STORE)
                    dq = q1 - tl.load(q_row + col)
                tl.debug_barrier()  # one thread overwrites below what every thread has just read
                tl.store(z_row + col, z1)
                tl.store(q_row + col, q1)
                loss = tl.maximum(loss + best, floor)
                if REF == 2:
                    ref = tl.maximum(ref + best, floor)
                change += best.to(tl.float64)
                n += 1
                tl.debug_barrier()  # and every thread reads the new values in the next pass
            go = accept & (n < budget)
        tl.store(moves_ptr + r, n)
        tl.store(change_ptr + r, change)


def _launch(Q, W_int, Scale, W_zero, G, loss, H, row_h, curv, min_int, max_int, *, K, eps, budget, store, ref, tracks):
    """Run the kernel: ``Q`` and ``W_int`` are updated; ``G``, ``loss`` and ``ref`` are workspaces."""
    R, d = G.shape
    dev, dtype = G.device, G.dtype
    # The kernel addresses every matrix row by row, whatever the strides of the caller's tensors.
    q = Q if Q.is_contiguous() else Q.contiguous()
    z = W_int.to(torch.int16).contiguous()
    moves = torch.zeros(R, dtype=torch.int32, device=dev)
    change = torch.zeros(R, dtype=torch.float64, device=dev)
    one = torch.ones((), dtype=dtype, device=dev)
    const = torch.stack([
        one * eps,
        one / d,  # the factor PyTorch's CUDA division by a number multiplies with
        torch.full_like(one, 1e-12), torch.full_like(one, float("inf")),
        one * (1.5 / torch.finfo(dtype).eps), one * 0,
    ])
    which = moves if row_h is None else row_h.to(torch.int64).contiguous()
    with torch.cuda.device(dev):
        _descend[(R,)](
            G.contiguous(), H.contiguous(), curv.contiguous(), which, q, z,
            Scale.to(dtype).contiguous(), W_zero.to(dtype).contiguous(),
            loss.contiguous(), loss if ref is None else ref.contiguous(), moves, change, const,
            d, budget, min_int, max_int,
            K=K, STORE=_STORES[store], SHARED=row_h is None, REF=0 if ref is None else 2 if tracks else 1,
            TILE=_TILE, DOUBLE=dtype == torch.float64, num_warps=_WARPS, enable_fp_fusion=False,
        )
    if q is not Q:
        Q.copy_(q)
    W_int.copy_(z)
    return moves.to(torch.int64), change


def descend(
    Q, W_int, Scale, W_zero, G, loss, H, row_h, curv, min_int: int, max_int: int, *, K: int, eps: float, budget: int,
    store: Optional[torch.dtype], ref: Optional[torch.Tensor], tracks: bool, reference: Callable,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``(moves per row, float64 loss change per row)``, or ``None`` when the tensor solver has to run.

    ``reference(rows)`` solves copies of the given rows with the tensor solver and returns
    ``(Q, W_int, moves)``; it is called for the first solve of a kind only. On ``None`` no argument has changed.
    """
    R, d = G.shape
    kind = (G.device.index, d, G.dtype, store, K, row_h is None, None if ref is None else tracks)
    if kind not in _CHECKED:
        rows = torch.linspace(0, R - 1, min(R, _CHECK_ROWS), device=G.device).round().long().unique()
        want = reference(rows)
        try:
            q, z = Q[rows], W_int[rows]
            moves, _ = _launch(
                q, z, Scale[rows], W_zero[rows], G[rows], loss[rows], H, None if row_h is None else row_h[rows], curv,
                min_int, max_int,
                K=K, eps=eps, budget=budget, store=store, ref=None if ref is None else ref[rows], tracks=tracks,
            )
            pairs = zip(("weights", "codes", "moves"), want, (q, z, moves))
            wrong = [name for name, a, b in pairs if not torch.equal(a, b)]
            reason = f"different {', '.join(wrong)}" if wrong else None
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as error:  # a compile or launch failure
            reason = f"{type(error).__name__}: {error}"
        _CHECKED[kind] = reason
        if reason is None:
            logger.info("greedy solves on %s with %d inputs: GPU kernel (%d rows checked against the tensor solver)",
                        G.device, d, rows.numel())
        else:
            message = f"the ReQuant GPU kernel is not used for {kind}: {reason}"
            if backend() == "triton":
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    if _CHECKED[kind] is not None:
        return None
    return _launch(
        Q, W_int, Scale, W_zero, G, loss, H, row_h, curv, min_int, max_int,
        K=K, eps=eps, budget=budget, store=store, ref=ref, tracks=tracks,
    )
