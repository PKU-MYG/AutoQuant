"""The operations of :class:`~auto_quant.serving.rows.Rows` in fused GPU kernels.

One launch reads an activation once and writes it once: SwiGLU (behind the constants of the two factors, where a linear in
front of it has some that its GEMM cannot add), the shift and the scales of a local rotation, the butterflies, the matrix across the runs (the 12 x 12
factor of 12288 features), the norm, the cast and the quantizer happen in registers, row by row. Over several ranks it is
one launch before the all-to-all and one behind it, and a third if a range spans the ranks. As in
:mod:`~auto_quant.kernels.activation_triton` every product and sum is rounded on its own and in the same order as in the
tensor operations.

Program 0 of a launch adds the number of rows to a counter in GPU memory. So the count also grows when a CUDA graph
replays the launch, where no Python runs: that is how the evaluation knows that a transform was applied.
"""

from __future__ import annotations

import torch

from auto_quant.kernels.activation_triton import tl, triton
from auto_quant.serving.rows import Rows, power_of_two_above

_TILE = 8192
_MAX_ROW = 32768
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def supported(rows: Rows) -> bool:
    """Whether the kernels can take these rows; otherwise the tensor operations of :class:`Rows` do."""
    if triton is None:
        return False
    spec = rows.spec
    two = lambda n: n & (n - 1) == 0  # noqa: E731
    if spec.size and not (two(rows.run) and two(rows.share) and (rows.runs == 1 or rows.width == rows.runs * rows.share)):
        return False
    if rows.grouped and not (two(rows.group) and rows.width % rows.group == 0):
        return False
    return power_of_two_above(rows.width) <= _MAX_ROW


if triton is not None:

    @triton.jit
    def _round(x, NEAREST: tl.constexpr):
        """The nearest integer, ties to even, for ``|x| < 2^22``."""
        return (x + NEAREST) - NEAREST

    @triton.jit
    def _load(
        x_ptr, offsets_ptr, ids_ptr, shift_ptr, scale_ptr, r, column, rows, stride, half,
        SWIGLU: tl.constexpr, OFFSETS: tl.constexpr, SHIFT: tl.constexpr, SCALE: tl.constexpr,
    ):
        """Features ``column`` (below ``half``, the width) of the rows ``r``, in front of the butterflies."""
        inside = column < half
        keep = (r < rows)[:, None] & inside[None, :]
        at = r[:, None] * stride + column[None, :]
        x = tl.load(x_ptr + at, mask=keep, other=0.0).to(tl.float32)
        if SWIGLU:  # as vLLM's silu_and_mul: SiLU is rounded to the type of the activation before the product
            up = tl.load(x_ptr + at + half, mask=keep, other=0.0).to(tl.float32)
            if OFFSETS:  # the row of the table is that of the expert, and the sum has the type of a linear's output
                expert = tl.load(ids_ptr + r, mask=r < rows, other=0).to(tl.int64)
                where = expert[:, None] * stride + column[None, :]
                x += tl.load(offsets_ptr + where, mask=keep, other=0.0).to(tl.float32)
                up += tl.load(offsets_ptr + where + half, mask=keep, other=0.0).to(tl.float32)
                x = x.to(x_ptr.dtype.element_ty).to(tl.float32)
                up = up.to(x_ptr.dtype.element_ty).to(tl.float32)
            x = tl.div_rn(x, 1.0 + tl.extra.cuda.libdevice.exp(-x)).to(x_ptr.dtype.element_ty).to(tl.float32)
            x = (x * up).to(x_ptr.dtype.element_ty).to(tl.float32)
        if SHIFT:
            x = x - tl.load(shift_ptr + column, mask=inside, other=0.0)[None, :]
        if SCALE:
            x = x * tl.load(scale_ptr + column, mask=inside, other=0.0)[None, :]
        return x

    @triton.jit
    def _butterflies(x, ROWS: tl.constexpr, N: tl.constexpr, FIRST: tl.constexpr, LAST: tl.constexpr):
        for stage in tl.static_range(FIRST, LAST):
            x = tl.reshape(x, (ROWS, N >> (stage + 1), 2, 1 << stage))
            a, b = tl.split(tl.permute(x, (0, 1, 3, 2)))
            x = tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2))
            x = tl.reshape(x, (ROWS, N))
        return x

    @triton.jit
    def _in_type(x, like, NATIVE: tl.constexpr):
        if NATIVE:
            x = x.to(like.dtype.element_ty).to(tl.float32)
        return x

    @triton.jit
    def _quantize_native(x, low, high, clip, like, LEVELS: tl.constexpr, SYM: tl.constexpr):
        """The quantizer with every operation rounded to the type of the activation, as ActQuantizer has it for groups."""
        low, high = _in_type(low * clip, like, True), _in_type(high * clip, like, True)
        if SYM:
            high = tl.maximum(tl.abs(low), high)
            step = tl.where(high == 0.0, 1.0, _in_type(tl.div_rn(high, LEVELS * 1.0), like, True))[:, :, None]
            code = _round(_in_type(tl.div_rn(x, step), like, True), 12582912.0)
            code = tl.minimum(tl.maximum(code, -LEVELS - 1.0), LEVELS * 1.0)
        else:
            empty = (low == 0.0) & (high == 0.0)
            low, high = tl.where(empty, -1.0, low), tl.where(empty, 1.0, high)
            step = _in_type(tl.div_rn(_in_type(high - low, like, True), LEVELS * 1.0), like, True)
            zero = _round(_in_type(tl.div_rn(-low, step), like, True), 12582912.0)[:, :, None]
            step = step[:, :, None]
            code = _round(_in_type(tl.div_rn(x, step), like, True), 12582912.0)
            code = tl.minimum(tl.maximum(_in_type(code + zero, like, True), 0.0), LEVELS * 1.0)
            code = _in_type(code - zero, like, True)
        return step * code + tl.sum(x * 0.0, axis=2)[:, :, None]

    @triton.jit
    def _quantize(x, low, high, clip, LEVELS: tl.constexpr, SYM: tl.constexpr):
        """``x`` is ``[row, group, feature]``, the bounds are ``[row, group]``."""
        low, high = low * clip, high * clip
        if SYM:
            high = tl.maximum(tl.abs(low), high)
            low = high * 0.0
            empty = high == 0.0
            high = tl.where(empty, LEVELS * 1.0, high)
        else:
            empty = (low == 0.0) & (high == 0.0)
            low = tl.where(empty, -1.0, low)
            high = tl.where(empty, 1.0, high)
        # Subnormal operands of a division count as zeros, and a NaN is no minimum: see activation_triton._rows.
        tiny = high - low < 2.0**-60
        lift = tl.where(tiny, 2.0**64, 1.0)
        x, low, high = x * lift[:, :, None], low * lift, high * lift
        step = tl.div_rn(high - low, LEVELS * 1.0) + tl.sum(x * 0.0, axis=2)
        code = _round(tl.div_rn(x, step[:, :, None]), 12582912.0)
        if SYM:
            code = tl.minimum(tl.maximum(code, -LEVELS - 1.0), LEVELS * 1.0)
        else:
            zero = _round(tl.div_rn(-low, step), 12582912.0)[:, :, None]
            code = tl.minimum(tl.maximum(code + zero, 0.0), LEVELS * 1.0) - zero
        return step[:, :, None] * code * tl.where(tiny, 2.0**-64, 1.0)[:, :, None]

    @triton.jit
    def _finish(
        x, y_ptr, bounds_ptr, r, rows, width, norm, clip,
        ROWS: tl.constexpr, N: tl.constexpr, HADAMARD: tl.constexpr, LEVELS: tl.constexpr, SYM: tl.constexpr,
        GROUP: tl.constexpr, NATIVE: tl.constexpr, BOUNDS: tl.constexpr,
    ):
        """Norm, cast, quantizer (``BOUNDS``: only its bounds, which other ranks have to see first) and store."""
        if HADAMARD:
            x = (x * norm).to(y_ptr.dtype.element_ty).to(tl.float32)
        if BOUNDS:
            tl.store(bounds_ptr + r * 2, tl.maximum(-tl.min(x, axis=1), 0.0), mask=r < rows)
            tl.store(bounds_ptr + r * 2 + 1, tl.maximum(tl.max(x, axis=1), 0.0), mask=r < rows)
        elif LEVELS > 0:
            x = tl.reshape(x, (ROWS, N // GROUP, GROUP))
            low = tl.minimum(tl.min(x, axis=2), 0.0)
            high = tl.maximum(tl.max(x, axis=2), 0.0)
            if NATIVE:
                x = _quantize_native(x, low, high, clip, y_ptr, LEVELS, SYM)
            else:
                x = _quantize(x, low, high, clip, LEVELS, SYM)
            x = tl.reshape(x, (ROWS, N))
        j = tl.arange(0, N)
        tl.store(y_ptr + r[:, None] * width + j[None, :], x.to(y_ptr.dtype.element_ty), mask=(r < rows)[:, None] & (j < width)[None, :])

    @triton.jit
    def _count(count_ptr, rows):
        if tl.program_id(0) == 0:
            if tl.program_id(1) == 0:
                tl.atomic_add(count_ptr, tl.full((), rows, dtype=tl.int64))  # a launch for one row has ``rows`` as a constant

    @triton.jit
    def _whole(
        x_ptr, y_ptr, signs_ptr, bounds_ptr, count_ptr, offsets_ptr, ids_ptr, shift_ptr, scale_ptr,
        rows, width, stride, norm, clip,
        RUN: tl.constexpr, RUNS: tl.constexpr, PAD: tl.constexpr, FIRST: tl.constexpr, LAST: tl.constexpr,
        ROWS: tl.constexpr, SWIGLU: tl.constexpr, OFFSETS: tl.constexpr, SHIFT: tl.constexpr, SCALE: tl.constexpr,
        HADAMARD: tl.constexpr, LEVELS: tl.constexpr, SYM: tl.constexpr,
        GROUP: tl.constexpr, NATIVE: tl.constexpr, BOUNDS: tl.constexpr,
    ):
        """Everything for ``ROWS`` rows that are on this GPU in full."""
        _count(count_ptr, rows)
        r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        j = tl.arange(0, RUN)
        if RUNS == 1:
            x = _load(x_ptr, offsets_ptr, ids_ptr, shift_ptr, scale_ptr, r, j, rows, stride, width, SWIGLU, OFFSETS, SHIFT, SCALE)
            x = _butterflies(x, ROWS, RUN, FIRST, LAST)
        else:
            k = tl.arange(0, PAD)
            x = tl.zeros((ROWS, PAD, RUN), dtype=tl.float32)
            for s in range(0, RUNS):
                v = _load(
                    x_ptr, offsets_ptr, ids_ptr, shift_ptr, scale_ptr, r, s * RUN + j, rows, stride, width,
                    SWIGLU, OFFSETS, SHIFT, SCALE,
                )
                v = _butterflies(v, ROWS, RUN, FIRST, LAST)
                sign = tl.load(signs_ptr + k * RUNS + s, mask=k < RUNS, other=0.0)
                x += sign[None, :, None] * v[:, None, :]
            x = tl.reshape(x, (ROWS, PAD * RUN))
        _finish(x, y_ptr, bounds_ptr, r, rows, width, norm, clip, ROWS, PAD * RUN, HADAMARD, LEVELS, SYM, GROUP, NATIVE, BOUNDS)

    @triton.jit
    def _spread(
        x_ptr, y_ptr, count_ptr, offsets_ptr, ids_ptr, shift_ptr, scale_ptr, rows, width, stride,
        RUN: tl.constexpr, PER: tl.constexpr, SHARE: tl.constexpr, FIRST: tl.constexpr, LAST: tl.constexpr,
        ROWS: tl.constexpr, SWIGLU: tl.constexpr, OFFSETS: tl.constexpr, SHIFT: tl.constexpr, SCALE: tl.constexpr,
    ):
        """:meth:`Rows.spread` of one of the ``PER`` runs on this rank."""
        _count(count_ptr, rows)
        r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        s = tl.program_id(1)
        j = tl.arange(0, RUN)
        keep = (r < rows)[:, None]
        x = _load(
            x_ptr, offsets_ptr, ids_ptr, shift_ptr, scale_ptr, r, s * RUN + j, rows, stride, width, SWIGLU, OFFSETS, SHIFT, SCALE
        )
        x = _butterflies(x, ROWS, RUN, FIRST, LAST)
        at = (((j // SHARE)[None, :] * rows + r[:, None]) * PER + s) * SHARE + (j % SHARE)[None, :]
        tl.store(y_ptr + at, x, mask=keep)

    @triton.jit
    def _mix(
        x_ptr, y_ptr, signs_ptr, bounds_ptr, rows, width, norm, clip,
        SHARE: tl.constexpr, RUNS: tl.constexpr, PAD: tl.constexpr, PER: tl.constexpr, ROWS: tl.constexpr,
        LEVELS: tl.constexpr, SYM: tl.constexpr, GROUP: tl.constexpr, NATIVE: tl.constexpr, BOUNDS: tl.constexpr,
    ):
        """:meth:`Rows.mix` of what the exchange brought."""
        r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        j = tl.arange(0, SHARE)
        k = tl.arange(0, PAD)
        x = tl.zeros((ROWS, PAD, SHARE), dtype=tl.float32)
        for s in range(0, RUNS):
            at = (((s // PER) * rows + r[:, None]) * PER + s % PER) * SHARE + j[None, :]
            v = tl.load(x_ptr + at, mask=(r < rows)[:, None], other=0.0)
            sign = tl.load(signs_ptr + k * RUNS + s, mask=k < RUNS, other=0.0)
            x += sign[None, :, None] * v[:, None, :]
        x = tl.reshape(x, (ROWS, PAD * SHARE))
        _finish(x, y_ptr, bounds_ptr, r, rows, width, norm, clip, ROWS, PAD * SHARE, True, LEVELS, SYM, GROUP, NATIVE, BOUNDS)

    @triton.jit
    def _apply_bounds(
        y_ptr, bounds_ptr, rows, width, clip, N: tl.constexpr, ROWS: tl.constexpr, LEVELS: tl.constexpr, SYM: tl.constexpr,
    ):
        """:meth:`Rows.quantize` in place, with the bounds of whole rows."""
        r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        j = tl.arange(0, N)
        keep = (r < rows)[:, None] & (j < width)[None, :]
        at = r[:, None] * width + j[None, :]
        x = tl.load(y_ptr + at, mask=keep, other=0.0).to(tl.float32)
        low = -tl.load(bounds_ptr + r * 2, mask=r < rows, other=0.0)
        high = tl.load(bounds_ptr + r * 2 + 1, mask=r < rows, other=0.0)
        x = _quantize(tl.reshape(x, (ROWS, 1, N)), low[:, None], high[:, None], clip, LEVELS, SYM)
        tl.store(y_ptr + at, tl.reshape(x, (ROWS, N)).to(y_ptr.dtype.element_ty), mask=keep)


def _programs(rows: int, tile: int) -> int:
    return (rows + tile - 1) // tile


def process(
    rows: Rows, x: torch.Tensor, count: torch.Tensor, *, swiglu: bool = False, out: torch.Tensor | None = None,
    offsets: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """``rows(x)``; with ``swiglu`` ``x`` is ``[gate, up]``, twice as wide. ``count`` (int64) grows by the number of rows.

    ``offsets``: a table as wide as ``x`` and the number of its line for every row, which is added to it before the SwiGLU.
    """
    rows.require_vectors()
    stride = rows.width * (2 if swiglu else 1)
    shape = (*x.shape[:-1], rows.width)
    x = x.reshape(-1, stride).contiguous()
    n = x.shape[0]
    y = x.new_empty((n, rows.width)) if out is None else out.view(n, rows.width)
    if offsets is not None and not (swiglu and offsets[0].shape[1] == stride and offsets[1].numel() == n):
        raise ValueError(f"offsets {tuple(offsets[0].shape)} for {offsets[1].numel()} rows do not fit {n} rows of {stride}")
    if n == 0:
        return y.view(shape)
    q, hadamard = rows.spec.quantizer, bool(rows.spec.size)
    bounds = x.new_empty((n, 2), dtype=torch.float32) if rows.shared_range else x
    signs = x if rows.signs is None else rows.signs
    clip = 1.0 if q is None else q.clip_ratio
    first = _log2(rows.spec.block) if hadamard else 0
    table, ids = (x, x) if offsets is None else (offsets[0].contiguous(), offsets[1].reshape(-1).contiguous())
    front = (table, ids, x if rows.shift is None else rows.shift, x if rows.scale is None else rows.scale)
    loads = {"SWIGLU": swiglu, "OFFSETS": offsets is not None, "SHIFT": rows.shift is not None, "SCALE": rows.scale is not None}
    grid = {"num_warps": 8, "enable_fp_fusion": False}
    common = {"LEVELS": 0 if q is None else q.levels, "SYM": q is not None and q.sym, "NATIVE": rows.grouped, "BOUNDS": rows.shared_range}
    with torch.cuda.device(x.device):
        if rows.split:
            per, pad = rows.runs // rows.ranks, power_of_two_above(rows.runs)
            sent = x.new_empty((rows.ranks, n, per, rows.share), dtype=torch.float32)
            tile = max(1, _TILE // rows.run)
            _spread[(_programs(n, tile), per)](
                x, sent, count, *front, n, rows.width, stride, RUN=rows.run, PER=per, SHARE=rows.share, FIRST=first,
                LAST=first + rows.last, ROWS=tile, **loads, **grid,
            )
            got = rows.exchange(sent)
            wide = pad * rows.share
            tile = max(1, _TILE // wide)
            _mix[(_programs(n, tile),)](
                got, y, signs, bounds, n, rows.width, rows.norm, clip, SHARE=rows.share, RUNS=rows.runs, PAD=pad, PER=per,
                ROWS=tile, GROUP=rows.group if rows.grouped else wide, **common, **grid,
            )
        else:
            # Several transforms side by side (R3) are the lower stages of one row, if no runs have to be mixed.
            run = power_of_two_above(rows.width) if rows.runs == 1 else rows.run
            pad = 1 if rows.runs == 1 else power_of_two_above(rows.runs)
            wide = pad * run
            tile = max(1, _TILE // wide)
            _whole[(_programs(n, tile),)](
                x, y, signs, bounds, count, *front, n, rows.width, stride, rows.norm, clip, RUN=run, RUNS=rows.runs, PAD=pad,
                FIRST=first, LAST=first + rows.last, ROWS=tile, **loads, HADAMARD=hadamard,
                GROUP=rows.group if rows.grouped else wide, **common, **grid,
            )
        if rows.shared_range:
            bounds = rows.maximum(bounds)
            wide = power_of_two_above(rows.width)
            tile = max(1, _TILE // wide)
            _apply_bounds[(_programs(n, tile),)](
                y, bounds, n, rows.width, clip, N=wide, ROWS=tile, LEVELS=q.levels, SYM=q.sym, **grid
            )
    return y.view(shape)


def _log2(n: int) -> int:
    return n.bit_length() - 1
