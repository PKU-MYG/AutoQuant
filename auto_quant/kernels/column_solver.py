"""The column-by-column solve of GPTQ and GPTAQ (Phase 1).

Columns are quantized in turn, and the error of each is spread over the columns behind it with its row of the
inverse Hessian's Cholesky factor ``Hinv``; GPTAQ adds its correction ``P``::

    q_i = nearest grid point of w_i,    e_i = (w_i - q_i) / Hinv[i, i],
    W[:, i:] -= e_i Hinv[i, i:] - w_i P[i, i:]

Inside a block of columns this happens column by column; the columns behind the block get its errors in one product.

As tensor operations a block of 128 columns takes more than a thousand small GPU launches, and hundreds of thousands
of them make up most of the time of a mixture-of-experts block. Rows never interact, so on CUDA one Triton program
takes a row through the whole block: one launch. The arithmetic is the one of the tensor operations, step by step
(float32, every product and sum rounded on its own: compiled without fused multiply-add), and so are the resulting
bits. This is checked at run time: the first block of each kind also sends a sample of its rows through the tensor
operations, and any difference (or a compile error) switches that kind back to them with a warning.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
import warnings
from typing import Dict, NamedTuple, Optional

import torch

from auto_quant.kernels.hessian import cholesky_inverse_hessian, hessian_block_on_dev
from auto_quant.kernels.quant_primitives import (
    act_order_group_index,
    asym_dequant,
    group_param_quantizer,
    sym_dequant,
    with_group_params,
)
from auto_quant.utils.last_input import LastInput

try:  # part of PyTorch's Linux CUDA wheels
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except Exception:  # pragma: no cover - CPU-only installations, macOS
    triton = tl = libdevice = None

logger = logging.getLogger(__name__)

BACKENDS = ("auto", "torch", "triton")
_WARPS = 4
_CHECK_ROWS = 64
#: Weights whose grids are searched together (one group of columns per row of the search).
_FIT_TOGETHER = 1 << 22

#: Outcome of the run-time check per kind of block: ``None`` passed, else why the tensor operations are used.
_CHECKED: Dict[tuple, Optional[str]] = {}


def backend() -> str:
    """``AQ_COLUMN_BACKEND``: ``auto`` (default), ``torch`` or ``triton`` (no fallback)."""
    value = os.environ.get("AQ_COLUMN_BACKEND", "auto").strip().lower() or "auto"
    if value not in BACKENDS:
        raise ValueError(f"AQ_COLUMN_BACKEND must be one of {BACKENDS}; got {value!r}")
    return value


# -- the Hessian's factor -------------------------------------------------------------------------------------------


class Factor(NamedTuple):
    """What the solve reads of a Hessian."""

    #: Columns without evidence (zero diagonal): their weights are set to zero.
    dead: torch.Tensor
    #: The order of the solve (``None``: as stored) and its inverse.
    perm: Optional[torch.Tensor]
    invperm: Optional[torch.Tensor]
    #: Upper Cholesky factor of the damped Hessian's inverse, in the order of the solve.
    Hinv: torch.Tensor


_LOCAL = threading.local()


def factorize(H: torch.Tensor, *, percdamp: float, actorder: bool, dev: torch.device) -> Factor:
    """The :class:`Factor` of ``H``, which is not modified.

    The linears of a sequential group hold the same statistics tensor and are solved one after another: the factor
    is computed for the first of them and kept as long as the tensor lives.
    """
    memo = getattr(_LOCAL, "memo", None)
    if memo is None:
        memo = _LOCAL.memo = LastInput()
    key = (float(percdamp), bool(actorder), torch.device(dev))
    found = memo.get(H, key)
    return found if found is not None else memo.put(H, _factorize(H, percdamp, actorder, dev), key)


def _factorize(H: torch.Tensor, percdamp: float, actorder: bool, dev: torch.device) -> Factor:
    columns = H.shape[0]
    H = H.clone()
    if (H == 0).all():  # Fall back to RTN if no calibration data is provided
        H = torch.eye(columns, device=H.device, dtype=H.dtype)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    perm = invperm = None
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        H = H[perm][:, perm]
        invperm = torch.argsort(perm)
    damp_percent, step = percdamp, 0.0015
    diag = torch.arange(columns, device=H.device)
    while 1 > damp_percent > 0:
        try:
            H[diag, diag] += damp_percent * torch.mean(torch.diag(H))
            return Factor(dead, perm, invperm, cholesky_inverse_hessian(H, dev=dev))
        except torch._C._LinAlgError:
            logger.warning(
                "Quantization: Current `damp_percent = %.5f` is too low, auto-incrementing by `%.5f`", damp_percent, step
            )
            damp_percent += step
    raise ValueError(f"Quantization: `damp_percent` must between 0 and 1. current is {damp_percent}")


# -- the grids ------------------------------------------------------------------------------------------------------


def fit_groups(quantizer, W: torch.Tensor, groupsize: int):
    """``(scale, zero)``, ``[rows, groups]``: ``quantizer.find_params`` of every group of ``groupsize`` columns of ``W``.

    The rows of a fit do not interact, so the groups are fitted together, as more rows.
    """
    rows, columns = W.shape
    whole = columns // groupsize if quantizer.perchannel and quantizer.weight_groupsize <= 0 else 0
    together = max(1, _FIT_TOGETHER // max(1, rows * groupsize))
    parts = [(first, min(together, whole - first)) for first in range(0, whole, together)]
    parts += [(first, 1) for first in range(whole, (columns + groupsize - 1) // groupsize)]
    scales, zeros = [], []
    for first, count in parts:
        part = W[:, first * groupsize : (first + count) * groupsize]
        fitted = copy.deepcopy(quantizer)
        fitted.find_params(part.reshape(rows * count, -1))
        scales.append(fitted.scale.reshape(rows, count))
        zeros.append(fitted.zero.reshape(rows, count))
    return torch.cat(scales, 1), torch.cat(zeros, 1)


class ColumnGrids:
    """Scale and zero of the columns of a solve: one grid per row, fixed groups, or groups fitted on the way.

    * ``groupsize = -1``: the parameters of ``quantizer``;
    * ``static``: groups of the original columns, fitted here to the original weights (``W``, not permuted);
    * else groups of the solve's columns, each fitted when its first column is reached.
    """

    def __init__(self, quantizer, W, *, groupsize: int = -1, static: bool = False, perm=None):
        self.quantizer, self.groupsize = quantizer, groupsize
        self._scale, self._zero = quantizer.scale, quantizer.zero
        self._group_of = None
        if groupsize != -1 and static:
            self._scale, self._zero = fit_groups(quantizer, W, groupsize)
            order = torch.arange(W.shape[1], device=W.device) if perm is None else perm.to(W.device)
            self._group_of = order // groupsize
        self._dynamic = groupsize != -1 and not static

    def solved_quantizer(self, scale=None, zero=None, invperm=None):
        """The quantizer of a solved weight, with the parameters of every group.

        ``scale`` / ``zero`` are the solution's, per column in the order of the solve; only groups fitted on the way need them.
        """
        if self.groupsize == -1:
            return self.quantizer
        if not self._dynamic:
            return with_group_params(self.quantizer, self._scale, self._zero, self.groupsize)
        if invperm is not None:
            scale, zero = scale[:, invperm], zero[:, invperm]
        index = act_order_group_index(invperm, self.groupsize, invperm is not None, False)
        return group_param_quantizer(self.quantizer, scale, zero, self.groupsize, g_idx=index)

    def of(self, W: torch.Tensor, start: int, stop: int):
        """``(scale, zero)``, ``[rows, stop - start]``, of columns ``start`` to ``stop`` of the solve."""
        size = self.groupsize
        if self._group_of is not None:
            at = self._group_of[start:stop]
            return self._scale[:, at], self._zero[:, at]
        if not self._dynamic:
            shape = (W.shape[0], stop - start)
            return self._scale.reshape(-1, 1).expand(shape), self._zero.reshape(-1, 1).expand(shape)
        # The block's columns do not change ``W`` before its end: the groups that begin in it are fitted now.
        first = (start + size - 1) // size
        last = (stop + size - 1) // size  # one behind the last group that begins before ``stop``
        scale, zero = [], []
        if first * size > start:  # columns of the group that began in an earlier block
            scale.append(self._scale.expand(-1, min(stop, first * size) - start))
            zero.append(self._zero.expand(-1, min(stop, first * size) - start))
        if last > first:
            columns = torch.arange(first * size, stop, device=W.device) // size - first
            fitted = fit_groups(self.quantizer, W[:, first * size : last * size], size)
            scale.append(fitted[0][:, columns])
            zero.append(fitted[1][:, columns])
            self._scale, self._zero = (part[:, -1:] for part in fitted)
        return torch.cat(scale, 1), torch.cat(zero, 1)


# -- one block ------------------------------------------------------------------------------------------------------


class Block(NamedTuple):
    """A solved block: quantized weights, integer codes, scaled errors, and the columns as the solve left them."""

    Q: torch.Tensor
    codes: torch.Tensor
    errors: torch.Tensor
    W: torch.Tensor


def _solve_by_tensors(W1, H1, P1, S1, Z1, low: int, high: int, sym: bool) -> Block:
    W1 = W1.clone()
    Q1, codes, errors = (torch.zeros_like(W1) for _ in range(3))
    for i in range(W1.shape[1]):
        w, scale, zero = W1[:, i], S1[:, i], Z1[:, i]
        code = torch.round(w / scale)
        code = torch.clamp(code if sym else code + zero, low, high)
        q = sym_dequant(code, scale) if sym else asym_dequant(code, scale, zero)
        error = (w - q) / H1[i, i]
        update = error.unsqueeze(1).matmul(H1[i, i:].unsqueeze(0))
        if P1 is not None:
            update = update - w.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0))
        W1[:, i:] -= update
        Q1[:, i], codes[:, i], errors[:, i] = q, code, error
    return Block(Q1, codes, errors, W1)


if triton is not None:

    @triton.jit
    def _element(x, here):
        """The entry of ``x`` where ``here`` holds (it does once), bit for bit: a float sum would lose the sign of ``-0.0``."""
        return tl.sum(tl.where(here, x.to(tl.int32, bitcast=True), 0), axis=0).to(tl.float32, bitcast=True)

    @triton.jit
    def _lift(x):
        """A power of two that keeps ``x`` from being subnormal: ``div.rn.ftz`` takes such an operand for a zero."""
        return tl.where(tl.abs(x) < 2.0**-60, 2.0**64, 1.0)

    @triton.jit
    def _solve(
        w_ptr, h_ptr, p_ptr, s_ptr, z_ptr, q_ptr, code_ptr, e_ptr, n, low, high,
        N: tl.constexpr, CORRECTED: tl.constexpr, SYMMETRIC: tl.constexpr,
    ):
        """One program: one row through the ``n <= N`` columns of its block."""
        row = tl.program_id(0).to(tl.int64) * n
        at = tl.arange(0, N)
        inside = at < n
        w = tl.load(w_ptr + row + at, mask=inside, other=0.0)
        scale = tl.load(s_ptr + row + at, mask=inside, other=1.0)
        zero = w * 0.0
        if not SYMMETRIC:
            zero = tl.load(z_ptr + row + at, mask=inside, other=0.0)
        q = w * 0.0
        code = w * 0.0
        error = w * 0.0
        for i in range(0, n):
            here = at == i
            wi = _element(w, here)
            si = _element(scale, here)
            lift = _lift(si)
            ci = libdevice.rint(tl.div_rn(wi * lift, si * lift))
            zi = wi * 0.0
            if not SYMMETRIC:
                zi = _element(zero, here)
                ci = ci + zi
            ci = tl.where(ci == ci, tl.minimum(tl.maximum(ci, low), high), ci)  # clamped alone, a NaN would become the code ``low``
            if SYMMETRIC:
                qi = si * ci
            else:
                qi = si * (ci - zi)
            lift = _lift(wi - qi)
            ei = tl.div_rn((wi - qi) * lift, tl.load(h_ptr + i * n + i)) * tl.where(lift > 1.0, 2.0**-64, 1.0)
            behind = inside & (at >= i)
            update = ei * tl.load(h_ptr + i * n + at, mask=behind, other=0.0)
            if CORRECTED:
                update = update - wi * tl.load(p_ptr + i * n + at, mask=behind, other=0.0)
            w = tl.where(behind, w - update, w)
            q = tl.where(here, qi, q)
            code = tl.where(here, ci, code)
            error = tl.where(here, ei, error)
        tl.store(w_ptr + row + at, w, mask=inside)
        tl.store(q_ptr + row + at, q, mask=inside)
        tl.store(code_ptr + row + at, code, mask=inside)
        tl.store(e_ptr + row + at, error, mask=inside)


def _launch(W1, H1, P1, S1, Z1, low: int, high: int, sym: bool) -> Block:
    W1 = W1.clone(memory_format=torch.contiguous_format)
    out = [torch.empty_like(W1) for _ in range(3)]
    rows, n = W1.shape
    H1 = H1.contiguous()
    with torch.cuda.device(W1.device):
        _solve[(rows,)](
            W1, H1, H1 if P1 is None else P1.contiguous(), S1.contiguous(), Z1.contiguous(), *out,
            n, float(low), float(high),
            N=1 << (n - 1).bit_length(), CORRECTED=P1 is not None, SYMMETRIC=sym,
            num_warps=_WARPS, enable_fp_fusion=False,
        )
    return Block(*out, W1)


def _usable(W1: torch.Tensor) -> bool:
    return (
        triton is not None and W1.device.type == "cuda" and W1.dtype == torch.float32
        and 0 < W1.shape[1] <= 1024 and W1.shape[0] > 0 and backend() != "torch"
    )


def solve_block(W1, H1, P1, S1, Z1, low: int, high: int, sym: bool) -> Block:
    """Quantize the columns ``W1`` in turn (``H1`` / ``P1``: the block's square of ``Hinv`` / ``P``; no argument changes)."""
    if not _usable(W1):
        return _solve_by_tensors(W1, H1, P1, S1, Z1, low, high, sym)
    kind = (W1.device.index, W1.shape[1], P1 is not None, sym)
    if kind not in _CHECKED:
        rows = torch.linspace(0, W1.shape[0] - 1, min(W1.shape[0], _CHECK_ROWS), device=W1.device).round().long().unique()
        sample = W1[rows], H1, P1, S1[rows], Z1[rows], low, high, sym
        want = _solve_by_tensors(*sample)
        try:
            wrong = [name for name, a, b in zip(Block._fields, _launch(*sample), want) if not torch.equal(a, b)]
            reason = f"different {', '.join(wrong)}" if wrong else None
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as error:  # a compile or launch failure
            reason = f"{type(error).__name__}: {error}"
        _CHECKED[kind] = reason
        if reason is None:
            logger.info("column solves on %s in blocks of %d%s: GPU kernel (%d rows checked against the tensor operations)",
                        W1.device, W1.shape[1], " with GPTAQ's correction" if P1 is not None else "", rows.numel())
        else:
            message = f"the GPU kernel of the column solve is not used for {kind}: {reason}"
            if backend() == "triton":
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    solver = _launch if _CHECKED[kind] is None else _solve_by_tensors
    return solver(W1, H1, P1, S1, Z1, low, high, sym)


# -- all columns ----------------------------------------------------------------------------------------------------


class Solution(NamedTuple):
    """``[rows, columns]`` each, in the order of the solve; ``codes`` / ``scale`` / ``zero`` only when asked for."""

    Q: torch.Tensor
    codes: Optional[torch.Tensor]
    scale: Optional[torch.Tensor]
    zero: Optional[torch.Tensor]


def solve_columns(
    W: torch.Tensor, Hinv: torch.Tensor, grids: ColumnGrids, *, P: Optional[torch.Tensor] = None, blocksize: int = 128,
    codes: bool = False, params: bool = False,
) -> Solution:
    """Quantize ``W`` (float32, columns in the order of the solve; a workspace) against the factor ``Hinv``."""
    quantizer, dev, columns = grids.quantizer, W.device, W.shape[1]
    if quantizer.bits >= 16:
        raise ValueError(f"a {quantizer.bits}-bit weight has no grid to solve on")
    maxq, sym = int(quantizer.maxq), bool(quantizer.sym)
    low, high = (-(maxq + 1), maxq) if sym else (0, maxq)
    Q = torch.zeros_like(W)
    kept = [torch.zeros_like(W) if wanted else None for wanted in (codes, params, params)]
    for start in range(0, columns, blocksize):
        stop = min(start + blocksize, columns)
        scale, zero = grids.of(W, start, stop)
        block = solve_block(
            W[:, start:stop], hessian_block_on_dev(Hinv[start:stop, start:stop], dev),
            None if P is None else hessian_block_on_dev(P[start:stop, start:stop], dev), scale, zero, low, high, sym,
        )
        Q[:, start:stop] = block.Q
        for whole, part in zip(kept, (block.codes, scale, zero)):
            if whole is not None:
                whole[:, start:stop] = part
        if stop < columns:
            tail = block.errors.matmul(hessian_block_on_dev(Hinv[start:stop, stop:], dev))
            if P is not None:
                tail = tail - block.W.matmul(hessian_block_on_dev(P[start:stop, stop:], dev))
            W[:, stop:] -= tail
    return Solution(Q, *kept)
