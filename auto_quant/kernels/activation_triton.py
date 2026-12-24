"""What a quantized linear does to its input rows, in one GPU launch: shift, scale, Walsh-Hadamard transform, quantize.

As tensor operations the transform of ``n`` features is ``log2(n)`` rounds of strided slices over the whole
activation in float32, and the per-token quantizer another dozen passes. Rows never interact, so on CUDA a Triton
program can take a few rows through all steps without leaving the chip: one read and one write of the activation.

The arithmetic is the one of :func:`~auto_quant.algorithms.transforms.rotation.hadamard.online_hadamard` and
:meth:`~auto_quant.algorithms.quantization.act.ActQuantizer.quantize_rows`, operation by operation: float32,
butterflies in the same order, every product and sum rounded on its own (compiled without fused multiply-add). The
results are the same bits. This is checked at run time: the first call of each kind also runs a sample of its rows
through the tensor operations, and any difference (or a compile error) switches that kind back to them with a warning.
"""

from __future__ import annotations

import functools
import logging
import os
import warnings
from typing import Callable, Dict, Optional

import torch

try:  # part of PyTorch's Linux CUDA wheels
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only installations, macOS
    triton = tl = None

logger = logging.getLogger(__name__)

BACKENDS = ("auto", "torch", "triton")
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_TILE = 8192
_WARPS = 8
_MAX_FEATURES = 8192
_CHECK_ROWS = 64

#: Outcome of the run-time check per kind of call: ``None`` passed, else why the tensor operations are used.
_CHECKED: Dict[tuple, Optional[str]] = {}


def backend() -> str:
    """``AQ_ACTIVATION_BACKEND``: ``auto`` (default), ``torch`` or ``triton`` (no fallback)."""
    value = os.environ.get("AQ_ACTIVATION_BACKEND", "auto").strip().lower() or "auto"
    if value not in BACKENDS:
        raise ValueError(f"AQ_ACTIVATION_BACKEND must be one of {BACKENDS}; got {value!r}")
    return value


def usable(x: torch.Tensor) -> bool:
    """Whether the kernel can process the rows (last dimension) of ``x``; gradients need the tensor operations."""
    n = x.shape[-1]
    return (
        triton is not None and x.device.type == "cuda" and x.dtype in _DTYPES and x.numel() > 0
        and 16 <= n <= _MAX_FEATURES and n & (n - 1) == 0
        and not (torch.is_grad_enabled() and x.requires_grad) and backend() != "torch"
    )


if triton is not None:

    @triton.jit
    def _round(x, NEAREST: tl.constexpr):
        """The nearest integer, ties to even, for ``|x| < 2^22``."""
        return (x + NEAREST) - NEAREST

    @triton.jit
    def _rows(
        x_ptr, y_ptr, shift_ptr, scale_ptr, rows, norm, clip,
        N: tl.constexpr, STAGES: tl.constexpr, ROWS: tl.constexpr, SHIFTED: tl.constexpr, SCALED: tl.constexpr,
        LEVELS: tl.constexpr,
    ):
        """One program: ``ROWS`` rows."""
        r = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        j = tl.arange(0, N)
        inside = (r < rows)[:, None]
        at = r[:, None] * N + j[None, :]
        x = tl.load(x_ptr + at, mask=inside, other=0.0).to(tl.float32)
        if SHIFTED:
            x = x - tl.load(shift_ptr + j)[None, :]
        if SCALED:
            x = x * tl.load(scale_ptr + j)[None, :]
        if STAGES > 0:
            for stage in tl.static_range(0, STAGES):
                x = tl.reshape(x, (ROWS, N >> (stage + 1), 2, 1 << stage))
                a, b = tl.split(tl.permute(x, (0, 1, 3, 2)))
                x = tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2))
                x = tl.reshape(x, (ROWS, N))
            x = x * norm
            x = x.to(y_ptr.dtype.element_ty).to(tl.float32)
        if LEVELS > 0:
            low = tl.minimum(tl.min(x, axis=1), 0.0) * clip
            high = tl.maximum(tl.max(x, axis=1), 0.0) * clip
            empty = (low == 0.0) & (high == 0.0)
            low = tl.where(empty, -1.0, low)
            high = tl.where(empty, 1.0, high)
            # The division takes subnormal operands for zeros (``div.rn.ftz``): a row of such numbers is quantized 2^64 times as large.
            tiny = high - low < 2.0**-60
            lift = tl.where(tiny, 2.0**64, 1.0)
            x, low, high = x * lift[:, None], low * lift, high * lift
            # Minimum and maximum pass over a NaN. As with the tensor operations, a row that holds one, or an infinity, becomes NaN:
            # the sum is 0 for every other row.
            step = tl.div_rn(high - low, LEVELS * 1.0) + tl.sum(x * 0.0, axis=1)
            zero = _round(tl.div_rn(-low, step), 12582912.0)
            code = _round(tl.div_rn(x, step[:, None]), 12582912.0) + zero[:, None]
            code = tl.minimum(tl.maximum(code, 0.0), LEVELS * 1.0)
            x = step[:, None] * (code - zero[:, None]) * tl.where(tiny, 2.0**-64, 1.0)[:, None]
        tl.store(y_ptr + at, x.to(y_ptr.dtype.element_ty), mask=inside)


@functools.lru_cache(maxsize=None)
def _norm(n: int) -> float:
    """What CUDA multiplies with to divide by the host number ``sqrt(n)``: its float32 reciprocal."""
    return float(1.0 / torch.tensor(n).sqrt())


def _launch(
    x: torch.Tensor, shift: Optional[torch.Tensor], scale: Optional[torch.Tensor], hadamard: bool, levels: int, clip: float,
) -> torch.Tensor:
    n = x.shape[-1]
    rows = x.reshape(-1, n).contiguous()
    y = torch.empty_like(rows)
    tile = max(1, _TILE // n)
    with torch.cuda.device(x.device):
        _rows[((rows.shape[0] + tile - 1) // tile,)](
            rows, y, *(rows if vector is None else vector.float().contiguous() for vector in (shift, scale)),
            rows.shape[0], _norm(n), clip,
            N=n, STAGES=n.bit_length() - 1 if hadamard else 0, ROWS=tile, SHIFTED=shift is not None,
            SCALED=scale is not None, LEVELS=levels,
            num_warps=_WARPS, enable_fp_fusion=False,
        )
    return y.view(x.shape)


def process_rows(
    x: torch.Tensor, reference: Callable[[torch.Tensor], torch.Tensor], *, shift: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None, hadamard: bool = False, levels: int = 0, clip: float = 1.0,
) -> Optional[torch.Tensor]:
    """``x`` after the chosen steps, or ``None`` when the tensor operations have to run.

    ``shift`` is subtracted from the features and ``scale`` multiplies them (in float32, one entry per feature),
    ``hadamard`` applies the normalized transform, ``levels = 2^bits - 1 > 0`` quantizes each row in its own asymmetric range times ``clip``.
    ``reference(rows)`` does the same with tensor operations; it is called for the first call of a kind only.
    """
    kind = (x.device.index, x.shape[-1], x.dtype, shift is not None, scale is not None, hadamard, levels, clip)
    if kind not in _CHECKED:
        rows = x.reshape(-1, x.shape[-1])
        rows = rows[torch.linspace(0, rows.shape[0] - 1, min(rows.shape[0], _CHECK_ROWS), device=x.device).round().long()]
        want = reference(rows)
        try:
            got = _launch(rows, shift, scale, hadamard, levels, clip)
            reason = None if ((got == want) | (got.isnan() & want.isnan())).all() else "different values"
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as error:  # a compile or launch failure
            reason = f"{type(error).__name__}: {error}"
        _CHECKED[kind] = reason
        if reason is None:
            logger.info("activation rows on %s with %d features: GPU kernel (%d rows checked against the tensor operations)",
                        x.device, x.shape[-1], rows.shape[0])
        else:
            message = f"the activation GPU kernel is not used for {kind}: {reason}"
            if backend() == "triton":
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    return None if _CHECKED[kind] is not None else _launch(x, shift, scale, hadamard, levels, clip)
