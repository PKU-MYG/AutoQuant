# Weight-quantization primitives (scale/zero-point search, fake-quant).
# Based on QuaRot (https://github.com/spcl/QuaRot) and the GPTQ paper/repo.

from __future__ import annotations

import torch


def get_minq_maxq(bits, sym):
    """
    Return integer grid bounds for ``bits``-bit quantization.

    Args:
        bits: Bit width.
        sym: If True, use a symmetric integer range; otherwise asymmetric.

    Returns:
        ``(minq, maxq)`` tensors on CPU (moved to the weight device later).
    """
    if sym:
        maxq = torch.tensor(2 ** (bits - 1) - 1)
        minq = -maxq - 1
    else:
        maxq = torch.tensor(2**bits - 1)
        minq = 0

    return minq, maxq


def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero


def asym_dequant(q, scale, zero):
    return scale * (q - zero)


def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))


def sym_quant(x, scale, maxq):
    scale = scale.to(x.device)
    q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
    return q, scale


def sym_dequant(q, scale):
    return scale * q


def sym_quant_dequant(x, scale, maxq):
    return sym_dequant(*sym_quant(x, scale, maxq))


class STEQuantize(torch.autograd.Function):
    """Symmetric fake-quant with a straight-through estimator backward."""

    @staticmethod
    def forward(ctx, x, scale, maxq):
        scale = scale.to(x.device)
        q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
        return scale * q

    @staticmethod
    def backward(ctx, grad_output):
        # Quantize/dequantize is treated as identity in the backward pass.
        return grad_output, None, None


class AsymSTEQuantize(torch.autograd.Function):
    """Asymmetric fake-quant with a straight-through estimator backward."""

    @staticmethod
    def forward(ctx, x, scale, zero, maxq):
        scale = scale.to(x.device)
        zero = zero.to(x.device)
        q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
        return scale * (q - zero)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None


class WeightQuantizer(torch.nn.Module):
    """
    Per-channel or group-wise weight fake-quantizer (GPTQ / QuaRot lineage).

    Call :meth:`configure`, then :meth:`find_params` on FP weights, then
    :meth:`fake_quantize` / :meth:`quantize`. With ``w_clip=True``, scale/zero
    are chosen by a shrink-grid search on ``xmin``/``xmax`` that minimizes
    ``|q - x|**norm`` (default ``norm=2.4``, not pure MSE).
    """

    def __init__(self, shape: int = 1) -> None:
        super(WeightQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))
        self.w_clip = False
        # Legacy alias of ``w_clip`` for older pickled ``quantizers.pt`` / readers.
        self.mse = False

    def configure(
        self,
        bits,
        perchannel: bool = False,
        sym: bool = True,
        w_clip: bool | None = None,
        norm: float = 2.4,
        grid: int = 50,
        maxshrink: float = 0.5,
        weight_groupsize: int = -1,
        *,
        mse: bool | None = None,
    ) -> None:
        """
        Configure bit-width and optional weight-clip scale search.

        Args:
            bits: Weight bit width.
            perchannel: If True, one scale (and zero) per output channel.
            sym: Symmetric vs asymmetric integer grid.
            w_clip: Enable shrink-grid search for scale/zero. Defaults to False
                when both ``w_clip`` and ``mse`` are omitted.
            norm: Error exponent used by the clip search (QuaRot default 2.4).
            grid: Number of shrink steps along each of xmin/xmax when ``w_clip``.
            maxshrink: Fraction of the grid used (search depth = maxshrink * grid).
            weight_groupsize: Group size along the input dimension; ``-1`` disables
                group-wise fitting.
            mse: Deprecated alias of ``w_clip`` (same boolean flag).

        Raises:
            ValueError: If both ``w_clip`` and ``mse`` are set to conflicting values.
        """
        if w_clip is None and mse is None:
            enabled = False
        elif w_clip is None:
            enabled = bool(mse)
        else:
            enabled = bool(w_clip)
            if mse is not None and bool(mse) != enabled:
                raise ValueError(
                    "configure(): pass only one of w_clip= or mse=, "
                    "not conflicting values"
                )

        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.w_clip = enabled
        self.mse = enabled
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.weight_groupsize = weight_groupsize
        if sym:
            self.maxq = torch.tensor(2 ** (bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2**bits - 1)

    def find_params_weight_groupwise(self, x) -> None:
        """
        Fit scale/zero with group-wise ranges along the last dimension.

        Args:
            x: Weight tensor shaped ``[out_features, in_features]`` where
                ``in_features`` is divisible by ``weight_groupsize``.
        """
        init_shape = x.shape
        x = x.reshape(
            x.shape[-2], x.shape[-1] // self.weight_groupsize, self.weight_groupsize
        )

        xmax = torch.amax(x, dim=-1, keepdim=True)
        xmin = torch.amin(x, dim=-1, keepdim=True)

        if self.sym:
            self.scale = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5) / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            # Avoid a degenerate zero-width range on all-zero groups.
            empty = (xmin == 0) & (xmax == 0)
            xmin[empty] = -1
            xmax[empty] = +1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        self.scale = self.scale.repeat(1, 1, self.weight_groupsize)
        self.zero = self.zero.repeat(1, 1, self.weight_groupsize)

        if self.w_clip:
            self._search_clip_scales_groupwise(x, xmin, xmax)

        self.scale = self.scale.reshape(init_shape)
        self.zero = self.zero.reshape(init_shape)

    def _search_clip_scales_groupwise(self, x, xmin, xmax) -> None:
        """Shrink xmin/xmax on a grid; keep the lowest ``|q-x|**norm`` scales."""
        best = torch.full(
            [x.shape[0], x.shape[1]], float("inf"), device=x.device
        ).type_as(x)
        for i in range(int(self.maxshrink * self.grid)):
            for j in range(int(self.maxshrink * self.grid)):
                xmin1 = (1 - i / self.grid) * xmin
                xmax1 = (1 - j / self.grid) * xmax

                if self.sym:
                    scale1 = torch.maximum(torch.abs(xmin1), xmax1).clamp(min=1e-5) / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    scale1 = scale1.repeat(1, 1, self.weight_groupsize)
                    zero1 = zero1.repeat(1, 1, self.weight_groupsize)
                    q = sym_quant_dequant(x, scale1, self.maxq)
                else:
                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    scale1 = scale1.repeat(1, 1, self.weight_groupsize)
                    zero1 = zero1.repeat(1, 1, self.weight_groupsize)
                    q = asym_quant_dequant(x, scale1, zero1, self.maxq)

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, -1)
                improved = err < best
                if torch.any(improved):
                    best[improved] = err[improved]
                    self.scale[improved] = scale1[improved]
                    self.zero[improved] = zero1[improved]

    def find_params(self, x) -> None:
        """
        Fit ``scale`` / ``zero`` from a floating-point weight tensor.

        Args:
            x: Weight values (typically ``[out_features, in_features]``).
                No-op when ``bits == 16``.
        """
        # Unpickled pre-rename quantizers only expose ``mse``.
        if not hasattr(self, "w_clip"):
            self.w_clip = bool(getattr(self, "mse", False))
        if self.bits == 16:
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape

        if self.weight_groupsize > 0:
            self.find_params_weight_groupwise(x)
            return
        elif self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        # Clamp ranges against zero so an all-negative or all-positive channel
        # still gets a valid min/max for asymmetric (or abs-max for symmetric).
        zero_ref = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], zero_ref)
        xmax = torch.maximum(x.max(1)[0], zero_ref)

        if self.sym:
            self.scale = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5) / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            empty = (xmin == 0) & (xmax == 0)
            xmin[empty] = -1
            xmax[empty] = +1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        if self.w_clip:
            self._search_clip_scales(x, xmin, xmax)

        if not self.perchannel:
            rows = shape[0]
            self.scale = self.scale.repeat(rows)
            self.zero = self.zero.repeat(rows)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)

    def _search_clip_scales(self, x, xmin, xmax) -> None:
        """Shrink xmin/xmax on a grid; keep the lowest ``|q-x|**norm`` scales."""
        best = torch.full([x.shape[0]], float("inf"), device=x.device)
        for i in range(int(self.maxshrink * self.grid)):
            for j in range(int(self.maxshrink * self.grid)):
                xmin1 = (1 - i / self.grid) * xmin
                xmax1 = (1 - j / self.grid) * xmax

                if self.sym:
                    scale1 = torch.maximum(torch.abs(xmin1), xmax1).clamp(min=1e-5) / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    q = sym_quant_dequant(x, scale1.unsqueeze(1), self.maxq)
                else:
                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = asym_quant_dequant(
                        x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq
                    )

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                improved = err < best
                if torch.any(improved):
                    best[improved] = err[improved]
                    self.scale[improved] = scale1[improved]
                    self.zero[improved] = zero1[improved]

    def quantize(self, x):
        """
        Fake-quantize ``x`` with STE (for differentiable paths).

        Args:
            x: Tensor to quantize.

        Returns:
            Fake-quantized tensor, or ``x`` unchanged if not ready / 16-bit.
        """
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            if self.sym:
                return STEQuantize.apply(x, self.scale, self.maxq).to(x_dtype)
            return AsymSTEQuantize.apply(x, self.scale, self.zero, self.maxq).to(
                x_dtype
            )
        return x

    def fake_quantize(self, x, st_idx=None, end_idx=None):
        """
        Quantize weights and also return integer codes and scales.

        Args:
            x: Floating-point weights.
            st_idx: Optional start index into per-channel scale/zero (column slice).
            end_idx: Optional exclusive end index paired with ``st_idx``.

        Returns:
            ``(fake_quant_weight, qint, scale)``, or ``(None, None, None)`` when
            the quantizer is not ready or ``bits >= 16``.
        """
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            scale = self.scale.to(x.device)
            zero = self.zero.to(x.device)
            if st_idx is not None and end_idx is not None:
                scale = scale[st_idx:end_idx]
                zero = zero[st_idx:end_idx]
            if self.sym:
                mq = self.maxq.to(device=x.device, dtype=x.dtype)
                qint = torch.clamp(torch.round(x / scale), -(mq + 1), mq)
                return (sym_dequant(qint, scale)).to(x_dtype), qint, scale
            mq = self.maxq.to(device=x.device, dtype=x.dtype)
            qint = torch.clamp(torch.round(x / scale) + zero, 0, mq)
            return (asym_dequant(qint, scale, zero)).to(x_dtype), qint, scale
        else:
            return None, None, None

    def enabled(self):
        return self.maxq > 0

    def ready(self):
        return torch.all(self.scale != 0)
