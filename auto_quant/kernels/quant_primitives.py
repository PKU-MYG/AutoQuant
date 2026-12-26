# Weight-quantization primitives (scale/zero-point search, fake-quant).
# Based on QuaRot (https://github.com/spcl/QuaRot) and the GPTQ paper/repo.

from __future__ import annotations

import copy
import itertools

import torch

#: Weights times candidate scales that the clip search holds at once.
_SEARCH_TOGETHER = 1 << 26


def replace_weight_(module: torch.nn.Module, values: torch.Tensor, dtype: torch.dtype | None = None) -> None:
    """Give ``module`` the weight ``values``.

    The weight of a routed expert may be a slice of the tensor all experts of its layer were loaded as. On a GPU it is
    written in place: that tensor stays until its last slice is gone, so every tensor of its own would come on top.
    """
    weight = module.weight.data
    values = values.to(weight.dtype if dtype is None else dtype)
    if (
        weight.is_cuda and weight.untyped_storage().nbytes() > weight.numel() * weight.element_size()
        and values.dtype == weight.dtype and values.shape == weight.shape
    ):
        weight.copy_(values)
    else:
        module.weight.data = values


def check_grid(bits, sym, name: str = "bits", asymmetric: str = "sym=False") -> None:
    """
    Raise ``ValueError`` for a bit width that has no grid: every value would become a NaN.

    A range is divided by the largest level, which is 0 for a symmetric grid of one bit (its levels are -1 and 0) and
    for any grid of no bits. ``name`` and ``asymmetric``: what the caller calls the setting and its way out.
    """
    if bits < 1:
        raise ValueError(f"{name} must be at least 1; got {bits}")
    if sym and bits < 2:
        raise ValueError(
            f"{name}={bits} has no symmetric grid (its levels would be -1 and 0). Use {asymmetric}, or at least 2 bits."
        )


def get_minq_maxq(bits, sym):
    """
    Return integer grid bounds for ``bits``-bit quantization (``ValueError`` where there is none, see ``check_grid``).

    Args:
        bits: Bit width.
        sym: If True, use a symmetric integer range; otherwise asymmetric.

    Returns:
        ``(minq, maxq)`` tensors on CPU (moved to the weight device later).
    """
    check_grid(bits, sym)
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


def _coerce_clip_scale_search(obj) -> bool:
    """
    Read ``clip_scale_search`` from a quantizer, including older pickles.

    Older ``quantizers.pt`` objects may only store ``w_clip`` or the historical
    ``mse`` boolean; those map onto ``clip_scale_search``.
    """
    if hasattr(obj, "clip_scale_search"):
        return bool(obj.clip_scale_search)
    if hasattr(obj, "w_clip"):
        return bool(obj.w_clip)
    return bool(getattr(obj, "mse", False))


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
    :meth:`fake_quantize` / :meth:`quantize`. With ``clip_scale_search=True``,
    scale/zero are chosen by a shrink-grid search on ``xmin``/``xmax`` that
    minimizes ``|q - x|**norm`` (default ``norm=2.4``, not pure MSE).

    Clip search runs in the weight's native dtype (no FP32 upcast) unless
    ``clip_scale_search_dtype="float32"`` scores the same candidates in float32.
    Candidates may be evaluated in chunks of ``clip_scale_search_chunk`` while
    staying bit-exact with the serial nested ``(i, j)`` order.

    Parameter layouts (``scale`` / ``zero``):

    * per-channel: ``[out, 1]``;
    * group-wise (``weight_groupsize > 0``): compact ``[out, n_groups]`` with
      column ``c`` in group ``g_idx[c]`` (default ``c // weight_groupsize``;
      an explicit ``g_idx`` buffer records act-order groups);
    * per-element ``[out, in]``: group-wise checkpoints written before the
      compact layout; still read as-is.

    :meth:`expanded_params` materializes broadcastable per-column views for
    compute; storage, checkpoints and synchronization keep the compact form.
    """

    def __init__(self, shape: int = 1) -> None:
        super(WeightQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))
        self.register_buffer("g_idx", None)
        self.clip_scale_search = False

    def configure(
        self,
        bits,
        perchannel: bool = False,
        sym: bool = True,
        clip_scale_search: bool = False,
        norm: float = 2.4,
        grid: int = 50,
        maxshrink: float = 0.5,
        weight_groupsize: int = -1,
        clip_scale_search_chunk: int = 16,
        clip_scale_search_dtype: str = "weight",
    ) -> None:
        """
        Configure bit-width and optional clip-based scale search.

        Args:
            bits: Weight bit width.
            perchannel: If True, one scale (and zero) per output channel.
            sym: Symmetric vs asymmetric integer grid.
            clip_scale_search: Enable shrink-grid search for scale/zero.
            norm: Error exponent used by the clip search (QuaRot default 2.4).
            grid: Number of shrink steps along each of xmin/xmax when searching.
            maxshrink: Fraction of the grid used (search depth = maxshrink * grid).
            weight_groupsize: Group size along the input dimension; ``-1`` disables
                group-wise fitting.
            clip_scale_search_chunk: Number of ``(i, j)`` clip candidates evaluated
                together. Arithmetic stays in the weight dtype (no FP32 upcast);
                results are bit-exact with the serial nested loops.
            clip_scale_search_dtype: Dtype the candidates' errors are summed and
                compared in. ``"weight"``: the weight's own; a bfloat16 sum
                resolves relative differences of 2^-8 only, so candidates closer
                than that tie and the least clipped of them is kept.
                ``"float32"``: the same candidate scales, compared exactly enough.
        """
        if clip_scale_search_dtype not in ("weight", "float32"):
            raise ValueError(f"clip_scale_search_dtype must be 'weight' or 'float32'; got {clip_scale_search_dtype!r}")
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.clip_scale_search = bool(clip_scale_search)
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.weight_groupsize = weight_groupsize
        self.clip_scale_search_chunk = max(1, int(clip_scale_search_chunk))
        self.clip_scale_search_dtype = clip_scale_search_dtype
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

        if self.clip_scale_search:
            if self.sym:
                self.scale = self._search_symmetric_clip(x, xmin, xmax, self.scale)
            else:
                self._search_clip_scales_groupwise(x, xmin, xmax)

        # Every column of a group shares its parameters: keep one per group
        # (``[out, n_groups]``; contiguous groups need no ``g_idx``).
        self.scale = self.scale[..., 0].reshape(init_shape[:-1] + (-1,)).contiguous()
        self.zero = self.zero[..., 0].reshape(init_shape[:-1] + (-1,)).contiguous()
        self.g_idx = None

    def _candidates_together(self, x) -> int:
        """Candidates of the clip search scored at once: ``clip_scale_search_chunk``, fewer for a large weight.

        The result does not depend on it.
        """
        chunk = max(1, int(getattr(self, "clip_scale_search_chunk", 16)))
        return max(1, min(chunk, _SEARCH_TOGETHER // max(1, x.numel())))

    def _score_dtype(self, x) -> torch.dtype:
        """Dtype the clip search computes and compares the errors of ``x`` in."""
        widen = getattr(self, "clip_scale_search_dtype", "weight") == "float32"
        return torch.float32 if widen and x.dtype in (torch.bfloat16, torch.float16) else x.dtype

    def _search_symmetric_clip(self, x, xmin, xmax, scale):
        """Symmetric clip search; returns ``scale`` with every improved range replaced.

        ``x`` is ``[..., n]`` and the ranges and ``scale`` are ``[..., 1]``. The pair
        ``(i, j)`` of the shrink grid has the scale ``max(|f_i xmin|, f_j xmax) / maxq``,
        so its ``t * t`` pairs hold at most ``2 t`` distinct scales per range: the
        shrinks of one end, wherever the other end can be shrunk below them. Only
        those are scored. Equal errors go to the scale whose first pair comes first
        in the ``(i, j)`` order, which is what visiting all pairs in turn keeps.
        """
        t = int(self.maxshrink * self.grid)
        if t <= 0:
            return scale
        fac = [1.0 - i / self.grid for i in range(t)]

        def shrunk(end, start, count):
            return torch.stack([f * xmax if end else torch.abs(f * xmin) for f in fac[start : start + count]])

        x_b = x.unsqueeze(0).to(self._score_dtype(x))
        best = torch.full_like(scale, float("inf"), dtype=torch.promote_types(x_b.dtype, scale.dtype))
        best_first = torch.full_like(scale, -1, dtype=torch.int32)
        chunk = self._candidates_together(x)
        beside = max(1, x.shape[-1] // 8)  # bounds of the other end at a time: little memory next to the candidates
        for end, start in itertools.product((0, 1), range(0, t, chunk)):
            bound = shrunk(end, start, chunk)
            own = torch.arange(start, start + len(bound), dtype=torch.int32, device=x.device).view(-1, *[1] * scale.dim())
            # Shrinking lowers a bound, so the pairs with this bound start at the first shrink of
            # the other end that does not exceed it (``t``: there is none).
            other = sum(
                (shrunk(1 - end, k, beside).unsqueeze(0) > bound.unsqueeze(1)).sum(1, dtype=torch.int32)
                for k in range(0, t, beside)
            )
            first = other * t + own if end else own * t + other
            scale1 = bound.clamp(min=1e-5) / self.maxq
            # One tensor of candidates: ``sym_quant_dequant(x_b, scale1, maxq) - x_b`` in place.
            q = (x_b / scale1).round_().clamp_(-(self.maxq + 1), self.maxq).mul_(scale1).sub_(x_b)
            err = torch.sum(q.abs_().pow_(self.norm), -1, keepdim=True).masked_fill_(other >= t, float("inf"))
            del q
            chunk_best = err.amin(dim=0)
            order, pick = first.masked_fill_(err != chunk_best, t * t).min(dim=0)
            improved = (chunk_best < best) | ((chunk_best == best) & (order < best_first))
            best = torch.where(improved, chunk_best, best)
            best_first = torch.where(improved, order, best_first)
            scale = torch.where(improved, scale1.gather(0, pick.unsqueeze(0)).squeeze(0), scale)
        return scale

    def _search_clip_scales_groupwise(self, x, xmin, xmax) -> None:
        """Shrink xmin/xmax on a grid; keep the lowest ``|q-x|**norm`` scales (asymmetric grids).

        Chunked over ``(i, j)`` in native dtype; bit-exact with nested loops.
        """
        t = int(self.maxshrink * self.grid)
        if t <= 0:
            return
        chunk = self._candidates_together(x)
        x_b = x.unsqueeze(0).to(self._score_dtype(x))
        best = torch.full(
            [x.shape[0], x.shape[1]], float("inf"), device=x.device
        ).type_as(x_b)
        # Match nested: factor is Python float ``1 - i/grid``, then * tensor.
        fac = [1.0 - i / self.grid for i in range(t)]
        pairs = [(i, j) for i in range(t) for j in range(t)]
        n_out, n_grp = x.shape[0], x.shape[1]
        out_idx = torch.arange(n_out, device=x.device)
        grp_idx = torch.arange(n_grp, device=x.device)
        oo = out_idx.view(-1, 1).expand(n_out, n_grp)
        gg = grp_idx.view(1, -1).expand(n_out, n_grp)

        for start in range(0, len(pairs), chunk):
            batch = pairs[start : start + chunk]
            n = len(batch)
            xmin1 = torch.stack([fac[i] * xmin for i, j in batch], dim=0)
            xmax1 = torch.stack([fac[j] * xmax for i, j in batch], dim=0)

            # x: [O, G, g], scales: [N, O, G, 1]
            scale1 = (xmax1 - xmin1) / self.maxq
            zero1 = torch.round(-xmin1 / scale1)
            q = asym_quant_dequant(x_b, scale1, zero1, self.maxq)

            q = q - x_b
            q.abs_()
            q.pow_(self.norm)
            err = torch.sum(q, -1)  # [N, O, G]
            chunk_best, chunk_idx = err.min(dim=0)  # [O, G]
            improved = chunk_best < best
            if torch.any(improved):
                best[improved] = chunk_best[improved]
                pick = chunk_idx[improved]
                oi = oo[improved]
                gi = gg[improved]
                self.scale[improved] = scale1[pick, oi, gi]
                self.zero[improved] = zero1[pick, oi, gi]

    def find_params(self, x) -> None:
        """
        Fit ``scale`` / ``zero`` from a floating-point weight tensor.

        Args:
            x: Weight values (typically ``[out_features, in_features]``).
                No-op when ``bits == 16``.
        """
        self.clip_scale_search = _coerce_clip_scale_search(self)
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

        if self.clip_scale_search:
            if self.sym:
                ranges = (xmin.unsqueeze(-1), xmax.unsqueeze(-1), self.scale.unsqueeze(-1))
                self.scale = self._search_symmetric_clip(x, *ranges).squeeze(-1)
            else:
                self._search_clip_scales(x, xmin, xmax)

        if not self.perchannel:
            rows = shape[0]
            self.scale = self.scale.repeat(rows)
            self.zero = self.zero.repeat(rows)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)

    def _search_clip_scales(self, x, xmin, xmax) -> None:
        """Shrink xmin/xmax on a grid; keep the lowest ``|q-x|**norm`` scales (asymmetric grids).

        Chunked over ``(i, j)`` in native dtype; bit-exact with nested loops.
        """
        t = int(self.maxshrink * self.grid)
        if t <= 0:
            return
        chunk = self._candidates_together(x)
        # Match nested: ``best`` is fp32 ``inf`` (default dtype of ``torch.full``).
        best = torch.full([x.shape[0]], float("inf"), device=x.device)
        x_b = x.unsqueeze(0).to(self._score_dtype(x))
        fac = [1.0 - i / self.grid for i in range(t)]
        pairs = [(i, j) for i in range(t) for j in range(t)]
        n_out = x.shape[0]
        out_idx = torch.arange(n_out, device=x.device)

        for start in range(0, len(pairs), chunk):
            batch = pairs[start : start + chunk]
            xmin1 = torch.stack([fac[i] * xmin for i, j in batch], dim=0)
            xmax1 = torch.stack([fac[j] * xmax for i, j in batch], dim=0)

            scale1 = (xmax1 - xmin1) / self.maxq
            zero1 = torch.round(-xmin1 / scale1)
            q = asym_quant_dequant(
                x_b,
                scale1.unsqueeze(-1),
                zero1.unsqueeze(-1),
                self.maxq,
            )

            # Same reduction as nested in-place abs/pow/sum over the in-dim.
            q = q - x_b
            q.abs_()
            q.pow_(self.norm)
            err = torch.sum(q, -1)  # [N, O]
            chunk_best, chunk_idx = err.min(dim=0)
            improved = chunk_best < best
            if torch.any(improved):
                best[improved] = chunk_best[improved]
                pick = chunk_idx[improved]
                oi = out_idx[improved]
                self.scale[improved] = scale1[pick, oi]
                self.zero[improved] = zero1[pick, oi]

    def group_index(self, columns: int) -> torch.Tensor | None:
        """Column -> group map when ``scale``/``zero`` hold one entry per group.

        An explicit ``g_idx`` always wins: with ``weight_groupsize == 1`` the
        compact layout has one group per column, so its width cannot tell it
        apart from the legacy per-element layout. Without ``g_idx``, ``None``
        when the parameters already broadcast against a weight with
        ``columns`` input features (per-channel ``[out, 1]`` or the legacy
        per-element ``[out, in]`` layout, which never carries a ``g_idx``).
        """
        groupsize = int(getattr(self, "weight_groupsize", -1) or -1)
        scale = self.scale
        if groupsize <= 0 or scale.dim() < 2:
            return None
        g_idx = getattr(self, "g_idx", None)
        if g_idx is not None:
            if g_idx.numel() != columns:
                raise ValueError(
                    f"quantizer g_idx maps {g_idx.numel()} columns, the weight has {columns}"
                )
            return g_idx.to(device=scale.device, dtype=torch.long)
        if scale.shape[-1] in (1, columns):
            return None
        return torch.arange(columns, device=scale.device) // groupsize

    def expanded_params(self, columns: int, device=None):
        """``(scale, zero)`` broadcastable against a ``[..., columns]`` weight.

        Compact group parameters are gathered per column (a temporary
        ``[out, columns]`` tensor); other layouts are returned unchanged.
        """
        scale, zero = self.scale, self.zero
        if device is not None:
            scale, zero = scale.to(device), zero.to(device)
        g_idx = self.group_index(columns)
        if g_idx is None:
            return scale, zero
        g_idx = g_idx.to(scale.device)
        return scale[..., g_idx], zero[..., g_idx]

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
            scale, zero = self.expanded_params(x.shape[-1])
            if self.sym:
                return STEQuantize.apply(x, scale, self.maxq).to(x_dtype)
            return AsymSTEQuantize.apply(x, scale, zero, self.maxq).to(x_dtype)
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
            scale, zero = self.expanded_params(x.shape[-1], device=x.device)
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


def act_order_group_index(
    invperm: torch.Tensor | None,
    groupsize: int,
    actorder: bool,
    static_groups: bool,
) -> torch.Tensor | None:
    """Column -> group map of a GPTQ-family solve (``None``: contiguous groups).

    Dynamic act-order groups are formed over the permuted columns, so original
    column ``c`` (at permuted position ``invperm[c]``) is in group
    ``invperm[c] // groupsize``. Static groups and solves without act-order
    group contiguous original columns.
    """
    if not actorder or static_groups or invperm is None:
        return None
    return invperm // int(groupsize)


def group_param_quantizer(
    template: WeightQuantizer,
    scale: torch.Tensor,
    zero: torch.Tensor,
    groupsize: int,
    g_idx: torch.Tensor | None = None,
) -> WeightQuantizer:
    """
    Return a copy of ``template`` that carries every column group's parameters.

    GPTQ-family solves with ``groupsize > 0`` refit (or, with static groups,
    swap) the quantizer for each column group, so afterwards it only describes
    the last group. The returned quantizer stores the compact group layout
    (``[out_features, n_groups]`` ``scale`` / ``zero``, see
    :class:`WeightQuantizer`), so int4 packing, expert-parallel sync and
    checkpoints see the parameters each column was solved with.

    Args:
        template: Quantizer used during the solve (bits / sym / maxq source).
        scale: Per-column scales, shaped like the weight, original column order.
        zero: Per-column zero points, shaped like the weight.
        groupsize: Column group size used by the solve.
        g_idx: Column -> group map when groups are not contiguous column
            ranges (dynamic act-order groups: ``invperm // groupsize``).
            When given it is always stored, so every expert-parallel rank
            builds the same sync layout.
    """
    columns = scale.shape[-1]
    if g_idx is None:
        index = torch.arange(columns, device=scale.device) // int(groupsize)
    else:
        index = g_idx.to(device=scale.device, dtype=torch.long)
    n_groups = int(index.max()) + 1
    first = torch.full((n_groups,), columns, dtype=torch.long, device=scale.device)
    first.scatter_reduce_(
        0, index, torch.arange(columns, device=scale.device), reduce="amin"
    )
    group_scale = scale[..., first].contiguous()
    group_zero = zero[..., first].contiguous()
    if not (
        torch.equal(group_scale[..., index], scale)
        and torch.equal(group_zero[..., index], zero)
    ):
        raise ValueError(
            "group_param_quantizer: per-column parameters are not constant "
            "within each column group."
        )
    return with_group_params(template, group_scale, group_zero, groupsize, None if g_idx is None else index.clone())


def with_group_params(
    template: WeightQuantizer, scale: torch.Tensor, zero: torch.Tensor, groupsize: int, g_idx: torch.Tensor | None = None,
) -> WeightQuantizer:
    """A copy of ``template`` with the compact parameters (``[out_features, n_groups]``) of groups of ``groupsize`` columns."""
    quantizer = copy.deepcopy(template)
    quantizer.weight_groupsize = int(groupsize)
    quantizer.scale = scale
    quantizer.zero = zero
    if "g_idx" not in quantizer._buffers:
        # Quantizers unpickled from releases without the buffer.
        quantizer.register_buffer("g_idx", None)
    quantizer.g_idx = g_idx
    return quantizer
