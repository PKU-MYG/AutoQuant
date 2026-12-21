# Weight-quantization primitives (scale/zero-point search, fake-quant).
# Based on QuaRot (https://github.com/spcl/QuaRot) and the GPTQ paper/repo.
# Exact symmetric endpoint-union clip search inspired by REAL-Q
# (https://github.com/QianerPKU/REAL-Q, commit dbf35ae).

from __future__ import annotations

import copy
import math
from typing import Any

import torch


CLIP_SEARCH_IMPLEMENTATIONS = frozenset({"auto", "symmetric_union_exact", "cartesian"})
# Target scratch memory budget per bounded-memory symmetric union lane chunk.
_SYMMETRIC_UNION_TARGET_BYTES = 64 * 1024 * 1024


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


def _symmetric_union_candidates_and_first_keys(
    xmin: torch.Tensor,
    xmax: torch.Tensor,
    *,
    grid: int,
    candidate_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 2*M symmetric endpoint candidates and their earliest Cartesian visit keys.

    Inspired by REAL-Q's exact endpoint-union reduction: every pair ``(i, j)`` in
    the lexicographic Cartesian scan evaluates::

        max(abs((1.0 - i / grid) * xmin), (1.0 - j / grid) * xmax)

    which always equals one of its two operands. Each returned candidate carries
    its smallest lexicographic visit key ``i * M + j`` (or ``M * M`` when
    unreachable for that lane), preserving strict-``<`` earliest-winner tie
    semantics for all finite ``xmin`` / ``xmax``, including one-sided and zero
    lanes.
    """
    fac = [1.0 - i / grid for i in range(candidate_count)]
    # Keep the exact scalar-first multiply and post-multiply abs order of the
    # legacy Cartesian loop so native-dtype rounding and signed zero match.
    neg_candidates = torch.stack([torch.abs(f * xmin) for f in fac], dim=0)
    pos_candidates = torch.stack([f * xmax for f in fac], dim=0)

    sentinel = candidate_count * candidate_count
    neg_keys = torch.full(
        neg_candidates.shape, sentinel, dtype=torch.long, device=xmin.device
    )
    pos_keys = torch.full(
        pos_candidates.shape, sentinel, dtype=torch.long, device=xmin.device
    )
    idx = torch.arange(candidate_count, dtype=torch.long, device=xmin.device).reshape(
        (candidate_count,) + (1,) * xmin.ndim
    )

    # First j with pos[j] <= neg[i] gives the earliest visit (i, j) for neg[i].
    for j in range(candidate_count):
        eligible = pos_candidates[j].unsqueeze(0) <= neg_candidates
        unassigned = neg_keys == sentinel
        visit_keys = idx * candidate_count + j
        neg_keys = torch.where(eligible & unassigned, visit_keys, neg_keys)

    # First i with neg[i] <= pos[j] gives the earliest visit (i, j) for pos[j].
    for i in range(candidate_count):
        eligible = neg_candidates[i].unsqueeze(0) <= pos_candidates
        unassigned = pos_keys == sentinel
        visit_keys = i * candidate_count + idx
        pos_keys = torch.where(eligible & unassigned, visit_keys, pos_keys)

    return (
        torch.cat([neg_candidates, pos_candidates], dim=0),
        torch.cat([neg_keys, pos_keys], dim=0),
    )


def _symmetric_union_error(
    x_lanes: torch.Tensor,
    scales: torch.Tensor,
    *,
    maxq: torch.Tensor,
    norm: float,
) -> torch.Tensor:
    """Evaluate exact legacy QDQ + Lp error on ``x_lanes`` with broadcast scales.

    ``x_lanes`` has shape ``[..., width]`` and ``scales`` broadcasts to ``[..., 1]``.
    """
    q = sym_quant_dequant(x_lanes, scales.unsqueeze(-1), maxq)
    q = q - x_lanes
    q.abs_()
    q.pow_(norm)
    return torch.sum(q, -1)


def _search_clip_scales_symmetric_union(
    x_lanes: torch.Tensor,
    xmin_lanes: torch.Tensor,
    xmax_lanes: torch.Tensor,
    *,
    maxq: torch.Tensor,
    norm: float,
    grid: int,
    candidate_count: int,
    chunk: int,
    best_dtype: torch.dtype,
    target_bytes: int = _SYMMETRIC_UNION_TARGET_BYTES,
) -> torch.Tensor:
    """Bounded-memory exact symmetric clip-scale search over reachable endpoints.

    Scores only reachable ``(candidate, lane)`` pairs (``first_key < M * M``)
    and selects the exact lexicographic minimum in ``(error, first_key)`` among
    finite errors, falling back to the unclipped symmetric scale when every
    reachable candidate overflows to ``+inf`` or ``NaN``.
    """
    n_lanes, width = x_lanes.shape
    initial_scale = (
        torch.maximum(torch.abs(xmin_lanes), xmax_lanes).clamp(min=1e-5) / maxq
    )
    if n_lanes == 0 or candidate_count <= 0:
        return initial_scale

    cand_batch = max(1, min(int(chunk), 2 * candidate_count))
    # Bound working memory for batched QDQ tensors (~3x tensor size for q, tmp, out).
    bytes_per_lane = max(
        1, width * max(x_lanes.element_size(), initial_scale.element_size()) * 3
    )
    lane_chunk = max(
        1, min(n_lanes, target_bytes // max(1, cand_batch * bytes_per_lane))
    )

    sentinel = candidate_count * candidate_count
    result_scale = initial_scale.clone()

    for lane_start in range(0, n_lanes, lane_chunk):
        lane_end = min(n_lanes, lane_start + lane_chunk)
        x_c = x_lanes[lane_start:lane_end]
        xmin_c = xmin_lanes[lane_start:lane_end]
        xmax_c = xmax_lanes[lane_start:lane_end]
        n_c = lane_end - lane_start

        candidates, first_keys = _symmetric_union_candidates_and_first_keys(
            xmin_c,
            xmax_c,
            grid=grid,
            candidate_count=candidate_count,
        )
        valid = first_keys < sentinel  # [2M, n_c]
        lane_counts = valid.sum(dim=0)  # [n_c]

        # Sort lanes by reachable-candidate count descending so every candidate
        # slot r is reachable on an exact contiguous lane prefix [0 : row_active[r]].
        lane_perm = lane_counts.argsort(descending=True)
        x_s = x_c.index_select(0, lane_perm)
        cand_s = candidates.index_select(1, lane_perm)
        fk_s = first_keys.index_select(1, lane_perm)

        # Sort each lane's candidates by earliest Cartesian visit key ascending.
        # Reachable candidates (key < sentinel) pack tightly at rows 0..k_l-1.
        cand_order = fk_s.argsort(dim=0)
        packed_scales = cand_s.gather(0, cand_order).clamp(min=1e-5) / maxq
        packed_fk = fk_s.gather(0, cand_order)
        row_active = (packed_fk < sentinel).sum(dim=1).tolist()

        best_err = torch.full((n_c,), float("inf"), device=x_c.device, dtype=best_dtype)
        best_key = torch.full((n_c,), sentinel, device=x_c.device, dtype=torch.long)
        best_scale = result_scale[lane_start:lane_end].index_select(0, lane_perm)

        # Group consecutive rows that share the same reachable lane prefix
        # length into vectorized batches of up to cand_batch; ZERO unreachable
        # (candidate, lane) pairs are ever scored.
        r = 0
        n_rows = len(row_active)
        while r < n_rows:
            n_act = row_active[r]
            if n_act == 0:
                break
            r_end = r + 1
            while (
                r_end < n_rows
                and (r_end - r) < cand_batch
                and row_active[r_end] == n_act
            ):
                r_end += 1

            sc_b = packed_scales[r:r_end, :n_act]  # [B, n_act]
            fk_b = packed_fk[r:r_end, :n_act]  # [B, n_act]
            err_b = _symmetric_union_error(
                x_s[:n_act].unsqueeze(0), sc_b, maxq=maxq, norm=norm
            ).to(best_dtype)  # [B, n_act]

            if r_end - r == 1:
                batch_min_err = err_b[0]
                win_key = fk_b[0]
                win_scale = sc_b[0]
            else:
                finite_b = err_b < float("inf")
                elig_err = torch.where(
                    finite_b, err_b, torch.full_like(err_b, float("inf"))
                )
                batch_min_err = elig_err.amin(dim=0)
                tied = finite_b & (err_b == batch_min_err.unsqueeze(0))
                tie_keys = torch.where(
                    tied, fk_b, torch.full_like(fk_b, sentinel)
                )
                winner_pos = tie_keys.argmin(dim=0)
                win_key = tie_keys.gather(0, winner_pos.unsqueeze(0)).squeeze(0)
                win_scale = sc_b.gather(0, winner_pos.unsqueeze(0)).squeeze(0)

            cur_err = best_err[:n_act]
            cur_key = best_key[:n_act]
            better = batch_min_err < cur_err
            tie_earlier = (
                (batch_min_err == cur_err)
                & (batch_min_err < float("inf"))
                & (win_key < cur_key)
            )
            take = better | tie_earlier
            torch.where(take, batch_min_err, cur_err, out=cur_err)
            torch.where(take, win_key, cur_key, out=cur_key)
            torch.where(take, win_scale, best_scale[:n_act], out=best_scale[:n_act])
            r = r_end

        result_scale[lane_start:lane_end].scatter_(0, lane_perm, best_scale)

    return result_scale


def compute_rtn_quant_stats(
    weight_fp: torch.Tensor,
    q_weight: torch.Tensor,
    qint: torch.Tensor,
    quantizer: "WeightQuantizer",
) -> dict[str, Any]:
    """Compute exact per-linear RTN quantization diagnostics.

    Returns floor-hit counts (groups selecting the minimum grid scale),
    integer-code histogram, zero fraction, lowest-code fraction, and FP64
    squared error / energy terms for exact projection-level and aggregate NMSE.
    """
    w_fp64 = weight_fp.detach().to(torch.float64)
    q_fp64 = q_weight.detach().to(torch.float64)
    diff = q_fp64 - w_fp64
    mse_num = float((diff * diff).sum().item())
    energy_den = float((w_fp64 * w_fp64).sum().item())

    bits = int(quantizer.bits)
    sym = bool(quantizer.sym)
    minq, maxq = get_minq_maxq(bits, sym)
    minq_i = int(minq.item() if torch.is_tensor(minq) else minq)
    maxq_i = int(maxq.item() if torch.is_tensor(maxq) else maxq)

    codes = qint.detach().to(torch.int64).reshape(-1)
    n_weights = int(codes.numel())
    shifted = (codes - minq_i).clamp(0, maxq_i - minq_i)
    counts = torch.bincount(shifted, minlength=maxq_i - minq_i + 1).tolist()
    code_hist = {str(minq_i + idx): int(cnt) for idx, cnt in enumerate(counts)}
    zero_count = int(code_hist.get("0", 0))
    lowest_count = int(code_hist.get(str(minq_i), 0))

    scale = quantizer.scale.detach()
    total_groups = int(scale.numel())
    floor_hits = 0
    clamp_floor_hits = 0
    if sym:
        maxq_dev = quantizer.maxq.to(device=scale.device)
        clamp_scale = (
            torch.tensor(1e-5, device=scale.device, dtype=scale.dtype) / maxq_dev
        )
        clamp_floor_hits = int(scale.eq(clamp_scale).sum().item())

        if _coerce_clip_scale_search(quantizer):
            t = int(float(quantizer.maxshrink) * int(quantizer.grid))
            if t > 0:
                fac_last = 1.0 - (t - 1) / int(quantizer.grid)
                gs = int(getattr(quantizer, "weight_groupsize", -1) or -1)
                w_fit = weight_fp.detach().to(device=scale.device, dtype=scale.dtype)
                if gs > 0 and w_fit.dim() == 2 and w_fit.shape[-1] % gs == 0:
                    x_g = w_fit.reshape(
                        w_fit.shape[0], w_fit.shape[1] // gs, gs
                    )
                    xmin = torch.amin(x_g, dim=-1)
                    xmax = torch.amax(x_g, dim=-1)
                    min_s = (
                        torch.maximum(torch.abs(fac_last * xmin), fac_last * xmax)
                        .clamp(min=1e-5)
                        / maxq_dev
                    )
                    if min_s.shape == scale.shape:
                        floor_hits = int(scale.eq(min_s.to(scale.dtype)).sum().item())
                elif gs <= 0:
                    x_flat = w_fit.flatten(1)
                    zero_ref = torch.zeros(
                        x_flat.shape[0], device=x_flat.device, dtype=x_flat.dtype
                    )
                    xmin = torch.minimum(x_flat.min(1)[0], zero_ref)
                    xmax = torch.maximum(x_flat.max(1)[0], zero_ref)
                    min_s = (
                        torch.maximum(torch.abs(fac_last * xmin), fac_last * xmax)
                        .clamp(min=1e-5)
                        / maxq_dev
                    ).reshape(scale.shape)
                    floor_hits = int(scale.eq(min_s.to(scale.dtype)).sum().item())

    return {
        "total_weights": n_weights,
        "total_groups": total_groups,
        "floor_hit_groups": floor_hits,
        "floor_hit_fraction": (floor_hits / total_groups) if total_groups else 0.0,
        "clamp_floor_groups": clamp_floor_hits,
        "code_histogram": code_hist,
        "zero_count": zero_count,
        "zero_fraction": (zero_count / n_weights) if n_weights else 0.0,
        "lowest_code": minq_i,
        "lowest_code_count": lowest_count,
        "lowest_code_fraction": (lowest_count / n_weights) if n_weights else 0.0,
        "mse_num": mse_num,
        "energy_den": energy_den,
        "nmse": (mse_num / energy_den) if energy_den > 0.0 else 0.0,
        "fit_dtype": str(weight_fp.dtype),
        "clip_search_backend": getattr(quantizer, "last_clip_search_impl", "none"),
    }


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

    Clip search runs in the weight's native dtype (no FP32 upcast). Candidates
    may be evaluated via the bounded-memory exact symmetric endpoint-union
    search (``clip_search_impl='auto'`` or ``'symmetric_union_exact'``) or the
    chunked Cartesian oracle (``'cartesian'``), staying bit-exact with the
    serial nested ``(i, j)`` order.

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
        self.clip_search_impl = "auto"
        self.last_clip_search_impl = "none"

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
        clip_search_impl: str = "auto",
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
            clip_scale_search_chunk: Number of candidates evaluated together.
                Arithmetic stays in the weight dtype (no FP32 upcast); results
                are bit-exact with the serial nested loops.
            clip_search_impl: ``'auto'`` (exact symmetric union when eligible,
                else Cartesian fallback), ``'symmetric_union_exact'``, or
                ``'cartesian'`` (oracle).
        """
        impl = str(clip_search_impl).strip().lower()
        if impl not in CLIP_SEARCH_IMPLEMENTATIONS:
            raise ValueError(
                "clip_search_impl must be one of "
                f"{sorted(CLIP_SEARCH_IMPLEMENTATIONS)}; got {clip_search_impl!r}."
            )
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.clip_scale_search = bool(clip_scale_search)
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.weight_groupsize = weight_groupsize
        self.clip_scale_search_chunk = max(1, int(clip_scale_search_chunk))
        self.clip_search_impl = impl
        self.last_clip_search_impl = "none"
        if sym:
            self.maxq = torch.tensor(2 ** (bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2**bits - 1)

    def _can_use_symmetric_union(self, x: torch.Tensor) -> bool:
        """Return True when the exact symmetric endpoint-union backend applies."""
        impl = str(getattr(self, "clip_search_impl", "auto")).strip().lower()
        if impl not in ("auto", "symmetric_union_exact"):
            return False
        if not self.clip_scale_search or not self.sym:
            return False
        if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return False
        if (
            not isinstance(self.grid, int)
            or isinstance(self.grid, bool)
            or self.grid <= 0
            or not isinstance(self.maxshrink, (int, float))
            or isinstance(self.maxshrink, bool)
            or not math.isfinite(float(self.maxshrink))
            or not (0.0 < float(self.maxshrink) <= 1.0)
            or int(self.maxshrink * self.grid) <= 0
        ):
            return False
        return bool(torch.isfinite(x).all())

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

        self.last_clip_search_impl = "none"
        if self.clip_scale_search:
            if self._can_use_symmetric_union(x):
                n_out, n_grp, grp_w = x.shape
                selected = _search_clip_scales_symmetric_union(
                    x.reshape(n_out * n_grp, grp_w),
                    xmin.reshape(n_out * n_grp),
                    xmax.reshape(n_out * n_grp),
                    maxq=self.maxq,
                    norm=self.norm,
                    grid=self.grid,
                    candidate_count=int(self.maxshrink * self.grid),
                    chunk=max(1, int(getattr(self, "clip_scale_search_chunk", 16))),
                    best_dtype=x.dtype,
                )
                self.scale = selected.reshape(init_shape[:-1] + (-1,)).contiguous()
                self.zero = torch.zeros_like(self.scale)
                self.g_idx = None
                self.last_clip_search_impl = "symmetric_union_exact"
                return
            self.scale = self.scale.repeat(1, 1, self.weight_groupsize)
            self.zero = self.zero.repeat(1, 1, self.weight_groupsize)
            self._search_clip_scales_groupwise(x, xmin, xmax)
            self.last_clip_search_impl = "cartesian"
            self.scale = self.scale[..., 0].reshape(init_shape[:-1] + (-1,)).contiguous()
            self.zero = self.zero[..., 0].reshape(init_shape[:-1] + (-1,)).contiguous()
            self.g_idx = None
            return

        # Every column of a group shares its parameters: keep one per group
        # (``[out, n_groups]``; contiguous groups need no ``g_idx``).
        self.scale = self.scale[..., 0].reshape(init_shape[:-1] + (-1,)).contiguous()
        self.zero = self.zero[..., 0].reshape(init_shape[:-1] + (-1,)).contiguous()
        self.g_idx = None

    def _search_clip_scales_groupwise(self, x, xmin, xmax) -> None:
        """Shrink xmin/xmax on a grid; keep the lowest ``|q-x|**norm`` scales.

        Chunked over ``(i, j)`` in native dtype; bit-exact with nested loops.
        Kept as the exact oracle and asymmetric / non-finite fallback.
        """
        t = int(self.maxshrink * self.grid)
        if t <= 0:
            return
        chunk = max(1, int(getattr(self, "clip_scale_search_chunk", 16)))
        best = torch.full(
            [x.shape[0], x.shape[1]], float("inf"), device=x.device
        ).type_as(x)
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
            xmin1 = torch.stack([fac[i] * xmin for i, j in batch], dim=0)
            xmax1 = torch.stack([fac[j] * xmax for i, j in batch], dim=0)

            if self.sym:
                scale1 = (
                    torch.maximum(torch.abs(xmin1), xmax1).clamp(min=1e-5) / self.maxq
                )
                zero1 = torch.zeros_like(scale1)
            else:
                scale1 = (xmax1 - xmin1) / self.maxq
                zero1 = torch.round(-xmin1 / scale1)

            scale_full = scale1.repeat(1, 1, 1, self.weight_groupsize)
            zero_full = zero1.repeat(1, 1, 1, self.weight_groupsize)
            # x: [O, G, g], scales: [N, O, G, g]
            x_b = x.unsqueeze(0)
            if self.sym:
                q = sym_quant_dequant(x_b, scale_full, self.maxq)
            else:
                q = asym_quant_dequant(x_b, scale_full, zero_full, self.maxq)

            q = q - x_b
            q.abs_()
            q.pow_(self.norm)
            err = torch.sum(q, -1)  # [N, O, G]
            err_safe = torch.where(
                torch.isnan(err), torch.full_like(err, float("inf")), err
            )
            chunk_best, chunk_idx = err_safe.min(dim=0)  # [O, G]
            improved = chunk_best < best
            if torch.any(improved):
                best[improved] = chunk_best[improved]
                pick = chunk_idx[improved]
                oi = oo[improved]
                gi = gg[improved]
                self.scale[improved] = scale_full[pick, oi, gi]
                self.zero[improved] = zero_full[pick, oi, gi]

    def find_params(self, x) -> None:
        """
        Fit ``scale`` / ``zero`` from a floating-point weight tensor.

        Args:
            x: Weight values (typically ``[out_features, in_features]``).
                No-op when ``bits == 16``.
        """
        self.clip_scale_search = _coerce_clip_scale_search(self)
        if self.bits == 16:
            self.last_clip_search_impl = "none"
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

        self.last_clip_search_impl = "none"
        if self.clip_scale_search:
            if self._can_use_symmetric_union(x):
                self.scale = _search_clip_scales_symmetric_union(
                    x,
                    xmin,
                    xmax,
                    maxq=self.maxq,
                    norm=self.norm,
                    grid=self.grid,
                    candidate_count=int(self.maxshrink * self.grid),
                    chunk=max(1, int(getattr(self, "clip_scale_search_chunk", 16))),
                    best_dtype=torch.float32,
                )
                self.zero = torch.zeros_like(self.scale)
                self.last_clip_search_impl = "symmetric_union_exact"
            else:
                self._search_clip_scales(x, xmin, xmax)
                self.last_clip_search_impl = "cartesian"

        if not self.perchannel:
            rows = shape[0]
            self.scale = self.scale.repeat(rows)
            self.zero = self.zero.repeat(rows)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)

    def _search_clip_scales(self, x, xmin, xmax) -> None:
        """Shrink xmin/xmax on a grid; keep the lowest ``|q-x|**norm`` scales.

        Chunked over ``(i, j)`` in native dtype; bit-exact with nested loops.
        Kept as the exact oracle and asymmetric / non-finite fallback.
        """
        t = int(self.maxshrink * self.grid)
        if t <= 0:
            return
        chunk = max(1, int(getattr(self, "clip_scale_search_chunk", 16)))
        # Match nested: ``best`` is fp32 ``inf`` (default dtype of ``torch.full``).
        best = torch.full([x.shape[0]], float("inf"), device=x.device)
        fac = [1.0 - i / self.grid for i in range(t)]
        pairs = [(i, j) for i in range(t) for j in range(t)]
        n_out = x.shape[0]
        out_idx = torch.arange(n_out, device=x.device)

        for start in range(0, len(pairs), chunk):
            batch = pairs[start : start + chunk]
            xmin1 = torch.stack([fac[i] * xmin for i, j in batch], dim=0)
            xmax1 = torch.stack([fac[j] * xmax for i, j in batch], dim=0)

            if self.sym:
                scale1 = (
                    torch.maximum(torch.abs(xmin1), xmax1).clamp(min=1e-5) / self.maxq
                )
                zero1 = torch.zeros_like(scale1)
                q = sym_quant_dequant(x.unsqueeze(0), scale1.unsqueeze(-1), self.maxq)
            else:
                scale1 = (xmax1 - xmin1) / self.maxq
                zero1 = torch.round(-xmin1 / scale1)
                q = asym_quant_dequant(
                    x.unsqueeze(0),
                    scale1.unsqueeze(-1),
                    zero1.unsqueeze(-1),
                    self.maxq,
                )

            # Same reduction as nested in-place abs/pow/sum over the in-dim.
            q = q - x.unsqueeze(0)
            q.abs_()
            q.pow_(self.norm)
            err = torch.sum(q, -1)  # [N, O]
            err_safe = torch.where(
                torch.isnan(err), torch.full_like(err, float("inf")), err
            )
            chunk_best, chunk_idx = err_safe.min(dim=0)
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
    quantizer = copy.deepcopy(template)
    quantizer.weight_groupsize = int(groupsize)
    quantizer.scale = group_scale
    quantizer.zero = group_zero
    if "g_idx" not in quantizer._buffers:
        # Quantizers unpickled from releases without the buffer.
        quantizer.register_buffer("g_idx", None)
    quantizer.g_idx = None if g_idx is None else index.clone()
    return quantizer
