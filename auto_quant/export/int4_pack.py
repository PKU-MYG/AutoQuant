"""Pack symmetric or asymmetric W4 fake-quant weights into uint8 tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from auto_quant.kernels.requant import _recover_w_int


@dataclass(frozen=True)
class Int4LinearEntry:
    """One packed linear weight plus scale and optional zero-point metadata.

    ``scale`` (bfloat16) and ``zero`` are per-channel ``[out, 1]``, compact
    group-wise ``[out, n_groups]`` (``group_size`` set; column ``c`` uses group
    ``g_idx[c]``, or ``c // group_size`` when ``g_idx`` is ``None``), or the
    per-element ``[out, in]`` layout of older packs. Symmetric entries store
    no zero points. Asymmetric ``zero`` is ``uint8`` when every zero point is
    an integer in ``[0, 255]`` and ``float32`` otherwise; loaders must treat it
    as a numeric tensor.
    """

    shape: tuple[int, ...]
    packed: torch.Tensor
    scale: torch.Tensor
    sym: bool = True
    bits: int = 4
    zero: torch.Tensor | None = None
    group_size: int | None = None
    g_idx: torch.Tensor | None = None


def recover_int_codes(weight: torch.Tensor, quantizer) -> torch.Tensor:
    """Recover integer quant codes from fake-quant ``weight`` and its quantizer."""
    return _recover_w_int(weight, quantizer).to(torch.int8)


def _pack_int4_nibbles(qint: torch.Tensor, function_name: str) -> torch.Tensor:
    if qint.ndim != 2:
        raise ValueError(
            f"{function_name} expects rank-2 tensor, got shape {tuple(qint.shape)}"
        )
    q = qint.to(torch.int16)
    q = q & 0x0F
    out_features, in_features = q.shape
    if in_features % 2 == 1:
        q = torch.nn.functional.pad(q, (0, 1))
    pairs = q.view(out_features, -1, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8)
    return packed.contiguous()


def pack_sym_int4(qint: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values ``[-8, 7]`` into uint8 nibbles."""
    return _pack_int4_nibbles(qint, "pack_sym_int4")


def pack_asym_int4(qint: torch.Tensor) -> torch.Tensor:
    """Pack unsigned int4 values ``[0, 15]`` into uint8 nibbles."""
    return _pack_int4_nibbles(qint, "pack_asym_int4")


def _unpack_int4_nibbles(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    p = packed.to(torch.int16)
    low = p & 0x0F
    high = (p >> 4) & 0x0F
    return torch.stack([low, high], dim=-1).reshape(
        packed.shape[0], -1
    )[:, :in_features]


def unpack_sym_int4(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """Unpack uint8 packed tensor back to signed int4 codes ``[-8, 7]``."""
    q = _unpack_int4_nibbles(packed, in_features)
    q = torch.where(q >= 8, q - 16, q)
    return q.to(torch.int8)


def unpack_asym_int4(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """Unpack uint8 packed tensor back to unsigned int4 codes ``[0, 15]``."""
    return _unpack_int4_nibbles(packed, in_features).to(torch.uint8)


def _entry_column_index(entry: Int4LinearEntry, in_features: int) -> torch.Tensor | None:
    """Column -> group map for compact group metadata (``None``: broadcasts as stored).

    A stored ``g_idx`` wins over the shape rule, as in
    :meth:`~auto_quant.kernels.quant_primitives.WeightQuantizer.group_index`.
    """
    if not entry.group_size:
        return None
    if entry.g_idx is not None:
        return entry.g_idx.to(torch.long)
    if entry.scale.shape[-1] in (1, in_features):
        return None
    return torch.arange(in_features) // int(entry.group_size)


def dequant_sym_int4(qint: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize symmetric int4 codes with per-channel ``scale``."""
    scale = scale.to(device=qint.device, dtype=torch.float32)
    return (qint.to(torch.float32) * scale).to(dtype)


def dequant_asym_int4(
    qint: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize asymmetric int4 codes with scale and zero-point metadata."""
    scale = scale.to(device=qint.device, dtype=torch.float32)
    zero = zero.to(device=qint.device, dtype=torch.float32)
    return ((qint.to(torch.float32) - zero) * scale).to(dtype)


def _zero_point_storage(zero: torch.Tensor) -> torch.Tensor:
    """Return asymmetric zero points in a dtype that keeps their values.

    Per-channel fits keep zero points inside the code range, so they stay
    compact ``uint8``. Group-wise fits do not clamp ``round(-xmin / scale)``:
    an all-positive group gets a negative zero point, and all-negative or
    constant groups can exceed 255. Those are stored as ``float32`` (exact for
    the fp32 / bf16 / fp16 values a quantizer holds); a ``uint8`` cast would
    wrap them and change every dequantized weight in the group.
    """
    zero = zero.detach().cpu().to(torch.float32)
    if not bool(torch.isfinite(zero).all()):
        raise ValueError("Asymmetric zero points must be finite.")
    fits_uint8 = bool(((zero == zero.round()) & (zero >= 0) & (zero <= 255)).all())
    return zero.to(torch.uint8) if fits_uint8 else zero


def _compact_group_metadata(quantizer, in_features: int):
    """``(scale, zero, group_size, g_idx)`` to store for ``quantizer``.

    Compact group quantizers are stored as they are (``g_idx`` only for
    non-contiguous act-order groups). Per-element metadata from older
    checkpoints is compacted when every contiguous column group shares one
    ``(scale, zero)``; otherwise it is stored per element unchanged.
    """
    scale, zero = quantizer.scale.detach(), quantizer.zero.detach()
    groupsize = int(getattr(quantizer, "weight_groupsize", -1) or -1)
    if groupsize <= 0 or scale.dim() != 2 or scale.shape[-1] == 1:
        return scale, zero, None, None
    if quantizer.group_index(in_features) is not None:
        g_idx = getattr(quantizer, "g_idx", None)
        if g_idx is not None:
            g_idx = g_idx.detach().cpu().to(torch.long)
            if torch.equal(g_idx, torch.arange(in_features) // groupsize):
                g_idx = None
            else:
                g_idx = g_idx.to(torch.int32)
        return scale, zero, groupsize, g_idx
    # Legacy per-element layout: compact only when it is exactly contiguous.
    first = torch.arange(0, in_features, groupsize)
    index = torch.arange(in_features) // groupsize
    group_scale, group_zero = scale[:, first], zero[:, first]
    if torch.equal(group_scale[:, index], scale) and torch.equal(group_zero[:, index], zero):
        return group_scale, group_zero, groupsize, None
    return scale, zero, None, None


def _check_codes_reproduce_weight(
    weight: torch.Tensor, qint: torch.Tensor, quantizer
) -> None:
    """Reject quantizer metadata that does not describe ``weight``'s grid.

    ``weight`` is already fake-quantized, so dequantizing its recovered codes
    with the same uncompressed scale / zero must reproduce it up to the weight
    dtype's rounding. A mismatch means the metadata is stale or incomplete,
    e.g. a grouped GPTQ checkpoint whose quantizer kept only the last group's
    parameters; packing it would silently corrupt the other groups.
    """
    w = weight.detach().float()
    scale, zero = quantizer.expanded_params(w.shape[-1], device=w.device)
    scale = scale.detach().to(torch.float32)
    codes = qint.to(device=w.device, dtype=torch.float32)
    if not quantizer.sym:
        codes = codes - zero.detach().to(torch.float32)
    err = (codes * scale - w).abs()
    eps = torch.finfo(weight.dtype).eps if weight.is_floating_point() else 0.0
    off_grid = err > 4 * eps * w.abs() + 1e-3 * scale.abs()
    if bool(off_grid.any()):
        raise ValueError(
            "Int4 packing: quantizer scale/zero do not reproduce the fake-quant "
            f"weight ({int(off_grid.sum())}/{w.numel()} values off grid, max abs "
            f"error {float(err.max()):.4g}). The quantizer metadata is stale or "
            "incomplete (for example a group-wise GPTQ checkpoint whose quantizer "
            "only kept the last group's scale); re-run quantization."
        )


def pack_linear_weight(weight: torch.Tensor, quantizer) -> Int4LinearEntry:
    """Pack one fake-quant linear weight into int4 plus quantization metadata."""
    if int(quantizer.bits) != 4:
        raise ValueError(
            f"Int4 packing requires a 4-bit quantizer, got {quantizer.bits} bits."
        )
    qint = recover_int_codes(weight, quantizer)
    _check_codes_reproduce_weight(weight, qint, quantizer)
    packed = pack_sym_int4(qint) if quantizer.sym else pack_asym_int4(qint)
    scale, zero, group_size, g_idx = _compact_group_metadata(quantizer, weight.shape[-1])
    return Int4LinearEntry(
        shape=tuple(weight.shape),
        packed=packed.cpu(),
        scale=scale.cpu().to(torch.bfloat16),
        sym=bool(quantizer.sym),
        bits=int(quantizer.bits),
        zero=None if quantizer.sym else _zero_point_storage(zero),
        group_size=group_size,
        g_idx=g_idx,
    )


def dequant_linear_entry(entry: Int4LinearEntry, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Reconstruct a dense weight matrix from a packed int4 entry."""
    out_features, in_features = entry.shape
    index = _entry_column_index(entry, in_features)
    scale = entry.scale if index is None else entry.scale[:, index]
    if entry.sym:
        qint = unpack_sym_int4(entry.packed, in_features)
        return dequant_sym_int4(qint, scale, dtype)
    if entry.zero is None:
        raise ValueError("Asymmetric int4 entry is missing zero-point metadata.")
    zero = entry.zero if index is None else entry.zero[:, index]
    qint = unpack_asym_int4(entry.packed, in_features)
    return dequant_asym_int4(qint, scale, zero, dtype)


def entry_to_dict(entry: Int4LinearEntry) -> dict[str, Any]:
    payload = {
        "shape": list(entry.shape),
        "packed": entry.packed,
        "scale": entry.scale,
        "sym": entry.sym,
        "bits": entry.bits,
    }
    if entry.zero is not None:
        payload["zero"] = entry.zero
    if entry.group_size is not None:
        payload["group_size"] = int(entry.group_size)
    if entry.g_idx is not None:
        payload["g_idx"] = entry.g_idx
    return payload


def entry_from_dict(blob: dict[str, Any]) -> Int4LinearEntry:
    group_size = blob.get("group_size")
    return Int4LinearEntry(
        shape=tuple(blob["shape"]),
        packed=blob["packed"],
        scale=blob["scale"],
        sym=bool(blob.get("sym", True)),
        bits=int(blob.get("bits", 4)),
        zero=blob.get("zero"),
        group_size=int(group_size) if group_size is not None else None,
        g_idx=blob.get("g_idx"),
    )
