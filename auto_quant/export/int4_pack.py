"""Pack symmetric W4 fake-quant weights into uint8 int4 tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from auto_quant.kernels.requant import _recover_w_int


@dataclass(frozen=True)
class Int4LinearEntry:
    """One packed linear weight plus per-channel scale metadata."""

    shape: tuple[int, ...]
    packed: torch.Tensor
    scale: torch.Tensor
    sym: bool = True
    bits: int = 4


def recover_int_codes(weight: torch.Tensor, quantizer) -> torch.Tensor:
    """Recover integer quant codes from fake-quant ``weight`` and its quantizer."""
    return _recover_w_int(weight, quantizer).to(torch.int8)


def pack_sym_int4(qint: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values ``[-8, 7]`` into uint8 (two nibbles per byte).

    Layout: column-major pairs — even column in low nibble, odd in high nibble.
    """
    if qint.ndim != 2:
        raise ValueError(f"pack_sym_int4 expects rank-2 tensor, got shape {tuple(qint.shape)}")
    q = qint.to(torch.int16)
    q = q & 0x0F
    out_features, in_features = q.shape
    if in_features % 2 == 1:
        q = torch.nn.functional.pad(q, (0, 1))
    pairs = q.view(out_features, -1, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8)
    return packed.contiguous()


def unpack_sym_int4(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """Unpack uint8 packed tensor back to signed int4 codes ``[-8, 7]``."""
    p = packed.to(torch.int16)
    low = p & 0x0F
    high = (p >> 4) & 0x0F
    q = torch.stack([low, high], dim=-1).reshape(packed.shape[0], -1)[:, :in_features]
    q = torch.where(q >= 8, q - 16, q)
    return q.to(torch.int8)


def dequant_sym_int4(qint: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize symmetric int4 codes with per-channel ``scale``."""
    scale = scale.to(device=qint.device, dtype=torch.float32)
    return (qint.to(torch.float32) * scale).to(dtype)


def pack_linear_weight(weight: torch.Tensor, quantizer) -> Int4LinearEntry:
    """Pack one fake-quant linear weight into int4 + scale."""
    if not quantizer.sym:
        raise NotImplementedError("Only symmetric W4 packing is implemented.")
    qint = recover_int_codes(weight, quantizer)
    packed = pack_sym_int4(qint)
    scale = quantizer.scale.detach().cpu().to(torch.bfloat16)
    return Int4LinearEntry(
        shape=tuple(weight.shape),
        packed=packed.cpu(),
        scale=scale,
        sym=True,
        bits=int(quantizer.bits),
    )


def dequant_linear_entry(entry: Int4LinearEntry, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Reconstruct a dense weight matrix from a packed int4 entry."""
    out_features, in_features = entry.shape
    qint = unpack_sym_int4(entry.packed, in_features)
    return dequant_sym_int4(qint, entry.scale, dtype)


def entry_to_dict(entry: Int4LinearEntry) -> dict[str, Any]:
    return {
        "shape": list(entry.shape),
        "packed": entry.packed,
        "scale": entry.scale,
        "sym": entry.sym,
        "bits": entry.bits,
    }


def entry_from_dict(blob: dict[str, Any]) -> Int4LinearEntry:
    return Int4LinearEntry(
        shape=tuple(blob["shape"]),
        packed=blob["packed"],
        scale=blob["scale"],
        sym=bool(blob.get("sym", True)),
        bits=int(blob.get("bits", 4)),
    )
