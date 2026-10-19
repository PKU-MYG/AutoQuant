"""Single-file tensor checkpoints written and read in bounded chunks.

``torch.save`` needs every tensor as one CPU object, so saving a GPU-resident
activation bank copied the whole bank to host memory first, and
``torch.load`` materialized whole tensors again on restore. This format
streams tensors through a staging buffer of at most ``chunk_bytes`` (or one
leading-dimension row, if larger) in both directions.

Layout::

    [tensor data, each tensor C-contiguous and 64-byte aligned]
    [JSON metadata, UTF-8]
    [8-byte little-endian metadata length][8-byte magic]

The metadata holds a caller-defined ``header`` plus, per tensor, its dtype,
shape, offset, byte count and CRC32. The footer is written last, so a file
without a valid footer (or with a size that does not match it) is
incomplete.
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Mapping, Optional

import torch

from auto_quant.utils.atomic_io import atomic_write

_MAGIC = b"AQTSTRM1"
_FOOTER = struct.Struct("<Q8s")
_ALIGN = 64
FORMAT = "autoquant-tensor-stream-v1"


class TensorFileError(RuntimeError):
    """The file is not a complete, readable tensor-stream file."""


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _parse_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise TensorFileError(f"unknown dtype {name!r}")
    return dtype


def _nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _rows(tensor: torch.Tensor) -> torch.Tensor:
    """View with a leading row dimension (0-dim tensors become one row)."""
    return tensor.reshape(1) if tensor.dim() == 0 else tensor


def _rows_per_chunk(rows: torch.Tensor, chunk_bytes: int) -> int:
    row_bytes = max(1, _nbytes(rows[0])) if rows.shape[0] else 1
    return max(1, int(chunk_bytes) // row_bytes)


def _byte_view(tensor: torch.Tensor) -> memoryview:
    """Writable / readable byte view of a contiguous CPU tensor."""
    return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())


def _write_tensor(handle, tensor: torch.Tensor, chunk_bytes: int) -> int:
    rows = _rows(tensor.detach())
    crc = 0
    if rows.numel() == 0:
        return crc
    step = _rows_per_chunk(rows, chunk_bytes)
    direct = rows.device.type == "cpu" and rows.is_contiguous()
    staging = None
    if not direct:
        staging = torch.empty((min(step, rows.shape[0]),) + tuple(rows.shape[1:]), dtype=rows.dtype)
    for start in range(0, rows.shape[0], step):
        part = rows[start : start + step]
        if not direct:
            part = staging[: part.shape[0]].copy_(part)
        view = _byte_view(part)
        crc = zlib.crc32(view, crc)
        handle.write(view)
    return crc


def _pad(handle, written: int) -> int:
    pad = (-written) % _ALIGN
    if pad:
        handle.write(b"\0" * pad)
    return written + pad


def write_tensor_file(
    path: str | Path,
    header: Mapping,
    tensors: Mapping[str, Optional[torch.Tensor]],
    *,
    chunk_bytes: int,
    durable: bool = False,
) -> dict:
    """Atomically write ``tensors`` (``None`` entries are skipped) with ``header``.

    Tensors may live on any device; non-CPU or non-contiguous tensors are
    staged through a CPU buffer of at most ``chunk_bytes`` (or one row).
    Returns the metadata written to the footer.
    """
    entries = []
    offset = 0
    with atomic_write(path, durable=durable) as handle:
        for name, tensor in tensors.items():
            if tensor is None:
                continue
            crc = _write_tensor(handle, tensor, chunk_bytes)
            nbytes = _nbytes(tensor)
            entries.append(
                {
                    "name": name,
                    "dtype": _dtype_name(tensor.dtype),
                    "shape": list(tensor.shape),
                    "offset": offset,
                    "nbytes": nbytes,
                    "crc32": crc,
                }
            )
            offset = _pad(handle, offset + nbytes)
        meta = {"format": FORMAT, "header": dict(header), "tensors": entries, "data_bytes": offset}
        blob = json.dumps(meta, sort_keys=True).encode("utf-8")
        handle.write(blob)
        handle.write(_FOOTER.pack(len(blob), _MAGIC))
    return meta


def read_tensor_meta(path: str | Path) -> dict:
    """Return the metadata of a complete tensor-stream file (no tensor data is read)."""
    path = Path(path)
    try:
        size = path.stat().st_size
        with open(path, "rb") as handle:
            if size < _FOOTER.size:
                raise TensorFileError(f"{path} is too short to be a tensor-stream file")
            handle.seek(size - _FOOTER.size)
            length, magic = _FOOTER.unpack(handle.read(_FOOTER.size))
            if magic != _MAGIC:
                raise TensorFileError(f"{path} has no tensor-stream footer")
            if length > size - _FOOTER.size:
                raise TensorFileError(f"{path} has a corrupt footer")
            handle.seek(size - _FOOTER.size - length)
            meta = json.loads(handle.read(length).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise TensorFileError(f"cannot read {path}: {exc}") from exc
    if meta.get("format") != FORMAT:
        raise TensorFileError(f"{path} has format {meta.get('format')!r}, expected {FORMAT!r}")
    if meta.get("data_bytes", -1) + length + _FOOTER.size != size:
        raise TensorFileError(f"{path} is incomplete or has trailing data")
    return meta


def _entry(meta: dict, name: str) -> dict:
    for entry in meta["tensors"]:
        if entry["name"] == name:
            return entry
    raise KeyError(name)


def tensor_spec(meta: dict, name: str) -> Optional[tuple[tuple[int, ...], torch.dtype]]:
    """``(shape, dtype)`` of tensor ``name`` in ``meta``, or ``None`` if absent."""
    try:
        entry = _entry(meta, name)
    except KeyError:
        return None
    return tuple(entry["shape"]), _parse_dtype(entry["dtype"])


def _stream_rows(path: Path, meta: dict, name: str, chunk_bytes: int, rows_like: torch.Tensor):
    """Yield ``(start, cpu_rows)`` chunks of tensor ``name`` read into a reused buffer."""
    entry = _entry(meta, name)
    step = _rows_per_chunk(rows_like, chunk_bytes)
    total_rows = rows_like.shape[0]
    staging = torch.empty((min(step, total_rows),) + tuple(rows_like.shape[1:]), dtype=rows_like.dtype)
    with open(path, "rb") as handle:
        handle.seek(entry["offset"])
        for start in range(0, total_rows, step):
            part = staging[: min(step, total_rows - start)]
            view = _byte_view(part)
            if handle.readinto(view) != len(view):
                raise TensorFileError(f"{path}: tensor {name!r} is truncated")
            yield start, part


def verify_tensor_file(path: str | Path, meta: dict, *, chunk_bytes: int) -> None:
    """Check every tensor's CRC32 by streaming the data (no tensor is materialized)."""
    path = Path(path)
    for entry in meta["tensors"]:
        shape, dtype = tuple(entry["shape"]), _parse_dtype(entry["dtype"])
        rows_like = _rows(torch.empty(shape, dtype=dtype, device="meta"))
        crc = 0
        if rows_like.numel():
            for _, part in _stream_rows(path, meta, entry["name"], chunk_bytes, rows_like):
                crc = zlib.crc32(_byte_view(part), crc)
        if crc != entry["crc32"]:
            raise TensorFileError(f"{path}: tensor {entry['name']!r} fails its checksum")


def read_tensor_into_(
    path: str | Path, meta: dict, name: str, dest: torch.Tensor, *, chunk_bytes: int
) -> torch.Tensor:
    """Copy tensor ``name`` into ``dest`` (any device) through a bounded CPU buffer.

    ``dest`` must have the stored shape; the stored values are converted to
    ``dest.dtype`` chunk by chunk.
    """
    path = Path(path)
    shape, dtype = tensor_spec(meta, name) or ((), None)
    if dtype is None:
        raise KeyError(name)
    if tuple(dest.shape) != shape:
        raise ValueError(f"{path}: tensor {name!r} is shaped {shape}, destination {tuple(dest.shape)}")
    rows_dest = _rows(dest)
    rows_like = _rows(torch.empty(shape, dtype=dtype, device="meta"))
    if rows_like.numel():
        for start, part in _stream_rows(path, meta, name, chunk_bytes, rows_like):
            rows_dest[start : start + part.shape[0]].copy_(part)
    return dest


def read_tensor(path: str | Path, meta: dict, name: str, *, chunk_bytes: int = 64 * 2**20) -> torch.Tensor:
    """Materialize tensor ``name`` as a new CPU tensor."""
    shape, dtype = tensor_spec(meta, name) or ((), None)
    if dtype is None:
        raise KeyError(name)
    return read_tensor_into_(path, meta, name, torch.empty(shape, dtype=dtype), chunk_bytes=chunk_bytes)
