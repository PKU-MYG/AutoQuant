"""Activation checkpoints stream through a bounded staging buffer.

Before, saving a device-resident bank copied all of it to host memory for
``torch.save`` and resuming materialized every saved tensor again with
``torch.load``. The tensor-stream format writes and restores through one
reused buffer of at most ``chunk_bytes`` (or one leading-dimension row).
Staging is measured with a dispatch-mode allocation tracker on CPU; tensors
that cannot be read in place (non-contiguous here, device-resident in real
runs) take the staging path. CUDA banks are exercised only by the
CUDA-marked test.

Runs on CPU; no download.
"""

from __future__ import annotations

import pytest
import torch

from auto_quant.modeling.resume_checkpoints import ActivationCheckpoint
from auto_quant.utils import tensor_stream
from _hardware import requires_cuda
from _memory import LiveTensorBytes

CHUNK = 4096


def _bank(rows=64, seq=8, hidden=32, dtype=torch.bfloat16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, seq, hidden, generator=generator).to(dtype)


def test_round_trip_keeps_values_dtypes_and_header(tmp_path):
    tensors = {
        "bank": _bank(),
        "fp32": torch.randn(5, 3),
        "scalar": torch.tensor(2.5),
        "empty": torch.zeros(0, 4),
        "ints": torch.arange(10, dtype=torch.int64),
        "skipped": None,
    }
    path = tmp_path / "t.bin"
    tensor_stream.write_tensor_file(path, {"layer": 3, "ids": [1, 2]}, tensors, chunk_bytes=CHUNK)
    meta = tensor_stream.read_tensor_meta(path)
    assert meta["header"] == {"layer": 3, "ids": [1, 2]}
    assert tensor_stream.tensor_spec(meta, "skipped") is None
    tensor_stream.verify_tensor_file(path, meta, chunk_bytes=CHUNK)
    for name, tensor in tensors.items():
        if tensor is None:
            continue
        loaded = tensor_stream.read_tensor(path, meta, name, chunk_bytes=CHUNK)
        assert loaded.dtype == tensor.dtype and torch.equal(loaded, tensor), name


def test_saving_a_non_resident_bank_stages_one_chunk(tmp_path):
    bank = _bank(rows=128).transpose(1, 2)  # not readable in place
    assert not bank.is_contiguous()
    row_bytes = bank[0].numel() * bank.element_size()
    with LiveTensorBytes() as mem:
        tensor_stream.write_tensor_file(tmp_path / "t.bin", {}, {"inps": bank}, chunk_bytes=CHUNK)
    staging = max(CHUNK // row_bytes, 1) * row_bytes
    assert mem.peak <= staging, (mem.peak, staging)
    assert bank.numel() * bank.element_size() >= 16 * staging  # a full copy would be far larger
    meta = tensor_stream.read_tensor_meta(tmp_path / "t.bin")
    assert torch.equal(tensor_stream.read_tensor(tmp_path / "t.bin", meta, "inps"), bank)


def test_contiguous_cpu_banks_are_written_in_place(tmp_path):
    bank = _bank(rows=64)
    with LiveTensorBytes() as mem:
        tensor_stream.write_tensor_file(tmp_path / "t.bin", {}, {"inps": bank}, chunk_bytes=CHUNK)
    assert mem.peak == 0


def test_restore_reads_into_the_bank_through_one_chunk(tmp_path):
    bank = _bank(rows=64)
    path = tmp_path / "t.bin"
    tensor_stream.write_tensor_file(path, {"layer_index": 0}, {"inps": bank}, chunk_bytes=CHUNK)
    dest = torch.zeros_like(bank)
    row_bytes = bank[0].numel() * bank.element_size()
    ckpt = ActivationCheckpoint.open(path)
    with LiveTensorBytes() as mem:
        ckpt.copy_into_("inps", dest, chunk_bytes=CHUNK)
    assert torch.equal(dest, bank)
    assert mem.peak <= max(CHUNK // row_bytes, 1) * row_bytes

    # The legacy torch.save path materializes the whole saved tensor.
    legacy = tmp_path / "legacy.pt"
    torch.save({"inps": bank}, legacy)
    with LiveTensorBytes() as mem:
        dest.copy_(torch.load(legacy, weights_only=True)["inps"])
    assert mem.peak >= bank.numel() * bank.element_size()


def test_a_row_larger_than_the_budget_is_staged_alone(tmp_path):
    bank = _bank(rows=4, seq=64, hidden=64).transpose(1, 2)
    row_bytes = bank[0].numel() * bank.element_size()
    assert row_bytes > CHUNK
    with LiveTensorBytes() as mem:
        tensor_stream.write_tensor_file(tmp_path / "t.bin", {}, {"inps": bank}, chunk_bytes=CHUNK)
    assert mem.peak <= row_bytes


@pytest.mark.parametrize("damage", ["truncate", "append", "footer"])
def test_incomplete_files_are_rejected(tmp_path, damage):
    path = tmp_path / "t.bin"
    tensor_stream.write_tensor_file(path, {}, {"inps": _bank(rows=4)}, chunk_bytes=CHUNK)
    data = path.read_bytes()
    if damage == "truncate":
        path.write_bytes(data[: len(data) // 2])
    elif damage == "append":
        path.write_bytes(data + b"\0")
    else:
        path.write_bytes(data[:-4] + b"XXXX")
    with pytest.raises(tensor_stream.TensorFileError):
        tensor_stream.read_tensor_meta(path)


def test_corrupt_data_fails_its_checksum(tmp_path):
    path = tmp_path / "t.bin"
    tensor_stream.write_tensor_file(path, {}, {"inps": _bank(rows=4)}, chunk_bytes=CHUNK)
    data = bytearray(path.read_bytes())
    data[100] ^= 0x01
    path.write_bytes(bytes(data))
    meta = tensor_stream.read_tensor_meta(path)  # the footer is intact
    with pytest.raises(tensor_stream.TensorFileError, match="checksum"):
        tensor_stream.verify_tensor_file(path, meta, chunk_bytes=CHUNK)


def test_failed_write_publishes_nothing(tmp_path, monkeypatch):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(tensor_stream, "_write_tensor", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        tensor_stream.write_tensor_file(tmp_path / "t.bin", {}, {"inps": _bank(rows=4)}, chunk_bytes=CHUNK)
    assert list(tmp_path.iterdir()) == []


@requires_cuda
def test_cuda_bank_staging_is_bounded(tmp_path):
    """Host staging for a CUDA bank stays within one chunk (unverified without CUDA)."""
    bank = _bank(rows=256).cuda()
    row_bytes = bank[0].numel() * bank.element_size()
    with LiveTensorBytes() as mem:
        tensor_stream.write_tensor_file(tmp_path / "t.bin", {}, {"inps": bank}, chunk_bytes=CHUNK)
    assert mem.peak <= max(CHUNK // row_bytes, 1) * row_bytes
    dest = torch.empty_like(bank)
    meta = tensor_stream.read_tensor_meta(tmp_path / "t.bin")
    tensor_stream.read_tensor_into_(tmp_path / "t.bin", meta, "inps", dest, chunk_bytes=CHUNK)
    assert torch.equal(dest, bank)
