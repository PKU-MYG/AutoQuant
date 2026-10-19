"""Symmetric and asymmetric packed-W4 round-trip tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch

from auto_quant.export.int4_pack import (
    Int4LinearEntry,
    dequant_linear_entry,
    entry_from_dict,
    entry_to_dict,
    pack_asym_int4,
    pack_linear_weight,
    unpack_asym_int4,
)
from auto_quant.export.int4_runtime import pack_model_from_layer_dir
from auto_quant.kernels.quant_primitives import WeightQuantizer


def test_unsigned_int4_nibble_round_trip_with_odd_columns():
    codes = torch.tensor(
        [[0, 1, 7, 8, 15], [15, 14, 9, 2, 0]],
        dtype=torch.uint8,
    )
    packed = pack_asym_int4(codes)

    assert packed.shape == (2, 3)
    assert torch.equal(unpack_asym_int4(packed, codes.shape[1]), codes)


def test_asymmetric_linear_entry_round_trip():
    weight = torch.tensor(
        [
            [-1.2, -0.7, 0.0, 0.4, 1.1],
            [-0.1, 0.2, 0.8, 1.3, 2.0],
        ],
        dtype=torch.float32,
    )
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=False)
    quantizer.find_params(weight)
    fake_quant, _, _ = quantizer.fake_quantize(weight)

    entry = pack_linear_weight(fake_quant, quantizer)
    restored = entry_from_dict(entry_to_dict(entry))
    reconstructed = dequant_linear_entry(restored, dtype=torch.float32)

    assert entry.sym is False
    assert entry.zero is not None
    assert entry.zero.dtype == torch.uint8
    assert torch.allclose(reconstructed, fake_quant, atol=5e-3, rtol=0)


def test_legacy_symmetric_entry_without_zero_still_loads():
    entry = Int4LinearEntry(
        shape=(1, 2),
        packed=torch.tensor([[0x1F]], dtype=torch.uint8),
        scale=torch.tensor([[0.5]], dtype=torch.bfloat16),
    )
    payload = entry_to_dict(entry)

    assert "zero" not in payload
    restored = entry_from_dict(payload)
    assert restored.sym is True
    assert restored.zero is None
    assert torch.equal(
        dequant_linear_entry(restored, dtype=torch.float32),
        torch.tensor([[-0.5, 0.5]]),
    )


def test_asymmetric_layer_checkpoint_serializes_zero_points():
    weight = torch.tensor([[-1.0, -0.25, 0.5, 1.0]], dtype=torch.float32)
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=False)
    quantizer.find_params(weight)
    fake_quant, _, _ = quantizer.fake_quantize(weight)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        source = root / "source"
        layers = source / "layers"
        output = root / "int4"
        layers.mkdir(parents=True)
        key = "model.layers.0.proj"
        torch.save(
            {
                "layer_index": 0,
                "block_prefix": "model.layers",
                "state_dict": {"proj.weight": fake_quant},
                "quantizers": {key: quantizer},
            },
            layers / "layer_0000.pt",
        )

        pack_model_from_layer_dir(source, output)

        shard = torch.load(
            output / "int4_0000.pt",
            map_location="cpu",
            weights_only=False,
        )
        manifest = json.loads((output / "int4_manifest.json").read_text())
        assert shard["entries"][key]["sym"] is False
        assert shard["entries"][key]["zero"].dtype == torch.uint8
        assert manifest["sym"] is False


def _groupwise_asym_quantizer(weight: torch.Tensor, groupsize: int) -> WeightQuantizer:
    quantizer = WeightQuantizer()
    quantizer.configure(
        4,
        perchannel=True,
        sym=False,
        clip_scale_search=False,
        weight_groupsize=groupsize,
    )
    quantizer.find_params(weight)
    return quantizer


@pytest.mark.parametrize(
    "group,expected_zero,stored_dtype",
    [
        ([1.0, 2.0], -15.0, torch.float32),  # all positive: negative zero point
        ([-20.0, -19.0], 300.0, torch.float32),  # all negative: above uint8
        ([-2.0, -1.0], 30.0, torch.uint8),  # all negative, still fits uint8
        ([-1.0, 2.0], 5.0, torch.uint8),  # mixed sign: inside the code range
        ([0.75, 0.75], None, torch.float32),  # constant: |zero| ~ 1e6
        ([0.0, 0.0], 7.0, torch.uint8),  # all zero: widened to [-1, 1]
    ],
    ids=["positive", "negative-wide", "negative", "mixed", "constant", "zeros"],
)
def test_groupwise_asymmetric_zero_points_round_trip(group, expected_zero, stored_dtype):
    weight = torch.tensor([group], dtype=torch.float32)
    quantizer = _groupwise_asym_quantizer(weight, groupsize=2)
    fake_quant, codes, _ = quantizer.fake_quantize(weight)
    if expected_zero is not None:
        assert torch.equal(quantizer.zero, torch.full_like(quantizer.zero, expected_zero))

    entry = entry_from_dict(entry_to_dict(pack_linear_weight(fake_quant, quantizer)))
    reconstructed = dequant_linear_entry(entry, dtype=torch.float32)

    # Zero points are stored exactly (no uint8 wrap-around).
    assert entry.zero.dtype == stored_dtype
    assert torch.equal(entry.zero.to(torch.float32), quantizer.zero)
    # Codes and zero points are exact; the only error is bf16 scale storage.
    stored_scale = quantizer.scale.to(torch.bfloat16).float()
    assert torch.equal(reconstructed, (codes - quantizer.zero) * stored_scale)
    assert torch.allclose(reconstructed, fake_quant, rtol=2**-8, atol=0)


def test_mixed_groupwise_asymmetric_layer_checkpoint_round_trip():
    weight = torch.tensor(
        [
            [1.0, 2.0, -20.0, -19.0, -1.0, 2.0, 0.75, 0.75],
            [0.5, 0.6, -0.3, 0.9, 7.0, 7.5, -4.0, -3.0],
        ]
    )
    quantizer = _groupwise_asym_quantizer(weight, groupsize=2)
    fake_quant, codes, _ = quantizer.fake_quantize(weight)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        layers = root / "source" / "layers"
        layers.mkdir(parents=True)
        key = "model.layers.0.proj"
        torch.save(
            {
                "layer_index": 0,
                "block_prefix": "model.layers",
                "state_dict": {"proj.weight": fake_quant},
                "quantizers": {key: quantizer},
            },
            layers / "layer_0000.pt",
        )
        pack_model_from_layer_dir(root / "source", root / "int4")
        shard = torch.load(root / "int4" / "int4_0000.pt", weights_only=False)

    entry = entry_from_dict(shard["entries"][key])
    assert entry.zero.dtype == torch.float32
    assert torch.equal(entry.zero, quantizer.zero)
    reconstructed = dequant_linear_entry(entry, dtype=torch.float32)
    scale, zero = quantizer.expanded_params(weight.shape[1])
    stored_scale = scale.to(torch.bfloat16).float()
    assert torch.equal(reconstructed, (codes - zero) * stored_scale)
    assert torch.allclose(reconstructed, fake_quant, rtol=2**-8, atol=0)


@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
def test_bf16_groupwise_rtn_weights_pass_grid_check(sym):
    """bf16 fake-quant rounding must not trip the pack-time metadata check."""
    generator = torch.Generator().manual_seed(5)
    weight = (torch.randn(8, 64, generator=generator) * 0.05).to(torch.bfloat16)
    quantizer = WeightQuantizer()
    quantizer.configure(
        4, perchannel=True, sym=sym, clip_scale_search=True, weight_groupsize=16
    )
    quantizer.find_params(weight)
    fake_quant, _, _ = quantizer.fake_quantize(weight)

    reconstructed = dequant_linear_entry(
        pack_linear_weight(fake_quant, quantizer), dtype=torch.float32
    )
    assert torch.allclose(reconstructed, fake_quant.float(), rtol=2**-6, atol=0)


def test_pack_rejects_metadata_that_does_not_reproduce_weight():
    """A grouped weight with only the last group's scale must not pack silently."""
    stale = WeightQuantizer()
    stale.configure(4, perchannel=True, sym=True)
    stale.find_params(torch.tensor([[8.0, 16.0]]))
    weight = torch.tensor([[0.1142857, 0.2, 6.8571434, 16.0]])

    with pytest.raises(ValueError, match="do not reproduce"):
        pack_linear_weight(weight, stale)


if __name__ == "__main__":
    test_unsigned_int4_nibble_round_trip_with_odd_columns()
    test_asymmetric_linear_entry_round_trip()
    test_legacy_symmetric_entry_without_zero_still_loads()
    test_asymmetric_layer_checkpoint_serializes_zero_points()
    print("int4 packing tests: OK")
