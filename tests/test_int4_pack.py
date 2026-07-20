"""Symmetric and asymmetric packed-W4 round-trip tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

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


if __name__ == "__main__":
    test_unsigned_int4_nibble_round_trip_with_odd_columns()
    test_asymmetric_linear_entry_round_trip()
    test_legacy_symmetric_entry_without_zero_still_loads()
    test_asymmetric_layer_checkpoint_serializes_zero_points()
    print("int4 packing tests: OK")
