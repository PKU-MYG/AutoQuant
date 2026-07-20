"""Regression tests for disk-layerwise and int4 packing I/O paths."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

from auto_quant.export.int4_runtime import pack_model_from_layer_dir
from auto_quant.modeling.disk_layerwise import hydrate_module_


class _TensorLoader:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.tensors = tensors

    def resolve(self, key: str) -> str | None:
        return key if key in self.tensors else None

    def load(self, key: str, device: torch.device | str) -> torch.Tensor:
        return self.tensors[key].to(device)


def test_hydrate_module_combines_device_and_dtype_conversion():
    module = nn.Linear(3, 2, device="meta")
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    bias = torch.arange(2, dtype=torch.float32)
    loader = _TensorLoader({"block.weight": weight, "block.bias": bias})

    hydrate_module_(module, loader, "block.", device="cpu", dtype=torch.float16)

    assert module.weight.device.type == "cpu"
    assert module.weight.dtype == torch.float16
    assert torch.equal(module.weight.float(), weight)
    assert torch.equal(module.bias.float(), bias)


def test_pack_model_loads_each_layer_checkpoint_once():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        source = root / "source"
        layers = source / "layers"
        output = root / "packed"
        layers.mkdir(parents=True)
        torch.save(
            {
                "layer_index": 0,
                "block_prefix": "model.layers",
                "state_dict": {},
                "quantizers": {},
            },
            layers / "layer_0000.pt",
        )

        original_load = torch.load
        with patch(
            "auto_quant.export.int4_runtime.torch.load",
            wraps=original_load,
        ) as mocked_load:
            pack_model_from_layer_dir(source, output)

        assert mocked_load.call_count == 1
        manifest = json.loads((output / "int4_manifest.json").read_text())
        assert manifest["layers"] == ["int4_0000.pt"]


if __name__ == "__main__":
    test_hydrate_module_combines_device_and_dtype_conversion()
    test_pack_model_loads_each_layer_checkpoint_once()
    print("I/O optimization tests: OK")
