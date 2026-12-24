"""RTN rounds the routed experts of a block in stacks: the weights and grids of separate calls, bit for bit."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from auto_quant.calibration import driver
from auto_quant.config import QuantConfig
from _hardware import requires_cuda

DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]


def _linears(device, dtype):
    generator = torch.Generator().manual_seed(0)
    linears = []
    for name, (rows, columns) in {
        "self_attn.q_proj": (24, 64), "mlp.shared_expert.up_proj": (32, 64),
        **{f"mlp.experts.{e}.{part}": (64, 32) if part == "down_proj" else (32, 64)
           for e in range(11) for part in ("gate_proj", "up_proj", "down_proj")},
    }.items():
        module = nn.Linear(columns, rows, bias=False)
        spread = (torch.randn(rows, 1, generator=generator) * 0.7).exp()
        module.weight.data = (0.03 * spread * torch.randn(rows, columns, generator=generator)).to(device, dtype)
        module.weight.data[1] = 0
        module.weight.data[2].abs_()
        linears.append((name, module))
    return linears


@pytest.mark.parametrize("fields", [
    dict(sym=True, group_size=32), dict(sym=True, group_size=-1), dict(sym=False, group_size=32),
    dict(sym=True, group_size=16, clip_scale_search=False), dict(sym=True, group_size=32, clip_scale_search_dtype="float32"),
], ids=lambda fields: "-".join(map(str, fields.values())))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("device", DEVICES)
def test_stacked_experts_keep_the_bits_of_separate_ones(monkeypatch, device, dtype, fields):
    config, results, calls = QuantConfig(bits=4, **fields), [], []
    round_to_grid = driver._round_to_grid

    def counted(modules, *args):
        calls.append(len(modules))
        return round_to_grid(modules, *args)

    monkeypatch.setattr(driver, "_round_to_grid", counted)
    for together in (1, 4 * 64 * 32, 1 << 23):
        monkeypatch.setattr(driver, "_ROUND_TOGETHER", together)
        calls.clear()
        linears = [(*item, driver._make_quantizer(config, weight_groupsize=driver._group_size(config))) for item in _linears(device, dtype)]
        driver._round_all_to_grid(linears, dtype)
        assert sum(calls) == len(linears)
        assert sorted(calls) == {1: [1] * 35, 4 * 64 * 32: [1, 1, 2, 3] + [4] * 7, 1 << 23: [1, 1, 11, 22]}[together]
        results.append(linears)
    for other in results[1:]:
        for (name, module, quantizer), (_, want, grid) in zip(other, results[0]):
            assert torch.equal(module.weight, want.weight), name
            assert torch.equal(quantizer.scale, grid.scale) and torch.equal(quantizer.zero, grid.zero), name
            assert quantizer.maxq == grid.maxq and quantizer.g_idx is None
            assert module.weight.untyped_storage().nbytes() == module.weight.nbytes  # nothing keeps the stack alive
            assert torch.equal(quantizer.fake_quantize(want.weight.data)[0], grid.fake_quantize(want.weight.data)[0])
