"""Unit tests for ReQuant-style per-token activation quantization."""

from __future__ import annotations

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import (
    ActQuantWrapper,
    ActQuantizer,
    add_actquant,
    configure_actquant,
    disable_act_quant,
    enable_act_quant,
    needs_act_quant,
    unwrap_actquant_for_export,
)
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
from auto_quant.config import QuantConfig
from auto_quant.modeling.analyzer import ModelAnalyzer


def test_act_quantizer_per_token_scale_shape():
    q = ActQuantizer()
    q.configure(bits=4, sym=False, clip_ratio=0.9)
    x = torch.randn(2, 8, 16)
    q.find_params(x)
    assert q.scale.shape == x.shape
    assert q.zero.shape == x.shape
    y = q(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    q.free()


def test_a16_is_identity():
    q = ActQuantizer()
    q.configure(bits=16)
    x = torch.randn(3, 5)
    assert torch.equal(q(x), x)


def test_needs_act_quant_flag():
    assert not needs_act_quant(QuantConfig(a_bits=16))
    assert needs_act_quant(QuantConfig(a_bits=4))


def test_add_actquant_nests_under_online_hadamard():
    lin = nn.Linear(8, 8, bias=False)
    had = OnlineHadamardLinear(lin)
    block = nn.Module()
    block.down_proj = had

    n = add_actquant(block)
    assert n == 1
    assert isinstance(block.down_proj, OnlineHadamardLinear)
    assert isinstance(block.down_proj.module, ActQuantWrapper)
    assert isinstance(block.down_proj.module.module, nn.Linear)

    configure_actquant(block, a_bits=4, a_asym=True, a_clip_ratio=0.9)
    assert block.down_proj.module.quantizer.bits == 4
    assert block.down_proj.module.quantizer.sym is False

    x = torch.randn(2, 4, 8)
    y = block.down_proj(x)
    assert y.shape == (2, 4, 8)


def test_find_block_linears_skips_nested_module():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = ActQuantWrapper(nn.Linear(4, 4, bias=False))
            self.mlp = nn.Module()
            self.mlp.down_proj = OnlineHadamardLinear(
                ActQuantWrapper(nn.Linear(4, 4, bias=False))
            )

    block = Block()
    found = ModelAnalyzer.find_block_linears(block)
    assert set(found) == {"self_attn.q_proj", "mlp.down_proj"}
    assert isinstance(found["self_attn.q_proj"], ActQuantWrapper)
    assert isinstance(found["mlp.down_proj"], OnlineHadamardLinear)


def test_disable_enable_act_quant_roundtrip():
    wrap = ActQuantWrapper(nn.Linear(4, 4, bias=False))
    configure_actquant(wrap, a_bits=4, a_asym=True)
    bits = disable_act_quant(wrap)
    assert wrap.quantizer.bits == 16
    enable_act_quant(wrap, bits)
    assert wrap.quantizer.bits == 4


def test_unwrap_actquant_for_export():
    root = nn.Module()
    root.q_proj = ActQuantWrapper(nn.Linear(3, 3, bias=False))
    n = unwrap_actquant_for_export(root)
    assert n == 1
    assert isinstance(root.q_proj, nn.Linear)
