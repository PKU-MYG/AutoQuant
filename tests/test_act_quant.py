"""Activation fake-quant matches GPTQ_plus per-token ActQuantizer."""

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import (
    ActQuantWrapper,
    ActQuantizer,
    disable_act_quant,
    enable_act_quant,
    unwrap_weight_module,
    wrap_block_actquant,
)
from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
from auto_quant.modeling.analyzer import ModelAnalyzer


def _gptq_plus_asym(x, bits=4, clip=0.9):
    maxq = torch.tensor(2**bits - 1, device=x.device)
    flat = x.reshape(-1, x.shape[-1])
    tmp = torch.zeros(flat.shape[0], device=x.device)
    xmin = torch.minimum(flat.min(1)[0], tmp) * clip
    xmax = torch.maximum(flat.max(1)[0], tmp) * clip
    empty = (xmin == 0) & (xmax == 0)
    xmin = xmin.clone()
    xmax = xmax.clone()
    xmin[empty] = -1
    xmax[empty] = 1
    scale = ((xmax - xmin) / maxq).unsqueeze(1).repeat(1, flat.shape[-1]).reshape(x.shape)
    zero = torch.round(-xmin / ((xmax - xmin) / maxq))
    zero = zero.unsqueeze(1).repeat(1, flat.shape[-1]).reshape(x.shape)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def test_per_token_asym_matches_gptq_plus():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 8)
    q = ActQuantizer()
    q.configure(bits=4, sym=False, clip_ratio=0.9)
    q.find_params(x)
    got = q(x)
    ref = _gptq_plus_asym(x)
    assert torch.allclose(got, ref)


def test_wrapper_is_identity_at_16_and_changes_at_4():
    lin = nn.Linear(8, 4, bias=False)
    wrap = ActQuantWrapper(lin)
    x = torch.randn(1, 6, 8)
    wrap.quantizer.configure(bits=16, sym=False, clip_ratio=0.9)
    assert torch.equal(wrap(x), lin(x))
    wrap.quantizer.configure(bits=4, sym=False, clip_ratio=0.9)
    y = wrap(x)
    assert y.shape == lin(x).shape
    assert not torch.allclose(y, lin(x))


def test_disable_enable_and_linear_names():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
            self.self_attn.k_proj = nn.Linear(8, 4, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = OnlineHadamardLinear(nn.Linear(8, 8, bias=False))

    block = Block()
    n = wrap_block_actquant(block)
    assert n == 3
    names = ModelAnalyzer.find_block_linears(block)
    assert set(names) == {"self_attn.q_proj", "self_attn.k_proj", "mlp.down_proj"}
    assert isinstance(unwrap_weight_module(names["mlp.down_proj"]), nn.Linear)
    from auto_quant.algorithms.quantization.act import configure_block_actquant

    configure_block_actquant(block, a_bits=4, a_asym=True, a_clip_ratio=0.9)
    assert block.self_attn.q_proj.quantizer.bits == 4
    bits = disable_act_quant(block)
    assert block.self_attn.q_proj.quantizer.bits == 16
    enable_act_quant(block, bits)
    assert block.self_attn.q_proj.quantizer.bits == 4


def test_quant_hook_sees_fake_quant_input():
    lin = nn.Linear(4, 4, bias=False)
    wrap = ActQuantWrapper(lin)
    wrap.quantizer.configure(bits=4, sym=False, clip_ratio=1.0)
    seen = {}

    def hook(_m, inp, _out):
        seen["x"] = inp[0].detach().clone()

    unwrap_weight_module(wrap).register_forward_hook(hook)
    x = torch.randn(1, 3, 4)
    wrap(x)
    assert "x" in seen
    assert not torch.allclose(seen["x"], x)
    # 4-bit asymmetric values sit on the per-token grid (at most 16 levels per row).
    flat = seen["x"].reshape(-1, 4)
    for row in flat:
        assert row.unique().numel() <= 16
