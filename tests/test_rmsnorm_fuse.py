"""Unit tests for multi-model RMSNorm scale detection used by LN fuse."""

from __future__ import annotations

import torch
import torch.nn as nn

from auto_quant.algorithms.transforms.rotation.transform import (
    _fuse_ln_linears,
    _reset_rms_norm_to_identity,
    rms_norm_scale,
    rms_norm_scale_style,
)


class LlamaStyleRMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        v = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(v + 1e-6))


class Qwen35StyleRMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        v = x.pow(2).mean(-1, keepdim=True)
        out = x * torch.rsqrt(v + 1e-6)
        return out * (1.0 + self.weight)


class FakeGemmaRMSNorm(nn.Module):
    """No readable ``(1+w)`` in source; detection must fall back to class name."""

    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        # Deliberately opaque so source regex does not match.
        scale = self.weight
        return x * scale


def test_scale_style_detection():
    assert rms_norm_scale_style(LlamaStyleRMSNorm(4)) == "direct"
    assert rms_norm_scale_style(Qwen35StyleRMSNorm(4)) == "unit_plus"
    # Class-name fallback: "Gemma" substring.
    assert rms_norm_scale_style(FakeGemmaRMSNorm(4)) == "unit_plus"
    print("scale_style_detection: OK")


def test_fuse_llama_style_preserves_linear():
    torch.manual_seed(0)
    d, out = 8, 4
    ln = LlamaStyleRMSNorm(d)
    ln.weight.data.normal_(mean=1.0, std=0.2)
    linear = nn.Linear(d, out, bias=False)
    x = torch.randn(2, 3, d)
    with torch.no_grad():
        ref = linear(ln(x))
        _fuse_ln_linears(ln, [linear])
        got = linear(ln(x))
    err = (got - ref).abs().max().item()
    assert err < 1e-5, err
    assert torch.allclose(ln.weight, torch.ones_like(ln.weight))
    print(f"fuse_llama_style: max_abs={err:.3e} OK")


def test_fuse_qwen35_style_preserves_linear():
    torch.manual_seed(0)
    d, out = 8, 4
    ln = Qwen35StyleRMSNorm(d)
    ln.weight.data.normal_(mean=0.0, std=0.2)
    linear = nn.Linear(d, out, bias=False)
    x = torch.randn(2, 3, d)
    with torch.no_grad():
        ref = linear(ln(x))
        _fuse_ln_linears(ln, [linear])
        got = linear(ln(x))
    err = (got - ref).abs().max().item()
    assert err < 1e-5, err
    assert torch.allclose(ln.weight, torch.zeros_like(ln.weight))
    # Scale folded as (1+w), not raw w.
    assert rms_norm_scale_style(ln) == "unit_plus"
    print(f"fuse_qwen35_style: max_abs={err:.3e} OK")


def test_reset_identity():
    ln = Qwen35StyleRMSNorm(4)
    ln.weight.data.fill_(0.3)
    _reset_rms_norm_to_identity(ln)
    assert torch.allclose(rms_norm_scale(ln), torch.ones(4, dtype=torch.float64))
    ln2 = LlamaStyleRMSNorm(4)
    ln2.weight.data.fill_(0.7)
    _reset_rms_norm_to_identity(ln2)
    assert torch.allclose(rms_norm_scale(ln2), torch.ones(4, dtype=torch.float64))
    print("reset_identity: OK")


if __name__ == "__main__":
    test_scale_style_detection()
    test_fuse_llama_style_preserves_linear()
    test_fuse_qwen35_style_preserves_linear()
    test_reset_identity()
    print("\nRMSNORM SCALE TESTS OK")
