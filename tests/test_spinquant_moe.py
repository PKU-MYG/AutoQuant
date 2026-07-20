"""Homogeneous MoE SpinQuant PTQ: FP preserve + hybrid rejection."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.algorithms.transforms.rotation.transform import (
    RotationTransform,
    _assert_spinquant_supported,
)
from auto_quant.modeling.analyzer import ModelAnalyzer


class LlamaRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        v = x.float().pow(2).mean(-1, keepdim=True)
        return (self.weight.float() * x.float() * torch.rsqrt(v + self.eps)).to(x.dtype)


class SelfAttn(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.n_heads = n_heads
        self.head_dim = d // n_heads

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        att = torch.softmax(att, dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(out)


class TopKRouter(nn.Module):
    """Bare-Parameter router (Qwen2/3.5 MoE style)."""

    def __init__(self, d, n_exp, top_k):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_exp, d) * 0.02)
        self.top_k = top_k
        self.num_experts = n_exp

    def forward(self, x):
        probs = torch.softmax(F.linear(x, self.weight), dim=-1)
        w, idx = probs.topk(self.top_k, dim=-1)
        return w / w.sum(-1, keepdim=True), idx


class Expert(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, d, h, n_exp, top_k):
        super().__init__()
        self.gate = TopKRouter(d, n_exp, top_k)
        self.experts = nn.ModuleList([Expert(d, h) for _ in range(n_exp)])
        self.shared_expert = Expert(d, h)
        self.shared_expert_gate = nn.Linear(d, 1, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        w, idx = self.gate(xf)
        out = torch.zeros_like(xf)
        for e, expert in enumerate(self.experts):
            sel = idx == e
            if sel.any():
                tok, slot = sel.nonzero(as_tuple=True)
                out[tok] += w[tok, slot].unsqueeze(-1) * expert(xf[tok])
        out = out + torch.sigmoid(self.shared_expert_gate(xf)) * self.shared_expert(xf)
        return out.reshape(B, T, D)


class Block(nn.Module):
    def __init__(self, d, n_heads, h, n_exp, top_k):
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(d)
        self.self_attn = SelfAttn(d, n_heads)
        self.post_attention_layernorm = LlamaRMSNorm(d)
        self.mlp = MoE(d, h, n_exp, top_k)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Inner(nn.Module):
    def __init__(self, vocab, d, n_layers, n_heads, h, n_exp, top_k):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(
            [Block(d, n_heads, h, n_exp, top_k) for _ in range(n_layers)]
        )
        self.norm = LlamaRMSNorm(d)


class HomogeneousMoeLM(nn.Module):
    """Qwen2-MoE-like: every block is full attention + MoE (no hybrid SSM)."""

    def __init__(
        self,
        vocab=64,
        d=32,
        n_layers=2,
        n_heads=4,
        h=64,
        n_exp=4,
        top_k=2,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=d,
            num_attention_heads=n_heads,
            num_key_value_heads=n_heads,
            intermediate_size=h,
            moe_intermediate_size=h,
            head_dim=d // n_heads,
            num_experts=n_exp,
            tie_word_embeddings=False,
            model_type="qwen2_moe",
            vocab_size=vocab,
        )
        self.model = Inner(vocab, d, n_layers, n_heads, h, n_exp, top_k)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.n_exp = n_exp

    def forward(self, input_ids, attention_mask=None):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        x = self.model.norm(x)
        return SimpleNamespace(logits=self.lm_head(x))


def _build_moe(seed=0):
    torch.manual_seed(seed)
    return HomogeneousMoeLM()


def test_spinquant_moe_supported_gate():
    model = _build_moe()
    analyzer = ModelAnalyzer(model)
    assert analyzer.is_moe(analyzer.get_layers()[0])
    _assert_spinquant_supported(analyzer)
    print("spinquant MoE gate: OK")


def test_spinquant_moe_fp_preserving():
    model = _build_moe()
    analyzer = ModelAnalyzer(model)
    block0 = analyzer.get_layers()[0]
    n_downs = len(analyzer.get_down_projs(block0))
    assert n_downs == model.n_exp + 1  # experts + shared

    x = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        before = model(x).logits.clone()
        RotationTransform(
            RotationConfig(
                enabled=True,
                mode="spinquant",
                seed=0,
                online_compensation=True,
                spinquant_r1=True,
                spinquant_r2=True,
                spinquant_r3=False,
                spinquant_r4=False,
                tie_gating=False,
            )
        ).apply(model, device="cpu")
        after = model(x).logits
    err = (after - before).abs().max().item()
    assert err < 5e-3, err
    assert getattr(model, "_spinquant_config", None) is not None
    print(f"spinquant MoE FP preserve: max_abs={err:.3e} OK (downs/layer={n_downs})")


def test_hybrid_still_rejected():
    from tests.test_hybrid_requant import _build as build_hybrid

    hybrid = build_hybrid(T=4, n_layers=4)
    try:
        _assert_spinquant_supported(ModelAnalyzer(hybrid))
        raise AssertionError("expected hybrid rejection")
    except NotImplementedError as exc:
        assert "hybrid" in str(exc).lower() or "attention" in str(exc).lower()

    try:
        RotationTransform(
            RotationConfig(enabled=True, mode="spinquant", tie_gating=False)
        ).apply(hybrid, device="cpu")
        raise AssertionError("expected apply() rejection")
    except NotImplementedError:
        pass
    print("hybrid rejection: OK")


def main():
    test_spinquant_moe_supported_gate()
    test_spinquant_moe_fp_preserving()
    test_hybrid_still_rejected()
    print("\nSPINQUANT MOE OK")


if __name__ == "__main__":
    main()
