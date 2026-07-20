"""Dense SpinQuant PTQ path: wiring, R.bin load, hybrid rejection."""

from __future__ import annotations

import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.algorithms.transforms.rotation.spinquant import (
    export_optimized_rotations,
)
from auto_quant.algorithms.transforms.rotation.transform import (
    RotationTransform,
    _assert_spinquant_supported,
    rotation_config_to_spinquant_config,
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


class MLP(nn.Module):
    def __init__(self, d, inter):
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, d, n_heads, inter):
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(d)
        self.self_attn = SelfAttn(d, n_heads)
        self.post_attention_layernorm = LlamaRMSNorm(d)
        self.mlp = MLP(d, inter)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Inner(nn.Module):
    def __init__(self, vocab, d, n_layers, n_heads, inter):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(
            [Block(d, n_heads, inter) for _ in range(n_layers)]
        )
        self.norm = LlamaRMSNorm(d)


class DenseLM(nn.Module):
    def __init__(self, vocab=64, d=32, n_layers=2, n_heads=4, inter=64):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=d,
            num_attention_heads=n_heads,
            num_key_value_heads=n_heads,
            intermediate_size=inter,
            head_dim=d // n_heads,
            tie_word_embeddings=False,
            model_type="llama",
            vocab_size=vocab,
        )
        self.model = Inner(vocab, d, n_layers, n_heads, inter)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        x = self.model.norm(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)


def _build_dense(seed=0):
    torch.manual_seed(seed)
    return DenseLM()


def test_config_maps_online_compensation_to_r4():
    cfg = RotationConfig(
        enabled=True,
        mode="spinquant",
        online_compensation=True,
        spinquant_r4=False,
    )
    sq = rotation_config_to_spinquant_config(cfg)
    assert sq.r4 is True
    assert sq.online_r1_rotation is False
    print("config map online_compensation -> r4: OK")


def test_spinquant_dense_fp_preserving():
    model = _build_dense()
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
    # R4 hooks restore FP equivalence for down_proj Hadamard.
    err = (after - before).abs().max().item()
    assert err < 5e-3, err
    assert getattr(model, "_spinquant_config", None) is not None
    print(f"spinquant dense FP preserve: max_abs={err:.3e} OK")


def test_optimized_rbin_load_and_export():
    model = _build_dense(seed=1)
    analyzer = ModelAnalyzer(model)
    d = analyzer.hidden_size
    hd = analyzer.head_dim
    n_layers = len(analyzer.get_layers())

    payload = {"R1": torch.eye(d)}
    for i in range(n_layers):
        # Non-identity orthogonal-ish Hadamard-like signs on diagonal for detectability.
        R2 = torch.eye(hd)
        R2[0, 0] = -1.0
        payload[f"model.layers.{i}.self_attn.R2"] = R2

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "R.bin")
        torch.save(payload, path)
        before_v = model.model.layers[0].self_attn.v_proj.weight.detach().clone()
        RotationTransform(
            RotationConfig(
                enabled=True,
                mode="spinquant",
                online_compensation=False,
                spinquant_r1=True,
                spinquant_r2=True,
                spinquant_r4=False,
                optimized_rotation_path=path,
                tie_gating=False,
            )
        ).apply(model, device="cpu")
        after_v = model.model.layers[0].self_attn.v_proj.weight
        assert not torch.equal(before_v, after_v)

        out = os.path.join(tmp, "export_R.bin")
        export_optimized_rotations(model, out, head_dim=hd)
        loaded = torch.load(out, map_location="cpu", weights_only=True)
        assert "R1" in loaded
        assert f"model.layers.0.self_attn.R2" in loaded
    print("optimized R.bin load/export: OK")


def test_hybrid_rejected():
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


def test_disk_layerwise_spinquant_guard():
    from auto_quant.calibration.driver import _assert_disk_ctx_supported

    cfg = SimpleNamespace(
        rotation=RotationConfig(enabled=True, mode="spinquant")
    )
    try:
        _assert_disk_ctx_supported(cfg, disk_ctx=object())
        raise AssertionError("expected disk-layerwise rejection")
    except NotImplementedError as exc:
        assert "disk-layerwise" in str(exc)
    print("disk-layerwise spinquant guard: OK")


def main():
    test_config_maps_online_compensation_to_r4()
    test_spinquant_dense_fp_preserving()
    test_optimized_rbin_load_and_export()
    test_hybrid_rejected()
    test_disk_layerwise_spinquant_guard()
    print("\nSPINQUANT DENSE OK")


if __name__ == "__main__":
    main()
