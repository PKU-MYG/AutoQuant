"""Rotation correctness on a synthetic Qwen3.5-MoE-like model.

Qwen3.5-MoE breaks every assumption the dense QuaRot path made:

* multimodal wrapper -> text decoder nested under ``model.language_model``;
* hybrid layers -> 3/4 are linear attention (GatedDeltaNet: ``in_proj_*`` /
  ``out_proj`` instead of ``q/k/v/o_proj``), 1/4 full attention;
* full attention has a *gated* ``q_proj`` (out = 2 * heads * head_dim);
* the MoE router is a bare ``nn.Parameter`` (``TopKRouter.weight``), not a Linear;
* fused experts + a shared expert + ``shared_expert_gate``.

This test reproduces that layout (with non-unit RMSNorm weights so LN-fusion is
non-trivial) and asserts the in-tree Hadamard rotation is FP output-preserving --
which only holds if:
  - nested embed/norm/head paths resolve,
  - ``input_layernorm`` is fused into the linear-attn ``in_proj_*`` (not dropped),
  - ``in_proj_*`` / ``out_proj`` are R1-rotated (residual closes),
  - the bare-Parameter router is R1-rotated (routing preserved),
  - R2 is skipped for the gated ``q_proj``.

Runs on CPU; no download.
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from auto_quant.modeling.analyzer import ModelAnalyzer


class RMSNorm(nn.Module):
    """Qwen3.5 / Gemma-style RMSNorm: ``RMS(x) * (1 + weight)``, weight init 0."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        v = x.float().pow(2).mean(-1, keepdim=True)
        out = x.float() * torch.rsqrt(v + self.eps)
        return (out * (1.0 + self.weight.float())).to(x.dtype)


class LinearAttn(nn.Module):
    """GatedDeltaNet-shaped stand-in: reads via in_proj_*, writes via out_proj.

    The intermediate compute (conv + gating) lives entirely in the projected
    key/value space, so R1 on the residual is invariant iff in_proj_*/out_proj are
    rotated -- exactly what we want to verify.
    """

    def __init__(self, d, k_dim=8, v_dim=16, n_heads=4):
        super().__init__()
        conv_dim = k_dim * 2 + v_dim
        self.in_proj_qkv = nn.Linear(d, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, v_dim, bias=False)
        self.in_proj_b = nn.Linear(d, n_heads, bias=False)
        self.in_proj_a = nn.Linear(d, n_heads, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=3, groups=conv_dim, padding=2, bias=False)
        self.out_proj = nn.Linear(v_dim, d, bias=False)
        self.k_dim, self.v_dim = k_dim, v_dim

    def forward(self, x):
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        qkv = self.conv1d(qkv)[..., :T].transpose(1, 2)  # causal depthwise conv
        _, _, v = qkv.split([self.k_dim, self.k_dim, self.v_dim], dim=-1)
        z = torch.sigmoid(self.in_proj_z(x))
        b = torch.sigmoid(self.in_proj_b(x)).mean(-1, keepdim=True)
        a = torch.tanh(self.in_proj_a(x)).mean(-1, keepdim=True)
        val = v * z * b + a  # arbitrary function of projected space
        return self.out_proj(val)


class FullAttn(nn.Module):
    def __init__(self, d, n_heads=4, head_dim=4):
        super().__init__()
        self.q_proj = nn.Linear(d, n_heads * head_dim * 2, bias=False)  # gated
        self.k_proj = nn.Linear(d, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d, bias=False)
        self.n_heads, self.head_dim = n_heads, head_dim

    def forward(self, x):
        B, T, D = x.shape
        shape = (B, T, self.n_heads, self.head_dim)
        qg = self.q_proj(x)
        q, gate = qg.chunk(2, dim=-1)
        q = q.view(*shape).transpose(1, 2)
        k = self.k_proj(x).view(*shape).transpose(1, 2)
        v = self.v_proj(x).view(*shape).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        att = torch.softmax(att + torch.triu(torch.full((T, T), float("-inf")), 1), dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        o = o * torch.sigmoid(gate)  # output gate
        return self.o_proj(o)


class TopKRouter(nn.Module):
    """Bare-Parameter router (no nn.Linear), like Qwen3_5MoeTopKRouter."""

    def __init__(self, d, n_exp, top_k):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_exp, d) * 0.02)
        self.top_k, self.num_experts = top_k, n_exp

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
    def __init__(self, layer_type, d, h, n_exp, top_k, n_heads, head_dim):
        super().__init__()
        self.input_layernorm = RMSNorm(d)
        if layer_type == "linear_attention":
            self.linear_attn = LinearAttn(d, n_heads=n_heads)
        else:
            self.self_attn = FullAttn(d, n_heads, head_dim)
        self.post_attention_layernorm = RMSNorm(d)
        self.mlp = MoE(d, h, n_exp, top_k)

    def forward(self, x):
        attn = getattr(self, "linear_attn", None) or getattr(self, "self_attn", None)
        x = x + attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class TextModel(nn.Module):
    def __init__(self, layer_types, d, h, n_exp, top_k, n_heads, head_dim, vocab):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(
            [Block(lt, d, h, n_exp, top_k, n_heads, head_dim) for lt in layer_types]
        )
        self.norm = RMSNorm(d)


class Qwen35Like(nn.Module):
    def __init__(self, d=16, h=8, n_exp=4, top_k=2, n_heads=4, head_dim=4, vocab=32):
        super().__init__()
        layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
        self.model = nn.Module()
        self.model.language_model = TextModel(layer_types, d, h, n_exp, top_k, n_heads, head_dim, vocab)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        text_cfg = SimpleNamespace(
            hidden_size=d, num_attention_heads=n_heads, head_dim=head_dim, num_experts=n_exp
        )
        self.config = SimpleNamespace(text_config=text_cfg, tie_word_embeddings=False)
        self.n_exp = n_exp

    def forward(self, ids):
        tm = self.model.language_model
        h = tm.embed_tokens(ids)
        for blk in tm.layers:
            h = blk(h)
        return self.lm_head(tm.norm(h))


def _init_nontrivial(m):
    for mod in m.modules():
        if isinstance(mod, RMSNorm):
            # Non-zero (1+w) scale so LN fusion is non-trivial under unit_plus semantics.
            nn.init.normal_(mod.weight, mean=0.0, std=0.15)
    for p in m.parameters():
        if p.dim() >= 2:
            nn.init.normal_(p, std=0.05)


def test_analyzer_qwen35_layout():
    m = Qwen35Like()
    a = ModelAnalyzer(m)
    assert a.block_path == "model.language_model.layers", a.block_path
    assert a.get_embed_layer() is not None and a.get_norm_before_head() is not None
    assert a.get_lm_head() is not None
    assert a.hidden_size == 16 and a.head_dim == 4
    assert a.supports_rotation(), "nested Qwen3.5 layout should support rotation"

    blocks = a.get_layers()
    lin, full = blocks[0], blocks[3]
    # linear-attn readers/writers
    lin_readers = {id(x) for x in a.get_attn_readers(lin)}
    assert len(lin_readers) == 4, "in_proj_qkv/z/b/a should all be readers"
    assert len(a.get_attn_writers(lin)) == 1, "out_proj is the sole writer"
    # full-attn: gated q detected, R2 will be skipped
    assert a.is_gated_attention(full), "gated q_proj must be detected"
    assert len(a.get_attn_readers(full)) == 3 and len(a.get_attn_writers(full)) == 1
    # bare-Parameter router discovered per block
    assert len(a.get_router_params(lin)) == 1, "TopKRouter.weight must be found"
    # MoE down projections: experts + shared
    assert len(a.get_down_projs(lin)) == m.n_exp + 1
    print("analyzer(qwen3.5): nested path + hybrid readers/writers + router param OK")
    return True


def test_qwen35_rotation_output_preserving():
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.algorithms.transforms.rotation.transform import RotationTransform

    torch.manual_seed(0)
    m = Qwen35Like().eval()
    _init_nontrivial(m)

    ids = torch.randint(0, 32, (2, 6))
    with torch.no_grad():
        ref = m(ids)

    cfg = RotationConfig(enabled=True, mode="hadamard", online_compensation=True)
    RotationTransform(cfg).apply(m, device="cpu")

    with torch.no_grad():
        got = m(ids)

    max_abs = (got - ref).abs().max().item()
    rel = max_abs / (ref.abs().max().item() + 1e-6)
    ok = rel < 1e-3
    print(f"rotation(qwen3.5): max_abs_diff={max_abs:.3e} rel={rel:.3e} -> {'OK' if ok else 'FAIL'}")
    assert ok, f"Qwen3.5-like rotation not output-preserving (rel={rel:.3e})"
    return True


def test_qwen35_streaming_rotation_output_preserving():
    """disk-layerwise path: rotate non-block once, then each block after hydrate."""
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.algorithms.transforms.rotation.transform import StreamingRotation

    torch.manual_seed(0)
    m = Qwen35Like().eval()
    _init_nontrivial(m)
    m.config.text_config.layer_types = [
        "linear_attention", "linear_attention", "linear_attention", "full_attention"
    ]
    m.config.text_config.attn_output_gate = True

    ids = torch.randint(0, 32, (2, 6))
    with torch.no_grad():
        ref = m(ids)

    a = ModelAnalyzer(m)
    cfg = RotationConfig(
        enabled=True, mode="hadamard", online_compensation=True, tie_gating=False
    )
    stream = StreamingRotation(a, cfg, seed=0)
    stream.apply_non_block(torch.device("cpu"))
    for i, block in enumerate(a.get_layers()):
        stream.apply_block(block, i, torch.device("cpu"))

    with torch.no_grad():
        got = m(ids)
    max_abs = (got - ref).abs().max().item()
    rel = max_abs / (ref.abs().max().item() + 1e-6)
    ok = rel < 1e-3
    print(f"streaming_rotation(qwen3.5): max_abs_diff={max_abs:.3e} rel={rel:.3e} -> {'OK' if ok else 'FAIL'}")
    assert ok, f"streaming rotation not output-preserving (rel={rel:.3e})"
    return True


def main():
    ok = True
    ok &= test_analyzer_qwen35_layout()
    ok &= test_qwen35_rotation_output_preserving()
    ok &= test_qwen35_streaming_rotation_output_preserving()
    print("\nQWEN3.5 ROTATION OK" if ok else "\nQWEN3.5 ROTATION FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
