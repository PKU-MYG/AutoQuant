"""Hybrid-decoder (Qwen3.5-MoE-like) RTN+ReQuant calibration correctness.

Qwen3.5-MoE interleaves linear/SSM attention (GatedDeltaNet) with full attention,
and -- critically -- the two layer types receive *different* ``attention_mask``
kwargs from the model forward (full-attention: a 4-D causal mask; linear
attention: ``None`` for unpadded input). The block-wise driver used to capture the
block-0 forward context once and replay it for every block, which is wrong for a
hybrid stack (a full-attention block would be fed the linear block's ``None`` mask
-> bidirectional attention -> corrupted ReQuant calibration).

This test builds a faithful hybrid model that mirrors that mask dispatch and
verifies the new ``_capture_per_type_kwargs`` / ``_BlockContext`` path:

  1. the hybrid decoder is detected;
  2. per-type masks are captured correctly (full -> causal, linear -> None);
  3. the per-block calibration forward *reconstructs the true forward* exactly
     (unquantized) -- the core correctness property;
  4. a negative control: feeding a full-attention block the linear (None) mask
     changes its output, proving the per-block mask actually matters;
  5. full rtn(+rotate)+requant runs end-to-end and quantizes weights.

Runs on CPU; no download.
"""
import copy
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.calibration.driver import (
    _BlockContext,
    _block_layer_types,
    _capture_per_type_kwargs,
    _fp_cache_names,
    _hybrid_reason,
    run_gptq_family,
    run_rtn,
)
from auto_quant.kernels.requant import FPInputsCache


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        v = x.float().pow(2).mean(-1, keepdim=True)
        return (self.weight * (x.float() * torch.rsqrt(v + self.eps))).to(x.dtype)


class LinearAttn(nn.Module):
    """GatedDeltaNet-shaped stand-in; ignores position_embeddings, honors a padding mask."""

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

    def forward(self, x, attention_mask=None):
        B, T, _ = x.shape
        if attention_mask is not None and attention_mask.dim() == 2:
            x = x * attention_mask[:, :, None].to(x.dtype)
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        qkv = self.conv1d(qkv)[..., :T].transpose(1, 2)
        _, _, v = qkv.split([self.k_dim, self.k_dim, self.v_dim], dim=-1)
        z = torch.sigmoid(self.in_proj_z(x))
        b = torch.sigmoid(self.in_proj_b(x)).mean(-1, keepdim=True)
        a = torch.tanh(self.in_proj_a(x)).mean(-1, keepdim=True)
        return self.out_proj(v * z * b + a)


class FullAttn(nn.Module):
    """Gated-q full attention; uses the additive attention_mask (causal if provided)."""

    def __init__(self, d, n_heads=4, head_dim=4):
        super().__init__()
        self.q_proj = nn.Linear(d, n_heads * head_dim * 2, bias=False)  # gated
        self.k_proj = nn.Linear(d, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d, bias=False)
        self.n_heads, self.head_dim = n_heads, head_dim

    def forward(self, x, attention_mask=None, position_embeddings=None):
        B, T, D = x.shape
        shape = (B, T, self.n_heads, self.head_dim)
        q, gate = self.q_proj(x).chunk(2, dim=-1)
        q = q.view(*shape).transpose(1, 2)
        k = self.k_proj(x).view(*shape).transpose(1, 2)
        v = self.v_proj(x).view(*shape).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        if attention_mask is not None:
            att = att + attention_mask.to(att.dtype)  # 4-D additive (causal) mask
        att = torch.softmax(att, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return self.o_proj(o * torch.sigmoid(gate))


class TopKRouter(nn.Module):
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
        self.layer_type = layer_type
        self.input_layernorm = RMSNorm(d)
        if layer_type == "linear_attention":
            self.linear_attn = LinearAttn(d, n_heads=n_heads)
        else:
            self.self_attn = FullAttn(d, n_heads, head_dim)
        self.post_attention_layernorm = RMSNorm(d)
        self.mlp = MoE(d, h, n_exp, top_k)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                position_ids=None, past_key_values=None, use_cache=False, **kw):
        residual = hidden_states
        x = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, attention_mask=attention_mask)
        else:
            x = self.self_attn(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        hidden_states = residual + x
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class Rotary(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)))

    def forward(self, x, position_ids):
        pos = position_ids.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat([pos, pos], dim=-1)
        return emb.cos(), emb.sin()


class TextModel(nn.Module):
    def __init__(self, layer_types, d, h, n_exp, top_k, n_heads, head_dim, vocab):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.rotary_emb = Rotary(head_dim)
        self.layers = nn.ModuleList(
            [Block(lt, d, h, n_exp, top_k, n_heads, head_dim) for lt in layer_types]
        )
        self.norm = RMSNorm(d)
        self.layer_types = layer_types

    def forward(self, input_ids, attention_mask=None, use_cache=False, **kw):
        h = self.embed_tokens(input_ids)
        B, T, D = h.shape
        causal = torch.triu(torch.full((T, T), float("-inf"), device=h.device), 1).view(1, 1, T, T)
        linear_mask = None  # unpadded calibration -> None (mirrors _update_linear_attn_mask)
        pos_ids = torch.arange(T, device=h.device).unsqueeze(0)
        pos_emb = self.rotary_emb(h, pos_ids)
        for i, blk in enumerate(self.layers):
            mask = causal if self.layer_types[i] == "full_attention" else linear_mask
            h = blk(h, position_embeddings=pos_emb, attention_mask=mask,
                    position_ids=pos_ids, use_cache=use_cache)
        return self.norm(h)


class Qwen35Like(nn.Module):
    def __init__(self, d=16, h=8, n_exp=4, top_k=2, n_heads=4, head_dim=4, vocab=32, n_layers=8):
        super().__init__()
        layer_types = [
            "full_attention" if (i % 4 == 3) else "linear_attention" for i in range(n_layers)
        ]
        self.model = nn.Module()
        self.model.language_model = TextModel(layer_types, d, h, n_exp, top_k, n_heads, head_dim, vocab)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        text_cfg = SimpleNamespace(
            hidden_size=d, num_attention_heads=n_heads, head_dim=head_dim,
            num_experts=n_exp, layer_types=layer_types,
        )
        self.config = SimpleNamespace(text_config=text_cfg, tie_word_embeddings=False, use_cache=False)
        self.layer_types = layer_types

    def forward(self, input_ids, attention_mask=None, use_cache=False, **kw):
        return self.lm_head(self.model.language_model(input_ids, use_cache=use_cache))


def _init(m):
    for mod in m.modules():
        if isinstance(mod, RMSNorm):
            nn.init.normal_(mod.weight, mean=1.0, std=0.15)
    for p in m.parameters():
        if p.dim() >= 2:
            nn.init.normal_(p, std=0.05)


def _build(n_layers=8, T=6, seed=0):
    torch.manual_seed(seed)
    m = Qwen35Like(n_layers=n_layers).eval()
    _init(m)
    return m


def test_per_block_kwargs_reconstruct_true_forward():
    """Per-block calibration forward must reproduce the real (per-type-masked) forward."""
    T = 6
    m = _build(T=T)
    ids = torch.randint(0, 32, (1, T))

    # Ground truth: capture each block's (input, output) from a clean full forward.
    tm = m.model.language_model
    gt_in, gt_out = {}, {}

    def mk(i):
        def hook(_mod, args, out):
            gt_in[i] = args[0].detach().clone()
            gt_out[i] = out.detach().clone()
        return hook

    handles = [blk.register_forward_hook(mk(i)) for i, blk in enumerate(tm.layers)]
    with torch.no_grad():
        m(ids)
    for hh in handles:
        hh.remove()

    analyzer = ModelAnalyzer(m)
    reason = _hybrid_reason(analyzer)
    assert reason is not None, "hybrid decoder should be detected"

    layer_types = _block_layer_types(analyzer)
    assert layer_types == m.layer_types, (layer_types, m.layer_types)

    per_type, shared, extra = _capture_per_type_kwargs(m, analyzer, ids, torch.device("cpu"), layer_types)
    assert per_type["linear_attention"] is None, "linear attn mask must be None (unpadded)"
    assert per_type["full_attention"] is not None, "full attn must get a causal mask"
    assert per_type["full_attention"].dim() == 4
    ctx = _BlockContext(extra, shared, per_type, layer_types)

    # Reconstruct each block forward with the captured per-block context.
    max_diff = 0.0
    for i, blk in enumerate(tm.layers):
        with torch.no_grad():
            got = blk(gt_in[i], **ctx.kwargs(i))
        d = (got - gt_out[i]).abs().max().item()
        max_diff = max(max_diff, d)
    assert max_diff < 1e-5, f"per-block calibration diverged from true forward: {max_diff:.3e}"

    # Negative control: feeding a full-attention block the linear (None) mask must differ.
    full_idx = m.layer_types.index("full_attention")
    with torch.no_grad():
        wrong = tm.layers[full_idx](gt_in[full_idx], **{**ctx.kwargs(full_idx), "attention_mask": None})
    wrong_diff = (wrong - gt_out[full_idx]).abs().max().item()
    assert wrong_diff > 1e-4, "wrong (None) mask should change full-attention output"

    print(f"hybrid calib: reconstruct max_diff={max_diff:.3e}, wrong-mask diff={wrong_diff:.3e} -> OK")
    return True


def test_fp_cache_skips_routed_experts():
    """Routed expert inputs are unused by dXXT and must not be cached."""
    routed_name = "mlp.experts.0.gate_proj"
    shared_name = "mlp.shared_expert.gate_proj"
    sequential = [[routed_name], [shared_name]]
    modules = {
        routed_name: nn.Linear(4, 3, bias=False),
        shared_name: nn.Linear(4, 3, bias=False),
    }
    cache = FPInputsCache(
        sequential,
        device="cpu",
        names=_fp_cache_names(sequential),
    )
    cache.add_hook(modules)
    assert len(cache.handles) == 1

    x = torch.randn(2, 4)
    modules[routed_name](x)
    modules[shared_name](x)
    cache.clear_hook()

    assert routed_name not in cache.fp_cache
    assert len(cache.fp_cache[shared_name]) == 1
    assert torch.equal(cache.fp_cache[shared_name][0], x.t())


def test_filtered_fp_cache_preserves_requant_weights():
    """Skipping unused routed caches must not change quantized weights."""
    from auto_quant import RTNConfig
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.config import ReQuantHParams

    T = 4
    filtered_model = _build(T=T, n_layers=1, seed=11)
    legacy_model = copy.deepcopy(filtered_model)
    generator = torch.Generator().manual_seed(13)
    batches = [
        torch.randint(0, 32, (1, T), generator=generator)
        for _ in range(2)
    ]
    cfg = RTNConfig(
        bits=4,
        sym=True,
        group_size=-1,
        use_requant=True,
        requant=ReQuantHParams(num_sweeps=1, num_candidates=1),
        rotation=RotationConfig(enabled=False),
    )

    import auto_quant.calibration.driver as driver
    import auto_quant.kernels.requant as requant_kernel

    paired_jobs = []
    real_execute = requant_kernel._execute_requant_jobs

    def execute(jobs, **kwargs):
        paired_jobs.extend(job.name for job in jobs if job.dXXT is not None)
        return real_execute(jobs, **kwargs)

    with patch.object(driver, "_fp_cache_names", wraps=driver._fp_cache_names) as filtered_names, \
            patch.object(requant_kernel, "_execute_requant_jobs", execute):
        run_rtn(filtered_model, cfg, batches, device="cpu", seqlen=T)
    # The capture this test is about must have run (RTN + ReQuant pairs the
    # reference inputs by default), and its statistic must have reached Phase-2.
    assert filtered_names.call_count >= 1
    cached = [name for call in filtered_names.call_args_list for name in driver._fp_cache_names(*call.args)]
    assert cached and not any(".experts." in name for name in cached)
    assert paired_jobs and not any(".experts." in name for name in paired_jobs)

    with patch(
        "auto_quant.calibration.driver._fp_cache_names",
        side_effect=lambda groups: [name for group in groups for name in group],
    ) as legacy_names:
        run_rtn(legacy_model, cfg, batches, device="cpu", seqlen=T)
    assert legacy_names.call_count >= 1

    for name, filtered_param in filtered_model.named_parameters():
        legacy_param = dict(legacy_model.named_parameters())[name]
        assert torch.equal(filtered_param, legacy_param), name

    # H-only refinement needs no capture at all.
    h_only_model = _build(T=T, n_layers=1, seed=11)
    h_only = RTNConfig(
        bits=4,
        sym=True,
        group_size=-1,
        use_requant=True,
        requant=ReQuantHParams(num_sweeps=1, num_candidates=1, mismatch="none"),
        rotation=RotationConfig(enabled=False),
    )
    with patch.object(driver, "_fp_cache_names", wraps=driver._fp_cache_names) as unused:
        run_rtn(h_only_model, h_only, batches, device="cpu", seqlen=T)
    assert unused.call_count == 0


def test_rtn_rotate_requant_runs_on_hybrid():
    """End-to-end: rtn + rotate + requant completes on a hybrid decoder and quantizes."""
    from auto_quant import RTNConfig
    from auto_quant.config import ReQuantHParams
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig

    T = 8
    m = _build(T=T, n_layers=8)
    before = {n: p.detach().clone() for n, p in m.named_parameters()
              if "layers" in n and "experts.0.gate_proj" in n}

    batches = [torch.randint(0, 32, (2, T)) for _ in range(2)]
    cfg = RTNConfig(
        bits=4, sym=True, group_size=-1,
        use_requant=True, requant=ReQuantHParams(num_sweeps=2, num_candidates=2),
        rotation=RotationConfig(enabled=True, mode="quarot", online_compensation=True),
    )
    quantizers = run_rtn(m, cfg, batches, device="cpu", seqlen=T)
    assert quantizers, "no quantizers produced"
    # A quantized expert weight must have changed.
    changed = any(not torch.equal(before[n], dict(m.named_parameters())[n]) for n in before)
    assert changed, "expected quantized expert weights to change"
    print(f"hybrid rtn+rotate+requant: {len(quantizers)} layers quantized -> OK")
    return True


def test_gptq_family_runs_on_hybrid():
    """GPTQ/GPTAQ must use the correct forward kwargs for each block type."""
    from auto_quant import GPTAQConfig, GPTQConfig
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig

    T = 4
    batches = [torch.randint(0, 32, (2, T))]
    for config_cls in (GPTQConfig, GPTAQConfig):
        reference_model = _build(T=T, n_layers=4, seed=17)
        expert_parallel_model = copy.deepcopy(reference_model)
        before = (
            reference_model.model.language_model.layers[3]
            .self_attn.q_proj.weight.clone()
        )
        config = config_cls(
            bits=4,
            sym=True,
            group_size=-1,
            act_order=False,
            clip_scale_search=False,
            rotation=RotationConfig(enabled=False),
        )

        reference_quantizers = run_gptq_family(
            reference_model,
            config,
            batches,
            device="cpu",
            seqlen=T,
        )
        expert_parallel_quantizers = run_gptq_family(
            expert_parallel_model,
            config,
            batches,
            device="cpu",
            seqlen=T,
            expert_parallel_solve="true",
        )

        assert reference_quantizers, f"{config.algorithm} produced no quantizers"
        after = (
            reference_model.model.language_model.layers[3]
            .self_attn.q_proj.weight
        )
        assert not torch.equal(before, after), (
            f"{config.algorithm} did not quantize the full-attention block"
        )
        for name, reference_param in reference_model.named_parameters():
            parallel_param = dict(expert_parallel_model.named_parameters())[name]
            assert torch.equal(reference_param, parallel_param), (
                config.algorithm,
                name,
            )
        assert set(reference_quantizers) == set(expert_parallel_quantizers)
        for key, reference_quantizer in reference_quantizers.items():
            parallel_quantizer = expert_parallel_quantizers[key]
            assert torch.equal(reference_quantizer.scale, parallel_quantizer.scale)
            assert torch.equal(reference_quantizer.zero, parallel_quantizer.zero)
    print("hybrid GPTQ/GPTAQ: per-layer-type kwargs -> OK")
    return True


def main():
    ok = True
    ok &= test_per_block_kwargs_reconstruct_true_forward()
    test_fp_cache_skips_routed_experts()
    test_filtered_fp_cache_preserves_requant_weights()
    ok &= test_rtn_rotate_requant_runs_on_hybrid()
    ok &= test_gptq_family_runs_on_hybrid()
    print("\nHYBRID REQUANT OK" if ok else "\nHYBRID REQUANT FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
