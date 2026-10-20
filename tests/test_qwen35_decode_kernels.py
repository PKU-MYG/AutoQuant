"""Fused Qwen3.5-MoE decode kernels vs the HF reference ops they replace."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf

from auto_quant.kernels.qwen35_decode import (
    conv1d_update_silu,
    decode_attention,
    deltanet_decode,
    gated_rmsnorm,
    moe_route,
    qk_norm_rope,
    rmsnorm,
)

DEV = "cuda"
BF16 = torch.bfloat16


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def test_rmsnorm():
    torch.manual_seed(0)
    norm = hf.Qwen3_5MoeRMSNorm(2048).to(DEV, BF16)
    norm.weight.data.normal_(0, 0.1)
    x = torch.randn(3, 2048, device=DEV, dtype=BF16)
    r = torch.randn(3, 2048, device=DEV, dtype=BF16)
    assert _rel(rmsnorm(x, norm.weight, norm.eps), norm(x)) < 5e-3
    s, y = rmsnorm(x, norm.weight, norm.eps, residual=r)
    assert torch.equal(s, r + x)
    assert _rel(y, norm(r + x)) < 5e-3


def test_gated_rmsnorm():
    torch.manual_seed(0)
    norm = hf.Qwen3_5MoeRMSNormGated(128).to(DEV, BF16)
    norm.weight.data.normal_(1, 0.1)
    x = torch.randn(2, 32, 128, device=DEV, dtype=BF16)
    zbuf = torch.randn(2, 5000, device=DEV, dtype=BF16)
    z = zbuf[:, 100 : 100 + 4096].view(2, 32, 128)
    ref = norm(x.reshape(-1, 128), z.reshape(-1, 128)).view(2, 32, 128)
    assert _rel(gated_rmsnorm(x, z, norm.weight, norm.variance_epsilon), ref) < 5e-3


def test_conv1d_update():
    torch.manual_seed(0)
    B, C = 2, 8192
    w = torch.randn(C, 1, 4, device=DEV, dtype=BF16) * 0.3
    xbuf = torch.randn(B, C + 100, device=DEV, dtype=BF16)
    x = xbuf[:, :C]
    for transposed in (False, True):
        state = torch.randn(B, C, 4, device=DEV, dtype=BF16)
        if transposed:
            state = torch.zeros_like(state.transpose(1, 2).contiguous().transpose(1, 2)).copy_(state)
            assert state.stride(-1) != 1
        ref_state = state.clone()
        ref = hf.torch_causal_conv1d_update(x.unsqueeze(-1), ref_state, w.squeeze(1), None, "silu")[..., 0]
        out = conv1d_update_silu(x, state, w)
        assert torch.equal(state, ref_state)
        assert _rel(out, ref) < 1e-2


def test_deltanet_decode():
    torch.manual_seed(0)
    B, Hk, H, K, V = 2, 16, 32, 128, 128
    key_dim = Hk * K
    qkv = torch.randn(B, 2 * key_dim + H * V, device=DEV, dtype=BF16)
    a = torch.randn(B, H, device=DEV, dtype=BF16)
    b = torch.randn(B, H, device=DEV, dtype=BF16)
    A_log = torch.log(torch.rand(H, device=DEV) * 16 + 0.1).to(BF16)
    dt_bias = torch.randn(H, device=DEV, dtype=BF16)
    for state_dtype in (BF16, torch.float32):
        state = (torch.randn(B, H, K, V, device=DEV) * 0.1).to(state_dtype)
        q, k, v = torch.split(qkv, [key_dim, key_dim, H * V], dim=-1)
        q = q.view(B, 1, Hk, K).repeat_interleave(H // Hk, dim=2)
        k = k.view(B, 1, Hk, K).repeat_interleave(H // Hk, dim=2)
        v = v.view(B, 1, H, V)
        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
        ref, ref_state = hf.torch_recurrent_gated_delta_rule(
            q, k, v, g=g.unsqueeze(1), beta=b.sigmoid().unsqueeze(1), initial_state=state.float(),
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        out = deltanet_decode(qkv, a, b, A_log, dt_bias, state, Hk)
        assert _rel(out, ref[:, 0]) < 2e-2, state_dtype
        assert _rel(state, ref_state) < 1e-2, state_dtype


def test_moe_route():
    torch.manual_seed(0)
    T, E, k = 37, 256, 8
    logits = torch.randn(T, E + 1, device=DEV, dtype=BF16) * 2
    ids, w = moe_route(logits, E, k, has_shared=True)
    probs = torch.softmax(logits[:, :E], dim=-1, dtype=torch.float32)
    top_w, top_i = torch.topk(probs, k, dim=-1)
    top_w = (top_w / top_w.sum(-1, keepdim=True)).to(BF16)
    # bf16 logits tie often; compare selected probabilities rather than tie order.
    assert torch.equal(probs.gather(1, ids[:, :k].long()), probs.gather(1, top_i))
    assert torch.equal(w[:, :k], top_w)
    assert (ids[:, k] == E).all()
    assert torch.equal(w[:, k], torch.sigmoid(logits[:, E]))


def test_qk_norm_rope_and_attention():
    torch.manual_seed(0)
    B, Hq, Hkv, D, ROT, L = 2, 16, 2, 256, 64, 300
    norm = hf.Qwen3_5MoeRMSNorm(D).to(DEV, BF16)
    norm.weight.data.normal_(0, 0.1)
    qg = torch.randn(B, Hq, 2 * D, device=DEV, dtype=BF16)
    q = qg[:, :, :D]
    freqs = torch.rand(B, 1, ROT // 2, device=DEV) * 50
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = emb.cos().to(BF16), emb.sin().to(BF16)
    q4 = norm(q).unsqueeze(2)
    ref_q = hf.apply_rotary_pos_emb(q4, q4, cos, sin)[0][:, :, 0]
    out_q = qk_norm_rope(q, norm.weight, cos.view(B, -1), sin.view(B, -1), norm.eps)
    assert _rel(out_q, ref_q) < 1e-2

    k_cache = torch.randn(B, Hkv, L, D, device=DEV, dtype=BF16)
    v_cache = torch.randn(B, Hkv, L, D, device=DEV, dtype=BF16)
    k_new = torch.randn(B, Hkv, D, device=DEV, dtype=BF16)
    pos = torch.tensor([137], device=DEV)
    qk_norm_rope(k_new, norm.weight, cos.view(B, -1), sin.view(B, -1), norm.eps, cache=k_cache, pos=pos)
    ref_k = qk_norm_rope(k_new, norm.weight, cos.view(B, -1), sin.view(B, -1), norm.eps)
    assert torch.equal(k_cache[:, :, 137], ref_k)

    n = int(pos) + 1
    gate = qg[:, :, D:]
    for num_splits in (1, 16):
        out = decode_attention(out_q, k_cache, v_cache, pos, gate, D**-0.5, num_splits=num_splits)
        kk = k_cache[:, :, :n].repeat_interleave(Hq // Hkv, 1)
        vv = v_cache[:, :, :n].repeat_interleave(Hq // Hkv, 1)
        ref = F.scaled_dot_product_attention(out_q.unsqueeze(2).float(), kk.float(), vv.float())[:, :, 0]
        ref = ref.to(BF16) * torch.sigmoid(gate)
        assert _rel(out, ref) < 1e-2, num_splits


if __name__ == "__main__":
    for fn in (
        test_rmsnorm, test_gated_rmsnorm, test_conv1d_update, test_deltanet_decode,
        test_moe_route, test_qk_norm_rope_and_attention,
    ):
        fn()
        print(f"{fn.__name__}: OK", flush=True)
    print("qwen35 decode kernel tests: OK")
