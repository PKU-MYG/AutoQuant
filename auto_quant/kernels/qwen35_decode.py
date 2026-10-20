"""Fused Triton kernels for single-token Qwen3.5-MoE decode.

Each kernel replaces a chain of small PyTorch ops from the HF reference implementation
(``modeling_qwen3_5_moe``) and reproduces its bf16 rounding points, so the fused decode
step stays numerically on par with HF while launching ~12 kernels per layer instead of ~80:

* :func:`rmsnorm` - ``Qwen3_5MoeRMSNorm`` (``x * rsqrt(mean(x^2)+eps) * (1 + w)``), optionally
  fused with the preceding residual add.
* :func:`gated_rmsnorm` - ``Qwen3_5MoeRMSNormGated`` (``norm(x) * w * silu(z)``).
* :func:`conv1d_update_silu` - ``torch_causal_conv1d_update`` (+ SiLU), in-place conv state.
* :func:`deltanet_decode` - post-conv Q/K/V split, L2 norm, gating and the gated delta-rule
  recurrence (``torch_recurrent_gated_delta_rule``, T=1) with an in-place fp32 state; adapted
  from ExecuTorch ``fused_deltanet_decode.py`` (BSD).
* :func:`moe_route` - softmax + top-k + renormalisation of ``Qwen3_5MoeTopKRouter`` plus the
  sigmoid shared-expert gate, emitted as one ``[T, top_k + 1]`` routing table.
* :func:`qk_norm_rope` - per-head ``q_norm`` / ``k_norm`` followed by partial RoPE.
* :func:`decode_attention` - split-K (flash-decoding) GQA attention over the valid prefix of
  a static KV cache, with the output gate ``* sigmoid(gate)`` fused into the reduction.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------- #
# RMSNorm variants
# --------------------------------------------------------------------------- #


@triton.jit
def _rmsnorm_kernel(
    x_ptr, r_ptr, w_ptr, y_ptr, s_ptr,
    N, eps,
    stride_x, stride_r, stride_y, stride_s,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0)
    if HAS_RESIDUAL:
        r = tl.load(r_ptr + row * stride_r + offs, mask=mask, other=0.0)
        x = (x.to(tl.float32) + r.to(tl.float32)).to(s_ptr.dtype.element_ty)
        tl.store(s_ptr + row * stride_s + offs, x, mask=mask)
    x = x.to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, (x * inv * (1.0 + w)).to(y_ptr.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None):
    """``Qwen3_5MoeRMSNorm(x)``; with ``residual`` returns ``(x + residual, norm(x + residual))``."""
    shape = x.shape
    N = shape[-1]
    x2 = x.reshape(-1, N)
    y = torch.empty_like(x2)
    if residual is not None:
        r2 = residual.reshape(-1, N)
        s = torch.empty_like(x2)
    else:
        r2, s = x2, y
    _rmsnorm_kernel[(x2.shape[0],)](
        x2, r2, weight, y, s,
        N, eps,
        x2.stride(0), r2.stride(0), y.stride(0), s.stride(0),
        HAS_RESIDUAL=residual is not None,
        BLOCK=triton.next_power_of_2(N),
        num_warps=4 if N >= 1024 else 1,
    )
    if residual is not None:
        return s.view(shape), y.view(shape)
    return y.view(shape)


@triton.jit
def _gated_rmsnorm_kernel(
    x_ptr, z_ptr, w_ptr, y_ptr,
    H, N, eps,
    stride_xb, stride_xh, stride_zb, stride_zh, stride_yb, stride_yh,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // H
    h = row % H
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + b * stride_xb + h * stride_xh + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + b * stride_zb + h * stride_zh + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    dt = y_ptr.dtype.element_ty
    n = (x * tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)).to(dt)
    n = (w.to(tl.float32) * n.to(tl.float32)).to(dt)
    y = n.to(tl.float32) * (z * tl.sigmoid(z))
    tl.store(y_ptr + b * stride_yb + h * stride_yh + offs, y.to(dt), mask=mask)


def gated_rmsnorm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``Qwen3_5MoeRMSNormGated`` over ``[B, H, D]`` views (``z`` may be strided)."""
    B, H, D = x.shape
    y = torch.empty((B, H, D), device=x.device, dtype=x.dtype)
    _gated_rmsnorm_kernel[(B * H,)](
        x, z, weight, y,
        H, D, eps,
        x.stride(0), x.stride(1), z.stride(0), z.stride(1), y.stride(0), y.stride(1),
        BLOCK=triton.next_power_of_2(D),
        num_warps=1,
    )
    return y


# --------------------------------------------------------------------------- #
# GatedDeltaNet decode
# --------------------------------------------------------------------------- #


@triton.jit
def _conv1d_update_silu_kernel(
    x_ptr, state_ptr, w_ptr, y_ptr,
    C,
    stride_xb, stride_sb, stride_sc, stride_sk, stride_yb,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    s_row = state_ptr + b * stride_sb + c * stride_sc
    s1 = tl.load(s_row + 1 * stride_sk, mask=mask, other=0.0)
    s2 = tl.load(s_row + 2 * stride_sk, mask=mask, other=0.0)
    s3 = tl.load(s_row + 3 * stride_sk, mask=mask, other=0.0)
    x = tl.load(x_ptr + b * stride_xb + c, mask=mask, other=0.0).to(s1.dtype)
    w0 = tl.load(w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)
    acc = s1.to(tl.float32) * w0 + s2.to(tl.float32) * w1 + s3.to(tl.float32) * w2 + x.to(tl.float32) * w3
    acc = acc.to(y_ptr.dtype.element_ty).to(tl.float32)
    tl.store(s_row + 0 * stride_sk, s1, mask=mask)
    tl.store(s_row + 1 * stride_sk, s2, mask=mask)
    tl.store(s_row + 2 * stride_sk, s3, mask=mask)
    tl.store(s_row + 3 * stride_sk, x, mask=mask)
    tl.store(y_ptr + b * stride_yb + c, (acc * tl.sigmoid(acc)).to(y_ptr.dtype.element_ty), mask=mask)


def conv1d_update_silu(x: torch.Tensor, conv_state: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv (kernel 4) for one new token; updates ``conv_state [B, C, 4]`` in place.

    HF allocates the state with ``zeros_like`` of the transposed prefill tensor, so any strides are accepted.
    """
    B, C = x.shape
    if conv_state.shape[-1] != 4:
        raise ValueError("conv1d_update_silu expects a kernel-4 conv state")
    w = weight.reshape(C, 4)
    y = torch.empty((B, C), device=x.device, dtype=x.dtype)
    BLOCK_C = 256
    _conv1d_update_silu_kernel[(B, triton.cdiv(C, BLOCK_C))](
        x, conv_state, w, y,
        C,
        x.stride(0), conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), y.stride(0),
        BLOCK_C=BLOCK_C,
        num_warps=2,
    )
    return y


@triton.jit
def _l2norm_in_dtype(x):
    """HF ``l2norm`` evaluated in the activation dtype (bf16 rounding after each op), returned as fp32."""
    dt = x.dtype
    xf = x.to(tl.float32)
    ss = tl.sum((xf * xf).to(dt).to(tl.float32), axis=0).to(dt).to(tl.float32)
    inv = tl.rsqrt((ss + 1e-6).to(dt).to(tl.float32)).to(dt).to(tl.float32)
    return (xf * inv).to(dt).to(tl.float32)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_V": 16}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_V": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_V": 32}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_V": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_V": 128}, num_warps=8, num_stages=1),
    ],
    key=["K", "V", "H"],
    restore_value=["state_ptr"],
)
@triton.jit
def _deltanet_decode_kernel(
    qkv_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, state_ptr, o_ptr,
    stride_qkv, stride_a, stride_b,
    stride_sb, stride_sh, stride_sk,
    stride_ob, stride_oh,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    KEY_DIM: tl.constexpr,
    V_PER_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    bid = pid // H
    h = pid % H
    kh = h // V_PER_K
    offs_v = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_k = tl.arange(0, K)
    base = qkv_ptr + bid * stride_qkv

    q = _l2norm_in_dtype(tl.load(base + kh * K + offs_k)) * (1.0 / tl.sqrt(K * 1.0))
    k = _l2norm_in_dtype(tl.load(base + KEY_DIM + kh * K + offs_k))
    v = tl.load(base + 2 * KEY_DIM + h * V + offs_v).to(tl.float32)

    a = tl.load(a_ptr + bid * stride_a + h).to(tl.float32) + tl.load(dtb_ptr + h).to(tl.float32)
    softplus = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(a)))
    decay = tl.exp(-tl.exp(tl.load(alog_ptr + h).to(tl.float32)) * softplus)
    b_raw = tl.load(b_ptr + bid * stride_b + h)
    beta = tl.sigmoid(b_raw.to(tl.float32)).to(b_raw.dtype).to(tl.float32)

    s_ptrs = state_ptr + bid * stride_sb + h * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :]
    s = tl.load(s_ptrs).to(tl.float32) * decay
    delta = (v - tl.sum(s * k[:, None], axis=0)) * beta
    s = s + k[:, None] * delta[None, :]
    tl.store(s_ptrs, s.to(state_ptr.dtype.element_ty))
    out = tl.sum(s * q[:, None], axis=0)
    tl.store(o_ptr + bid * stride_ob + h * stride_oh + offs_v, out.to(o_ptr.dtype.element_ty))


def deltanet_decode(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
) -> torch.Tensor:
    """One gated delta-rule step; ``state [B, H, K, V]`` is updated in place. Returns ``[B, H, V]``."""
    B = qkv.shape[0]
    _, H, K, V = state.shape
    if state.stride(-1) != 1:
        raise ValueError("recurrent state must be contiguous in V")
    out = torch.empty((B, H, V), device=qkv.device, dtype=qkv.dtype)
    _deltanet_decode_kernel[lambda meta: (B * H, triton.cdiv(V, meta["BLOCK_V"]))](
        qkv, a, b, A_log, dt_bias, state, out,
        qkv.stride(0), a.stride(0), b.stride(0),
        state.stride(0), state.stride(1), state.stride(2),
        out.stride(0), out.stride(1),
        H=H, K=K, V=V, KEY_DIM=num_k_heads * K, V_PER_K=H // num_k_heads,
    )
    return out


# --------------------------------------------------------------------------- #
# MoE routing
# --------------------------------------------------------------------------- #


@triton.jit
def _moe_route_kernel(
    logits_ptr, ids_ptr, w_ptr,
    E, stride_l, stride_i, stride_w,
    TOP_K: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    row = logits_ptr + t * stride_l
    logit = tl.load(row + offs, mask=mask, other=float("-inf")).to(tl.float32)
    p = tl.exp(logit - tl.max(logit, axis=0))
    p = tl.where(mask, p, 0.0)
    p = p / tl.sum(p, axis=0)
    slots = tl.arange(0, BLOCK_K)
    vals = tl.zeros((BLOCK_K,), dtype=tl.float32)
    idx = tl.zeros((BLOCK_K,), dtype=tl.int32)
    for j in tl.static_range(TOP_K):
        best = tl.max(p, axis=0)
        arg = tl.argmax(p, axis=0)
        vals = tl.where(slots == j, best, vals)
        idx = tl.where(slots == j, arg.to(tl.int32), idx)
        p = tl.where(offs == arg, -1.0, p)
    w = vals / tl.sum(vals, axis=0)
    w = w.to(w_ptr.dtype.element_ty).to(tl.float32)
    n_out = TOP_K
    if HAS_SHARED:
        g = tl.load(row + E).to(tl.float32)
        w = tl.where(slots == TOP_K, tl.sigmoid(g), w)
        idx = tl.where(slots == TOP_K, E, idx)
        n_out = TOP_K + 1
    out_mask = slots < n_out
    tl.store(ids_ptr + t * stride_i + slots, idx, mask=out_mask)
    tl.store(w_ptr + t * stride_w + slots, w.to(w_ptr.dtype.element_ty), mask=out_mask)


def moe_route(logits: torch.Tensor, num_experts: int, top_k: int, has_shared: bool):
    """Routing table from router logits ``[T, E (+1 shared-gate column)]``.

    Returns ``(ids int32 [T, k'], weights [T, k'])`` with ``k' = top_k (+1)``; the shared
    expert (if any) is id ``E`` with weight ``sigmoid(shared_gate_logit)``.
    """
    T = logits.shape[0]
    k_out = top_k + int(has_shared)
    ids = torch.empty((T, k_out), device=logits.device, dtype=torch.int32)
    weights = torch.empty((T, k_out), device=logits.device, dtype=logits.dtype)
    if T:
        _moe_route_kernel[(T,)](
            logits, ids, weights,
            num_experts, logits.stride(0), ids.stride(0), weights.stride(0),
            TOP_K=top_k,
            HAS_SHARED=has_shared,
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=triton.next_power_of_2(k_out),
            num_warps=1,
        )
    return ids, weights


# --------------------------------------------------------------------------- #
# Full attention decode
# --------------------------------------------------------------------------- #


@triton.jit
def _qk_norm_rope_kernel(
    x_ptr, w_ptr, cos_ptr, sin_ptr, y_ptr, pos_ptr,
    H, eps,
    stride_xb, stride_xh, stride_cb, stride_yb, stride_yh, stride_yl,
    D: tl.constexpr,
    ROT: tl.constexpr,
    TO_CACHE: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // H
    h = row % H
    d = tl.arange(0, D)
    half: tl.constexpr = ROT // 2
    partner = tl.where(d < half, d + half, tl.where(d < ROT, d - half, d))
    x_row = x_ptr + b * stride_xb + h * stride_xh
    x = tl.load(x_row + d).to(tl.float32)
    xp = tl.load(x_row + partner).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    wp = tl.load(w_ptr + partner).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    dt = y_ptr.dtype.element_ty
    y = (x * inv * (1.0 + w)).to(dt).to(tl.float32)
    yp = (xp * inv * (1.0 + wp)).to(dt).to(tl.float32)
    rot = d < ROT
    c = tl.load(cos_ptr + b * stride_cb + d, mask=rot, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + b * stride_cb + d, mask=rot, other=0.0).to(tl.float32)
    sign = tl.where(d < half, -1.0, 1.0)
    r = (y * c).to(dt).to(tl.float32) + (sign * yp * s).to(dt).to(tl.float32)
    out = tl.where(rot, r, y).to(dt)
    if TO_CACHE:
        pos = tl.load(pos_ptr)
        tl.store(y_ptr + b * stride_yb + h * stride_yh + pos * stride_yl + d, out)
    else:
        tl.store(y_ptr + b * stride_yb + h * stride_yh + d, out)


def qk_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    cache: torch.Tensor | None = None,
    pos: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """RMSNorm(1+w) per head of ``x [B, H, D]`` (strided ok) then partial RoPE.

    ``cos`` / ``sin``: ``[B, ROT]``. With ``cache [B, H, L, D]`` and ``pos`` (device scalar
    tensor) the result is written to ``cache[:, :, pos]`` instead of being returned.
    """
    B, H, D = x.shape
    ROT = cos.shape[-1]
    if cache is None:
        y = torch.empty((B, H, D), device=x.device, dtype=x.dtype)
        strides = (y.stride(0), y.stride(1), 0)
    else:
        y = cache
        strides = (cache.stride(0), cache.stride(1), cache.stride(2))
    _qk_norm_rope_kernel[(B * H,)](
        x, weight, cos, sin, y, pos if pos is not None else x,
        H, eps,
        x.stride(0), x.stride(1), cos.stride(0), *strides,
        D=D, ROT=ROT, TO_CACHE=cache is not None,
        num_warps=2,
    )
    return None if cache is not None else y


@triton.jit
def _attn_split_kernel(
    q_ptr, k_ptr, v_ptr, pos_ptr, m_ptr, l_ptr, acc_ptr,
    Hkv, scale,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_kl,
    stride_vb, stride_vh, stride_vl,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_L: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = bh // Hkv
    hk = bh % Hkv
    n = tl.load(pos_ptr) + 1
    chunk = tl.cdiv(tl.cdiv(n, NUM_SPLITS), BLOCK_L) * BLOCK_L
    start = sp * chunk
    end = tl.minimum(start + chunk, n)
    g = tl.arange(0, BLOCK_G)
    d = tl.arange(0, D)
    q = tl.load(
        q_ptr + b * stride_qb + (hk * G + g)[:, None] * stride_qh + d[None, :], mask=(g < G)[:, None], other=0.0
    )
    m_i = tl.full((BLOCK_G,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_G, D), dtype=tl.float32)
    k_base = k_ptr + b * stride_kb + hk * stride_kh
    v_base = v_ptr + b * stride_vb + hk * stride_vh
    for s0 in range(start, end, BLOCK_L):
        offs_l = s0 + tl.arange(0, BLOCK_L)
        lm = offs_l < end
        k = tl.load(k_base + offs_l[:, None] * stride_kl + d[None, :], mask=lm[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        qk = tl.where(lm[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_base + offs_l[:, None] * stride_vl + d[None, :], mask=lm[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    o = (bh * NUM_SPLITS + sp) * BLOCK_G
    tl.store(m_ptr + o + g, m_i)
    tl.store(l_ptr + o + g, l_i)
    tl.store(acc_ptr + (o + g)[:, None] * D + d[None, :], acc)


@triton.jit
def _attn_reduce_kernel(
    m_ptr, l_ptr, acc_ptr, gate_ptr, out_ptr,
    Hkv,
    stride_gb, stride_gh, stride_ob, stride_oh,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_G: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // Hkv
    hk = bh % Hkv
    g = tl.arange(0, BLOCK_G)
    d = tl.arange(0, D)
    m_all = tl.full((BLOCK_G,), float("-inf"), dtype=tl.float32)
    for sp in range(NUM_SPLITS):
        m_all = tl.maximum(m_all, tl.load(m_ptr + (bh * NUM_SPLITS + sp) * BLOCK_G + g))
    l_all = tl.zeros((BLOCK_G,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_G, D), dtype=tl.float32)
    for sp in range(NUM_SPLITS):
        o = (bh * NUM_SPLITS + sp) * BLOCK_G
        m = tl.load(m_ptr + o + g)
        w = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_all))
        l_all += tl.load(l_ptr + o + g) * w
        acc += tl.load(acc_ptr + (o + g)[:, None] * D + d[None, :]) * w[:, None]
    dt = out_ptr.dtype.element_ty
    attn = (acc / l_all[:, None]).to(dt)
    gmask = (g < G)[:, None]
    heads = (hk * G + g)[:, None]
    gate = tl.load(gate_ptr + b * stride_gb + heads * stride_gh + d[None, :], mask=gmask, other=0.0)
    gate = tl.sigmoid(gate.to(tl.float32)).to(dt)
    y = (attn.to(tl.float32) * gate.to(tl.float32)).to(dt)
    tl.store(out_ptr + b * stride_ob + heads * stride_oh + d[None, :], y, mask=gmask)


def decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos: torch.Tensor,
    gate: torch.Tensor,
    scale: float,
    num_splits: int = 16,
) -> torch.Tensor:
    """``softmax(q k^T * scale) v * sigmoid(gate)`` for one query token over ``cache[:, :, :pos+1]``.

    ``q`` / ``gate``: ``[B, Hq, D]`` (strided ok); caches ``[B, Hkv, L, D]``. Returns ``[B, Hq, D]``.
    """
    B, Hq, D = q.shape
    Hkv = k_cache.shape[1]
    G = Hq // Hkv
    BLOCK_G = max(16, triton.next_power_of_2(G))
    dev = q.device
    m = torch.empty((B * Hkv, num_splits, BLOCK_G), device=dev, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty((B * Hkv, num_splits, BLOCK_G, D), device=dev, dtype=torch.float32)
    _attn_split_kernel[(B * Hkv, num_splits)](
        q, k_cache, v_cache, pos, m, l, acc,
        Hkv, scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        G=G, D=D, BLOCK_G=BLOCK_G, BLOCK_L=32, NUM_SPLITS=num_splits,
        num_warps=4, num_stages=2,
    )
    out = torch.empty((B, Hq, D), device=dev, dtype=q.dtype)
    _attn_reduce_kernel[(B * Hkv,)](
        m, l, acc, gate, out,
        Hkv,
        gate.stride(0), gate.stride(1), out.stride(0), out.stride(1),
        G=G, D=D, BLOCK_G=BLOCK_G, NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out
