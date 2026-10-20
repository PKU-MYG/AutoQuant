"""Triton W4A16 kernels: packed int4 weights x bf16/fp16 activations.

Packed weight layout (shared by dense and MoE kernels; identical to the ExecuTorch
CUDA backend / vLLM ``fused_moe_kernel_gptq_awq`` layout):

* ``qweight``: ``uint8 [N, K // 2]`` (MoE: ``[E, N, K // 2]``). Byte ``j`` of row ``n``
  holds column ``2j`` in the low nibble and column ``2j + 1`` in the high nibble.
* Each nibble is the unsigned code ``u = q - qmin`` (``q + 8`` for symmetric int4).
* ``scales``: ``fp32 [N]`` (MoE: ``[E, N]``), one scale per output channel.
* Dequantized weight: ``w[n, k] = (u[n, k] - zero[n]) * scales[n]`` with ``zero = 8``
  for symmetric checkpoints, or a per-channel ``uint8 [N]`` zero point otherwise.

Because scales are per output channel they are applied once to the fp32 accumulator,
so the inner loops only unpack nibbles and subtract the zero point.

Kernel structure and decode/prefill tile configs follow
``executorch/backends/cuda/triton/kernels/{fused_moe,int4_matmul}.py`` (BSD), whose
INT4 unpacking is in turn adapted from vLLM (Apache-2.0). Additions here: per-channel
fp32 scales, SiLU fused into the gate/up epilogue so the expert intermediate can be
Hadamard-rotated before ``down_proj`` (QuaRot online compensation), and an optional
shared expert folded in as an extra expert id.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

SYM_ZERO = 8


def pack_uint4(codes: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 4-bit codes ``[..., K]`` (values 0..15) into ``uint8 [..., K // 2]``."""
    if codes.shape[-1] % 2:
        raise ValueError(f"K must be even for int4 packing, got {codes.shape[-1]}")
    c = codes.to(torch.uint8)
    return (c[..., 0::2] & 0x0F) | ((c[..., 1::2] & 0x0F) << 4)


def unpack_uint4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_uint4`; returns ``uint8 [..., 2 * K_packed]``."""
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def dequant_w4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference dequantization (torch ops) for tests and export verification."""
    u = unpack_uint4(qweight).to(torch.float32)
    z = SYM_ZERO if zeros is None else zeros.to(torch.float32).unsqueeze(-1)
    return ((u - z) * scales.to(torch.float32).unsqueeze(-1)).to(dtype)


# --------------------------------------------------------------------------- #
# Dense linear
# --------------------------------------------------------------------------- #

_MATVEC_CONFIGS = [
    triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
    for bn, bk, w, s in (
        (4, 256, 2, 3),
        (8, 256, 2, 3),
        (8, 512, 4, 3),
        (16, 256, 4, 3),
        (16, 512, 4, 4),
        (32, 256, 4, 3),
        (4, 512, 4, 4),
        (8, 128, 2, 4),
    )
]


@triton.autotune(configs=_MATVEC_CONFIGS, key=["N", "K", "HAS_ZERO"])
@triton.jit
def _w4a16_matvec_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    z_ptr,
    y_ptr,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_ym,
    HAS_ZERO: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_b = tl.arange(0, BLOCK_K // 2)
    if HAS_ZERO:
        zero = tl.load(z_ptr + offs_n, mask=n_mask, other=0).to(tl.float32)[:, None]
    else:
        zero = 8.0
    half_k = K // 2
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_row = w_ptr + offs_n[:, None].to(tl.int64) * stride_wn
    x_row = x_ptr + m * stride_xm
    for kb in range(0, half_k, BLOCK_K // 2):
        b_idx = kb + offs_b
        b_mask = b_idx < half_k
        w = tl.load(w_row + b_idx[None, :], mask=n_mask[:, None] & b_mask[None, :], other=0)
        xe = tl.load(x_row + 2 * b_idx, mask=b_mask, other=0.0).to(tl.float32)
        xo = tl.load(x_row + 2 * b_idx + 1, mask=b_mask, other=0.0).to(tl.float32)
        lo = (w & 0xF).to(tl.float32) - zero
        hi = (w >> 4).to(tl.float32) - zero
        acc += tl.sum(lo * xe[None, :] + hi * xo[None, :], axis=1)
    s = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
    tl.store(y_ptr + m * stride_ym + offs_n, (acc * s).to(y_ptr.dtype.element_ty), mask=n_mask)


_GEMM_CONFIGS = [
    triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8}, num_warps=w, num_stages=s)
    for bm, bn, bk, w, s in (
        (128, 128, 128, 8, 3),
        (128, 256, 64, 8, 3),
        (64, 128, 128, 4, 4),
        (128, 64, 128, 4, 3),
        (64, 256, 64, 4, 4),
        (64, 64, 128, 4, 4),
        (16, 128, 128, 4, 5),
        (16, 64, 128, 4, 5),
        (32, 128, 128, 4, 4),
        (32, 256, 64, 4, 4),
    )
]


@triton.autotune(configs=_GEMM_CONFIGS, key=["M_BUCKET", "N", "K", "HAS_ZERO"])
@triton.jit
def _w4a16_gemm_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    z_ptr,
    c_ptr,
    M,
    N,
    K,
    M_BUCKET,
    stride_am,
    stride_wn,
    stride_cm,
    HAS_ZERO: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * stride_wn + (offs_k[:, None] // 2)
    shift = ((offs_k % 2) * 4).to(tl.uint8)[:, None]
    if HAS_ZERO:
        zero = tl.load(z_ptr + offs_n, mask=n_mask, other=0).to(tl.int16)[None, :]
    else:
        zero = 8

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
        w = ((w >> shift) & 0xF).to(tl.int16) - zero
        acc = tl.dot(a, w.to(a.dtype), acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K // 2

    s = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
    c = (acc * s[None, :]).to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, c, mask=m_mask[:, None] & n_mask[None, :])


MATVEC_MAX_M = 4


def _m_bucket(m: int) -> int:
    return min(triton.next_power_of_2(m), 4096)


def w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None = None,
) -> torch.Tensor:
    """``y = x @ dequant(qweight).T`` without materializing the dense weight."""
    N, K = qweight.shape[0], qweight.shape[1] * 2
    if x.shape[-1] != K:
        raise ValueError(f"input dim {x.shape[-1]} != packed weight K {K}")
    out_shape = (*x.shape[:-1], N)
    x2 = x.reshape(-1, K)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0:
        return y.view(out_shape)
    has_zero = zeros is not None
    z = zeros if has_zero else scales
    if M <= MATVEC_MAX_M:
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), M)  # noqa: E731
        _w4a16_matvec_kernel[grid](
            x2, qweight, scales, z, y,
            N, K,
            x2.stride(0), qweight.stride(0), y.stride(0),
            HAS_ZERO=has_zero,
        )
    else:
        grid = lambda meta: (  # noqa: E731
            triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
        )
        _w4a16_gemm_kernel[grid](
            x2, qweight, scales, z, y,
            M, N, K, _m_bucket(M),
            x2.stride(0), qweight.stride(0), y.stride(0),
            HAS_ZERO=has_zero,
        )
    return y.view(out_shape)


# --------------------------------------------------------------------------- #
# Fused MoE (SwiGLU experts): gate_up -> silu*up -> [online Hadamard] -> down
# --------------------------------------------------------------------------- #
#
# Expert weights: w13 ``uint8 [E, 2I, H // 2]`` (gate rows [0, I), up rows [I, 2I)),
# w2 ``uint8 [E, H, I // 2]``; scales ``fp32 [E, 2I]`` / ``[E, H]``. Routing is given
# per token as ``topk_ids / topk_weights [T, KK]``; a shared expert can be folded in
# as an extra expert id with its sigmoid gate as the routing weight.

_MOE_GEMV_CONFIGS = [
    triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
    for bn, bk, w, s in (
        (8, 256, 2, 3),
        (8, 512, 4, 3),
        (16, 256, 2, 4),
        (16, 256, 4, 3),
        (16, 512, 4, 3),
        (32, 256, 4, 3),
        (32, 128, 4, 4),
    )
]


@triton.autotune(configs=_MOE_GEMV_CONFIGS, key=["I", "K"])
@triton.jit
def _moe_gate_up_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    ids_ptr,
    out_ptr,
    I,
    K,
    KK,
    stride_xt,
    stride_we,
    stride_wn,
    stride_se,
    stride_op,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    p = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(ids_ptr + p).to(tl.int64)
    t = p // KK
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_b = tl.arange(0, BLOCK_K // 2)
    wg_row = w_ptr + e * stride_we + offs_n[:, None].to(tl.int64) * stride_wn
    wu_row = wg_row + I * stride_wn
    x_row = x_ptr + t * stride_xt
    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for kb in range(0, K // 2, BLOCK_K // 2):
        b_idx = kb + offs_b
        xe = tl.load(x_row + 2 * b_idx).to(tl.float32)[None, :]
        xo = tl.load(x_row + 2 * b_idx + 1).to(tl.float32)[None, :]
        wg = tl.load(wg_row + b_idx[None, :])
        wu = tl.load(wu_row + b_idx[None, :])
        acc_g += tl.sum(((wg & 0xF).to(tl.float32) - 8.0) * xe + ((wg >> 4).to(tl.float32) - 8.0) * xo, axis=1)
        acc_u += tl.sum(((wu & 0xF).to(tl.float32) - 8.0) * xe + ((wu >> 4).to(tl.float32) - 8.0) * xo, axis=1)
    g = acc_g * tl.load(s_ptr + e * stride_se + offs_n)
    u = acc_u * tl.load(s_ptr + e * stride_se + I + offs_n)
    h = g * tl.sigmoid(g) * u
    tl.store(out_ptr + p * stride_op + offs_n, h.to(out_ptr.dtype.element_ty))


_MOE_DOWN_GEMV_CONFIGS = [
    triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
    for bn, bk, w, s in (
        (4, 512, 2, 3),
        (4, 512, 4, 3),
        (8, 512, 4, 3),
        (8, 512, 4, 4),
        (16, 512, 4, 3),
        (2, 512, 2, 4),
        (8, 256, 2, 4),
        (16, 256, 4, 4),
    )
]


@triton.jit
def _sym_lo(w):
    """Low nibble of uint8 ``w`` minus 8 as fp32 (exponent-bias trick, no int->float convert)."""
    return ((w & 0xF).to(tl.int32) | 0x4B000000).to(tl.float32, bitcast=True) - 8388616.0


@triton.jit
def _sym_hi(w):
    return ((w >> 4).to(tl.int32) | 0x4B000000).to(tl.float32, bitcast=True) - 8388616.0


@triton.autotune(configs=_MOE_DOWN_GEMV_CONFIGS, key=["N", "K"])
@triton.jit
def _moe_down_gemv_kernel(
    h_ptr,
    w_ptr,
    s_ptr,
    ids_ptr,
    rw_ptr,
    out_ptr,
    N,
    K,
    KK,
    stride_hp,
    stride_we,
    stride_wn,
    stride_se,
    stride_ot,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One flat loop over (pair, k-block) so the software pipeliner prefetches the next
    # expert's rows while the current one is reduced (a nested pair/k loop is not pipelined).
    t = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_b = tl.arange(0, BLOCK_K // 2)
    nkb = K // BLOCK_K
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for it in range(0, KK * nkb):
        kk = it // nkb
        b_idx = (it % nkb) * (BLOCK_K // 2) + offs_b
        p = t * KK + kk
        e = tl.load(ids_ptr + p).to(tl.int64)
        rw = tl.load(rw_ptr + p).to(tl.float32)
        w = tl.load(w_ptr + e * stride_we + offs_n[:, None].to(tl.int64) * stride_wn + b_idx[None, :])
        he = tl.load(h_ptr + p * stride_hp + 2 * b_idx).to(tl.float32)[None, :]
        ho = tl.load(h_ptr + p * stride_hp + 2 * b_idx + 1).to(tl.float32)[None, :]
        part = tl.sum(_sym_lo(w) * he + _sym_hi(w) * ho, axis=1)
        acc += part * tl.load(s_ptr + e * stride_se + offs_n) * rw
    tl.store(out_ptr + t * stride_ot + offs_n, acc.to(out_ptr.dtype.element_ty))


# (BLOCK_N=128, BLOCK_K=128) is left out: Triton 3.5 on sm_89 produced illegal memory
# accesses for it in the gate/up kernel (two 128x128 weight tiles per stage).
_MOE_MM_CONFIGS = [
    triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
    for bn, bk, w, s in (
        (64, 64, 4, 3),
        (64, 128, 4, 3),
        (128, 64, 4, 3),
        (64, 128, 8, 4),
        (128, 64, 8, 4),
    )
]


@triton.autotune(configs=_MOE_MM_CONFIGS, key=["I", "K", "BLOCK_M"])
@triton.jit
def _moe_gate_up_mm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_ptr,
    out_ptr,
    I,
    K,
    KK,
    P,
    stride_xt,
    stride_we,
    stride_wn,
    stride_se,
    stride_op,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(I, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m * BLOCK_M >= tl.load(num_post_ptr):
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pair = tl.load(sorted_ids_ptr + offs_m)
    valid = pair < P
    tok = (pair // KK).to(tl.int64)
    e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = x_ptr + tok[:, None] * stride_xt + offs_k[None, :]
    wg_ptrs = w_ptr + e * stride_we + offs_n[None, :].to(tl.int64) * stride_wn + (offs_k[:, None] // 2)
    wu_ptrs = wg_ptrs + I * stride_wn
    shift = ((offs_k % 2) * 4).to(tl.uint8)[:, None]
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
        wg = ((tl.load(wg_ptrs) >> shift) & 0xF).to(tl.int16) - 8
        wu = ((tl.load(wu_ptrs) >> shift) & 0xF).to(tl.int16) - 8
        acc_g = tl.dot(a, wg.to(a.dtype), acc_g)
        acc_u = tl.dot(a, wu.to(a.dtype), acc_u)
        a_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K // 2
        wu_ptrs += BLOCK_K // 2
    g = acc_g * tl.load(s_ptr + e * stride_se + offs_n)[None, :]
    u = acc_u * tl.load(s_ptr + e * stride_se + I + offs_n)[None, :]
    h = g * tl.sigmoid(g) * u
    out_ptrs = out_ptr + pair[:, None].to(tl.int64) * stride_op + offs_n[None, :]
    tl.store(out_ptrs, h.to(out_ptr.dtype.element_ty), mask=valid[:, None])


@triton.autotune(configs=_MOE_MM_CONFIGS, key=["N", "K", "BLOCK_M"])
@triton.jit
def _moe_down_mm_kernel(
    h_ptr,
    w_ptr,
    s_ptr,
    rw_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_ptr,
    out_ptr,
    N,
    K,
    P,
    stride_hp,
    stride_we,
    stride_wn,
    stride_se,
    stride_op,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m * BLOCK_M >= tl.load(num_post_ptr):
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pair = tl.load(sorted_ids_ptr + offs_m)
    valid = pair < P
    pair64 = pair.to(tl.int64)
    e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = h_ptr + pair64[:, None] * stride_hp + offs_k[None, :]
    w_ptrs = w_ptr + e * stride_we + offs_n[None, :].to(tl.int64) * stride_wn + (offs_k[:, None] // 2)
    shift = ((offs_k % 2) * 4).to(tl.uint8)[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=valid[:, None], other=0.0)
        w = ((tl.load(w_ptrs) >> shift) & 0xF).to(tl.int16) - 8
        acc = tl.dot(a, w.to(a.dtype), acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K // 2
    rw = tl.load(rw_ptr + pair64, mask=valid, other=0.0).to(tl.float32)
    acc = acc * tl.load(s_ptr + e * stride_se + offs_n)[None, :] * rw[:, None]
    out_ptrs = out_ptr + pair64[:, None] * stride_op + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=valid[:, None])


def moe_align_block_size(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    """Group (token, slot) pairs by expert, each group padded to a multiple of ``block_m``.

    Returns ``(sorted_pair_ids, block_expert_ids, num_tokens_post_padded)``; padding
    entries hold ``P = topk_ids.numel()`` and are masked out by the kernels. Output
    shapes depend only on ``(P, num_experts, block_m)`` (no host sync).
    """
    flat = topk_ids.reshape(-1)
    P = flat.numel()
    dev = flat.device
    # scatter_add_ instead of bincount: bincount syncs with the host (not graph-capturable).
    counts = torch.zeros(num_experts, dtype=torch.long, device=dev).scatter_add_(
        0, flat.long(), torch.ones_like(flat, dtype=torch.long)
    )
    padded = (counts + block_m - 1) // block_m * block_m
    ends = torch.cumsum(padded, 0)
    sorted_e, order = torch.sort(flat, stable=True)
    count_starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(P, device=dev) - count_starts[sorted_e]
    dest = (ends - padded)[sorted_e] + rank
    max_padded = min(P + num_experts * (block_m - 1), P * block_m)
    num_blocks = triton.cdiv(max_padded, block_m)
    sorted_ids = torch.full((num_blocks * block_m,), P, dtype=torch.int32, device=dev)
    sorted_ids[dest] = order.to(torch.int32)
    block_starts = torch.arange(num_blocks, device=dev) * block_m
    expert_ids = torch.searchsorted(ends, block_starts, right=True)
    expert_ids = expert_ids.clamp_max_(num_experts - 1).to(torch.int32)
    return sorted_ids, expert_ids, ends[-1:].to(torch.int32)


MOE_GEMV_MAX_PAIRS = 64


def _moe_block_m(num_pairs: int) -> int:
    # ExecuTorch measured BLOCK_M=64 ~1.3x faster than 16 for Qwen3.5 prefill.
    if num_pairs <= 512:
        return 16
    if num_pairs <= 2048:
        return 32
    return 64


def fused_moe_w4a16(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    hadamard_down: bool = False,
) -> torch.Tensor:
    """SwiGLU MoE with symmetric int4 experts; returns ``sum_k w_k * expert_k(x)``.

    ``hadamard_down`` applies the normalized Walsh-Hadamard transform to the expert
    intermediate activation before ``down_proj`` (QuaRot online compensation).
    """
    T, H = x.shape
    E, two_i, _ = w13.shape
    I = two_i // 2
    if H % 512 or I % 512:
        raise ValueError(f"fused_moe_w4a16 needs hidden/intermediate multiples of 512, got {H}/{I}")
    KK = topk_ids.shape[1]
    P = T * KK
    if x.stride(-1) != 1:
        x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    rw = topk_weights.contiguous()
    inter = torch.empty((P, I), device=x.device, dtype=x.dtype)

    if P <= MOE_GEMV_MAX_PAIRS:
        _moe_gate_up_gemv_kernel[lambda meta: (P, triton.cdiv(I, meta["BLOCK_N"]))](
            x, w13, w13_scales, ids, inter,
            I, H, KK,
            x.stride(0), w13.stride(0), w13.stride(1), w13_scales.stride(0), inter.stride(0),
        )
        if hadamard_down:
            inter = hadamard_transform(inter)
        out = torch.empty((T, H), device=x.device, dtype=x.dtype)
        _moe_down_gemv_kernel[lambda meta: (T, triton.cdiv(H, meta["BLOCK_N"]))](
            inter, w2, w2_scales, ids, rw, out,
            H, I, KK,
            inter.stride(0), w2.stride(0), w2.stride(1), w2_scales.stride(0), out.stride(0),
        )
        return out

    block_m = _moe_block_m(P)
    sorted_ids, expert_ids, num_post = moe_align_block_size(ids, block_m, E)
    num_m_blocks = expert_ids.numel()
    _moe_gate_up_mm_kernel[lambda meta: (num_m_blocks * triton.cdiv(I, meta["BLOCK_N"]),)](
        x, w13, w13_scales, sorted_ids, expert_ids, num_post, inter,
        I, H, KK, P,
        x.stride(0), w13.stride(0), w13.stride(1), w13_scales.stride(0), inter.stride(0),
        BLOCK_M=block_m,
    )
    if hadamard_down:
        inter = hadamard_transform(inter)
    out_pairs = torch.empty((P, H), device=x.device, dtype=x.dtype)
    _moe_down_mm_kernel[lambda meta: (num_m_blocks * triton.cdiv(H, meta["BLOCK_N"]),)](
        inter, w2, w2_scales, rw.reshape(-1), sorted_ids, expert_ids, num_post, out_pairs,
        H, I, P,
        inter.stride(0), w2.stride(0), w2.stride(1), w2_scales.stride(0), out_pairs.stride(0),
        BLOCK_M=block_m,
    )
    return out_pairs.view(T, KK, H).sum(dim=1)


def hadamard_transform(x: torch.Tensor) -> torch.Tensor:
    import fast_hadamard_transform

    n = x.shape[-1]
    return fast_hadamard_transform.hadamard_transform(x, scale=n ** -0.5)


def fused_moe_reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    hadamard_down: bool = False,
) -> torch.Tensor:
    """Dequantize-then-matmul reference for :func:`fused_moe_w4a16` (fp32 math)."""
    from auto_quant.algorithms.transforms.rotation.hadamard import matmul_hadU

    T, H = x.shape
    I = w13.shape[1] // 2
    out = torch.zeros((T, H), device=x.device, dtype=torch.float32)
    xf = x.float()
    for e in torch.unique(topk_ids).tolist():
        tok, slot = torch.nonzero(topk_ids == e, as_tuple=True)
        gu = xf[tok] @ dequant_w4(w13[e], w13_scales[e], dtype=torch.float32).T
        h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
        if hadamard_down:
            h = matmul_hadU(h)
        y = h @ dequant_w4(w2[e], w2_scales[e], dtype=torch.float32).T
        out.index_add_(0, tok, topk_weights[tok, slot].float()[:, None] * y)
    return out
