"""Triton W4A16 dense / fused-MoE kernels vs dequantize-then-matmul references."""

from __future__ import annotations

import torch

from auto_quant.kernels.w4a16 import (
    dequant_w4,
    fused_moe_reference,
    fused_moe_w4a16,
    moe_align_block_size,
    pack_uint4,
    unpack_uint4,
    w4a16_linear,
)


def _rand_weight(shape, device="cuda"):
    codes = torch.randint(0, 16, shape, device=device, dtype=torch.uint8)
    scales = torch.rand(shape[:-1], device=device, dtype=torch.float32) * 0.02 + 1e-3
    return pack_uint4(codes), scales


def _rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def test_pack_roundtrip():
    codes = torch.randint(0, 16, (7, 64), dtype=torch.uint8)
    assert torch.equal(unpack_uint4(pack_uint4(codes)), codes)


def test_dense_linear():
    torch.manual_seed(0)
    for N, K in ((512, 2048), (2048, 512)):
        qw, s = _rand_weight((N, K))
        for asym in (False, True):
            z = torch.randint(0, 16, (N,), device="cuda", dtype=torch.uint8) if asym else None
            w_ref = dequant_w4(qw, s, z, dtype=torch.float32)
            for M in (1, 3, 17, 300):
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                out = w4a16_linear(x, qw, s, z)
                assert out.shape == (M, N)
                err = _rel_err(out, x.float() @ w_ref.T)
                assert err < 1e-2, (N, K, M, asym, err)


def test_fused_moe():
    torch.manual_seed(0)
    E, H, I, KK = 17, 2048, 512, 8
    w13, s13 = _rand_weight((E, 2 * I, H))
    w2, s2 = _rand_weight((E, H, I))
    for T in (1, 4, 64, 300):
        x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
        probs = torch.softmax(torch.randn(T, E - 1, device="cuda"), -1)
        w, ids = torch.topk(probs, KK - 1, dim=-1)
        # Last slot plays the always-on shared expert (id E - 1, sigmoid-style gate).
        ids = torch.cat([ids, torch.full((T, 1), E - 1, device="cuda", dtype=ids.dtype)], 1)
        w = torch.cat([w / w.sum(-1, keepdim=True), torch.rand(T, 1, device="cuda")], 1)
        w = w.to(torch.bfloat16)
        for hadamard in (False, True):
            ref = fused_moe_reference(x, w13, s13, w2, s2, ids, w, hadamard_down=hadamard)
            out = fused_moe_w4a16(x, w13, s13, w2, s2, ids, w, hadamard_down=hadamard)
            err = _rel_err(out, ref)
            assert err < 2e-2, (T, hadamard, err)


def test_fused_moe_qwen35_shape():
    # Qwen3.5-35B-A3B expert table (256 routed + shared) with spread-out routing; T=16/64/256
    # cover BLOCK_M=16/32/64 of the grouped kernels.
    torch.manual_seed(0)
    E, H, I, KK = 257, 2048, 512, 9
    w13, s13 = _rand_weight((E, 2 * I, H))
    w2, s2 = _rand_weight((E, H, I))
    for T in (64, 16, 256):
        for _ in range(10):
            x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
            ids = torch.stack([torch.randperm(E - 1, device="cuda")[: KK - 1] for _ in range(T)])
            ids = torch.cat([ids, torch.full((T, 1), E - 1, device="cuda", dtype=ids.dtype)], 1)
            w = torch.rand(T, KK, device="cuda").to(torch.bfloat16)
            out = fused_moe_w4a16(x, w13, s13, w2, s2, ids, w, hadamard_down=True)
            torch.cuda.synchronize()
        ref = fused_moe_reference(x, w13, s13, w2, s2, ids, w, hadamard_down=True)
        assert _rel_err(out, ref) < 2e-2, T


def test_moe_align_skewed():
    ids = torch.tensor([[3, 3], [3, 0], [5, 3]], device="cuda")
    sorted_ids, expert_ids, num_post = moe_align_block_size(ids, 4, 9)
    P = ids.numel()
    assert sorted(sorted_ids[sorted_ids < P].tolist()) == list(range(P))
    flat = ids.reshape(-1)
    for blk in range(int(num_post.item()) // 4):
        members = sorted_ids[blk * 4 : (blk + 1) * 4]
        members = members[members < P]
        assert (flat[members.long()] == expert_ids[blk]).all()


if __name__ == "__main__":
    import time

    for fn in (test_pack_roundtrip, test_moe_align_skewed, test_dense_linear, test_fused_moe, test_fused_moe_qwen35_shape):
        t0 = time.perf_counter()
        fn()
        print(f"{fn.__name__}: OK ({time.perf_counter() - t0:.1f}s)", flush=True)
    print("w4a16 kernel tests: OK")
