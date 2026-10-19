"""Equivalence tests for shape-batched multi-linear ReQuant."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from auto_quant.kernels.requant import (
    ReQuantConfig,
    _RequantJob,
    _execute_requant_jobs,
    requant_from_config,
    requant_from_config_batched,
)
from _hardware import requires_cuda


def _make_linear_bundle(
    *,
    rows: int,
    cols: int,
    seed: int,
    device: torch.device,
    beta: float = 0.0,
    with_dxxt: bool = False,
):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    W = torch.randn(rows, cols, generator=g).to(device)
    scale = (torch.rand(rows, cols, generator=g) * 0.05 + 0.01).to(device)
    zero = torch.zeros_like(scale)
    W_int = torch.clamp(torch.round(W / scale), -8, 7)
    Q = (W_int * scale).to(dtype=torch.float32)
    W = W.to(dtype=torch.float32)
    scale = scale.to(dtype=torch.float32)
    X = torch.randn(cols, cols * 2, generator=g).to(device=device, dtype=torch.float32)
    H = (X @ X.t()) / X.shape[1]
    dXXT = None
    if with_dxxt:
        dX = torch.randn(cols, cols * 2, generator=g).to(device=device, dtype=torch.float32) * 0.01
        dXXT = dX @ X.t() / X.shape[1]
    cfg = ReQuantConfig(
        num_sweeps=2,
        num_candidates=2,
        beta=beta,
        min_gain_eps=0.2,
        quiet=True,
    )
    return W, Q, W_int.to(dtype=torch.float32), scale, zero, H, dXXT, cfg


def _make_jobs(
    n: int = 6,
    rows: int = 32,
    cols: int = 64,
    seed: int = 0,
    device="cpu",
    beta: float = 0.0,
    with_dxxt: bool = False,
    shapes: list[tuple[int, int]] | None = None,
):
    device = torch.device(device)
    jobs = []
    for i in range(n):
        r, c = shapes[i] if shapes is not None else (rows, cols)
        W, Q, W_int, scale, zero, H, dXXT, cfg = _make_linear_bundle(
            rows=r,
            cols=c,
            seed=seed + 17 * i,
            device=device,
            beta=beta,
            with_dxxt=with_dxxt,
        )
        mod = nn.Linear(c, r, bias=False).to(device)
        mod.weight.data.copy_(Q.to(mod.weight.dtype))
        jobs.append(
            _RequantJob(
                name=f"mlp.experts.{i}.down_proj",
                mod=mod,
                W_orig=W.clone(),
                Q_w=Q.clone(),
                W_int=W_int.clone(),
                scale=scale.clone(),
                zero=zero.clone(),
                H_orig=H.clone(),
                dXXT=None if dXXT is None else dXXT.clone(),
                min_int=-8,
                max_int=7,
                cfg=copy.deepcopy(cfg),
                weight_dtype=mod.weight.dtype,
            )
        )
    return jobs


def test_batched_kernel_matches_serial_cpu():
    device = torch.device("cpu")
    B, rows, cols = 5, 24, 48
    bundles = [
        _make_linear_bundle(rows=rows, cols=cols, seed=100 + i, device=device, beta=0.0)
        for i in range(B)
    ]
    cfg = bundles[0][-1]
    W_orig = torch.stack([b[0] for b in bundles])
    Q = torch.stack([b[1].clone() for b in bundles])
    W_int = torch.stack([b[2].clone() for b in bundles])
    Scale = torch.stack([b[3] for b in bundles])
    W_zero = torch.stack([b[4] for b in bundles])
    H = torch.stack([b[5] for b in bundles])

    Q_b, W_b, n_b = requant_from_config_batched(
        W_orig.clone(),
        Q.clone(),
        W_int.clone(),
        Scale.clone(),
        W_zero.clone(),
        H.clone(),
        None,
        -8,
        7,
        copy.deepcopy(cfg),
    )

    for i in range(B):
        Qi, Wi, ni = requant_from_config(
            bundles[i][0].clone(),
            bundles[i][1].clone(),
            bundles[i][2].clone(),
            bundles[i][3].clone(),
            bundles[i][4].clone(),
            bundles[i][5].clone(),
            None,
            -8,
            7,
            copy.deepcopy(cfg),
        )
        assert torch.equal(Q_b[i], Qi), f"Q mismatch at batch {i}"
        assert torch.equal(W_b[i], Wi), f"W_int mismatch at batch {i}"
        assert int(n_b[i].item()) == int(ni), f"update count mismatch at batch {i}"


def test_batched_kernel_matches_serial_with_dxxt_cpu():
    device = torch.device("cpu")
    B, rows, cols = 4, 16, 32
    bundles = [
        _make_linear_bundle(
            rows=rows, cols=cols, seed=200 + i, device=device, beta=0.25, with_dxxt=True
        )
        for i in range(B)
    ]
    cfg = bundles[0][-1]
    W_orig = torch.stack([b[0] for b in bundles])
    Q = torch.stack([b[1].clone() for b in bundles])
    W_int = torch.stack([b[2].clone() for b in bundles])
    Scale = torch.stack([b[3] for b in bundles])
    W_zero = torch.stack([b[4] for b in bundles])
    H = torch.stack([b[5] for b in bundles])
    dXXT = torch.stack([b[6] for b in bundles])

    Q_b, W_b, n_b = requant_from_config_batched(
        W_orig.clone(),
        Q.clone(),
        W_int.clone(),
        Scale.clone(),
        W_zero.clone(),
        H.clone(),
        dXXT.clone(),
        -8,
        7,
        copy.deepcopy(cfg),
    )
    for i in range(B):
        Qi, Wi, ni = requant_from_config(
            bundles[i][0].clone(),
            bundles[i][1].clone(),
            bundles[i][2].clone(),
            bundles[i][3].clone(),
            bundles[i][4].clone(),
            bundles[i][5].clone(),
            bundles[i][6].clone(),
            -8,
            7,
            copy.deepcopy(cfg),
        )
        assert torch.equal(Q_b[i], Qi), f"Q mismatch dxxt batch {i}"
        assert torch.equal(W_b[i], Wi), f"W_int mismatch dxxt batch {i}"
        assert int(n_b[i].item()) == int(ni)


def test_execute_jobs_batch_matches_serial_mixed_shapes_cpu():
    """workers>1 groups by shape; mixed shapes still match pure serial."""
    shapes = [(32, 64), (32, 64), (16, 48), (16, 48), (32, 64), (8, 24)]
    serial = _make_jobs(n=len(shapes), seed=7, device="cpu", shapes=shapes)
    batched = _make_jobs(n=len(shapes), seed=7, device="cpu", shapes=shapes)

    serial_out = _execute_requant_jobs(serial, workers=1, device=torch.device("cpu"))
    batch_out = _execute_requant_jobs(batched, workers=4, device=torch.device("cpu"))

    assert [n for n, _ in serial_out] == [n for n, _ in batch_out]
    assert [u for _, u in serial_out] == [u for _, u in batch_out]
    for s_job, b_job in zip(serial, batched):
        assert torch.equal(s_job.mod.weight.data, b_job.mod.weight.data), s_job.name


@requires_cuda
def test_batched_kernel_matches_serial_cuda():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda:0")
    B, rows, cols = 6, 64, 128
    bundles = [
        _make_linear_bundle(rows=rows, cols=cols, seed=300 + i, device=device, beta=0.0)
        for i in range(B)
    ]
    cfg = bundles[0][-1]
    W_orig = torch.stack([b[0] for b in bundles])
    Q = torch.stack([b[1].clone() for b in bundles])
    W_int = torch.stack([b[2].clone() for b in bundles])
    Scale = torch.stack([b[3] for b in bundles])
    W_zero = torch.stack([b[4] for b in bundles])
    H = torch.stack([b[5] for b in bundles])

    Q_b, W_b, n_b = requant_from_config_batched(
        W_orig.clone(),
        Q.clone(),
        W_int.clone(),
        Scale.clone(),
        W_zero.clone(),
        H.clone(),
        None,
        -8,
        7,
        copy.deepcopy(cfg),
    )
    for i in range(B):
        Qi, Wi, ni = requant_from_config(
            bundles[i][0].clone(),
            bundles[i][1].clone(),
            bundles[i][2].clone(),
            bundles[i][3].clone(),
            bundles[i][4].clone(),
            bundles[i][5].clone(),
            None,
            -8,
            7,
            copy.deepcopy(cfg),
        )
        assert torch.equal(Q_b[i], Qi), f"CUDA Q mismatch at batch {i}"
        assert torch.equal(W_b[i], Wi), f"CUDA W_int mismatch at batch {i}"
        assert int(n_b[i].item()) == int(ni)


@requires_cuda
def test_execute_jobs_batch_matches_serial_cuda():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda:0")
    serial = _make_jobs(n=8, rows=64, cols=128, seed=9, device=device)
    batched = _make_jobs(n=8, rows=64, cols=128, seed=9, device=device)
    serial_out = _execute_requant_jobs(serial, workers=1, device=device)
    batch_out = _execute_requant_jobs(batched, workers=4, device=device)
    assert [u for _, u in serial_out] == [u for _, u in batch_out]
    for s_job, b_job in zip(serial, batched):
        assert torch.equal(s_job.mod.weight.data, b_job.mod.weight.data), s_job.name


if __name__ == "__main__":
    test_batched_kernel_matches_serial_cpu()
    test_batched_kernel_matches_serial_with_dxxt_cpu()
    test_execute_jobs_batch_matches_serial_mixed_shapes_cpu()
    test_batched_kernel_matches_serial_cuda()
    test_execute_jobs_batch_matches_serial_cuda()
    print("requant batch-parallel tests: OK")
