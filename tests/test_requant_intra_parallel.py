"""Parity tests for within-rank multi-expert ReQuant parallelism."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from auto_quant.kernels.requant import (
    ReQuantConfig,
    _RequantJob,
    _execute_requant_jobs,
    requant_from_config,
    resolve_requant_intra_parallel,
)
from auto_quant.utils.distributed import resolve_solve_intra_parallel
from _hardware import requires_cuda


def test_resolve_solve_intra_parallel():
    assert resolve_solve_intra_parallel(1, 16) == 1
    assert resolve_solve_intra_parallel(4, 16) == 4
    assert resolve_solve_intra_parallel(32, 16) == 16
    # Default cap=8 for GPTQ/GPTAQ thread pools.
    assert resolve_solve_intra_parallel(0, 16) == 8
    assert resolve_solve_intra_parallel("auto", 3) == 3
    assert resolve_solve_intra_parallel(True, 16) == 8
    assert resolve_solve_intra_parallel(False, 16) == 1
    assert resolve_solve_intra_parallel(4, 1) == 1
    # ReQuant shape-batch auto = all jobs on this rank (cap=None).
    assert resolve_solve_intra_parallel(0, 128, cap=None) == 128
    assert resolve_solve_intra_parallel("auto", 64, cap=None) == 64
    assert resolve_solve_intra_parallel("all", 32, cap=None) == 32
    # Deprecated ReQuant-scoped alias uses uncapped auto.
    assert resolve_requant_intra_parallel(0, 16) == 16


def _make_jobs(n: int = 6, rows: int = 32, cols: int = 64, seed: int = 0, device="cpu"):
    device = torch.device(device)
    g = torch.Generator(device=device if device.type == "cpu" else "cpu")
    g.manual_seed(seed)
    jobs = []
    for i in range(n):
        W = torch.randn(rows, cols, generator=g).to(device)
        scale = (torch.rand(rows, cols, generator=g) * 0.05 + 0.01).to(device)
        zero = torch.zeros_like(scale)
        W_int = torch.clamp(torch.round(W / scale), -8, 7)
        Q = W_int * scale
        X = torch.randn(cols, cols * 2, generator=g).to(device)
        H = X @ X.t() / X.shape[1]
        mod = nn.Linear(cols, rows, bias=False).to(device)
        mod.weight.data.copy_(Q.to(mod.weight.dtype))
        cfg = ReQuantConfig(
            num_sweeps=2,
            num_candidates=2,
            beta=0.0,
            min_gain_eps=0.2,
            quiet=True,
        )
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
                dXXT=None,
                min_int=-8,
                max_int=7,
                cfg=cfg,
                weight_dtype=mod.weight.dtype,
            )
        )
    return jobs


def test_intra_parallel_matches_serial_cpu():
    serial_jobs = _make_jobs(n=6, seed=11, device="cpu")
    parallel_jobs = _make_jobs(n=6, seed=11, device="cpu")

    serial_out = _execute_requant_jobs(serial_jobs, workers=1, device=torch.device("cpu"))
    parallel_out = _execute_requant_jobs(
        parallel_jobs, workers=4, device=torch.device("cpu")
    )

    assert [n for n, _ in serial_out] == [n for n, _ in parallel_out]
    assert [u for _, u in serial_out] == [u for _, u in parallel_out]
    for s_job, p_job in zip(serial_jobs, parallel_jobs):
        assert torch.equal(s_job.mod.weight.data, p_job.mod.weight.data), s_job.name


@requires_cuda
def test_intra_parallel_matches_serial_cuda():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda:0")
    serial_jobs = _make_jobs(n=6, seed=13, device=device)
    parallel_jobs = _make_jobs(n=6, seed=13, device=device)

    serial_out = _execute_requant_jobs(serial_jobs, workers=1, device=device)
    parallel_out = _execute_requant_jobs(parallel_jobs, workers=4, device=device)

    assert [u for _, u in serial_out] == [u for _, u in parallel_out]
    for s_job, p_job in zip(serial_jobs, parallel_jobs):
        assert torch.equal(s_job.mod.weight.data, p_job.mod.weight.data), s_job.name


def test_requant_from_config_quiet_still_updates():
    jobs = _make_jobs(n=1, seed=3, device="cpu")
    job = jobs[0]
    Q1, W1, n1 = requant_from_config(
        job.W_orig.clone(),
        job.Q_w.clone(),
        job.W_int.clone(),
        job.scale.clone(),
        job.zero.clone(),
        job.H_orig.clone(),
        None,
        job.min_int,
        job.max_int,
        copy.deepcopy(job.cfg),
    )
    job.cfg.quiet = False
    Q2, W2, n2 = requant_from_config(
        job.W_orig.clone(),
        job.Q_w.clone(),
        job.W_int.clone(),
        job.scale.clone(),
        job.zero.clone(),
        job.H_orig.clone(),
        None,
        job.min_int,
        job.max_int,
        job.cfg,
    )
    assert n1 == n2
    assert torch.equal(Q1, Q2)
    assert torch.equal(W1, W2)


if __name__ == "__main__":
    test_resolve_solve_intra_parallel()
    test_intra_parallel_matches_serial_cpu()
    test_intra_parallel_matches_serial_cuda()
    test_requant_from_config_quiet_still_updates()
    print("requant intra-parallel tests: OK")
