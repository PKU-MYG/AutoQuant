"""Parity tests for behavior-preserving RTN+ReQuant performance paths."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import torch
import torch.multiprocessing as mp
import torch.nn as nn

from auto_quant.calibration.driver import _clone_requant_fp_weights
from auto_quant.kernels.requant import ReQuantConfig, requant_from_config
from auto_quant.utils.distributed import DPContext, merge_hessian_
from _hardware import requires_cuda_devices


def _requant_inputs(rows: int = 8, cols: int = 32):
    generator = torch.Generator().manual_seed(7)
    W_orig = torch.randn(rows, cols, generator=generator)
    scale = torch.rand(rows, cols, generator=generator) * 0.1 + 0.01
    zero = torch.zeros_like(scale)
    W_int = torch.clamp(torch.round(W_orig / scale), -8, 7)
    Q = W_int * scale
    X = torch.randn(cols, cols * 2, generator=generator)
    H = X @ X.t() / X.shape[1]
    return W_orig, Q, W_int, scale, zero, H


def test_requant_no_early_stop_matches_compatibility_path():
    """Sweep-level counting must match the old per-column counting path."""
    inputs = _requant_inputs()
    cols = inputs[1].shape[1]
    fast_cfg = ReQuantConfig(
        num_sweeps=2,
        num_candidates=2,
        min_gain_eps=0.2,
        early_stop_consecutive_cols=0,
    )
    compatibility_cfg = ReQuantConfig(
        num_sweeps=2,
        num_candidates=2,
        min_gain_eps=0.2,
        # Selects the per-column counting branch but can never stop.
        early_stop_consecutive_cols=cols + 1,
    )

    fast = requant_from_config(
        *(tensor.clone() for tensor in inputs[:5]),
        inputs[5].clone(),
        None,
        -8,
        7,
        fast_cfg,
    )
    compatibility = requant_from_config(
        *(tensor.clone() for tensor in inputs[:5]),
        inputs[5].clone(),
        None,
        -8,
        7,
        compatibility_cfg,
    )

    assert torch.equal(fast[0], compatibility[0])
    assert torch.equal(fast[1], compatibility[1])
    assert fast[2] == compatibility[2]


def test_merge_hessian_single_process_is_noop():
    H = torch.randn(4, 4)
    dXXT = torch.randn(4, 4)
    H_before = H.clone()
    dXXT_before = dXXT.clone()
    assert merge_hessian_(H, dXXT, 11, device=torch.device("cpu")) == 11
    assert torch.equal(H, H_before)
    assert torch.equal(dXXT, dXXT_before)


def test_expert_parallel_clones_only_owned_fp_weights():
    full = {
        "mlp.experts.0.up_proj": nn.Linear(4, 3, bias=False),
        "mlp.experts.1.up_proj": nn.Linear(4, 3, bias=False),
        "mlp.shared_expert.up_proj": nn.Linear(4, 3, bias=False),
        "mlp.gate": nn.Linear(4, 2, bias=False),
    }
    fp_weights = _clone_requant_fp_weights(
        full,
        layer_idx=2,
        config=SimpleNamespace(ignore_layers=()),
        dpc=DPContext(rank=1, world_size=2),
        expert_parallel_solve=True,
    )

    assert set(fp_weights) == {"model.layers.2.mlp.experts.1.up_proj"}
    assert fp_weights["model.layers.2.mlp.experts.1.up_proj"].data_ptr() != (
        full["mlp.experts.1.up_proj"].weight.data_ptr()
    )


def _nccl_cpu_hessian_worker(rank: int, world: int, init_file: str):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
    )
    try:
        n_local = rank + 1
        H = torch.full((2, 2), float(rank + 1), device="cpu")
        dXXT = torch.full((2, 2), float(10 * (rank + 1)), device="cpu")
        n_total = merge_hessian_(
            H,
            dXXT,
            n_local,
            device=torch.device(f"cuda:{rank}"),
        )
        assert n_total == 3
        assert torch.allclose(H, torch.full_like(H, 5.0 / 3.0))
        assert torch.allclose(dXXT, torch.full_like(dXXT, 50.0 / 3.0))
    finally:
        dist.destroy_process_group()


@requires_cuda_devices(2)
def test_nccl_merge_stages_cpu_hessian():
    """Exercise CPU Hessian staging when at least two CUDA devices are free."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return
    with tempfile.NamedTemporaryFile(delete=False) as handle:
        init_file = handle.name
    try:
        mp.spawn(
            _nccl_cpu_hessian_worker,
            args=(2, init_file),
            nprocs=2,
            join=True,
        )
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)


if __name__ == "__main__":
    test_requant_no_early_stop_matches_compatibility_path()
    test_merge_hessian_single_process_is_noop()
    test_expert_parallel_clones_only_owned_fp_weights()
    test_nccl_merge_stages_cpu_hessian()
    print("requant performance path tests: OK")
