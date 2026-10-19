"""Two-rank parity tests for GPTQ/GPTAQ expert-parallel solve."""

from __future__ import annotations

import os
import tempfile

import torch
import torch.multiprocessing as mp

from auto_quant import GPTAQConfig, GPTQConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration.driver import run_gptq_family
from auto_quant.config import ReQuantHParams
from auto_quant.export.int4_pack import pack_linear_weight
from auto_quant.modeling.analyzer import ModelAnalyzer
from test_hybrid_requant import _build
from _hardware import requires_cuda_devices

# Grouped variants: per-column group metadata must survive the EP broadcast.
_GROUPED_CASES = (
    ("gptq", dict(group_size=4, sym=False, act_order=True)),
    ("gptaq", dict(group_size=4, static_groups=True, act_order=True)),
    (
        "gptq",
        dict(
            group_size=4,
            use_requant=True,
            requant=ReQuantHParams(num_sweeps=1, num_candidates=2),
        ),
    ),
)


def _config(algorithm: str, **overrides):
    config_cls = GPTAQConfig if algorithm == "gptaq" else GPTQConfig
    fields = dict(
        bits=4,
        sym=True,
        group_size=-1,
        act_order=False,
        clip_scale_search=False,
        rotation=RotationConfig(enabled=False),
    )
    fields.update(overrides)
    return config_cls(**fields)


def _batches():
    generator = torch.Generator().manual_seed(29)
    return [
        torch.randint(0, 32, (1, 4), generator=generator)
        for _ in range(4)
    ]


def _parallel_worker(
    rank: int,
    world_size: int,
    init_file: str,
    expected_path: str,
    algorithm: str,
    overrides: dict | None = None,
):
    import torch.distributed as dist

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _build(T=4, n_layers=1, seed=23)
        quantizers = run_gptq_family(
            model,
            _config(algorithm, **(overrides or {})),
            _batches(),
            device="cpu",
            seqlen=4,
            expert_parallel_solve="true",
        )
        expected = torch.load(
            expected_path,
            map_location="cpu",
            weights_only=True,
        )
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor.cpu(), expected["model"][name]), (
                algorithm,
                rank,
                name,
            )
        assert set(quantizers) == set(expected["quantizers"])
        for key, quantizer in quantizers.items():
            expected_state = expected["quantizers"][key]
            assert torch.equal(quantizer.scale.cpu(), expected_state["scale"])
            assert torch.equal(quantizer.zero.cpu(), expected_state["zero"])
            g_idx = getattr(quantizer, "g_idx", None)
            if expected_state["g_idx"] is None:
                assert g_idx is None, (rank, key)
            else:
                assert torch.equal(g_idx.cpu(), expected_state["g_idx"]), (rank, key)
        groupsize = (overrides or {}).get("group_size", -1)
        if groupsize > 0:
            block = ModelAnalyzer(model).get_layers()[0]
            linears = ModelAnalyzer(model).find_block_linears(block)
            for key, quantizer in quantizers.items():
                weight = linears[key.split(".", 3)[3]].weight.data
                # Every rank holds the compact layout: one entry per group.
                n_groups = -(-weight.shape[1] // groupsize)
                assert tuple(quantizer.scale.shape) == (weight.shape[0], n_groups), (rank, key)
                # Raises when the metadata does not reproduce the weight grid.
                pack_linear_weight(weight, quantizer)
    finally:
        dist.destroy_process_group()


def _run_two_rank_parity(algorithm: str, overrides: dict | None = None):
    reference = _build(T=4, n_layers=1, seed=23)
    reference_quantizers = run_gptq_family(
        reference,
        _config(algorithm, **(overrides or {})),
        _batches(),
        device="cpu",
        seqlen=4,
        expert_parallel_solve="false",
    )
    with tempfile.NamedTemporaryFile(delete=False) as init_handle:
        init_file = init_handle.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as state_handle:
        expected_path = state_handle.name
    torch.save(
        {
            "model": reference.state_dict(),
            "quantizers": {
                key: {
                    "scale": quantizer.scale.cpu(),
                    "zero": quantizer.zero.cpu(),
                    "g_idx": (
                        None
                        if getattr(quantizer, "g_idx", None) is None
                        else quantizer.g_idx.cpu()
                    ),
                }
                for key, quantizer in reference_quantizers.items()
            },
        },
        expected_path,
    )
    try:
        mp.spawn(
            _parallel_worker,
            args=(2, init_file, expected_path, algorithm, overrides),
            nprocs=2,
            join=True,
        )
    finally:
        for path in (init_file, expected_path):
            if os.path.exists(path):
                os.unlink(path)


def test_two_rank_gptq_family_matches_single_process():
    for algorithm in ("gptq", "gptaq"):
        _run_two_rank_parity(algorithm)


def test_two_rank_grouped_gptq_family_matches_single_process():
    """Non-owner ranks must receive every group's per-column scale / zero."""
    for algorithm, overrides in _GROUPED_CASES:
        _run_two_rank_parity(algorithm, overrides)


def _nccl_worker(rank: int, world_size: int, init_file: str):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _build(T=4, n_layers=1, seed=31)
        quantizers = run_gptq_family(
            model,
            _config("gptaq"),
            _batches(),
            device=device,
            seqlen=4,
            expert_parallel_solve="true",
        )
        for name, tensor in model.state_dict().items():
            local = tensor.to(device)
            rank_zero = local.clone() if rank == 0 else torch.empty_like(local)
            dist.broadcast(rank_zero, src=0)
            assert torch.equal(local, rank_zero), (rank, name)
        for key, quantizer in quantizers.items():
            for attr in ("scale", "zero"):
                local = getattr(quantizer, attr).to(device)
                rank_zero = local.clone() if rank == 0 else torch.empty_like(local)
                dist.broadcast(rank_zero, src=0)
                assert torch.equal(local, rank_zero), (rank, key, attr)
    finally:
        dist.destroy_process_group()


@requires_cuda_devices(2)
def test_two_rank_nccl_weights_are_identical():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return
    with tempfile.NamedTemporaryFile(delete=False) as init_handle:
        init_file = init_handle.name
    try:
        mp.spawn(
            _nccl_worker,
            args=(2, init_file),
            nprocs=2,
            join=True,
        )
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)


if __name__ == "__main__":
    test_two_rank_gptq_family_matches_single_process()
    test_two_rank_grouped_gptq_family_matches_single_process()
    test_two_rank_nccl_weights_are_identical()
    print("GPTQ/GPTAQ expert-parallel tests: OK")
