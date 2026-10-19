"""4-rank NCCL smoke for MoE RTN+ReQuant expert-parallel solve."""

from __future__ import annotations

import os
import tempfile

import torch
import torch.multiprocessing as mp

from auto_quant import RTNConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration.driver import run_rtn
from auto_quant.config import ReQuantHParams
from test_hybrid_requant import _build
from _hardware import requires_cuda_devices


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
        generator = torch.Generator().manual_seed(99)
        batches = [
            torch.randint(0, 32, (1, 4), generator=generator)
            for _ in range(8)
        ]
        model = _build(T=4, n_layers=2, seed=42)
        cfg = RTNConfig(
            bits=4,
            sym=True,
            group_size=-1,
            use_requant=True,
            requant=ReQuantHParams(num_sweeps=2, num_candidates=2),
            rotation=RotationConfig(enabled=False),
        )
        quantizers = run_rtn(
            model,
            cfg,
            batches,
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
        if rank == 0:
            print(
                f"4-rank NCCL smoke OK: {len(quantizers)} quantizers, "
                "all ranks bit-identical"
            )
    finally:
        dist.destroy_process_group()


@requires_cuda_devices(4)
def test_four_rank_nccl_rtn_weights_are_identical():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        print("skip: need >=4 CUDA devices")
        return
    with tempfile.NamedTemporaryFile(delete=False) as init_handle:
        init_file = init_handle.name
    try:
        mp.spawn(
            _nccl_worker,
            args=(4, init_file),
            nprocs=4,
            join=True,
        )
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)


if __name__ == "__main__":
    test_four_rank_nccl_rtn_weights_are_identical()
    print("RTN expert-parallel 4gpu: OK")
