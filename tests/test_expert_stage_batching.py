"""Expert batching must keep strictly sequential GPTQ calibration semantics.

Routed-expert groups are batched to collect Hessians in one forward, but an
expert's down projection depends on its gate/up projections. The optimized
path must therefore batch per dependency stage and match an explicitly
sequential reference that processes every group on its own. (Comparing EP on
versus off inside the optimized path cannot detect a shared semantic change.)

Runs on CPU; no download.
"""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch

from auto_quant import GPTAQConfig, GPTQConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver
from auto_quant.config import ReQuantHParams
from test_hybrid_requant import _build


def test_expert_groups_are_batched_per_dependency_stage():
    sequential = [
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        ["self_attn.o_proj"],
        ["mlp.experts.1.gate_proj", "mlp.experts.1.up_proj"],
        ["mlp.experts.1.down_proj"],
        ["mlp.experts.10.gate_proj", "mlp.experts.10.up_proj"],
        ["mlp.experts.10.down_proj"],
        ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
        ["mlp.shared_expert.down_proj"],
        ["block_sparse_moe.experts.0.w1", "block_sparse_moe.experts.0.w3"],
        ["block_sparse_moe.experts.0.w2"],
        ["block_sparse_moe.experts.1.w1", "block_sparse_moe.experts.1.w3"],
        ["block_sparse_moe.experts.1.w2"],
    ]

    assert list(driver._partition_sequential_groups(sequential)) == [
        ("serial", [sequential[0]]),
        ("serial", [sequential[1]]),
        ("expert_batch", [sequential[2], sequential[4]]),
        ("expert_batch", [sequential[3], sequential[5]]),
        ("serial", [sequential[6]]),
        ("serial", [sequential[7]]),
        ("expert_batch", [sequential[8], sequential[10]]),
        ("expert_batch", [sequential[9], sequential[11]]),
    ]


def _strictly_sequential(sequential):
    for names in sequential:
        yield "serial", [list(names)]


def _config(algorithm, use_requant=False):
    config_cls = GPTAQConfig if algorithm == "gptaq" else GPTQConfig
    return config_cls(
        bits=4,
        sym=True,
        group_size=-1,
        act_order=False,
        clip_scale_search=False,
        use_requant=use_requant,
        requant=ReQuantHParams(num_sweeps=1, num_candidates=2),
        rotation=RotationConfig(enabled=False),
    )


def _batches():
    generator = torch.Generator().manual_seed(29)
    return [torch.randint(0, 32, (1, 4), generator=generator) for _ in range(4)]


@pytest.mark.parametrize(
    "algorithm,use_requant",
    [("gptq", False), ("gptaq", False), ("gptq", True)],
    ids=["gptq", "gptaq", "gptq+requant"],
)
@pytest.mark.parametrize("solve_intra_parallel", [1, 4])
def test_batched_expert_path_matches_sequential_reference(
    algorithm, use_requant, solve_intra_parallel
):
    optimized = _build(T=4, n_layers=1, seed=23)
    reference = copy.deepcopy(optimized)
    config = _config(algorithm, use_requant)

    optimized_quantizers = driver.run_gptq_family(
        optimized,
        config,
        _batches(),
        device="cpu",
        seqlen=4,
        solve_intra_parallel=solve_intra_parallel,
    )
    with patch.object(driver, "_partition_sequential_groups", _strictly_sequential):
        reference_quantizers = driver.run_gptq_family(
            reference, config, _batches(), device="cpu", seqlen=4
        )

    reference_params = dict(reference.named_parameters())
    for name, param in optimized.named_parameters():
        assert torch.equal(param, reference_params[name]), name
    assert set(optimized_quantizers) == set(reference_quantizers)
    for key, quantizer in optimized_quantizers.items():
        assert torch.equal(quantizer.scale, reference_quantizers[key].scale), key
        assert torch.equal(quantizer.zero, reference_quantizers[key].zero), key
