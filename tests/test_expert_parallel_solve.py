"""Unit tests for expert-parallel quantization solve helpers."""

from __future__ import annotations

import torch
import torch.nn as nn

from auto_quant.utils.distributed import (
    broadcast_tensor_,
    ensure_quantizer_sync_buffers_,
    expert_parallel_enabled,
    owner_for_linear,
    parse_expert_id,
    sync_module_weights_,
    sync_quantizer_state_,
)


def test_parse_expert_id():
    assert parse_expert_id("mlp.experts.17.down_proj") == 17
    assert parse_expert_id("model.layers.3.mlp.experts.0.gate_proj") == 0
    assert parse_expert_id("mlp.shared_expert.down_proj") is None
    assert parse_expert_id("self_attn.q_proj") is None
    assert parse_expert_id("mlp.gate") is None


def test_owner_for_linear():
    assert owner_for_linear("mlp.experts.0.gate_proj", 8) == 0
    assert owner_for_linear("mlp.experts.17.down_proj", 8) == 1
    assert owner_for_linear("mlp.experts.255.up_proj", 8) == 255 % 8
    assert owner_for_linear("mlp.shared_expert.down_proj", 8) == 0
    assert owner_for_linear("self_attn.o_proj", 8) == 0
    assert owner_for_linear("mlp.experts.17.down_proj", 1) == 0


def test_expert_parallel_enabled():
    assert expert_parallel_enabled("false", 8) is False
    assert expert_parallel_enabled(False, 8) is False
    assert expert_parallel_enabled("true", 8) is True
    assert expert_parallel_enabled("auto", 8) is True
    assert expert_parallel_enabled("auto", 1) is False
    assert expert_parallel_enabled("true", 1) is False
    assert expert_parallel_enabled("off", 8) is False


def test_sync_helpers_noop_single_process():
    """Without a process group, sync helpers must be identity no-ops."""
    lin = nn.Linear(4, 3, bias=False)
    w0 = lin.weight.data.clone()
    broadcast_tensor_(lin.weight.data, src=0)
    assert torch.equal(lin.weight.data, w0)

    mods = {"mlp.experts.1.down_proj": lin}
    owners = {"mlp.experts.1.down_proj": 0}
    sync_module_weights_(mods, list(mods), owners)
    assert torch.equal(lin.weight.data, w0)

    from auto_quant.kernels.quant_primitives import WeightQuantizer

    q = WeightQuantizer()
    q.configure(4, perchannel=True, sym=True)
    ensure_quantizer_sync_buffers_(q, lin.weight.data)
    assert q.scale.shape[0] == lin.weight.shape[0]
    q.scale.fill_(0.1)
    q.zero.zero_()
    quantizers = {"model.layers.0.mlp.experts.1.down_proj": q}
    qkeys = {"mlp.experts.1.down_proj": "model.layers.0.mlp.experts.1.down_proj"}
    sync_quantizer_state_(quantizers, qkeys, owners, modules_by_name=mods)
    assert torch.allclose(q.scale, torch.full_like(q.scale, 0.1))


if __name__ == "__main__":
    test_parse_expert_id()
    test_owner_for_linear()
    test_expert_parallel_enabled()
    test_sync_helpers_noop_single_process()
    print("expert-parallel solve tests: OK")
