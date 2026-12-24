"""The routed sum of the real Qwen3.5 MoE block, as the residual targets record it.

``LinearQwen3_5MoeSparseMoeBlock.forward`` adds the gated shared output in place to the tensor ``experts_forward``
returns. A recorded routed sum that shares its storage would hold the whole MoE output, and the residual target of the
shared expert would be wrong by the output of the shared expert itself.
"""
from __future__ import annotations

import copy

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5_moe")

from auto_quant.calibration.residual_targets import ResidualTargets
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.moe_unfuse import prepare_fused_moe_after_load
from auto_quant.modeling.fused_moe.qwen3_5_moe import LinearQwen3_5MoeSparseMoeBlock

SITE = "mlp.shared_expert.down_proj"


def _official_model():
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    config = Qwen3_5MoeTextConfig(
        hidden_size=32, num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], vocab_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        rope_parameters={
            "rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0],
        },
    )
    torch.manual_seed(0)
    model = Qwen3_5MoeForCausalLM(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            if param.dim() >= 2:
                param.normal_(0.0, param.shape[-1] ** -0.5)
    return model


@pytest.mark.parametrize("index", [0, 1])
@torch.no_grad()
def test_recorded_routed_sum_excludes_the_shared_expert(index):
    official = _official_model()
    model = copy.deepcopy(official)
    prepare_fused_moe_after_load(model, False)
    layer = model.model.layers[index]
    assert isinstance(layer.mlp, LinearQwen3_5MoeSparseMoeBlock)
    ids = torch.randint(0, 64, (2, 24), generator=torch.Generator().manual_seed(1))

    seen = {}
    reference = official.model.layers[index].mlp
    reference.experts.register_forward_hook(lambda _m, _a, out: seen.update(routed=out.clone()))
    reference.register_forward_hook(lambda _m, _a, out: seen.update(total=(out[0] if isinstance(out, tuple) else out).clone()))
    official(ids, use_cache=False)
    routed, total = seen["routed"].reshape(-1, 32), seen["total"].reshape(-1, 32)

    analyzer = ModelAnalyzer(model)
    targets = ResidualTargets(analyzer, layer, analyzer.find_block_linears(layer), [SITE])
    try:
        with targets.student():
            model(ids, use_cache=False)
        recorded = targets._student["Z"].reshape(-1, 32)
        error = targets.probe(lambda: model(ids, use_cache=False))
    finally:
        targets.close()

    torch.testing.assert_close(recorded, routed, rtol=1e-4, atol=1e-5)
    assert (total - routed).norm() > 0.1 * routed.norm()  # the shared expert is not negligible here
    assert error[SITE] < 1e-5 and not targets.dropped
