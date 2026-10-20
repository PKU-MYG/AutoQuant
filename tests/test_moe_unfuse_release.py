"""Unfused Qwen3.5-MoE blocks must be freed with the model (no process-global references)."""

from __future__ import annotations

import gc
import os
import sys
import unittest
import weakref

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.modeling.moe_unfuse import unfuse_loaded_experts  # noqa: E402


def _tiny_moe():
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    cfg = Qwen3_5MoeTextConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        layer_types=["linear_attention", "full_attention"],
    )
    return Qwen3_5MoeForCausalLM(cfg).eval()


class UnfuseReleaseTest(unittest.TestCase):
    def test_replaced_blocks_die_with_model(self):
        model = _tiny_moe()
        self.assertTrue(unfuse_loaded_experts(model))
        mlp = model.model.layers[0].mlp
        self.assertEqual(type(mlp.experts).__name__, "SequentialQwen3_5MoeExperts")
        refs = [weakref.ref(mlp), weakref.ref(mlp.experts[0].down_proj.weight)]
        del model, mlp
        gc.collect()
        self.assertEqual([r() is None for r in refs], [True, True])


if __name__ == "__main__":
    unittest.main()
