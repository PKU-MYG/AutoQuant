"""Qwen3_5ForConditionalGeneration keeps the official MTP head through export."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
from safetensors.torch import save_file

from auto_quant.modeling.qwen35_mtp import (
    install_qwen35_mtp_support,
    preserve_source_mtp_weights,
)


def _tiny_config():
    from transformers import Qwen3_5Config

    return Qwen3_5Config(
        text_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=128,
            max_position_embeddings=32,
            mtp_num_hidden_layers=1,
            layer_types=["full_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 0, 0],
            },
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=32,
            num_position_embeddings=16,
            patch_size=16,
            temporal_patch_size=2,
        ),
    )


def test_mtp_roundtrip_and_logits():
    install_qwen35_mtp_support()
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    model = Qwen3_5ForConditionalGeneration(_tiny_config())
    model.eval()
    assert type(model).__name__ == "Qwen3_5ForConditionalGeneration"
    assert model.mtp is not None
    keys = set(model.state_dict())
    for name in (
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight",
        "mtp.layers.0.mlp.down_proj.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
    ):
        assert name in keys, name

    hidden = torch.randn(2, 4, 32)
    input_ids = torch.randint(0, 128, (2, 4))
    logits = model.mtp_logits(hidden, input_ids=input_ids)
    assert logits.shape == (2, 4, 128)
    assert torch.isfinite(logits).all()

    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        cfg = json.loads(open(os.path.join(tmp, "config.json"), encoding="utf-8").read())
        assert cfg["architectures"] == ["Qwen3_5ForConditionalGeneration"]
        assert cfg["text_config"]["mtp_num_hidden_layers"] == 1
        weight_map = json.loads(
            open(os.path.join(tmp, "model.safetensors.index.json"), encoding="utf-8").read()
        )["weight_map"] if os.path.isfile(os.path.join(tmp, "model.safetensors.index.json")) else None
        if weight_map is None:
            from safetensors import safe_open

            with safe_open(os.path.join(tmp, "model.safetensors"), framework="pt") as handle:
                saved = set(handle.keys())
        else:
            saved = set(weight_map)
        assert "mtp.fc.weight" in saved

        reloaded = Qwen3_5ForConditionalGeneration.from_pretrained(tmp)
        assert torch.equal(reloaded.mtp.fc.weight, model.mtp.fc.weight)


def test_preserve_copies_moe_mtp_keys():
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
        save_file({"mtp.layers.0.mlp.experts.0.gate_proj.weight": torch.ones(4, 4)}, os.path.join(src, "model.safetensors"))
        save_file({"lm_head.weight": torch.zeros(4, 4)}, os.path.join(dst, "model.safetensors"))

        class _Cfg:
            _name_or_path = src

        class _Model:
            config = _Cfg()

        n = preserve_source_mtp_weights(_Model(), dst)
        assert n == 1
        index = json.loads(open(os.path.join(dst, "model.safetensors.index.json"), encoding="utf-8").read())
        assert index["weight_map"]["mtp.layers.0.mlp.experts.0.gate_proj.weight"] == "mtp.safetensors"
        # A lone model.safetensors is renamed: HF ignores the index next to it.
        assert index["weight_map"]["lm_head.weight"] == "model-00001-of-00001.safetensors"
        assert not os.path.exists(os.path.join(dst, "model.safetensors"))


def test_preserve_refuses_source_tensors_for_attached_mtp():
    """An attached (possibly adapted) MTP head is never refilled from the source."""
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
        save_file({"mtp.fc.weight": torch.ones(4, 8)}, os.path.join(src, "model.safetensors"))
        save_file({"lm_head.weight": torch.zeros(4, 4)}, os.path.join(dst, "model.safetensors"))

        class _Cfg:
            _name_or_path = src

        class _Model:
            config = _Cfg()
            mtp = torch.nn.Linear(8, 4)

        with pytest.raises(RuntimeError, match="attached MTP head"):
            preserve_source_mtp_weights(_Model(), dst)


if __name__ == "__main__":
    test_mtp_roundtrip_and_logits()
    test_preserve_copies_moe_mtp_keys()
    test_preserve_refuses_source_tensors_for_attached_mtp()
    print("qwen35 mtp checks passed")
