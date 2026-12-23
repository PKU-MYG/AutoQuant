"""A tiny random Qwen4 checkpoint in the key layout of the released ones (needs transformers >= 5.26)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

TEXT = dict(
    vocab_size=256, hidden_size=64, num_hidden_layers=5,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention"],
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, attention_bias=False, max_position_embeddings=512,
    linear_num_key_heads=4, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_conv_kernel_dim=4, output_gate_type="sigmoid",
    num_experts=6, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=48,
    hc_count=4, hc_lowrank=8,
    ple_layer_ids=[2], ple_embed_dim=32, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
    ngram_vocab_size_base=101, make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=64, indexer_compress_ratio=4,
    eos_token_id=1, bos_token_id=1, tie_word_embeddings=False,
    rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.5,
                         mrope_interleaved=True, mrope_section=[2, 1, 1]),
)
VISION = dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64, num_position_embeddings=16)


def _released_layout(state: dict, experts: int) -> dict:
    """``save_pretrained`` writes one tensor per expert; the released checkpoints store them stacked."""
    out, parts = {}, {}
    for key, value in state.items():
        head, found, tail = key.partition(".mlp.experts.")
        if found and tail.split(".")[0].isdigit():
            index, leaf = tail.split(".")[:2]
            parts.setdefault(head + ".mlp.experts", {})[int(index), leaf] = value
        else:
            out[key] = value
    for prefix, group in parts.items():
        out[f"{prefix}.gate_up_proj"] = torch.stack(
            [torch.cat([group[e, "gate_proj"], group[e, "up_proj"]]) for e in range(experts)]
        )
        out[f"{prefix}.down_proj"] = torch.stack([group[e, "down_proj"] for e in range(experts)])
    return out


def build_checkpoint(path: Path, seed: int = 0, **text) -> Path:
    from safetensors.torch import load_file, save_file
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    torch.manual_seed(seed)
    config = Qwen4MoeConfig(
        text_config={**TEXT, **text}, vision_config=VISION, image_token_id=250, video_token_id=251,
        vision_start_token_id=252, vision_end_token_id=253, tie_word_embeddings=False,
    )
    model = Qwen4MoeForConditionalGeneration(config).to(torch.bfloat16).eval()
    for name, parameter in model.named_parameters():
        if parameter.dim() >= 2:
            fan_in = 1 if "embed" in name else parameter[0].numel()
            parameter.data.normal_(0, fan_in**-0.5)
        elif "norm" in name:
            parameter.data.normal_(0, 0.1)
    model.save_pretrained(path)
    state = _released_layout(load_file(path / "model.safetensors"), config.text_config.num_experts)
    # The released checkpoints also carry a multi-token head, which no class loads.
    state["mtp.fc_hidden.weight"] = torch.randn(64, 256, dtype=torch.bfloat16)
    state = {key: value.contiguous() for key, value in state.items()}
    names = sorted(state)
    cut = len(names) // 2
    weight_map = {}
    for index, part in enumerate((names[:cut], names[cut:]), 1):
        shard = f"model-{index:05d}-of-00002.safetensors"
        save_file({key: state[key] for key in part}, path / shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(part, shard))
    (path / "model.safetensors").unlink()
    total = sum(value.numel() * value.element_size() for value in state.values())
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
    )
    return path
