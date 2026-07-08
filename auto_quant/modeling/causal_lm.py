from __future__ import annotations


class CausalLMAutoQuantConfig:
    # Attribute name of Transformer layer block.
    layers_block_name = ""

    # Attribute names of modules outside the repeating Transformer blocks.
    outside_layer_modules = []

    # Attribute names of linear layers in each Transformer block.
    # These should be ordered as they are executed.
    inside_layer_modules = []


class TransformerBlockAutoQuantConfig(CausalLMAutoQuantConfig):
    # Common Hugging Face layout. Projects can subclass this for model-specific names.
    layers_block_name = "model.layers"

    outside_layer_modules = ["model.embed_tokens", "model.norm"]

    inside_layer_modules = [
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        ["self_attn.o_proj"],
        ["mlp.gate_proj", "mlp.up_proj"],
        ["mlp.down_proj"],
    ]


__all__ = ["CausalLMAutoQuantConfig", "TransformerBlockAutoQuantConfig"]
