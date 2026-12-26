"""A tiny saved causal LM (Llama layout, word-level tokenizer) for CPU eval tests."""

from __future__ import annotations

from pathlib import Path

import torch

VOCAB = 64


def write_tiny_checkpoint(
    path: Path, *, seed: int = 0, layers: int = 2, hidden: int = 32, heads: int = 4, kv_heads: int = 2
) -> Path:
    """Save the model and tokenizer under ``path`` (``hidden / heads`` is the head size)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoModelForCausalLM, LlamaConfig, PreTrainedTokenizerFast

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        max_position_embeddings=512,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    torch.manual_seed(seed)
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    vocab = {"[PAD]": 0, "[EOS]": 1, "[BOS]": 2}
    vocab.update({f"w{i}": i for i in range(3, VOCAB)})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[PAD]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[PAD]", pad_token="[PAD]", eos_token="[EOS]", bos_token="[BOS]"
    )
    tokenizer.save_pretrained(path)
    return path


#: What a run of an earlier release left beside weights with QuaRot's R4 in them.
ROTATED_YAML = "quant:\n  bits: 16\n  rotation:\n    enabled: true\n    mode: quarot\n    online_compensation: true\n"


def write_tiny_rotated_checkpoint(
    path: Path, *, seed: int = 0, hidden: int = 48, heads: int = 12, kv_heads: int = 6, scale: float = 5.0
):
    """A tiny checkpoint with the default rotation, QuaRot's, exported like the result of a run (weights not quantized).

    ``hidden=48`` gives an MLP width of 96 = 12 x 8 and there are 12 heads, so the Hadamard matrices in
    front of ``down_proj`` and across the heads both have a non-symmetric factor. The norm scales are
    random and the projection weights are ``scale`` times the tiny model's, so both norm fusions, the
    attentions and the MLPs matter. Returns ``(path, original)``; ``original`` is the unrotated float32 model.
    """
    import copy

    from transformers import AutoModelForCausalLM

    from auto_quant.algorithms.transforms.rotation.transform import RotationTransform
    from auto_quant.config import QuantConfig
    from auto_quant.export.exporter import export_model

    path = write_tiny_checkpoint(path, seed=seed, hidden=hidden, heads=heads, kv_heads=kv_heads)
    original = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    generator = torch.Generator().manual_seed(seed)
    for name, parameter in original.named_parameters():
        # own memory: loaded tensors may map the weight file, which is overwritten below
        parameter.data = parameter.data.clone()
        if "norm" in name:
            parameter.data.copy_(torch.rand(parameter.shape, generator=generator) + 0.5)
        elif "embed" not in name and "lm_head" not in name:
            parameter.data.mul_(scale)
    model, config = copy.deepcopy(original), QuantConfig()
    rotation = RotationTransform(config.rotation)
    rotation.apply(model, device="cpu")
    config.rotation = rotation.config
    export_model(model, str(path), "auto_quant", config)
    return path, original
