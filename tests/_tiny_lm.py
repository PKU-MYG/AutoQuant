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
