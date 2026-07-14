"""Eval-set encodings (test split) for PPL / KL."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from auto_quant.calibration.data import resolve_data_root, resolve_datasets_dir
from auto_quant.calibration.text_data import get_dataset_texts

logger = logging.getLogger("auto_quant.eval")


def get_test_encoding(
    tokenizer,
    dataset: str,
    *,
    dataset_root: str | Path | None = None,
) -> torch.Tensor:
    """Return ``input_ids`` ``[1, T]`` for the eval ``test`` split of ``dataset``."""
    data_root = resolve_data_root(dataset_root)
    datasets_dir = resolve_datasets_dir(data_root)
    logger.info("Loading eval texts: %s (datasets_dir=%s)", dataset, datasets_dir or "HF hub")
    texts = get_dataset_texts(tokenizer, dataset, "test", datasets_root=datasets_dir)
    enc = tokenizer("\n\n".join(texts), return_tensors="pt")
    return enc.input_ids


def chunk_input_ids(input_ids: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Trim and reshape ``[1, T]`` into ``[N, seq_len]`` non-overlapping windows."""
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    n = input_ids.numel() // seq_len
    if n <= 0:
        raise ValueError(f"Not enough tokens ({input_ids.numel()}) for seq_len={seq_len}")
    return input_ids[:, : n * seq_len].view(n, seq_len)
