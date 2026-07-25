"""Eval-set encodings (test split) for PPL / KL.

Tokenized ``input_ids`` are cached under
``{AUTOQUANT_DATA_ROOT}/cache/eval_encodings/`` so repeated evals skip
HF/dataset reloads and re-tokenization (a common OOM / disk-thrash source).
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

import torch

from auto_quant.calibration.data import (
    resolve_cache_dir,
    resolve_data_root,
    resolve_datasets_dir,
)
from auto_quant.calibration.text_data import get_dataset_texts

logger = logging.getLogger("auto_quant.eval")


def _tokenizer_cache_tag(tokenizer) -> str:
    name = getattr(tokenizer, "name_or_path", None) or "tokenizer"
    tag = re.sub(r"[^\w.\-]+", "_", Path(str(name)).name)[:80] or "tokenizer"
    # Distinguish chat-template variants (Llama-3 vs Llama-2 formatting).
    tmpl = getattr(tokenizer, "chat_template", None) or ""
    digest = hashlib.sha1(tmpl.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{tag}_{digest}"


def resolve_eval_encoding_cache_path(
    tokenizer,
    dataset: str,
    *,
    dataset_root: str | Path | None = None,
    split: str = "test",
) -> Path:
    data_root = resolve_data_root(dataset_root)
    cache_dir = resolve_cache_dir(data_root) / "eval_encodings"
    return cache_dir / f"{_tokenizer_cache_tag(tokenizer)}_{dataset}_{split}.pt"


def get_test_encoding(
    tokenizer,
    dataset: str,
    *,
    dataset_root: str | Path | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """Return ``input_ids`` ``[1, T]`` for the eval ``test`` split of ``dataset``.

    When ``use_cache`` is True, load/save a local ``.pt`` under the AutoQuant
    cache root so subsequent runs never re-download or re-tokenize.
    """
    cache_path = resolve_eval_encoding_cache_path(
        tokenizer, dataset, dataset_root=dataset_root, split="test"
    )
    if use_cache and cache_path.is_file():
        logger.info("Loading cached eval encoding: %s", cache_path)
        try:
            ids = torch.load(cache_path, map_location="cpu", weights_only=True)
        except TypeError:
            ids = torch.load(cache_path, map_location="cpu")
        if not torch.is_tensor(ids):
            raise TypeError(f"Expected Tensor in {cache_path}, got {type(ids).__name__}")
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        return ids.to(torch.long)

    data_root = resolve_data_root(dataset_root)
    datasets_dir = resolve_datasets_dir(data_root)
    logger.info(
        "Loading eval texts: %s (datasets_dir=%s)",
        dataset,
        datasets_dir or "HF hub",
    )
    texts = get_dataset_texts(tokenizer, dataset, "test", datasets_root=datasets_dir)
    enc = tokenizer("\n\n".join(texts), return_tensors="pt")
    ids = enc.input_ids.to(torch.long)

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ids.cpu(), cache_path)
        logger.info("Cached eval encoding -> %s (%d tokens)", cache_path, ids.numel())
    return ids


def chunk_input_ids(input_ids: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Trim and reshape ``[1, T]`` into ``[N, seq_len]`` non-overlapping windows."""
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    n = input_ids.numel() // seq_len
    if n <= 0:
        raise ValueError(f"Not enough tokens ({input_ids.numel()}) for seq_len={seq_len}")
    return input_ids[:, : n * seq_len].view(n, seq_len)
