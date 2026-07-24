"""Calibration / eval text loaders for AutoQuant-MoE.

Behaviour matches the historical concat-and-sample token window used for PTQ
calibration (``get_tokens``).

Dataset resolution order for each corpus:
  1. ``{datasets_root}/<local_dirname>`` if that directory exists
  2. Hugging Face hub id (requires network / HF cache)
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

logger = logging.getLogger("auto_quant")

# local dirname under datasets_root -> (hub_id, hub_config_or_None)
_DATASET_SPECS = {
    # Bare ``wikitext`` is rejected by huggingface_hub (needs namespace/name).
    "wikitext2": ("wikitext", "Salesforce/wikitext", "wikitext-2-raw-v1"),
    "neuralmagic": ("LLM_compression_calibration", "neuralmagic/LLM_compression_calibration", None),
    "ultrachat_2k": ("ultrachat_2k", "HuggingFaceH4/ultrachat_200k", None),
    "numinamath": ("NuminaMath-1.5", "AI-MO/NuminaMath-1.5", None),
}


def format_messages(messages: list[dict]) -> str:
    chunks = []
    system_done = False
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "").strip()
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unknown chat role {role!r}")
        if role == "system" and not system_done:
            chunks.append(f"### Instruction:\n{content}")
            system_done = True
        elif role == "user":
            chunks.append(f"### Instruction:\n{content}")
        elif role == "assistant":
            chunks.append(f"### Response:\n{content}")
    return "\n\n".join(chunks).strip()


def _load_dataset(local_name: str, hub_id: str, hub_config: str | None, *, datasets_root: Path | None, **kwargs):
    if datasets_root is not None:
        local = Path(datasets_root) / local_name
        if local.is_dir():
            logger.info("Loading dataset from local mirror %s", local)
            if hub_config is not None:
                return load_dataset(str(local), hub_config, **kwargs)
            return load_dataset(str(local), **kwargs)
    logger.info("Loading dataset from Hugging Face hub %s", hub_id)
    if hub_config is not None:
        return load_dataset(hub_id, hub_config, **kwargs)
    return load_dataset(hub_id, **kwargs)


def _get_wikitext2(split: str, *, datasets_root: Path | None) -> list[str]:
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split {split} for wikitext2")
    local, hub, cfg = _DATASET_SPECS["wikitext2"]
    data = _load_dataset(local, hub, cfg, datasets_root=datasets_root, split=split)
    return list(data["text"])


def _get_neuralmagic(tokenizer, split: str, *, datasets_root: Path | None) -> list[str]:
    if split != "train":
        raise ValueError("NeuralMagic only has a train split")

    def preprocess_fn(example):
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            text = tokenizer.apply_chat_template(
                example["messages"],
                add_generation_prompt=False,
                tokenize=False,
            )
        else:
            text = example["text"]
        return {"text": text}

    local, hub, cfg = _DATASET_SPECS["neuralmagic"]
    data = _load_dataset(local, hub, cfg, datasets_root=datasets_root, split=split)
    data = data.map(preprocess_fn, remove_columns=data.column_names)
    return list(data["text"])


def _get_ultrachat_2k(tokenizer, split: str, *, datasets_root: Path | None) -> list[str]:
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split {split} for ultrachat_2k")

    def preprocess_fn(example):
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            text = tokenizer.apply_chat_template(
                example["messages"],
                add_generation_prompt=False,
                tokenize=False,
            )
        else:
            text = format_messages(example["messages"])
        return {"text": text}

    local, hub, cfg = _DATASET_SPECS["ultrachat_2k"]
    hf_split = "test_sft[:256]" if split == "test" else "train_sft[256:]"
    data = _load_dataset(local, hub, cfg, datasets_root=datasets_root, split=hf_split)
    data = data.map(preprocess_fn, remove_columns=data.column_names)
    return list(data["text"])


def _get_numinamath(tokenizer, split: str, *, datasets_root: Path | None) -> list[str]:
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split {split} for numinamath")

    def preprocess_fn(example):
        example["messages"] = [
            {"content": example["problem"], "role": "user"},
            {"content": example["solution"], "role": "assistant"},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            text = tokenizer.apply_chat_template(
                example["messages"],
                add_generation_prompt=False,
                tokenize=False,
            )
        else:
            text = format_messages(example["messages"])
        return {"text": text}

    local, hub, cfg = _DATASET_SPECS["numinamath"]
    hf_split = "train[:128]" if split == "test" else "train[128:]"
    data = _load_dataset(local, hub, cfg, datasets_root=datasets_root, split=hf_split)
    data = data.map(preprocess_fn, remove_columns=data.column_names)
    return list(data["text"])


def _sample_concat_and_tokenize(
    texts: Sequence[str],
    tokenizer,
    seq_len: int,
    num_samples: int,
    seed: int | None = None,
) -> list[torch.Tensor]:
    if num_samples > len(texts):
        raise ValueError(
            f"num_samples({num_samples}) should be <= number of texts({len(texts)})"
        )
    random.seed(seed)
    np.random.seed(seed)

    logger.info("Tokenizing %d texts", len(texts))
    trainenc = tokenizer("\n\n".join(texts), return_tensors="pt")
    samples: list[torch.Tensor] = []
    selected_indices: set[int] = set()
    pbar = tqdm(total=num_samples, desc=f"Sampling {num_samples} x {seq_len}")
    while len(samples) < num_samples:
        idx = random.randint(0, trainenc.input_ids.shape[1] - seq_len - 1)
        if idx in selected_indices:
            continue
        tokens = trainenc.input_ids[:, idx : idx + seq_len].squeeze(0).clone()
        selected_indices.add(idx)
        samples.append(tokens)
        pbar.update(1)
    pbar.close()
    return samples


def get_dataset_texts(
    tokenizer,
    dataset_name: str,
    split: str,
    *,
    datasets_root: Path | None = None,
) -> list[str]:
    if dataset_name == "wikitext2":
        return _get_wikitext2(split, datasets_root=datasets_root)
    if dataset_name == "neuralmagic":
        return _get_neuralmagic(tokenizer, split, datasets_root=datasets_root)
    if dataset_name == "ultrachat_2k":
        return _get_ultrachat_2k(tokenizer, split, datasets_root=datasets_root)
    if dataset_name == "numinamath":
        return _get_numinamath(tokenizer, split, datasets_root=datasets_root)
    raise ValueError(f"Unknown dataset {dataset_name!r}")


def get_tokens(
    dataset_name: str,
    split: str,
    tokenizer,
    seq_len: int,
    num_samples: int,
    *,
    datasets_root: Path | None = None,
    save_path: str | Path | None = None,
    seed: int = 0,
) -> list[torch.Tensor]:
    """Sample ``num_samples`` length-``seq_len`` token windows for calibration."""
    if save_path is not None and os.path.isfile(save_path):
        logger.info("Loading tokens from %s", save_path)
        return torch.load(save_path, map_location="cpu", weights_only=True)

    logger.info("Fetching dataset: %s", dataset_name)
    texts = get_dataset_texts(tokenizer, dataset_name, split, datasets_root=datasets_root)
    logger.info("Sampling %d samples of length %d from %s...", num_samples, seq_len, dataset_name)
    tokens = _sample_concat_and_tokenize(texts, tokenizer, seq_len, num_samples, seed)

    if save_path is not None:
        save_path = Path(save_path)
        logger.info("Saving tokens to %s", save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tokens, save_path)

    return tokens
