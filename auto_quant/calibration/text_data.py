"""Calibration / eval text loaders for AutoQuant-MoE.

Behaviour matches the historical concat-and-sample token window used for PTQ
calibration (``get_tokens``).

Dataset resolution order for each corpus:
  1. ``{datasets_root}/<local_dirname>`` if that directory exists
  2. Hugging Face hub id (requires network / HF cache)

Hub loads can be pinned to a revision (branch, tag or commit) per corpus with
``AUTOQUANT_DATASET_REVISIONS="wikitext2=<rev>,ultrachat_2k=<rev>"`` or the
``revision`` argument; :func:`dataset_source` resolves it to the commit it
names so derived caches can be keyed by content that cannot change.
"""

from __future__ import annotations

import logging
import os
import random
import re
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


_REVISIONS_ENV = "AUTOQUANT_DATASET_REVISIONS"
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def dataset_revision_pins(raw: str | None = None) -> dict[str, str]:
    """Pinned hub revisions per corpus from ``AUTOQUANT_DATASET_REVISIONS`` (``name=rev,...``)."""
    raw = os.environ.get(_REVISIONS_ENV, "") if raw is None else raw
    pins = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, revision = (part.strip() for part in item.partition("="))
        if not sep or not revision or name not in _DATASET_SPECS:
            raise ValueError(
                f"{_REVISIONS_ENV}: expected NAME=REVISION with NAME in "
                f"{sorted(_DATASET_SPECS)}, got {item!r}"
            )
        pins[name] = revision
    return pins


def _hub_offline() -> bool:
    return any(
        os.environ.get(env, "").strip().lower() in ("1", "true", "yes", "on")
        for env in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")
    )


def _cached_hub_ref(repo_id: str, revision: str) -> str | None:
    """Commit ``revision`` named when ``repo_id`` was last downloaded (local HF hub cache)."""
    try:
        from huggingface_hub import constants

        ref = Path(constants.HF_HUB_CACHE) / f"datasets--{repo_id.replace('/', '--')}" / "refs" / revision
        value = ref.read_text(encoding="utf-8").strip()
    except Exception:  # noqa: BLE001 - no cache / ref: unknown
        return None
    return value if _COMMIT_RE.match(value) else None


def resolve_hub_revision(repo_id: str, revision: str | None = None) -> str | None:
    """Commit a hub dataset ``revision`` (default ``main``) names, or ``None`` if unknown.

    A full commit hash is returned unchanged. A branch or tag is resolved by
    the hub (unless offline), falling back to the ref the local HF hub cache
    recorded at the last download.
    """
    revision = revision or "main"
    if _COMMIT_RE.match(revision):
        return revision
    if not _hub_offline():
        try:
            from huggingface_hub import HfApi

            sha = HfApi().dataset_info(repo_id, revision=revision).sha
            if sha and _COMMIT_RE.match(sha):
                return sha
        except Exception as exc:  # noqa: BLE001 - network / auth / unknown revision
            logger.debug("Could not resolve %s@%s on the hub: %s", repo_id, revision, exc)
    return _cached_hub_ref(repo_id, revision)


def _load_dataset(
    local_name: str,
    hub_id: str,
    hub_config: str | None,
    *,
    datasets_root: Path | None,
    revision: str | None = None,
    **kwargs,
):
    if datasets_root is not None:
        local = Path(datasets_root) / local_name
        if local.is_dir():
            logger.info("Loading dataset from local mirror %s", local)
            if hub_config is not None:
                return load_dataset(str(local), hub_config, **kwargs)
            return load_dataset(str(local), **kwargs)
    if revision is not None:
        kwargs["revision"] = revision
    logger.info("Loading dataset from Hugging Face hub %s%s", hub_id, f"@{revision}" if revision else "")
    if hub_config is not None:
        return load_dataset(hub_id, hub_config, **kwargs)
    return load_dataset(hub_id, **kwargs)


def dataset_source(
    dataset_name: str, *, datasets_root: Path | None = None, revision: str | None = None
) -> dict:
    """Where :func:`get_dataset_texts` reads ``dataset_name`` from (same order as the loaders).

    Returns ``{"kind": "local", "path": ...}`` for an existing local mirror,
    otherwise ``{"kind": "hub", "id", "config", "revision", "commit"}``:
    ``revision`` is the requested one (argument, else the
    ``AUTOQUANT_DATASET_REVISIONS`` pin, else ``None`` for ``main``) and
    ``commit`` the hash it resolves to (``None`` when it cannot be resolved).
    """
    if dataset_name not in _DATASET_SPECS:
        raise ValueError(f"Unknown dataset {dataset_name!r}")
    local_name, hub_id, hub_config = _DATASET_SPECS[dataset_name]
    if datasets_root is not None:
        local = Path(datasets_root) / local_name
        if local.is_dir():
            return {"kind": "local", "path": str(local.resolve())}
    if revision is None:
        revision = dataset_revision_pins().get(dataset_name)
    return {
        "kind": "hub",
        "id": hub_id,
        "config": hub_config,
        "revision": revision,
        "commit": resolve_hub_revision(hub_id, revision),
    }


def _get_wikitext2(split: str, *, datasets_root: Path | None, revision: str | None = None) -> list[str]:
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown split {split} for wikitext2")
    local, hub, cfg = _DATASET_SPECS["wikitext2"]
    data = _load_dataset(local, hub, cfg, datasets_root=datasets_root, revision=revision, split=split)
    return list(data["text"])


def _get_neuralmagic(tokenizer, split: str, *, datasets_root: Path | None, revision: str | None = None) -> list[str]:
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
    data = _load_dataset(local, hub, cfg, datasets_root=datasets_root, revision=revision, split=split)
    data = data.map(preprocess_fn, remove_columns=data.column_names)
    return list(data["text"])


def _get_ultrachat_2k(tokenizer, split: str, *, datasets_root: Path | None, revision: str | None = None) -> list[str]:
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
    data = _load_dataset(local, hub, cfg, datasets_root=datasets_root, revision=revision, split=hf_split)
    data = data.map(preprocess_fn, remove_columns=data.column_names)
    return list(data["text"])


def _get_numinamath(tokenizer, split: str, *, datasets_root: Path | None, revision: str | None = None) -> list[str]:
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
    data = _load_dataset(local, hub, cfg, datasets_root=datasets_root, revision=revision, split=hf_split)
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
    revision: str | None = None,
) -> list[str]:
    """Texts of ``dataset_name`` / ``split``; hub loads use ``revision`` (default: the pin)."""
    if dataset_name not in _DATASET_SPECS:
        raise ValueError(f"Unknown dataset {dataset_name!r}")
    if revision is None:
        revision = dataset_revision_pins().get(dataset_name)
    if dataset_name == "wikitext2":
        return _get_wikitext2(split, datasets_root=datasets_root, revision=revision)
    if dataset_name == "neuralmagic":
        return _get_neuralmagic(tokenizer, split, datasets_root=datasets_root, revision=revision)
    if dataset_name == "ultrachat_2k":
        return _get_ultrachat_2k(tokenizer, split, datasets_root=datasets_root, revision=revision)
    return _get_numinamath(tokenizer, split, datasets_root=datasets_root, revision=revision)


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
