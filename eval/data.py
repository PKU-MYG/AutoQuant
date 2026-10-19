"""Eval-set encodings (test split) for PPL / KL.

Tokenized ``input_ids`` are cached under
``{AUTOQUANT_DATA_ROOT}/cache/eval_encodings/`` so repeated evals skip
HF/dataset reloads and re-tokenization (a common OOM / disk-thrash source).

Entries are keyed and validated by the tokenizer's content fingerprint, the
dataset source and the split / text-construction format (see
:mod:`eval.cache_store`). A local mirror is identified by its file manifest; a
hub dataset by the commit its (pinned) revision resolves to, or, when that
commit cannot be resolved, by a digest of the loaded texts. Identical
tokenizer copies share entries; any change of vocabulary or tokenization
behaviour, of the chat template, of a mirror's files or of the hub commit
rebuilds them. Concurrent evaluations build one entry once.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import torch

from auto_quant.calibration.data import (
    resolve_cache_dir,
    resolve_data_root,
    resolve_datasets_dir,
)
from auto_quant.calibration.text_data import dataset_source, get_dataset_texts
from eval import cache_store

logger = logging.getLogger("auto_quant.eval")

# Bump when the cached payload or how eval texts are built / joined changes.
_ENCODING_CACHE_FORMAT = "autoquant-eval-encoding-v3"
_TOKENIZER_FINGERPRINT_VERSION = 2

# Texts whose encodings expose normalization, pre-tokenization, byte fallback,
# BOS/EOS insertion and special-token handling differences.
_PROBE_TEXTS = (
    "Hello world! The quick brown fox jumps over the lazy dog.",
    "  leading spaces\ttabs\nnew lines\r\n  and   gaps  ",
    "\u00dcn\u00efc\u00f6d\u00e9 caf\u00e9 \u2014 \u201cquotes\u201d \u65e5\u672c\u8a9e \U0001f600",
    "x = [1, 2, 3]; print(x**2)  # 12345.678",
    "<s></s><|endoftext|><|im_start|>user",
)
# init kwargs that name files / locations rather than encoding behaviour.
_PATH_SETTING_HINTS = ("file", "path", "dir", "auto_map", "processor_class")


def _tokenizer_cache_tag(tokenizer) -> str:
    """Readable file-name prefix; identity comes from :func:`tokenizer_fingerprint`."""
    name = getattr(tokenizer, "name_or_path", None) or "tokenizer"
    tag = re.sub(r"[^\w.\-]+", "_", Path(str(name)).name)[:80] or "tokenizer"
    # Distinguish chat-template variants (Llama-3 vs Llama-2 formatting).
    tmpl = getattr(tokenizer, "chat_template", None) or ""
    digest = hashlib.sha1(tmpl.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{tag}_{digest}"


def _optional(read):
    try:
        return read()
    except Exception:  # noqa: BLE001 - tokenizer implementations vary widely
        return None


def _encoding_settings(tokenizer) -> dict | None:
    init_kwargs = getattr(tokenizer, "init_kwargs", None)
    if not isinstance(init_kwargs, dict):
        return None
    return {
        key: value
        for key, value in init_kwargs.items()
        if not any(hint in key for hint in _PATH_SETTING_HINTS)
    }


def tokenizer_fingerprint(tokenizer) -> str:
    """Content digest of a tokenizer's encoding behaviour.

    Covers the class, vocabulary (incl. added tokens), chat template, special
    tokens, encoding-relevant init settings, the fast backend's serialization
    (normalizer, pre-tokenizer, model incl. merges, post-processor) and the ids
    of fixed probe strings. Components a tokenizer does not expose are
    recorded as ``None``. Source paths are deliberately excluded: the FP
    teacher and a quantized checkpoint usually ship identical tokenizer
    copies, and their caches should stay shared.
    """
    backend = _optional(lambda: tokenizer.backend_tokenizer.to_str())
    payload = {
        "version": _TOKENIZER_FINGERPRINT_VERSION,
        "class": type(tokenizer).__name__,
        "size": _optional(lambda: len(tokenizer)),
        "vocab": _optional(lambda: sorted(tokenizer.get_vocab().items())),
        "chat_template": getattr(tokenizer, "chat_template", None) or "",
        "special_tokens": _optional(lambda: dict(tokenizer.special_tokens_map)),
        "added_tokens": _optional(
            lambda: sorted((int(i), str(t)) for i, t in tokenizer.added_tokens_decoder.items())
        ),
        "settings": _encoding_settings(tokenizer),
        "backend": (
            hashlib.sha256(backend.encode("utf-8")).hexdigest() if backend else None
        ),
        "probe": _optional(
            lambda: [list(tokenizer(text)["input_ids"]) for text in _PROBE_TEXTS]
        ),
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8", errors="ignore")).hexdigest()


def texts_digest(texts) -> str:
    """Content digest of a list of eval texts (order and boundaries included)."""
    h = hashlib.sha256()
    for text in texts:
        blob = text.encode("utf-8", errors="surrogatepass")
        h.update(len(blob).to_bytes(8, "little"))
        h.update(blob)
    return h.hexdigest()


def dataset_identity(
    dataset: str,
    split: str,
    datasets_dir: Path | None,
    *,
    source: dict | None = None,
    content: str | None = None,
) -> dict:
    """Identity of the eval texts of ``dataset`` / ``split``.

    A local mirror is identified by its resolved path and a manifest
    (relative path, size, mtime) of its files, so replacing or editing it
    invalidates derived caches. A hub dataset is identified by id / config
    and the commit its revision resolves to (see
    :func:`~auto_quant.calibration.text_data.dataset_source`); ``content`` (a
    :func:`texts_digest`) identifies the texts when no commit is known.
    """
    if source is None:
        source = dataset_source(dataset, datasets_root=datasets_dir)
    if source["kind"] == "local":
        root = Path(source["path"])
        files = []
        for entry in sorted(root.rglob("*")):
            rel = entry.relative_to(root)
            if entry.is_file() and not any(part.startswith(".") for part in rel.parts):
                stat = entry.stat()
                files.append([rel.as_posix(), stat.st_size, stat.st_mtime_ns])
        source = {**source, "files": files}
    identity = {"dataset": dataset, "split": split, "source": source}
    if content is not None:
        identity["content"] = content
    return identity


def encoding_cache_meta(
    tokenizer,
    dataset: str,
    split: str,
    datasets_dir: Path | None,
    *,
    source: dict | None = None,
    content: str | None = None,
) -> dict:
    """Everything a cached eval encoding depends on."""
    return {
        "tokenizer": tokenizer_fingerprint(tokenizer),
        "data": dataset_identity(dataset, split, datasets_dir, source=source, content=content),
        "join": "\n\n",
    }


def resolve_eval_encoding_cache_path(
    tokenizer,
    dataset: str,
    *,
    dataset_root: str | Path | None = None,
    split: str = "test",
    cache_key: str | None = None,
) -> Path:
    """Cache file for an eval encoding (``cache_key``: digest of its identity metadata)."""
    data_root = resolve_data_root(dataset_root)
    cache_dir = resolve_cache_dir(data_root) / "eval_encodings"
    if cache_key is None:
        datasets_dir = resolve_datasets_dir(data_root)
        cache_key = cache_store.digest(
            encoding_cache_meta(tokenizer, dataset, split, datasets_dir)
        )
    return cache_dir / f"{_tokenizer_cache_tag(tokenizer)}_{dataset}_{split}_{cache_key[:16]}.pt"


def get_test_encoding(
    tokenizer,
    dataset: str,
    *,
    dataset_root: str | Path | None = None,
    use_cache: bool = True,
    revision: str | None = None,
) -> torch.Tensor:
    """Return ``input_ids`` ``[1, T]`` for the eval ``test`` split of ``dataset``.

    When ``use_cache`` is True, load/save a validated local ``.pt`` under the
    AutoQuant cache root so subsequent runs never re-download or re-tokenize.
    Hub texts are loaded at the commit ``revision`` (default: the
    ``AUTOQUANT_DATASET_REVISIONS`` pin, else ``main``) resolves to; when no
    commit can be resolved the texts are loaded on every call and the entry
    is validated by their content.
    """
    data_root = resolve_data_root(dataset_root)
    datasets_dir = resolve_datasets_dir(data_root)
    source = dataset_source(dataset, datasets_root=datasets_dir, revision=revision)
    load_revision = source.get("commit") or source.get("revision")
    loaded: list = []

    def _texts():
        if not loaded:
            logger.info(
                "Loading eval texts: %s (datasets_dir=%s)",
                dataset,
                datasets_dir or "HF hub",
            )
            loaded.append(
                get_dataset_texts(
                    tokenizer, dataset, "test", datasets_root=datasets_dir, revision=load_revision
                )
            )
        return loaded[0]

    def _encode():
        enc = tokenizer("\n\n".join(_texts()), return_tensors="pt")
        return enc.input_ids.to(torch.long).cpu()

    if not use_cache:
        return _encode()

    content = None
    if source["kind"] == "hub" and source.get("commit") is None:
        logger.warning(
            "Hub revision %r of %s could not be resolved to a commit; validating the "
            "cached encoding by text content. Pin it with AUTOQUANT_DATASET_REVISIONS "
            "or use a local mirror to skip the reload.",
            source.get("revision") or "main",
            source["id"],
        )
        content = texts_digest(_texts())
    meta = encoding_cache_meta(tokenizer, dataset, "test", datasets_dir, source=source, content=content)
    cache_path = resolve_eval_encoding_cache_path(
        tokenizer,
        dataset,
        dataset_root=dataset_root,
        split="test",
        cache_key=cache_store.digest(meta),
    )
    ids, was_cached = cache_store.load_or_build(
        cache_path,
        fmt=_ENCODING_CACHE_FORMAT,
        meta=meta,
        payload_key="input_ids",
        build=_encode,
        weights_only=True,
    )
    if was_cached:
        logger.info("Loaded cached eval encoding: %s", cache_path)
    else:
        logger.info("Cached eval encoding -> %s (%d tokens)", cache_path, ids.numel())
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    return ids.to(torch.long)


def chunk_input_ids(input_ids: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Trim and reshape ``[1, T]`` into ``[N, seq_len]`` non-overlapping windows."""
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    n = input_ids.numel() // seq_len
    if n <= 0:
        raise ValueError(f"Not enough tokens ({input_ids.numel()}) for seq_len={seq_len}")
    return input_ids[:, : n * seq_len].view(n, seq_len)


def eval_windows(
    input_ids: torch.Tensor, seq_len: int, max_batches: int | None = None
) -> torch.Tensor:
    """Windows evaluated by :func:`eval.layerwise.get_hidden_states` (``<= 0`` = all)."""
    windows = chunk_input_ids(input_ids, seq_len)
    if max_batches is not None and max_batches > 0:
        windows = windows[:max_batches]
    return windows
