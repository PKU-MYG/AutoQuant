"""Calibration batch loading for AutoQuant-MoE.

Uses the in-tree loaders in :mod:`auto_quant.calibration.text_data`.

Local data layout (optional offline mirrors)::

    /home/mayongge/dataset/LLM_compression_calibration
    /home/mayongge/dataset/wikitext
    /home/mayongge/dataset/ultrachat_2k
    /home/mayongge/dataset/NuminaMath-1.5

    # or nested under a parent data root:
    {data_root}/datasets/<same names>
    {data_root}/cache/tokens/{model}-{dataset}_s{nsamples}_blk{seqlen}.pt

``data_root`` resolution order:
  1. explicit ``dataset_root`` / ``--dataset-root``
  2. env ``AUTOQUANT_DATA_ROOT``
  3. ``~/dataset`` when it holds mirrors
  4. ``<repo>/datasets`` when it holds mirrors

Missing local mirrors fall back to the Hugging Face hub.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Sequence

import torch

from auto_quant.calibration.text_data import get_tokens as load_text_tokens

logger = logging.getLogger("auto_quant")

SUPPORTED_DATASETS = ("wikitext2", "neuralmagic", "ultrachat_2k", "numinamath")

_KNOWN_DATASET_DIRS = (
    "LLM_compression_calibration",
    "wikitext",
    "ultrachat_2k",
    "NuminaMath-1.5",
)


def build_calibration_batches(
    samples: Sequence,
    *,
    seqlen: int,
    batch_size: int = 1,
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """Normalize samples and group windows into ``[batch, seqlen]`` tensors.

    Accepts:
      * a list of 1-D / 2-D LongTensors of token ids
      * a list of python lists of token ids
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    windows: list[torch.Tensor] = []
    for sample in samples:
        if not torch.is_tensor(sample):
            sample = torch.tensor(sample, dtype=torch.long)
        sample = sample.to(torch.long)
        if sample.dim() == 1:
            sample = sample.unsqueeze(0)
        if sample.shape[-1] > seqlen:
            sample = sample[..., :seqlen]
        windows.extend(row.unsqueeze(0) for row in sample)

    return [
        torch.cat(windows[start : start + batch_size], dim=0).to(device)
        for start in range(0, len(windows), batch_size)
    ]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _looks_like_datasets_dir(path: Path) -> bool:
    """True if ``path`` directly contains at least one known offline mirror."""
    if not path.is_dir():
        return False
    return any((path / name).is_dir() for name in _KNOWN_DATASET_DIRS)


def resolve_data_root(dataset_root: str | Path | None = None) -> Path | None:
    """Resolve a directory that holds offline dataset mirrors (and optional cache).

    Returns ``None`` when no local root is configured; loaders then use HF hub.
    """
    if dataset_root is not None:
        root = Path(dataset_root).expanduser().resolve()
        return root if root.is_dir() else None

    env = os.environ.get("AUTOQUANT_DATA_ROOT", "").strip()
    if env:
        root = Path(env).expanduser().resolve()
        return root if root.is_dir() else None

    for candidate in (Path.home() / "dataset", Path("/home/mayongge/dataset")):
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        if _looks_like_datasets_dir(resolved):
            return resolved

    repo_datasets = _repo_root() / "datasets"
    if _looks_like_datasets_dir(repo_datasets):
        return repo_datasets
    return None


def resolve_datasets_dir(data_root: Path | None) -> Path | None:
    """Return the directory that directly contains dataset mirrors.

    Supports both layouts::

        {data_root}/wikitext            # flat (legacy)
        {data_root}/datasets/wikitext   # nested (``cache_eval_datasets.sh``)

    Prefer the nested ``datasets/`` tree when it already holds mirrors, so
    ``AUTOQUANT_DATA_ROOT=/.../dataset`` resolves to ``.../dataset/datasets``
    instead of the empty parent that only contains ``cache/``.
    """
    if data_root is None:
        return None
    nested = data_root / "datasets"
    if _looks_like_datasets_dir(nested):
        return nested.resolve()
    if _looks_like_datasets_dir(data_root):
        return data_root.resolve()
    # Preferred target for ``scripts/cache_eval_datasets.sh``.
    if nested.is_dir() or data_root.name in ("dataset", "datasets"):
        return nested.resolve()
    if data_root.is_dir():
        return data_root.resolve()
    return None


def resolve_cache_dir(data_root: Path | None) -> Path:
    env = os.environ.get("AUTOQUANT_CACHE_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if data_root is not None:
        return (data_root / "cache").resolve()
    return (_repo_root() / "cache").resolve()


def resolve_tokens_cache_path(
    *,
    model_name: str,
    nsamples: int,
    seqlen: int,
    dataset: str = "neuralmagic",
    dataset_root: str | Path | None = None,
    tokens_cache: str | Path | None = None,
) -> Path | None:
    """Resolve a pre-tokenized calibration cache if present.

    Layout::

        {cache_dir}/tokens/{model_name}-{dataset}_s{nsamples}_blk{seqlen}.pt
    """
    if tokens_cache is not None:
        path = Path(tokens_cache).expanduser().resolve()
        return path if path.is_file() else None

    data_root = resolve_data_root(dataset_root)
    token_dir = resolve_cache_dir(data_root) / "tokens"
    if not token_dir.is_dir():
        return None

    exact = token_dir / f"{model_name}-{dataset}_s{nsamples}_blk{seqlen}.pt"
    if exact.is_file():
        return exact

    prefix = f"{model_name}-{dataset}_s"
    suffix = f"_blk{seqlen}.pt"
    candidates = sorted(
        (p for p in token_dir.glob(f"{prefix}*{suffix}") if p.is_file()),
        key=lambda p: int(p.stem.split("_s")[1].split("_blk")[0]),
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_tokens_cache(path: str | Path, *, nsamples: int | None = None) -> list[torch.Tensor]:
    """Load a pre-tokenized cache: a list of 1-D LongTensors."""
    tokens = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tokens, list):
        raise TypeError(f"Expected list in token cache {path}, got {type(tokens).__name__}")
    if nsamples is not None:
        tokens = tokens[:nsamples]
    return tokens


def get_wikitext2_calibration(
    tokenizer,
    *,
    nsamples: int = 128,
    seqlen: int = 2048,
    seed: int = 0,
    split: str = "train",
    dataset_dir: str | Path | None = None,
    dataset_root: str | Path | None = None,
) -> list[torch.Tensor]:
    """Build wikitext-2 calibration windows (concat-corpus random slices)."""
    from datasets import load_dataset

    data_root = resolve_data_root(dataset_root)
    datasets_dir = resolve_datasets_dir(data_root)

    local_paths: list[Path] = []
    if dataset_dir is not None:
        local_paths.append(Path(dataset_dir))
    if datasets_dir is not None:
        local_paths.append(datasets_dir / "wikitext")

    data = None
    for path in local_paths:
        if path.is_dir():
            data = load_dataset(str(path), "wikitext-2-raw-v1", split=split)
            break
    if data is None:
        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)

    enc = tokenizer("\n\n".join(data["text"]), return_tensors="pt")
    input_ids = enc.input_ids
    g = torch.Generator()
    g.manual_seed(seed)
    batches = []
    max_start = input_ids.shape[1] - seqlen - 1
    for _ in range(nsamples):
        i = int(torch.randint(0, max_start, (1,), generator=g).item())
        batches.append(input_ids[:, i : i + seqlen])
    return batches


def _normalize_token_list(tokens: list, nsamples: int) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for t in tokens[:nsamples]:
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=torch.long)
        if t.dim() == 1:
            t = t.unsqueeze(0)
        out.append(t.to(torch.long))
    return out


def get_calibration_batches(
    tokenizer,
    *,
    nsamples: int = 128,
    seqlen: int = 2048,
    seed: int = 0,
    model_name: str | None = None,
    dataset: str = "neuralmagic",
    dataset_root: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    tokens_cache: str | Path | None = None,
) -> list[torch.Tensor]:
    """Load calibration batches via in-tree text loaders.

    Default dataset is ``neuralmagic`` (= Open-Platypus /
    ``neuralmagic/LLM_compression_calibration``).
    """
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset {dataset!r}. Use one of {SUPPORTED_DATASETS}, "
            f"or pass --tokens-cache."
        )

    if model_name:
        cache_path = resolve_tokens_cache_path(
            model_name=model_name,
            nsamples=nsamples,
            seqlen=seqlen,
            dataset=dataset,
            dataset_root=dataset_root,
            tokens_cache=tokens_cache,
        )
        if cache_path is not None:
            logger.info("Using token cache %s", cache_path)
            return load_tokens_cache(cache_path, nsamples=nsamples)

    data_root = resolve_data_root(dataset_root)
    datasets_dir = resolve_datasets_dir(data_root)
    if dataset_dir is not None:
        datasets_dir = Path(dataset_dir).expanduser().resolve()

    cache_dir = resolve_cache_dir(data_root)
    save_path = None
    if model_name:
        save_path = cache_dir / "tokens" / f"{model_name}-{dataset}_s{nsamples}_blk{seqlen}.pt"

    logger.info(
        "Loading calibration (%s, n=%d, seqlen=%d); datasets_dir=%s",
        dataset,
        nsamples,
        seqlen,
        datasets_dir or "HF hub",
    )
    tokens = load_text_tokens(
        dataset,
        "train",
        tokenizer,
        seqlen,
        nsamples,
        datasets_root=datasets_dir,
        save_path=save_path,
        seed=seed,
    )
    return _normalize_token_list(tokens, nsamples)
