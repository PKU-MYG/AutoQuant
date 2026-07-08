from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import torch


def build_calibration_batches(
    samples: Sequence,
    *,
    seqlen: int,
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """Normalize calibration ``samples`` into a list of ``[1, seqlen]`` LongTensors.

    Accepts:
      * a list of 1-D / 2-D LongTensors of token ids
      * a list of python lists of token ids
    """
    batches: list[torch.Tensor] = []
    for sample in samples:
        if not torch.is_tensor(sample):
            sample = torch.tensor(sample, dtype=torch.long)
        sample = sample.to(torch.long)
        if sample.dim() == 1:
            sample = sample.unsqueeze(0)
        if sample.shape[-1] > seqlen:
            sample = sample[..., :seqlen]
        batches.append(sample.to(device))
    return batches


def _resolve_gptq_plus_root(gptq_plus_root: str | Path | None) -> Path | None:
    if gptq_plus_root is None:
        env = os.environ.get("GPTQ_PLUS_ROOT", "").strip()
        if env:
            gptq_plus_root = env
        else:
            return None
    root = Path(gptq_plus_root).expanduser().resolve()
    return root if root.is_dir() else None


def resolve_tokens_cache_path(
    *,
    model_name: str,
    nsamples: int,
    seqlen: int,
    dataset: str = "wikitext2",
    gptq_plus_root: str | Path | None = None,
    tokens_cache: str | Path | None = None,
) -> Path | None:
    """Resolve a pre-tokenized calibration cache if present.

    Layout::

        {root}/cache/tokens/{model_name}-{dataset}_s{nsamples}_blk{seqlen}.pt

    When the exact ``nsamples`` file is missing, the largest available cache with
    the same model / dataset / seqlen is used (caller may slice).
    """
    if tokens_cache is not None:
        path = Path(tokens_cache).expanduser().resolve()
        return path if path.is_file() else None

    root = _resolve_gptq_plus_root(gptq_plus_root)
    if root is None:
        return None

    exact = root / "cache" / "tokens" / f"{model_name}-{dataset}_s{nsamples}_blk{seqlen}.pt"
    if exact.is_file():
        return exact

    token_dir = root / "cache" / "tokens"
    if not token_dir.is_dir():
        return None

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
    gptq_plus_root: str | Path | None = None,
) -> list[torch.Tensor]:
    """Build wikitext-2 calibration windows.

    Resolution order:
      1. Local mirror: ``{root}/datasets/wikitext`` (fully offline).
      2. Explicit ``dataset_dir`` if provided.
      3. HuggingFace hub ``wikitext / wikitext-2-raw-v1``.
    """
    from datasets import load_dataset

    root = _resolve_gptq_plus_root(gptq_plus_root)
    local_paths = []
    if dataset_dir is not None:
        local_paths.append(Path(dataset_dir))
    if root is not None:
        local_paths.append(root / "datasets" / "wikitext")

    data = None
    for path in local_paths:
        if path.is_dir():
            data = load_dataset(str(path), "wikitext-2-raw-v1", split=split)
            break
    if data is None:
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)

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


def get_calibration_batches(
    tokenizer,
    *,
    nsamples: int = 128,
    seqlen: int = 2048,
    seed: int = 0,
    model_name: str | None = None,
    dataset: str = "wikitext2",
    gptq_plus_root: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    tokens_cache: str | Path | None = None,
) -> list[torch.Tensor]:
    """Load calibration batches, preferring local caches when available."""
    if model_name:
        cache_path = resolve_tokens_cache_path(
            model_name=model_name,
            nsamples=nsamples,
            seqlen=seqlen,
            dataset=dataset,
            gptq_plus_root=gptq_plus_root,
            tokens_cache=tokens_cache,
        )
        if cache_path is not None:
            return load_tokens_cache(cache_path, nsamples=nsamples)

    if dataset == "wikitext2":
        return get_wikitext2_calibration(
            tokenizer,
            nsamples=nsamples,
            seqlen=seqlen,
            seed=seed,
            dataset_dir=dataset_dir,
            gptq_plus_root=gptq_plus_root,
        )
    raise ValueError(f"Unsupported dataset {dataset!r}; use wikitext2 or pass --tokens-cache.")
