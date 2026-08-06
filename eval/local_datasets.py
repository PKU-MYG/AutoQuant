"""Helpers to pick eval corpora from offline mirrors."""

from __future__ import annotations

import logging
from pathlib import Path

from auto_quant.calibration.data import resolve_data_root, resolve_datasets_dir
from auto_quant.calibration.text_data import _DATASET_SPECS

logger = logging.getLogger("auto_quant.eval")

# eval name -> required local directory name under datasets_root
_EVAL_LOCAL_DIRS = {
    name: spec[0] for name, spec in _DATASET_SPECS.items()
}


def list_local_eval_datasets(dataset_root: str | Path | None = None) -> list[str]:
    """Return eval dataset names that have an offline mirror on disk."""
    data_root = resolve_data_root(dataset_root)
    datasets_dir = resolve_datasets_dir(data_root)
    if datasets_dir is None:
        return []
    available: list[str] = []
    for eval_name, local_dir in _EVAL_LOCAL_DIRS.items():
        if (datasets_dir / local_dir).is_dir():
            available.append(eval_name)
    return available


def resolve_eval_datasets(
    requested: list[str] | tuple[str, ...] | None,
    *,
    dataset_root: str | Path | None = None,
    allow_hub_fallback: bool = True,
) -> list[str]:
    """Prefer local mirrors; optionally refuse hub fallback (``--local-only``)."""
    if not requested:
        requested = ("wikitext2",)

    data_root = resolve_data_root(dataset_root)
    datasets_dir = resolve_datasets_dir(data_root)
    local = set(list_local_eval_datasets(dataset_root))
    if datasets_dir is not None:
        logger.info(
            "Eval dataset mirrors dir=%s local=%s",
            datasets_dir,
            sorted(local) or "none",
        )

    if allow_hub_fallback:
        missing = [name for name in requested if name not in local]
        if missing:
            logger.warning(
                "Eval datasets without local mirror (will use HF hub/cache): %s. "
                "Prefetch with: bash scripts/cache_eval_datasets.sh",
                missing,
            )
        return list(requested)

    picked = [name for name in requested if name in local]
    missing = [name for name in requested if name not in local]
    if missing:
        logger.warning(
            "Skipping eval datasets without local mirror under %s: %s "
            "(cache with: bash scripts/cache_eval_datasets.sh, or omit --local-only)",
            datasets_dir or "<unset>",
            missing,
        )
    if not picked:
        raise FileNotFoundError(
            "No requested eval datasets have local mirrors. "
            f"Requested={list(requested)} local={sorted(local) or 'none'} "
            f"datasets_dir={datasets_dir}. "
            "Run: bash scripts/cache_eval_datasets.sh"
        )
    return picked
