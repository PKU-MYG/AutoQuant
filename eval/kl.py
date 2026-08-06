"""Quant PPL + top-20 KL — FlexRound ``eval/bench/kl_ppl_eval.run_kl_ppl`` style.

Per dataset:
  1. FP on CPU → load/build ``ref_logits`` cache + copy ``lm_head``
  2. Quant on CPU → layer-wise hidden states
  3. Chunked PPL & KL on GPU (lm_head only)
  4. Free per-dataset tensors

Never places the full FP model on GPU. Reported metrics are quantized only.
"""

from __future__ import annotations

import copy
import logging
import re
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from auto_quant.calibration.data import resolve_cache_dir, resolve_data_root
from auto_quant.modeling.analyzer import ModelAnalyzer
from eval.data import get_test_encoding
from eval.distribute import cleanup_memory
from eval.layerwise import get_hidden_states, ppl_kl_from_hidden
from eval.ppl import pretty_print_metrics

logger = logging.getLogger("auto_quant.eval")


def _model_cache_tag(model=None, path: str | Path | None = None) -> str:
    if path is not None:
        name = Path(str(path)).name
    else:
        name = getattr(getattr(model, "config", None), "_name_or_path", None) or "fp"
        name = Path(str(name)).name
    return re.sub(r"[^\w.\-]+", "_", name)[:80] or "fp"


def resolve_ref_hidden_cache_path(
    *,
    model_name: str,
    dataset: str,
    seq_len: int,
    max_batches: int | None,
    dataset_root: str | Path | None = None,
) -> Path:
    data_root = resolve_data_root(dataset_root)
    cache_dir = resolve_cache_dir(data_root) / "ref_logits"
    tag = f"{model_name}_{dataset}_test_{seq_len}"
    if max_batches is not None and max_batches > 0:
        tag = f"{tag}_n{max_batches}"
    return cache_dir / f"{tag}.cache"


def resolve_ref_lm_head_cache_path(
    *,
    model_name: str,
    dataset_root: str | Path | None = None,
) -> Path:
    data_root = resolve_data_root(dataset_root)
    return resolve_cache_dir(data_root) / "ref_logits" / f"{model_name}_lm_head.pt"


@torch.no_grad()
def get_or_build_ref_cache(
    fp_model,
    tokenizer,
    dataset: str,
    *,
    seq_len: int,
    max_batches: int | None,
    dataset_root: str | Path | None = None,
    device: torch.device | None = None,
    use_cache: bool = True,
    fp_model_path: str | Path | None = None,
) -> tuple[torch.Tensor, nn.Module]:
    """FlexRound ``get_or_build_ref_cache``: hidden cache + ``lm_head`` copy."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = _model_cache_tag(fp_model, fp_model_path)
    path = resolve_ref_hidden_cache_path(
        model_name=model_name,
        dataset=dataset,
        seq_len=seq_len,
        max_batches=max_batches,
        dataset_root=dataset_root,
    )
    head_path = resolve_ref_lm_head_cache_path(
        model_name=model_name, dataset_root=dataset_root
    )

    if use_cache and path.is_file():
        logger.info("Loading FP reference hidden cache: %s", path)
        try:
            ref_hidden = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ref_hidden = torch.load(path, map_location="cpu")
    else:
        logger.info("Computing FP reference hidden states for %s ...", dataset)
        ids = get_test_encoding(
            tokenizer, dataset, dataset_root=dataset_root, use_cache=use_cache
        )
        fp_model.cpu()
        ref_hidden, _ = get_hidden_states(
            fp_model,
            ids,
            seq_len=seq_len,
            max_batches=max_batches,
            device=device,
        )
        if use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ref_hidden.cpu(), path)
            logger.info("Saved FP reference cache: %s", path)

    if use_cache and head_path.is_file():
        try:
            ref_lm_head = torch.load(head_path, map_location="cpu", weights_only=False)
        except TypeError:
            ref_lm_head = torch.load(head_path, map_location="cpu")
    else:
        lm_head = ModelAnalyzer(fp_model).get_lm_head()
        if lm_head is None:
            raise RuntimeError("Could not locate FP lm_head")
        ref_lm_head = copy.deepcopy(lm_head).cpu()
        if use_cache:
            head_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ref_lm_head, head_path)

    return ref_hidden, ref_lm_head


@torch.no_grad()
def run_kl_ppl(
    fp_model,
    quant_model,
    tokenizer,
    datasets: Sequence[str],
    *,
    seq_len: int = 2048,
    max_batches: int | None = None,
    top_k: int = 20,
    dataset_root: str | Path | None = None,
    chunk_size: int = 16,
    use_cache: bool = True,
    fp_model_path: str | Path | None = None,
) -> OrderedDict[str, float]:
    """FlexRound ``run_kl_ppl``: per-dataset KL + quant PPL, both models on CPU."""
    metrics: OrderedDict[str, float] = OrderedDict()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp_model.eval()
    quant_model.eval()
    q_lm_head = ModelAnalyzer(quant_model).get_lm_head()
    if q_lm_head is None:
        raise RuntimeError("Could not locate quant lm_head")

    for name in datasets:
        logger.info("=" * 60)
        logger.info("KL & PPL on %s (FlexRound-style layerwise)", name)
        ids = get_test_encoding(
            tokenizer, name, dataset_root=dataset_root, use_cache=use_cache
        )

        fp_model.cpu()
        ref_hidden, ref_lm_head = get_or_build_ref_cache(
            fp_model,
            tokenizer,
            name,
            seq_len=seq_len,
            max_batches=max_batches,
            dataset_root=dataset_root,
            device=device,
            use_cache=use_cache,
            fp_model_path=fp_model_path,
        )

        quant_model.cpu()
        q_hidden, windows = get_hidden_states(
            quant_model,
            ids,
            seq_len=seq_len,
            max_batches=max_batches,
            device=device,
        )
        n = min(q_hidden.shape[0], ref_hidden.shape[0], windows.shape[0])
        logger.info("Using %d sequences x %d tokens", n, seq_len)

        ppl, kl = ppl_kl_from_hidden(
            q_hidden[:n],
            ref_hidden[:n],
            windows[:n],
            q_lm_head,
            ref_lm_head,
            device=device,
            top_k=top_k,
            chunk_size=chunk_size,
        )
        metrics[f"PPL-{name}"] = ppl
        metrics[f"KL-{name}"] = kl
        logger.info("%s: PPL=%.4f  KL=%.4e", name, ppl, kl)

        del q_hidden, ref_hidden, ref_lm_head, windows, ids
        cleanup_memory()

    pretty_print_metrics(metrics)
    return metrics


# Back-compat aliases used by older call sites / docs.
eval_kl_ppl = run_kl_ppl
