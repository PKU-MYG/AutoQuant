"""Perplexity evaluation on calibration-style corpora."""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import torch
from tqdm import tqdm

from eval.data import chunk_input_ids, get_test_encoding
from eval.distribute import cleanup_memory

logger = logging.getLogger("auto_quant.eval")


def _resolve_input_device(model) -> torch.device:
    """Device that should receive ``input_ids`` for this model."""
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        # Prefer the embed device when sharded.
        try:
            emb = model.get_input_embeddings()
            return next(emb.parameters()).device
        except StopIteration:
            pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def eval_wikitext2_ppl(
    model,
    tokenizer,
    *,
    seqlen: int = 2048,
    max_batches: int | None = 16,
    dataset_root: str | Path | None = None,
) -> float:
    """Sliding-window wikitext-2 test PPL via ``model(..., labels=...)``."""
    input_ids = get_test_encoding(tokenizer, "wikitext2", dataset_root=dataset_root)
    return _ppl_from_windows(model, input_ids, seqlen=seqlen, max_batches=max_batches)


@torch.no_grad()
def _ppl_from_windows(
    model,
    input_ids: torch.Tensor,
    *,
    seqlen: int,
    max_batches: int | None = None,
    chunk_size: int = 16,
) -> float:
    model.eval()
    windows = chunk_input_ids(input_ids, seqlen)
    if max_batches is not None and max_batches > 0:
        windows = windows[:max_batches]

    device = _resolve_input_device(model)
    # Prefer computing NLL via labels= when the model fits; fall back to chunked CE.
    nlls: list[torch.Tensor] = []
    for i in tqdm(range(windows.shape[0]), desc="PPL windows", ncols=80):
        chunk = windows[i : i + 1].to(device)
        out = model(chunk, labels=chunk)
        # HF loss is mean over non-ignored tokens (seqlen-1).
        nlls.append(out.loss.detach().float().reshape(1) * (seqlen - 1))
        del out
        cleanup_memory()

    # Reconstruct mean NLL: each window contributes loss*(seqlen-1) over (seqlen-1) tokens.
    total = torch.stack(nlls).sum()
    ppl = torch.exp(total / (len(nlls) * (seqlen - 1)))
    return float(ppl.item())


@torch.no_grad()
def eval_ppl_datasets(
    model,
    tokenizer,
    datasets: Sequence[str],
    *,
    seq_len: int = 2048,
    max_batches: int | None = None,
    dataset_root: str | Path | None = None,
) -> OrderedDict[str, float]:
    """Evaluate PPL on each named corpus; returns ``OrderedDict`` of ``PPL-<name>``."""
    metrics: OrderedDict[str, float] = OrderedDict()
    for name in datasets:
        logger.info("Evaluating PPL on %s", name)
        ids = get_test_encoding(tokenizer, name, dataset_root=dataset_root)
        ppl = _ppl_from_windows(model, ids, seqlen=seq_len, max_batches=max_batches)
        metrics[f"PPL-{name}"] = ppl
        logger.info("PPL-%s = %.4f", name, ppl)
        cleanup_memory()
    return metrics


def pretty_print_metrics(metrics: dict) -> None:
    headers = list(metrics.keys())
    values = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in metrics.values()]
    header_row = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    data_row = "| " + " | ".join(values) + " |"
    logger.info("\n%s\n%s\n%s", header_row, sep, data_row)
