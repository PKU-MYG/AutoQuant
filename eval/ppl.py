"""Perplexity evaluation on calibration-style corpora."""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import torch
from tqdm import tqdm

from auto_quant.modeling.analyzer import ModelAnalyzer
from eval.data import chunk_input_ids, get_test_encoding
from eval.distribute import cleanup_memory
from eval.layerwise import get_hidden_states, ppl_from_hidden

logger = logging.getLogger("auto_quant.eval")


def _resolve_input_device(model) -> torch.device:
    """Device that should receive ``input_ids`` for this model."""
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        try:
            emb = model.get_input_embeddings()
            return next(emb.parameters()).device
        except StopIteration:
            pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_compute_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _maybe_save_ref_cache(
    model,
    tokenizer,
    windows: torch.Tensor,
    hidden: torch.Tensor,
    *,
    dataset: str,
    max_batches: int | None,
    dataset_root: str | Path | None,
    identity: dict | None = None,
) -> None:
    """Persist FP hidden states so a later KL run can reuse them."""
    try:
        from eval.kl import save_ref_hidden_cache
    except Exception:
        return
    save_ref_hidden_cache(
        model,
        tokenizer,
        windows,
        hidden,
        dataset=dataset,
        max_batches=max_batches,
        dataset_root=dataset_root,
        identity=identity,
    )


@torch.no_grad()
def eval_wikitext2_ppl(
    model,
    tokenizer,
    *,
    seqlen: int = 2048,
    max_batches: int | None = 16,
    dataset_root: str | Path | None = None,
    layerwise: bool = True,
) -> float:
    """Wikitext-2 test PPL (layer-wise by default to avoid full-model VRAM)."""
    input_ids = get_test_encoding(tokenizer, "wikitext2", dataset_root=dataset_root)
    if layerwise:
        return _ppl_layerwise(
            model,
            input_ids,
            seq_len=seqlen,
            max_batches=max_batches,
            dataset="wikitext2",
            dataset_root=dataset_root,
            save_ref_cache=True,
            tokenizer=tokenizer,
        )
    return _ppl_from_windows(model, input_ids, seqlen=seqlen, max_batches=max_batches)


@torch.no_grad()
def _ppl_layerwise(
    model,
    input_ids: torch.Tensor,
    *,
    seq_len: int,
    max_batches: int | None = None,
    chunk_size: int = 16,
    dataset: str | None = None,
    dataset_root: str | Path | None = None,
    save_ref_cache: bool = False,
    tokenizer=None,
    ref_identity: dict | None = None,
) -> float:
    device = _resolve_compute_device()
    hidden, windows = get_hidden_states(
        model,
        input_ids,
        seq_len=seq_len,
        max_batches=max_batches,
        device=device,
    )
    # Reference cache keys include the tokenizer fingerprint, so skip without one.
    if save_ref_cache and dataset is not None and tokenizer is not None:
        _maybe_save_ref_cache(
            model,
            tokenizer,
            windows,
            hidden,
            dataset=dataset,
            max_batches=max_batches,
            dataset_root=dataset_root,
            identity=ref_identity,
        )
    lm_head = ModelAnalyzer(model).get_lm_head()
    if lm_head is None:
        raise RuntimeError("Could not locate lm_head for layer-wise PPL")
    return ppl_from_hidden(
        hidden, windows, lm_head, device=device, chunk_size=chunk_size
    )


@torch.no_grad()
def _ppl_from_windows(
    model,
    input_ids: torch.Tensor,
    *,
    seqlen: int,
    max_batches: int | None = None,
    chunk_size: int = 16,
) -> float:
    """Legacy full-model forward PPL (requires model already on device)."""
    model.eval()
    windows = chunk_input_ids(input_ids, seqlen)
    if max_batches is not None and max_batches > 0:
        windows = windows[:max_batches]

    device = _resolve_input_device(model)
    nlls: list[torch.Tensor] = []
    for i in tqdm(range(windows.shape[0]), desc="PPL windows", ncols=80):
        chunk = windows[i : i + 1].to(device)
        out = model(chunk, labels=chunk)
        nlls.append(out.loss.detach().float().reshape(1) * (seqlen - 1))
        del out
        cleanup_memory()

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
    layerwise: bool = True,
    save_ref_cache: bool = False,
    use_cache: bool = True,
) -> OrderedDict[str, float]:
    """Evaluate PPL on each named corpus; returns ``OrderedDict`` of ``PPL-<name>``."""
    metrics: OrderedDict[str, float] = OrderedDict()
    ref_identity = None
    if layerwise and save_ref_cache and tokenizer is not None:
        # One teacher identity for every dataset (a strict hash reads the model).
        from eval.kl import checkpoint_identity

        model.cpu()
        ref_identity = checkpoint_identity(model)
    for name in datasets:
        logger.info("Evaluating PPL on %s (layerwise=%s)", name, layerwise)
        ids = get_test_encoding(
            tokenizer, name, dataset_root=dataset_root, use_cache=use_cache
        )
        if layerwise:
            ppl = _ppl_layerwise(
                model,
                ids,
                seq_len=seq_len,
                max_batches=max_batches,
                dataset=name,
                dataset_root=dataset_root,
                save_ref_cache=save_ref_cache,
                tokenizer=tokenizer,
                ref_identity=ref_identity,
            )
        else:
            ppl = _ppl_from_windows(
                model, ids, seqlen=seq_len, max_batches=max_batches
            )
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
