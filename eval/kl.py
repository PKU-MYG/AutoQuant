"""Top-20 KL divergence between FP and quantized models (+ quant PPL)."""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from eval.data import chunk_input_ids, get_test_encoding
from eval.distribute import cleanup_memory
from eval.ppl import _resolve_input_device, pretty_print_metrics

logger = logging.getLogger("auto_quant.eval")


@torch.no_grad()
def _window_logits(model, window: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return ``[seq, vocab]`` logits for a single ``[1, seq]`` window on ``device``."""
    out = model(window.to(device))
    logits = out.logits[0].float()
    del out
    return logits


@torch.no_grad()
def eval_kl_ppl(
    fp_model,
    quant_model,
    tokenizer,
    datasets: Sequence[str],
    *,
    seq_len: int = 2048,
    max_batches: int | None = None,
    top_k: int = 20,
    dataset_root: str | Path | None = None,
) -> OrderedDict[str, float]:
    """Compute quant PPL and top-``k`` KL vs FP on each dataset.

    Both models must already be placed (single GPU or Accelerate dispatch).
    """
    metrics: OrderedDict[str, float] = OrderedDict()
    fp_model.eval()
    quant_model.eval()
    fp_dev = _resolve_input_device(fp_model)
    q_dev = _resolve_input_device(quant_model)

    for name in datasets:
        logger.info("Evaluating KL & PPL on %s", name)
        ids = get_test_encoding(tokenizer, name, dataset_root=dataset_root)
        windows = chunk_input_ids(ids, seq_len)
        if max_batches is not None and max_batches > 0:
            windows = windows[:max_batches]

        nlls: list[torch.Tensor] = []
        kl_sum = 0.0
        for i in tqdm(range(windows.shape[0]), desc=f"KL/PPL-{name}", ncols=80):
            w = windows[i : i + 1]
            q_logits = _window_logits(quant_model, w, q_dev)
            fp_logits = _window_logits(fp_model, w, fp_dev)

            # Quant PPL (teacher-forced NLL on quant logits).
            shift_q = q_logits[:-1]
            shift_labels = w[0, 1:].to(shift_q.device)
            nll = F.cross_entropy(shift_q, shift_labels, reduction="mean")
            nlls.append(nll.detach().float().reshape(1))

            # Top-k KL(fp || quant) on the FP top-k support.
            # Move both to a common device for the reduce.
            common = q_logits.device
            fp_l = fp_logits.to(common)
            q_l = q_logits
            ref_topk, indices = fp_l.topk(top_k, dim=-1, sorted=False)
            q_topk = q_l.gather(-1, indices)
            kl = F.kl_div(
                F.log_softmax(q_topk, dim=-1),
                F.softmax(ref_topk, dim=-1),
                reduction="none",
            )
            kl_sum += float(kl.float().sum(-1).mean().item())

            del q_logits, fp_logits, fp_l, q_l, ref_topk, q_topk, kl
            cleanup_memory()

        ppl = float(torch.exp(torch.cat(nlls).mean()).item())
        kl_mean = kl_sum / max(windows.shape[0], 1)
        metrics[f"PPL-{name}"] = ppl
        metrics[f"KL-{name}"] = kl_mean
        logger.info("PPL-%s=%.4f  KL-%s=%.4e", name, ppl, name, kl_mean)

    pretty_print_metrics(metrics)
    return metrics
