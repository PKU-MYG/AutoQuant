"""Multi-GPU model placement helpers for evaluation."""

from __future__ import annotations

import logging

import torch
from accelerate import dispatch_model, infer_auto_device_map
from accelerate.utils import get_balanced_memory

logger = logging.getLogger("auto_quant.eval")

_NO_SPLIT = [
    "Qwen3DecoderLayer",
    "Qwen3MoeDecoderLayer",
    "Qwen2MoeDecoderLayer",
    "Qwen3_5MoeDecoderLayer",
    "LlamaDecoderLayer",
]


def distribute_model(model) -> None:
    """Shard ``model`` across visible GPUs with Accelerate (no CPU offload)."""
    max_memory = get_balanced_memory(model, no_split_module_classes=_NO_SPLIT)
    device_map = infer_auto_device_map(
        model, max_memory=max_memory, no_split_module_classes=_NO_SPLIT
    )
    dispatch_model(model, device_map=device_map, offload_buffers=False)
    logger.info("Dispatched model across %d GPU(s)", torch.cuda.device_count())


def place_model(model, placement: str = "auto"):
    """Move ``model`` for QA only (full residency).

    PPL/KL must NOT use this — they are layer-wise (ReQuant ``_get_logits``).
    """
    if not torch.cuda.is_available():
        return model
    cleanup_memory()
    n_gpu = torch.cuda.device_count()
    use_dispatch = placement == "dispatch" or (placement == "auto" and n_gpu > 1)
    if use_dispatch:
        distribute_model(model)
    else:
        model.cuda()
        logger.info("Model on single CUDA device")
    return model


def cleanup_memory() -> None:
    """Match ReQuant ``memory_utils.cleanup_memory`` (light version)."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        torch.cuda.empty_cache()
