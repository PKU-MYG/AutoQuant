"""Fused MoE expert unfusing for quantization.

Qwen3.5-MoE (and similar) pack every expert into stacked 3-D weight tensors.
GPTQ / ReQuant need per-expert ``nn.Linear`` modules.  This package splits
those fused tensors in-memory before the block-wise driver runs.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("auto_quant")


def patch_fused_moe_loading(model_name: object, trust_remote_code: bool = True) -> bool:
    """Load-time class swap hook (reserved for future arch-specific patches).

    Qwen3.5-MoE is handled by the in-memory :func:`unfuse_loaded_experts` path
    after ``from_pretrained``.  Returns ``False`` so callers fall through.
    """
    del trust_remote_code
    if not isinstance(model_name, str):
        return False
    return False


def unfuse_loaded_experts(model: "torch.nn.Module") -> bool:
    """Replace fused MoE blocks with per-expert ``nn.Linear`` variants in place."""
    try:
        from auto_quant.modeling.fused_moe.replace_modules import apply_replacements
    except Exception as exc:  # pragma: no cover
        logger.debug("fused_moe.apply_replacements unavailable (%s).", exc)
        return False
    try:
        apply_replacements(model, auto_detect_moe=True)
    except Exception as exc:
        logger.warning("In-memory fused-MoE unfuse failed (%s); fused experts stay FP.", exc)
        return False
    try:
        from auto_quant.modeling.fused_moe.replace_modules import materialize_model_

        materialize_model_(model)
    except Exception as exc:
        logger.warning(
            "Fused-MoE expert materialization failed (%s); unfused experts remain on "
            "meta device and cannot be quantized.",
            exc,
        )
        return False
    return True


def _has_fused_experts(model: "torch.nn.Module") -> bool:
    try:
        from auto_quant.modeling.analyzer import ModelAnalyzer

        analyzer = ModelAnalyzer(model)
        return any(analyzer.find_fused_expert_params(block) for block in analyzer.get_layers())
    except Exception:
        return False


def require_unfused_experts(model: "torch.nn.Module", purpose: str) -> None:
    """Unfuse stacked experts, or raise: ``purpose`` acts on ``nn.Linear`` modules and would skip fused experts."""
    if not prepare_fused_moe_after_load(model, False):
        raise RuntimeError(
            f"{purpose} needs one nn.Linear per routed expert, but the stacked experts of this model could not be "
            "unfused; going on would silently leave every routed expert out."
        )


def prepare_fused_moe_after_load(model: "torch.nn.Module", patched_at_load: bool) -> bool:
    """Apply the in-memory unfuse fallback iff the load-time swap did not fire."""
    if patched_at_load:
        return True
    if not _has_fused_experts(model):
        return True
    unfuse_loaded_experts(model)
    return not _has_fused_experts(model)
