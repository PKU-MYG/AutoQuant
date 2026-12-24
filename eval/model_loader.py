"""Load HF checkpoints for eval with rotation / act-quant wrappers restored."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from eval.checkpoint import EvalCheckpointConfig, load_eval_checkpoint_config

logger = logging.getLogger("auto_quant.eval")


def _load_act_quant_config(path: str | Path) -> SimpleNamespace | None:
    cfg_path = Path(path) / "quant_config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if int(data.get("a_bits", 16)) >= 16:
        return None
    return SimpleNamespace(
        a_bits=int(data.get("a_bits", 16)),
        a_asym=bool(data.get("a_asym", False)),
        a_clip_ratio=float(data.get("a_clip_ratio", 1.0)),
        a_groupsize=int(data.get("a_groupsize", -1)),
        enable_aq_calibration=True,
    )


def _restore_rotation_wrappers(model, ckpt_cfg: EvalCheckpointConfig) -> None:
    if not ckpt_cfg.rotate:
        return

    if ckpt_cfg.rotation_mode == "spinquant":
        from auto_quant.modeling.moe_unfuse import require_unfused_experts

        require_unfused_experts(model, "SpinQuant restore")
        try:
            from auto_quant.algorithms.transforms.rotation.spinquant import (
                restore_spinquant_hooks_for_inference,
            )
        except ImportError as exc:
            logger.warning("SpinQuant restore unavailable: %s", exc)
            return
        n = restore_spinquant_hooks_for_inference(model)
        if n:
            logger.info("Restored SpinQuant online hooks (%d)", n)
        return

    if ckpt_cfg.needs_runtime_hadamard:
        from auto_quant.algorithms.transforms.rotation.transform import (
            wrap_online_hadamard_for_inference,
        )

        n = wrap_online_hadamard_for_inference(model, ckpt_cfg.rotation_mode, ckpt_cfg.input_scale_path)
        logger.info("Restored %d online Hadamard wrappers (mode=%s)", n, ckpt_cfg.rotation_mode)


def effective_act_quant_config(ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> SimpleNamespace | None:
    """Activation-quantization settings :func:`load_eval_model` restores for ``path``.

    The checkpoint config's ``a_bits`` first, else the ``quant_config.json``
    sidecar (which ``config.yaml`` checkpoints may also carry).
    """
    return ckpt_cfg.act_quant_config or _load_act_quant_config(path)


def _restore_act_quant(model, ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> None:
    aq_cfg = effective_act_quant_config(ckpt_cfg, path)
    if aq_cfg is None:
        return
    try:
        from auto_quant.algorithms.quantization.act import wrap_actquant_for_inference
    except ImportError:
        logger.warning(
            "Checkpoint requests a_bits=%s but AutoQuant-MoE has no act-quant "
            "module; skipping ActQuant restore.",
            aq_cfg.a_bits,
        )
        return

    n_aq = wrap_actquant_for_inference(model, aq_cfg)
    logger.info(
        "Restored ActQuant on %d linears (a_bits=%s a_asym=%s a_clip_ratio=%s)",
        n_aq,
        aq_cfg.a_bits,
        aq_cfg.a_asym,
        aq_cfg.a_clip_ratio,
    )


def restore_inference_wrappers(model, ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> None:
    """Put the online rotations and activation quantizers of checkpoint ``path`` on a plainly loaded ``model``."""
    _restore_rotation_wrappers(model, ckpt_cfg)
    _restore_act_quant(model, ckpt_cfg, path)


def load_eval_model(
    path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    ckpt_cfg: EvalCheckpointConfig | None = None,
    rotate: bool | None = None,
    device_map: Any = "cpu",
) -> tuple[Any, EvalCheckpointConfig]:
    """Load a causal LM and restore inference wrappers required by AutoQuant PTQ.

    ``device_map`` is passed to ``from_pretrained`` (default: CPU, where the
    layer-wise metrics start); the speed workers load straight onto their GPUs.
    """
    root = Path(path).resolve()
    ckpt_cfg = ckpt_cfg or load_eval_checkpoint_config(root)
    if rotate is not None:
        ckpt_cfg.rotate = bool(rotate)

    from auto_quant.modeling.qwen35_mtp import install_qwen35_mtp_support

    install_qwen35_mtp_support()
    # With the config passed in, dtype reaches the model. Otherwise AutoConfig consumes it, and the text model
    # of a composite checkpoint (Qwen3.5) silently follows text_config.dtype instead.
    model = AutoModelForCausalLM.from_pretrained(
        str(root),
        config=AutoConfig.from_pretrained(str(root), trust_remote_code=True),
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    restore_inference_wrappers(model, ckpt_cfg, root)
    return model, ckpt_cfg
