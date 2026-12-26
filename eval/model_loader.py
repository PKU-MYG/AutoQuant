"""Load HF checkpoints for eval with rotation / act-quant wrappers restored."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from auto_quant.modeling.ngram_embedding import pin_ngram_tables_
from eval.checkpoint import EvalCheckpointConfig, load_eval_checkpoint_config, use_exported_settings

logger = logging.getLogger("auto_quant.eval")


def _restore_rotation_wrappers(model, ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> None:
    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE, LocalRotation
    from auto_quant.algorithms.transforms.rotation.record import checkpoint_rotation, needs_online_transforms
    from auto_quant.modeling.analyzer import ModelAnalyzer

    local, recorded = LocalRotation.needed_by(path), checkpoint_rotation(path) or {}
    if not (ckpt_cfg.rotate or local):
        if needs_online_transforms(recorded):
            logger.warning(
                "Loading %s WITHOUT the online rotations that are the other half of the ones in its weights, as asked for "
                "(rotate=False): this is not the model that was quantized.", path,
            )
        return
    if local:
        # The weights are in rotated coordinates whatever the settings say.
        from auto_quant.modeling.moe_unfuse import prepare_fused_moe_after_load

        prepare_fused_moe_after_load(model, False)
        n = LocalRotation.of_checkpoint(ModelAnalyzer(model), path).wrap_model()
        logger.info("Restored the online rotations of %d linears from %s", n, STATE_FILE)
        return
    if recorded.get("scheme") == "local" or ModelAnalyzer(model).has_hyper_connections:
        raise FileNotFoundError(
            f"{path} was quantized with rotations around its linears, but {STATE_FILE} is missing: its weights "
            "cannot be used without it."
        )

    if ckpt_cfg.rotation_mode == "spinquant":
        from auto_quant.algorithms.transforms.rotation.spinquant import restore_spinquant_hooks_for_inference
        from auto_quant.modeling.moe_unfuse import require_unfused_experts

        require_unfused_experts(model, "SpinQuant restore")
        n = restore_spinquant_hooks_for_inference(model, ckpt_cfg.spinquant or recorded.get("spinquant"))
        if n:
            logger.info("Restored SpinQuant online hooks (%d)", n)
        return

    if ckpt_cfg.needs_runtime_hadamard:
        from auto_quant.algorithms.transforms.rotation.transform import (
            wrap_online_hadamard_for_inference,
        )

        n = wrap_online_hadamard_for_inference(
            model, down_proj=ckpt_cfg.online_compensation, cross_head=ckpt_cfg.cross_head_hadamard
        )
        logger.info(
            "Restored %d online Hadamard wrappers (mode=%s, down_proj=%s, across the attention heads=%s)",
            n, ckpt_cfg.rotation_mode, ckpt_cfg.online_compensation, ckpt_cfg.cross_head_hadamard,
        )


def effective_act_quant_config(ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> SimpleNamespace | None:
    """Settings of the activation and K cache quantizers :func:`load_eval_model` restores for ``path``, ``None`` for neither.

    Each of the two is the one of ``ckpt_cfg``, or, where that has none (16 bits), the one recorded with the checkpoint.
    """
    from auto_quant.algorithms.transforms.rotation.record import QUANTIZER_SETTINGS, checkpoint_settings

    recorded = use_exported_settings(EvalCheckpointConfig(quant_model=str(path)), checkpoint_settings(path))
    settled = dataclasses.replace(ckpt_cfg)
    for prefix, names in QUANTIZER_SETTINGS.items():
        if int(getattr(ckpt_cfg, names[0])) >= 16:
            for name in (*names, *(("qk_hadamard",) if prefix == "k" else ())):
                setattr(settled, name, getattr(recorded, name))
    return settled.act_quant_config


def _restore_act_quant(model, ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> None:
    aq_cfg = effective_act_quant_config(ckpt_cfg, path)
    if aq_cfg is None:
        return
    from auto_quant.algorithms.quantization.act import wrap_actquant_for_inference
    from auto_quant.algorithms.quantization.key_cache import key_quantizers

    n_aq = wrap_actquant_for_inference(model, aq_cfg)
    if n_aq:
        logger.info(
            "Restored ActQuant on %d linears (a_bits=%s a_asym=%s a_clip_ratio=%s)",
            n_aq,
            aq_cfg.a_bits,
            aq_cfg.a_asym,
            aq_cfg.a_clip_ratio,
        )
    if n_keys := len(key_quantizers(model)):
        logger.info(
            "Restored the K cache quantization of %d attentions (k_bits=%s k_asym=%s k_clip_ratio=%s k_groupsize=%s, "
            "queries and keys rotated=%s)",
            n_keys, aq_cfg.k_bits, aq_cfg.k_asym, aq_cfg.k_clip_ratio, aq_cfg.k_groupsize, aq_cfg.qk_hadamard,
        )


def restore_inference_wrappers(model, ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> None:
    """Give a plainly loaded ``model`` what the stored weights of ``path`` need at runtime: online rotations, activation quantizers."""
    _restore_rotation_wrappers(model, ckpt_cfg, path)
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
    # Given the config, the model gets the dtype. Otherwise transformers 5.8 (no longer 5.27) hands it to the config of
    # a composite checkpoint (Qwen3.5), and the text model silently follows text_config.dtype.
    model = AutoModelForCausalLM.from_pretrained(
        str(root),
        config=AutoConfig.from_pretrained(str(root), trust_remote_code=True),
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    pin_ngram_tables_(model)
    restore_inference_wrappers(model, ckpt_cfg, root)
    return model, ckpt_cfg
