"""Load HF checkpoints for eval with rotation / act-quant wrappers restored."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from transformers import AutoModelForCausalLM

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
    a_bits = int(data.get("a_bits", 16))
    k_bits = int(data.get("k_bits", 16))
    v_bits = int(data.get("v_bits", 16))
    if a_bits >= 16 and k_bits >= 16 and v_bits >= 16:
        return None
    return SimpleNamespace(
        a_bits=a_bits,
        a_asym=bool(data.get("a_asym", False)),
        a_clip_ratio=float(data.get("a_clip_ratio", 1.0)),
        a_groupsize=int(data.get("a_groupsize", -1)),
        k_bits=k_bits,
        k_asym=bool(data.get("k_asym", False)),
        k_clip_ratio=float(data.get("k_clip_ratio", 0.9)),
        k_groupsize=int(data.get("k_groupsize", -1)),
        v_bits=v_bits,
        v_asym=bool(data.get("v_asym", False)),
        v_clip_ratio=float(data.get("v_clip_ratio", 0.9)),
        v_groupsize=int(data.get("v_groupsize", -1)),
        enable_aq_calibration=True,
    )


def _restore_rotation_wrappers(model, ckpt_cfg: EvalCheckpointConfig) -> None:
    if not ckpt_cfg.rotate:
        return
    try:
        from auto_quant.modeling.moe_unfuse import prepare_fused_moe_after_load

        prepare_fused_moe_after_load(model, False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("MoE unfuse skipped: %s", exc)

    if ckpt_cfg.rotation_mode == "spinquant":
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

    if ckpt_cfg.online_compensation:
        from auto_quant.algorithms.transforms.rotation.transform import (
            wrap_online_hadamard_for_inference,
        )

        fp32_had = bool(getattr(ckpt_cfg, "online_hadamard_fp32", True))
        n = wrap_online_hadamard_for_inference(model, fp32_had=fp32_had)
        model._autoquant_restored_online_hadamard = n
        logger.info(
            "Restored OnlineHadamard on %d down_proj layers (fp32_had=%s)",
            n,
            fp32_had,
        )


def effective_act_quant_config(ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> SimpleNamespace | None:
    """Activation / KV-quantization settings :func:`load_eval_model` restores for ``path``.

    The checkpoint config's A/K/V settings first, else the ``quant_config.json``
    sidecar (which ``config.yaml`` checkpoints may also carry).
    """
    return ckpt_cfg.act_quant_config or _load_act_quant_config(path)


def _restore_act_quant(model, ckpt_cfg: EvalCheckpointConfig, path: str | Path) -> None:
    aq_cfg = effective_act_quant_config(ckpt_cfg, path)
    if aq_cfg is None:
        return
    try:
        from auto_quant.algorithms.quantization.act import (
            describe_akv_settings,
            restore_akv_quant_for_inference,
        )
    except ImportError:
        logger.warning(
            "Checkpoint requests A/K/V quantization but AutoQuant has no act-quant "
            "module; skipping restore."
        )
        return

    sites = restore_akv_quant_for_inference(model, aq_cfg)
    settings = describe_akv_settings(aq_cfg)
    model._autoquant_restored_akv = {"sites": sites, "settings": settings}
    logger.info(
        "Restored AKV wrappers (a_sites=%d v_sites=%d k_sites=%d; "
        "A=%d/%s/clip=%g/gs=%d, K=%d/%s/clip=%g/gs=%d, V=%d/%s/clip=%g/gs=%d)",
        sites["a_sites"],
        sites["v_sites"],
        sites["k_sites"],
        settings["a_bits"],
        "asym" if settings["a_asym"] else "sym",
        settings["a_clip_ratio"],
        settings["a_groupsize"],
        settings["k_bits"],
        "asym" if settings["k_asym"] else "sym",
        settings["k_clip_ratio"],
        settings["k_groupsize"],
        settings["v_bits"],
        "asym" if settings["v_asym"] else "sym",
        settings["v_clip_ratio"],
        settings["v_groupsize"],
    )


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
    model = AutoModelForCausalLM.from_pretrained(
        str(root),
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    _restore_rotation_wrappers(model, ckpt_cfg)
    _restore_act_quant(model, ckpt_cfg, root)
    return model, ckpt_cfg
