from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from auto_quant.config import QuantConfig
from auto_quant.utils.checkpoint_files import replaced_checkpoint

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("auto_quant")


def export_model(model: "torch.nn.Module", output_dir: str, format: str, quant_config: QuantConfig) -> None:
    """Save a quantized HF model with standard Linear weight keys. ``model`` computes afterwards what it did before.

    While the weights are written, the linears stand in the place of what wraps them (online rotations, activation
    quantizers), so that a checkpoint has ``down_proj.weight`` and not ``down_proj.module.weight``. What a reloaded
    model needs of it is recorded (:func:`write_quant_settings`) and restored by ``eval.model_loader``, or by hand with
    ``wrap_online_hadamard_for_inference``, ``LocalRotation.of_checkpoint(...).wrap_model()`` and
    ``wrap_actquant_for_inference``. The record of the rotation is that of the model, whatever ``quant_config`` asks for.
    The quantizers of activations and of the K cache are no part of the weights: they are those of ``quant_config``.

    A checkpoint that is in ``output_dir`` already is replaced as a whole, once the new one is complete.

    Qwen3.5 keeps its MTP head (rotation adapter flagged in the config) and,
    when exported from the text-only class, the composite source config and
    vision tensors (see :mod:`auto_quant.modeling.qwen35_mtp`).
    """
    from auto_quant.algorithms.transforms.rotation.record import write_settings
    from auto_quant.modeling.qwen35_mtp import (
        note_export,
        preserve_source_mtp_weights,
        restore_qwen35_source_layout,
        sync_mtp_rotation_config,
    )

    local_rotation = getattr(model, "_local_rotation", None)
    settings = quant_settings(format, quant_config, rotation_of(model, quant_config))
    _warn_of_other_quantizers(model, settings)
    with replaced_checkpoint(output_dir, settings) as output_path, plain_linears(model):
        sync_mtp_rotation_config(model)
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(output_path)
        else:
            import torch

            torch.save(model.state_dict(), output_path / "pytorch_model.bin")
        preserve_source_mtp_weights(model, output_path)
        restore_qwen35_source_layout(model, output_path)
        if local_rotation is not None:
            local_rotation.save(output_path)
        write_settings(output_path, settings)
        _write_spinquant_sidecar(output_path, settings["rotation"])
    note_export(model, output_dir)


@contextlib.contextmanager
def plain_linears(model: "torch.nn.Module") -> Iterator[None]:
    """``model`` with the linears themselves in the place of the modules that wrap them.

    For what goes by the names of the weights. Afterwards, also behind an error, the same wrappers are back, with their
    hooks and settings.
    """
    from auto_quant.algorithms.quantization.act import ActQuantWrapper, unwrap_weight_module
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear

    wrappers = (OnlineHadamardLinear, ActQuantWrapper)
    places = [
        (owner._modules, name, child)
        for owner in model.modules() if not isinstance(owner, wrappers)
        for name, child in owner._modules.items() if isinstance(child, wrappers)
    ]
    try:
        for children, name, wrapper in places:
            children[name] = unwrap_weight_module(wrapper)
        yield
    finally:
        for children, name, wrapper in places:
            children[name] = wrapper


def rotation_of(model: "torch.nn.Module", quant_config: QuantConfig) -> dict:
    """The record of the rotation of ``model``: what was applied to it and what its weights need at inference.

    Not what ``quant_config`` asks for. It may be exported without having been run, or leave a rotation alone that the model
    had before. A checkpoint has to compute what the model in memory does.
    """
    from auto_quant.algorithms.transforms.rotation.record import (
        QUANT_METHOD,
        SPINQUANT_METHOD,
        hadamard_sites,
        loaded_mark,
    )
    from auto_quant.algorithms.transforms.rotation.transform import online_hadamard_sites
    from auto_quant.exceptions import AutoQuantConfigurationError

    local, spinquant = getattr(model, "_local_rotation", None), getattr(model, "_spinquant_config", None)
    if local is not None:
        return rotation_record(quant_config, local)
    if spinquant is not None:
        return {"enabled": True, "mode": "spinquant", "spinquant": _spinquant_parts(spinquant), "qk_hadamard": False}
    applied, mark = getattr(model, "_applied_rotation", None), loaded_mark(model)
    if applied is not None:
        return rotation_record(quant_config, applied=applied)
    if mark is not None and mark["quant_method"] == QUANT_METHOD:
        raise AutoQuantConfigurationError(
            "The model was loaded without the online rotations its weights need, so nothing could store them. Load it with "
            "eval.model_loader.load_eval_model."
        )
    if mark is not None and mark["quant_method"] == SPINQUANT_METHOD:
        return dict(mark["rotation"])
    record, needed = rotation_record(quant_config), online_hadamard_sites(model)
    if record.get("mode") != "spinquant" and hadamard_sites(record) == needed:
        return record
    asked = quant_config.rotation
    if any(needed.values()):
        logger.warning(
            "The model has other online transforms than its configuration says (down_proj: %s, across the attention heads: %s). "
            "The checkpoint records those of the model.", needed["down_proj"], needed["cross_head"],
        )
        return {
            "enabled": True, "mode": "quarot", "scheme": "global", "qk_hadamard": record.get("qk_hadamard", False),
            "online_compensation": needed["down_proj"], "cross_head_hadamard": needed["cross_head"],
        }
    logger.warning(
        "The configuration rotates (rotation.mode=%s), but this model was not rotated: the checkpoint is recorded as "
        "unrotated. AutoQuant.quantize() rotates before it quantizes.", getattr(asked.mode, "value", asked.mode),
    )
    return {"enabled": False}


def quant_settings(format: str, quant_config: QuantConfig, rotation: dict) -> dict:
    """The contents of ``quant_config.json`` for weights with this ``rotation`` (:func:`rotation_of`)."""
    return {
        "format": format,
        "bits": quant_config.bits,
        "group_size": quant_config.group_size,
        "sym": quant_config.sym,
        "algorithm": quant_config.algorithm,
        "a_bits": int(getattr(quant_config, "a_bits", 16)),
        "a_asym": bool(getattr(quant_config, "a_asym", True)),
        "a_clip_ratio": float(getattr(quant_config, "a_clip_ratio", 0.9)),
        "a_groupsize": int(getattr(quant_config, "a_groupsize", -1)),
        "k_bits": int(getattr(quant_config, "k_bits", 16)),
        "k_asym": bool(getattr(quant_config, "k_asym", False)),
        "k_clip_ratio": float(getattr(quant_config, "k_clip_ratio", 1.0)),
        "k_groupsize": int(getattr(quant_config, "k_groupsize", -1)),
        "rotation": rotation,
    }


def _warn_of_other_quantizers(model: "torch.nn.Module", settings: dict) -> None:
    from auto_quant.algorithms.quantization.act import ActQuantWrapper
    from auto_quant.algorithms.quantization.key_cache import key_quantizers

    installed = {
        "a_bits": {module.quantizer.bits for module in model.modules() if isinstance(module, ActQuantWrapper)},
        "k_bits": {quantizer.bits for quantizer in key_quantizers(model).values()},
    }
    for name, bits in installed.items():
        if bits and bits != {settings[name]}:
            logger.warning(
                "The model in memory runs with %s=%s, but the configuration of this export says %s=%s. The checkpoint will "
                "be evaluated with the latter.", name, "/".join(map(str, sorted(bits))), name, settings[name],
            )


def write_quant_settings(output_path: str | Path, format: str, quant_config: QuantConfig, local_rotation=None) -> None:
    """Record in a directory what has to be known to load weights that a run with ``quant_config`` made.

    For weights without the model: those of a disk-layerwise run. ``quant_config`` is the configuration as it was executed
    (``AutoQuant.quant_config`` behind ``quantize()``), and ``local_rotation`` the rotation around the linears, if there is one.
    """
    from auto_quant.algorithms.transforms.rotation.record import write_settings

    write_settings(output_path, quant_settings(format, quant_config, rotation_record(quant_config, local_rotation)))


def rotation_record(quant_config, local_rotation=None, applied=None) -> dict:
    """The rotation of the exported weights as it was applied: the run turned off what the model cannot have.

    An online transform that is not restored silently breaks the model. ``local_rotation``: the rotation around the
    linears, or its description. ``applied``: the rotation of the weights, if it is another one than that of
    ``quant_config``.
    """
    from auto_quant.algorithms.quantization.key_cache import key_cache_settings
    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE

    rotation, keys = applied or getattr(quant_config, "rotation", None), key_cache_settings(quant_config)
    # R3 is a part of the quantization of the K cache, not of the weights.
    r3 = {"qk_hadamard": keys["hadamard"] and keys["k_bits"] < 16}
    if local_rotation is not None:
        described = local_rotation if isinstance(local_rotation, dict) else local_rotation.describe()
        return {"enabled": True, "scheme": "local", "file": STATE_FILE, **described, **r3}
    if rotation is None or not getattr(rotation, "enabled", False):
        return {"enabled": False}
    mode = getattr(rotation, "mode", "quarot")
    mode = str(getattr(mode, "value", mode))
    return {
        "enabled": True,
        "mode": mode,
        **({"scheme": "global"} if mode == "quarot" else {}),
        **(getattr(rotation, "applied", None) or {}),  # R1 and R2, which are in the weights: for the reader
        **r3,
        "online_compensation": bool(rotation.online_compensation),  # R4
        "cross_head_hadamard": bool(rotation.mixes_heads),
        "seed": int(getattr(rotation, "seed", 0)),
    }


def _spinquant_parts(config) -> dict:
    """What has to be known of SpinQuant's rotations to load weights that have them, as in ``spinquant_config.json``."""
    from auto_quant.exceptions import AutoQuantConfigurationError

    if getattr(config, "r1", True) and getattr(config, "online_r1_rotation", False):
        raise AutoQuantConfigurationError(
            "rotation.spinquant_online_r1 keeps R1 in hooks in front of the linears, and a checkpoint cannot hold them: its "
            "weights would be wrong wherever it is loaded. Rotate offline (the default), or use the model in memory."
        )
    return {
        "r1": bool(getattr(config, "r1", True)),
        "r2": bool(getattr(config, "r2", True)),
        "r3": bool(getattr(config, "r3", False)),
        "r4": bool(getattr(config, "r4", False)),
        "online_r1_rotation": bool(getattr(config, "online_r1_rotation", False)),
        "random_r3": bool(getattr(config, "random_r3", False)),
        "random_r4": bool(getattr(config, "random_r4", False)),
        "rotation_size": getattr(config, "rotation_size", None),
    }


def _write_spinquant_sidecar(output_path: Path, rotation: dict) -> None:
    """``spinquant_config.json``, where earlier releases look for SpinQuant's rotations."""
    from auto_quant.algorithms.transforms.rotation.record import SPINQUANT_FILE

    if rotation.get("mode") == "spinquant":
        text = json.dumps(rotation["spinquant"], indent=2, sort_keys=True) + "\n"
        (output_path / SPINQUANT_FILE).write_text(text, encoding="utf-8")
