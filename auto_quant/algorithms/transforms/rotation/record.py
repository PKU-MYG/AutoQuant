"""What a checkpoint says about the rotation of its weights.

A checkpoint quantized with ``rotation.scheme=local`` computes the original function only behind its online
transforms (``online_rotation.safetensors``), one quantized with ``rotation.online_compensation`` (QuaRot's R4)
only with the Hadamard in front of every ``down_proj``. Loaded without them it runs, and is wrong. Its
``config.json`` therefore names a quantization method of its own: engines that do not know the method refuse the
checkpoint (vLLM) or warn (transformers), and the loaders of this repository find out which transforms belong to it.
"""

from __future__ import annotations

import json
from pathlib import Path

#: ``quantization_config.quant_method`` of a checkpoint that needs its online transforms.
QUANT_METHOD = "auto_quant_local_rotation"
#: The same for the online Hadamard in front of ``down_proj``, which follows from the record alone: there is no file.
ONLINE_HADAMARD_METHOD = "auto_quant_online_hadamard"
_METHODS = (QUANT_METHOD, ONLINE_HADAMARD_METHOD)


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def marked_rotation(directory: str | Path, method: str = QUANT_METHOD) -> dict | None:
    """The online transforms ``config.json`` asks for: ``{"format", "sites", "digest"}``, or ``None``.

    With ``ONLINE_HADAMARD_METHOD``: the ``rotation`` of ``quant_config.json``, if it includes the Hadamard of ``down_proj``.
    """
    marker = _read_json(Path(directory) / "config.json").get("quantization_config") or {}
    return marker.get("rotation") if marker.get("quant_method") == method else None


def mark_checkpoint(directory: str | Path, rotation: dict | None, method: str = QUANT_METHOD) -> None:
    """Write ``rotation`` (see :func:`marked_rotation`) to ``config.json``; ``None`` takes an earlier mark of either kind away."""
    path = Path(directory) / "config.json"
    config = _read_json(path)
    marked = (config.get("quantization_config") or {}).get("quant_method") in _METHODS
    if rotation is None and not marked:
        return
    if rotation is None:
        del config["quantization_config"]
    elif not config:
        raise FileNotFoundError(f"{path} is missing: nothing would say that the weights need their online transforms")
    else:
        config["quantization_config"] = {"quant_method": method, "rotation": rotation}
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def online_hadamard_record(directory: str | Path) -> dict | None:
    """The recorded rotation, if the weights in ``directory`` need the online Hadamard in front of ``down_proj``.

    Checkpoints written before 25 December 2026 have no mark in ``config.json``; ``quant_config.json`` tells.
    """
    recorded = marked_rotation(directory, ONLINE_HADAMARD_METHOD) or checkpoint_rotation(directory) or {}
    return recorded if recorded.get("online_compensation") and recorded.get("mode", "quarot") == "quarot" else None


def refuse_rotated_source(model) -> None:
    """A checkpoint that needs its online transforms is no original model to quantize."""
    from auto_quant.exceptions import AutoQuantConfigurationError

    config = getattr(model, "config", None)
    marker, source = getattr(config, "quantization_config", None), getattr(config, "_name_or_path", None)
    marked = isinstance(marker, dict) and marker.get("quant_method") in _METHODS
    if marked or (source and online_hadamard_record(source) is not None):
        raise AutoQuantConfigurationError(
            "The model to quantize is itself the result of a run with online rotations: its weights are quantized and "
            "stored in rotated coordinates. Start from the original checkpoint."
        )


def checkpoint_rotation(directory: str | Path) -> dict | None:
    """How the weights in ``directory`` are rotated, as far as the checkpoint tells; ``None`` if it says nothing or no."""
    directory = Path(directory)
    if (marked := marked_rotation(directory)) is not None:
        return {"enabled": True, "scheme": "local", **marked}
    recorded = _read_json(directory / "quant_config.json").get("rotation")
    if recorded is None and (directory / "config.yaml").is_file():
        import yaml

        raw = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8")) or {}
        recorded = (raw.get("quant") or {}).get("rotation")
    return recorded if isinstance(recorded, dict) and recorded.get("enabled") else None
