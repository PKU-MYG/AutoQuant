"""What a checkpoint says about the rotation of its weights.

A checkpoint quantized with ``rotation.scheme=local`` computes the original function only behind its online
transforms (``online_rotation.safetensors``), one quantized with QuaRot's online Hadamard transforms only with those:
``rotation.online_compensation`` (R4) in front of every ``down_proj``, ``rotation.cross_head_hadamard`` across the heads
in front of every attention output projection. Loaded without them it runs, and is wrong. Its
``config.json`` therefore names a quantization method of its own: engines that do not know the method refuse the
checkpoint (vLLM) or warn (transformers), and the loaders of this repository find out which transforms belong to it.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from pathlib import Path

#: ``quantization_config.quant_method`` of a checkpoint that needs its online transforms.
QUANT_METHOD = "auto_quant_local_rotation"
#: The same for QuaRot's online Hadamard transforms, which follow from the record alone: there is no file.
ONLINE_HADAMARD_METHOD = "auto_quant_online_hadamard"
#: Marks of this repository: they name transforms, not a format the weights are stored in.
ROTATION_METHODS = (QUANT_METHOD, ONLINE_HADAMARD_METHOD)


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def marked_rotation(directory: str | Path, method: str = QUANT_METHOD) -> dict | None:
    """The online transforms ``config.json`` asks for: ``{"format", "sites", "digest"}``, or ``None``.

    With ``ONLINE_HADAMARD_METHOD``: the ``rotation`` of ``quant_config.json``, if it includes a Hadamard transform.
    """
    marker = _read_json(Path(directory) / "config.json").get("quantization_config") or {}
    return marker.get("rotation") if marker.get("quant_method") == method else None


def mark_checkpoint(directory: str | Path, rotation: dict | None, method: str = QUANT_METHOD) -> None:
    """Write ``rotation`` (see :func:`marked_rotation`) to ``config.json``; ``None`` takes an earlier mark of either kind away."""
    path = Path(directory) / "config.json"
    config = _read_json(path)
    marked = (config.get("quantization_config") or {}).get("quant_method") in ROTATION_METHODS
    if rotation is None and not marked:
        return
    if rotation is None:
        del config["quantization_config"]
    elif not config:
        raise FileNotFoundError(f"{path} is missing: nothing would say that the weights need their online transforms")
    else:
        config["quantization_config"] = {"quant_method": method, "rotation": rotation}
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def hadamard_sites(rotation: dict | None) -> dict[str, bool]:
    """Which of QuaRot's online transforms weights with this ``rotation`` record need: ``{"down_proj", "cross_head"}``.

    A record that does not mention the transform across the heads is older than it.
    """
    rotation = rotation or {}
    quarot = rotation.get("enabled", True) and rotation.get("mode", "quarot") == "quarot"
    return {
        "down_proj": bool(quarot and rotation.get("online_compensation")),
        "cross_head": bool(quarot and rotation.get("cross_head_hadamard")),
    }


def _mark(config) -> dict | None:
    """The mark of this repository in a loaded model's configuration (either kind)."""
    marker = getattr(config, "quantization_config", None)
    return marker if isinstance(marker, dict) and marker.get("quant_method") in ROTATION_METHODS else None


@contextlib.contextmanager
def mark_set_aside(model) -> Iterator[None]:
    """``model.config`` without its mark, for code that takes every ``quantization_config`` for one of transformers.

    lm-eval (0.4.13) builds transformers' configuration of the method from the model it is given, and an unknown one is
    an error there. Afterwards the mark is back: the model is still no original to quantize.
    """
    config = getattr(model, "config", None)
    if (marker := _mark(config)) is None:
        yield
        return
    del config.quantization_config
    try:
        yield
    finally:
        config.quantization_config = marker


def online_transforms(config) -> dict[str, bool] | None:
    """:func:`hadamard_sites` of the mark in a loaded model's configuration, or ``None`` without one."""
    marker = getattr(config, "quantization_config", None)
    if not isinstance(marker, dict) or marker.get("quant_method") != ONLINE_HADAMARD_METHOD:
        return None
    return hadamard_sites(marker.get("rotation"))


def online_hadamard_record(directory: str | Path) -> dict | None:
    """The recorded rotation, if the weights in ``directory`` need QuaRot's online Hadamard transforms (:func:`hadamard_sites`).

    Checkpoints written before 25 December 2026 have no mark in ``config.json``; ``quant_config.json`` tells.
    """
    recorded = marked_rotation(directory, ONLINE_HADAMARD_METHOD) or checkpoint_rotation(directory)
    return recorded if any(hadamard_sites(recorded).values()) else None


def refuse_rotated_source(model) -> None:
    """A checkpoint that needs its online transforms is no original model to quantize."""
    from auto_quant.exceptions import AutoQuantConfigurationError

    config = getattr(model, "config", None)
    source = getattr(config, "_name_or_path", None)
    if _mark(config) is not None or (source and online_hadamard_record(source) is not None):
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
