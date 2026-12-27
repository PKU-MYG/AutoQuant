"""What a checkpoint says about what its weights need at inference.

A checkpoint quantized with ``rotation.scheme=local`` computes the original function only behind its online
transforms (``online_rotation.safetensors``), one quantized with QuaRot's online Hadamard transforms only with those:
``rotation.online_compensation`` (R4) in front of every ``down_proj``, ``rotation.cross_head_hadamard`` across the heads
in front of every attention output projection. The same holds for the R4 of SpinQuant. Loaded without them it runs, and
is wrong. Its ``config.json`` therefore names a quantization method of its own: engines that do not know the method refuse
the checkpoint (vLLM) or warn (transformers), and the loaders of this repository find out which transforms belong to it.

``quant_config.json`` holds every setting. It is written together with the weights, so it decides. ``config.json`` repeats
what the evaluated model is another one without: the online transforms, and the quantizers of activations and of the K
cache. ``config.yaml`` and ``run_summary.json`` describe the run that made the weights and fill in what the export of an
earlier release did not record. :func:`checkpoint_settings` reads them all. Records that contradict each other or cannot
be read are an error: ignoring one of them would evaluate another model than the one that was quantized, silently.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path

from auto_quant.exceptions import AutoQuantConfigurationError

logger = logging.getLogger("auto_quant")

#: The settings of a checkpoint, next to its weights (and next to the layer files it is assembled from).
SETTINGS_FILE = "quant_config.json"
#: SpinQuant's rotations of a checkpoint. ``quant_config.json`` names them as well, but not in earlier releases.
SPINQUANT_FILE = "spinquant_config.json"

#: ``quantization_config.quant_method`` of a checkpoint that needs its online transforms.
QUANT_METHOD = "auto_quant_local_rotation"
#: The same for QuaRot's online Hadamard transforms, which follow from the record alone: there is no file.
ONLINE_HADAMARD_METHOD = "auto_quant_online_hadamard"
#: The same for the R4 of ``rotation.mode=spinquant``.
SPINQUANT_METHOD = "auto_quant_spinquant"
#: Marks of this repository: they name transforms, not a format the weights are stored in.
ROTATION_METHODS = (QUANT_METHOD, ONLINE_HADAMARD_METHOD, SPINQUANT_METHOD)
#: The mark of a checkpoint whose weights need no transform, but which was made for quantized activations or a quantized K
#: cache. An engine that knows nothing of them would load it and evaluate another model.
QUANTIZERS_METHOD = "auto_quant_input_quantizers"

#: Every mark of this repository.
MARKS = (*ROTATION_METHODS, QUANTIZERS_METHOD)

#: Where ``config.json`` repeats the settings of the quantizers below 16 bits. Engines ignore the key.
QUANTIZERS_KEY = "auto_quant_input_quantizers"
#: The settings of the activation quantizers and of the one of the K cache, the bits first.
QUANTIZER_SETTINGS = {
    prefix: tuple(f"{prefix}_{name}" for name in ("bits", "asym", "clip_ratio", "groupsize")) for prefix in ("a", "k")
}
#: What tells SpinQuant's online rotations apart: nothing else has to be known to restore them.
_SPINQUANT_PARTS = ("r3", "r4", "online_r1_rotation", "random_r3", "random_r4", "rotation_size")


def _read_json(path: Path) -> dict:
    """The object in ``path``, ``{}`` without such a file. A damaged one is an error, not a checkpoint without settings."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            return value
        problem = "it holds no JSON object"
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except (OSError, ValueError) as error:
        problem = str(error)
    raise AutoQuantConfigurationError(
        f"{path} cannot be read ({problem}), so nothing tells what the weights next to it need at inference. Restore the "
        "file, or export the checkpoint again."
    )


def _mark(section, methods=ROTATION_METHODS) -> dict | None:
    """``section``, a ``quantization_config``, if it is a mark of this repository with one of ``methods``."""
    return section if isinstance(section, dict) and section.get("quant_method") in methods else None


def _any_mark(section) -> dict | None:
    return _mark(section, MARKS)


def serving_method(directory: str | Path) -> str | None:
    """The quantization method ``config.json`` names if it is one of this repository, else ``None``."""
    return (_any_mark(_read_json(Path(directory) / "config.json").get("quantization_config")) or {}).get("quant_method")


def marked_rotation(directory: str | Path, method: str = QUANT_METHOD) -> dict | None:
    """The online transforms ``config.json`` asks for: ``{"format", "sites", "digest"}``, or ``None``.

    With one of the other ``ROTATION_METHODS``: the ``rotation`` of ``quant_config.json``, if it includes such transforms.
    """
    marker = _mark(_read_json(Path(directory) / "config.json").get("quantization_config")) or {}
    return marker.get("rotation") if marker.get("quant_method") == method else None


def mark_checkpoint(directory: str | Path, rotation: dict | None, method: str = QUANT_METHOD) -> None:
    """Write ``rotation`` (see :func:`marked_rotation`) to ``config.json``; ``None`` takes an earlier mark of any kind away."""
    path = Path(directory) / "config.json"
    config = _read_json(path)
    if rotation is None and _any_mark(config.get("quantization_config")) is None:
        return
    if rotation is None:
        del config["quantization_config"]
    elif not config:
        raise FileNotFoundError(f"{path} is missing: nothing would say that the weights need their online transforms")
    else:
        config["quantization_config"] = {"quant_method": method, "rotation": rotation}
    _write_json(path, config)


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_settings(directory: str | Path, settings: dict) -> None:
    """Write ``settings`` to ``quant_config.json``, and what must not be missed without that file to ``config.json``.

    Marks and quantizers an earlier checkpoint, or the source of this one, left in ``config.json`` are gone afterwards, also
    if nothing is known (``{}``).
    """
    directory = Path(directory)
    if settings:
        _write_json(directory / SETTINGS_FILE, settings)
    path = directory / "config.json"
    if not path.is_file():
        return
    rotation = settings.get("rotation")
    method = _online_method(rotation)
    if method == QUANT_METHOD:  # its file holds the rest
        rotation = {key: rotation[key] for key in ("format", "sites", "digest")}
    mark_checkpoint(directory, rotation if method else None, method or QUANT_METHOD)
    config = _read_json(path)
    quantizers = {
        name: settings[name] for names in QUANTIZER_SETTINGS.values() if int(settings.get(names[0], 16)) < 16
        for name in names if name in settings
    }
    if quantizers:
        config[QUANTIZERS_KEY] = quantizers
        if method is None:
            config["quantization_config"] = {"quant_method": QUANTIZERS_METHOD}
    elif config.pop(QUANTIZERS_KEY, None) is None:
        return
    _write_json(path, config)


def update_settings(directory: str | Path, **notes) -> None:
    """Add ``notes`` for the reader, which no loader needs, to the ``quant_config.json`` of a checkpoint."""
    path = Path(directory) / SETTINGS_FILE
    _write_json(path, {**_read_json(path), **notes})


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


def _online_method(rotation: dict | None) -> str | None:
    """The mark of weights with this ``rotation`` record; ``None`` if they compute the right function without transforms."""
    if not rotation or not rotation.get("enabled"):
        return None
    if rotation.get("scheme") == "local":
        return QUANT_METHOD
    if any(hadamard_sites(rotation).values()):
        return ONLINE_HADAMARD_METHOD
    parts = rotation.get("spinquant") or {}
    return SPINQUANT_METHOD if parts.get("r4") or parts.get("online_r1_rotation") else None


def needs_online_transforms(rotation: dict | None) -> bool:
    """Whether weights with this ``rotation`` record are wrong without transforms in front of the linears."""
    if not rotation or not rotation.get("enabled"):
        return False
    mode = rotation.get("mode", "quarot")
    # Not to know them (a mode of another version, SpinQuant without its file) is no reason to do without.
    unknown = mode not in ("quarot", "spinquant") or mode == "spinquant" and not rotation.get("spinquant")
    return unknown or _online_method(rotation) is not None


@contextlib.contextmanager
def mark_set_aside(model) -> Iterator[None]:
    """``model.config`` without its mark, for code that takes every ``quantization_config`` for one of transformers.

    lm-eval (0.4.13) builds transformers' configuration of the method from the model it is given, and an unknown one is
    an error there. Afterwards the mark is back: the model is still no original to quantize.
    """
    config = getattr(model, "config", None)
    if (marker := _any_mark(getattr(config, "quantization_config", None))) is None:
        yield
        return
    del config.quantization_config
    try:
        yield
    finally:
        config.quantization_config = marker


def loaded_mark(model) -> dict | None:
    """The mark of the checkpoint that ``model`` was loaded from: ``{"quant_method", "rotation"}``, or ``None`` without one."""
    config = getattr(model, "config", None)
    mark, source = _mark(getattr(config, "quantization_config", None)), getattr(config, "_name_or_path", None)
    if mark is None and source:  # the text model of a composite checkpoint only gets the configuration of its part
        mark = _mark(_read_json(Path(source) / "config.json").get("quantization_config"))
    return mark


# -- reading -------------------------------------------------------------------------------------------------------


def checkpoint_settings(directory: str | Path) -> dict:
    """What a checkpoint needs at inference besides its weights, as far as its files tell.

    ``{"a_bits", "a_asym", "a_clip_ratio", "a_groupsize"}`` and the same with ``k_``, if a record names the bits, and
    ``rotation``, if a record mentions it (see the module for which one decides). A quantizer that is recorded in part has
    the defaults of :class:`~auto_quant.config.QuantConfig` otherwise.
    """
    from auto_quant.config import QuantConfig

    directory = Path(directory)
    exported, config = _read_json(directory / SETTINGS_FILE), _read_json(directory / "config.json")
    run_file, run = _run_settings(directory)
    records = [(SETTINGS_FILE, exported), ("config.json", config.get(QUANTIZERS_KEY) or {}), (run_file, run)]
    settings: dict = {}
    for names in QUANTIZER_SETTINGS.values():
        found = _settled_quantizer(directory, names, records)
        if found:
            settings.update({name: getattr(QuantConfig, name) for name in names}, **found)
    recorded = _exported_rotation(directory, exported.get("rotation"), _mark(config.get("quantization_config")))
    if recorded is not None and recorded.get("qk_hadamard") and settings.get("k_bits", 16) >= 16:
        raise AutoQuantConfigurationError(
            f"{directory} was exported with a quantized K cache (its rotation includes qk_hadamard, the R3 of QuaRot), but "
            f"{'the k_bits it names are 16' if 'k_bits' in settings else 'nothing names its k_bits'}: {SETTINGS_FILE} is "
            "missing or was changed. Restore it, or export the checkpoint again."
        )
    rotation = _with_spinquant(directory, recorded, run_file, run.get("rotation"))
    if rotation is not None:
        settings["rotation"] = rotation
    return settings


def _yaml_settings(path: Path) -> dict | None:
    """The ``quant`` section of a ``config.yaml``; ``None`` for a file of another program."""
    import yaml

    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as error:
        if not re.search(r"^quant:", text, re.MULTILINE):
            return None
        raise AutoQuantConfigurationError(f"{path} cannot be read ({error}). Restore the file, or remove it.") from error
    section = raw.get("quant") if isinstance(raw, dict) else None
    return section if isinstance(section, dict) else None


def _summary_settings(path: Path) -> dict | None:
    """The configuration in a ``run_summary.json``. Those of earlier releases only name the weights and whether they are rotated."""
    summary = _read_json(path)
    if not summary:
        return None
    named = {key: summary[key] for key in ("bits", "group_size") if key in summary}
    if summary.get("rotate") is not None:
        named["rotation"] = {"enabled": bool(summary["rotate"])}
    section = summary.get("quant_config")
    return {**named, **(section if isinstance(section, dict) else {})}


#: The files that describe the run that made a checkpoint, with their readers. The first that is there counts.
RUN_RECORDS = {"config.yaml": _yaml_settings, "run_summary.json": _summary_settings}


def _run_settings(directory: Path) -> tuple[str, dict]:
    """The name of the file that describes the run, and the ``quant`` section of its configuration."""
    found = ((name, read(directory / name)) for name, read in RUN_RECORDS.items())
    return next(((name, section) for name, section in found if section is not None), ("config.yaml", {}))


def quantizer_conflict(names, ours: dict, theirs: dict) -> str | None:
    """The first of ``names`` (the bits first) two records disagree about, or ``None``.

    Nothing is said about a setting one of them does not mention, and at 16 bits and above the others have no effect.
    """
    bits, *others = names
    if ours.get(bits) is None or theirs.get(bits) is None:
        return None
    if min(int(ours[bits]), 16) != min(int(theirs[bits]), 16):
        return bits
    if int(ours[bits]) >= 16:
        return None
    return next((n for n in others if None not in (ours.get(n), theirs.get(n)) and ours[n] != theirs[n]), None)


def _settled_quantizer(directory: Path, names, records) -> dict:
    """The settings ``names`` of one quantizer from ``[(file, settings)]``, the one that decides first."""
    records = [(file, record) for file, record in records if record.get(names[0]) is not None]
    for (file, ours), (other, theirs) in itertools.combinations(records, 2):
        if (name := quantizer_conflict(names, ours, theirs)) is not None:
            advice = (
                "They are not of one export: restore the two files of the run that wrote the weights, or export again."
                if other == "config.json" else f"Correct or remove {other} if it describes another run than the weights."
            )
            raise AutoQuantConfigurationError(
                f"{directory}: {file} says {name}={ours[name]}, {other} says {name}={theirs[name]}. {advice}"
            )
    return {name: record[name] for _, record in reversed(records) for name in names if record.get(name) is not None}


def _describe_needs(rotation: dict) -> str:
    if not rotation.get("enabled"):
        return "no rotation"
    if rotation.get("scheme") == "local":
        return f"the transforms with the digest {rotation.get('digest')}"
    if rotation.get("mode", "quarot") != "quarot":
        return f"rotation.mode={rotation['mode']}"
    parts = [name for name in ("online_compensation", "cross_head_hadamard", "qk_hadamard") if rotation.get(name)]
    return "rotation." + ", rotation.".join(parts) if parts else "a rotation without online transforms"


def _exported_rotation(directory: Path, exported, mark: dict | None) -> dict | None:
    """The rotation in ``quant_config.json``, which must need the online transforms that ``config.json`` is marked with.

    Without a mark that file decides alone: exports before 25 December 2026 did not mark QuaRot's transforms.
    """
    exported = exported if isinstance(exported, dict) and "enabled" in exported else None
    if mark is None:
        return exported
    marked = {"enabled": True, **(mark.get("rotation") or {})}
    if mark["quant_method"] == QUANT_METHOD:
        marked["scheme"] = "local"
    if exported is None:
        return marked
    if marked.get("scheme") == "local" and exported.get("enabled") and exported.get("scheme") == "local":
        same = exported.get("digest") in (None, marked.get("digest"))
    else:
        same = _describe_needs(exported) == _describe_needs(marked)
    if not same:
        raise AutoQuantConfigurationError(
            f"{directory}: {SETTINGS_FILE} and config.json are not of one export. The first says that the weights have "
            f"{_describe_needs(exported)}, the second {_describe_needs(marked)}. Restore the two files of the run that wrote "
            "the weights, or export the checkpoint again."
        )
    return exported


def _is_spinquant(rotation: dict | None) -> bool:
    return bool(rotation and rotation.get("enabled") and rotation.get("mode") == "spinquant")


def _spinquant_parts(rotation: dict | None) -> dict | None:
    """The parts of SpinQuant that a ``rotation`` names: a record, or the fields of a RotationConfig."""
    if not _is_spinquant(rotation):
        return None
    if rotation.get("spinquant") or "spinquant_r4" not in rotation:
        return rotation.get("spinquant")
    return {
        "r1": bool(rotation.get("spinquant_r1", True)),
        "r2": bool(rotation.get("spinquant_r2", True)),
        "r3": bool(rotation.get("spinquant_r3")),
        "r4": bool(rotation["spinquant_r4"] or rotation.get("online_compensation")),
        "online_r1_rotation": bool(rotation.get("spinquant_online_r1")),
        "rotation_size": rotation.get("spinquant_rotation_size"),
    }


def _with_spinquant(directory: Path, recorded: dict | None, run_file: str, run) -> dict | None:
    """The rotation of the checkpoint, given what its export ``recorded`` and what the ``run`` was configured with.

    For SpinQuant ``spinquant`` names the parts, as ``spinquant_config.json`` does. That file alone also tells that it was
    applied, unless the export says otherwise: earlier releases left it behind when a directory was used again.
    """
    run = run if isinstance(run, dict) and "enabled" in run else None
    sidecar = _read_json(directory / SPINQUANT_FILE)
    if recorded is None and sidecar:
        if run is not None and "mode" in run and not _is_spinquant(run):
            raise AutoQuantConfigurationError(
                f"{directory}: {SPINQUANT_FILE} says that the weights are rotated by SpinQuant, {run_file} says that they have "
                f"{_describe_needs(run)}. Remove the one of the two that describes another run."
            )
        return {"enabled": True, "mode": "spinquant", "spinquant": sidecar}
    rotation = recorded if recorded is not None else run
    if rotation is None or not _is_spinquant(rotation):
        if sidecar:
            logger.warning("%s: ignoring %s of an earlier checkpoint in this directory.", directory, SPINQUANT_FILE)
        return rotation
    parts = _spinquant_parts(rotation) or _spinquant_parts(run) or {}
    if any(sidecar.get(key, value) != value for key, value in parts.items() if key in _SPINQUANT_PARTS):
        raise AutoQuantConfigurationError(
            f"{directory}: {SPINQUANT_FILE} names other rotations of SpinQuant than "
            f"{SETTINGS_FILE if _spinquant_parts(recorded) else run_file}. Restore the files of the run that wrote the "
            "weights, or export the checkpoint again."
        )
    return {**rotation, "spinquant": {**parts, **sidecar} or None}


def checkpoint_rotation(directory: str | Path) -> dict | None:
    """How the weights in ``directory`` are rotated, by all that is recorded; ``None`` if nothing says that they are."""
    rotation = checkpoint_settings(directory).get("rotation")
    return rotation if rotation and rotation.get("enabled") else None


def online_hadamard_record(directory: str | Path) -> dict | None:
    """The recorded rotation, if the weights in ``directory`` need QuaRot's online Hadamard transforms (:func:`hadamard_sites`)."""
    recorded = checkpoint_rotation(directory)
    return recorded if any(hadamard_sites(recorded).values()) else None


def refuse_rotated_source(model) -> None:
    """A checkpoint that needs its online transforms is no original model to quantize."""
    source = getattr(getattr(model, "config", None), "_name_or_path", None)
    if loaded_mark(model) is not None or (source and needs_online_transforms(checkpoint_rotation(source))):
        raise AutoQuantConfigurationError(
            "The model to quantize is itself the result of a run with online rotations: its weights are quantized and "
            "stored in rotated coordinates. Start from the original checkpoint."
        )
