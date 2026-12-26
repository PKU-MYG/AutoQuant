"""The files of a Hugging Face checkpoint: which of them hold its weights, and how a new checkpoint replaces an old one."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

logger = logging.getLogger("auto_quant")

WEIGHTS_FILE = "model.safetensors"
WEIGHTS_INDEX = "model.safetensors.index.json"
#: Weights under the names transformers and the disk-layerwise assembly give them, and their index.
_WEIGHTS = re.compile(r"(model|pytorch_model)(-\d{5}-of-\d{5})?\.(safetensors|bin)(\.index\.json)?")
#: What an interrupted assembly of an earlier release left behind.
_UNFINISHED = re.compile(r"\.tmp_shard_\d{5}\.safetensors")
#: Where a checkpoint is written before it takes its place.
_STAGED = ".checkpoint.partial"


def weight_map(directory: str | Path) -> dict[str, str]:
    """``{tensor: file}`` of a safetensors checkpoint, ``{}`` without one.

    In the order of transformers, so that both read the same weights: a lone ``model.safetensors`` goes before an index.
    A directory has both if checkpoints of different layouts were written to it one after the other.
    """
    directory = Path(directory)
    single, index = directory / WEIGHTS_FILE, directory / WEIGHTS_INDEX
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt") as handle:
            return dict.fromkeys(handle.keys(), single.name)
    return json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}) if index.is_file() else {}


@contextlib.contextmanager
def replaced_checkpoint(directory: str | Path, settings: dict) -> Iterator[Path]:
    """An empty directory to write a checkpoint with these ``settings`` (``quant_config.json``) into.

    When it is complete it takes the place of the one in ``directory``. Until then, and if writing fails, that one is
    untouched, which includes files a model in memory is mapped from. Nothing of it stays that a loader would take for a
    part of the new one: weights and their index, rotations, quantizers. The ``config.yaml`` and ``run_summary.json`` of a
    run with other quantizers get another name.
    """
    directory = Path(directory)
    staged = directory / _STAGED
    shutil.rmtree(staged, ignore_errors=True)  # of an export that was killed
    staged.mkdir(parents=True)
    try:
        yield staged
        written = list(staged.iterdir())
        for name in sorted(_replaced_files(directory) - {path.name for path in written}):
            logger.info("Removing %s, a part of the checkpoint that was here before.", directory / name)
            (directory / name).unlink()
        for path in written:
            if path.is_dir():
                shutil.copytree(path, directory / path.name, dirs_exist_ok=True)
            else:
                os.replace(path, directory / path.name)
        _set_aside_other_runs(directory, settings)
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def _replaced_files(directory: Path) -> set[str]:
    """The files in ``directory`` that belong to the weights there, as far as a loader goes by their names."""
    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE
    from auto_quant.algorithms.transforms.rotation.record import SETTINGS_FILE, SPINQUANT_FILE

    known = {STATE_FILE, SETTINGS_FILE, SPINQUANT_FILE, "quantizers.pt", "qk_refinement.json"}
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):  # no index one could follow
        known.update(json.loads((directory / WEIGHTS_INDEX).read_text(encoding="utf-8"))["weight_map"].values())
    names = {path.name for path in directory.iterdir() if path.is_file()}
    return {name for name in names if name in known or _WEIGHTS.fullmatch(name) or _UNFINISHED.fullmatch(name)}


def _set_aside_other_runs(directory: Path, settings: dict) -> None:
    """Rename the descriptions of a run whose quantizers are not those of the weights that are here now."""
    from auto_quant.algorithms.transforms.rotation.record import QUANTIZER_SETTINGS, RUN_RECORDS, quantizer_conflict
    from auto_quant.exceptions import AutoQuantConfigurationError

    def differs(run: dict) -> bool:
        weights = any(
            None not in (run.get(name), settings.get(name)) and run[name] != settings[name]
            for name in ("bits", "group_size", "sym")
        )
        return weights or any(quantizer_conflict(names, settings, run) for names in QUANTIZER_SETTINGS.values())

    for name, read in RUN_RECORDS.items():
        path = directory / name
        try:
            other = differs(read(path) or {})
        except AutoQuantConfigurationError:  # damaged
            other = True
        if other:
            kept = path.with_name(f"{path.stem}.earlier{path.suffix}")
            os.replace(path, kept)
            logger.warning("%s described another run than the one whose weights are there now: renamed to %s.", path, kept.name)
