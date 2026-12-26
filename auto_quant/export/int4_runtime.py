"""Apply packed int4 weights to a loaded HF model for inference."""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn

from auto_quant.export.int4_pack import (
    Int4LinearEntry,
    dequant_linear_entry,
    entry_from_dict,
    entry_to_dict,
    pack_linear_weight,
)
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.utils.checkpoint_files import weight_map

logger = logging.getLogger("auto_quant")

_EXPERT_KEY_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$"
)


def _ckpt_block_prefix(model: nn.Module) -> str:
    return ModelAnalyzer(model).block_path


def _quantizer_rel_name(quant_key: str, layer_idx: int) -> str:
    for prefix in (
        f"model.layers.{layer_idx}.",
        f"model.language_model.layers.{layer_idx}.",
    ):
        if quant_key.startswith(prefix):
            return quant_key[len(prefix) :]
    raise KeyError(f"Unexpected quantizer key '{quant_key}' for layer {layer_idx}")


def _get_layer_module(model: nn.Module, layer_idx: int) -> nn.Module:
    analyzer = ModelAnalyzer(model)
    return analyzer.get_layers()[layer_idx]


def _set_expert_slice(
    gate_up: torch.Tensor,
    down: torch.Tensor,
    expert_idx: int,
    proj: str,
    weight: torch.Tensor,
) -> None:
    inter = gate_up.shape[1] // 2
    if proj == "gate_proj":
        gate_up[expert_idx, :inter].copy_(weight)
    elif proj == "up_proj":
        gate_up[expert_idx, inter:].copy_(weight)
    elif proj == "down_proj":
        down[expert_idx].copy_(weight)
    else:
        raise ValueError(proj)


@torch.no_grad()
def apply_int4_entries_to_layer(
    model: nn.Module,
    layer_idx: int,
    entries: dict[str, Int4LinearEntry | dict],
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Write packed int4 entries for one decoder block back as dense weights."""
    layer = _get_layer_module(model, layer_idx)
    updated = 0

    fused_gate_up = None
    fused_down = None
    experts_mod = getattr(getattr(layer, "mlp", None), "experts", None)
    if experts_mod is not None and hasattr(experts_mod, "gate_up_proj"):
        fused_gate_up = experts_mod.gate_up_proj
        fused_down = experts_mod.down_proj

    pending_fused: dict[tuple[int, str], torch.Tensor] = {}

    for key, raw in entries.items():
        entry = raw if isinstance(raw, Int4LinearEntry) else entry_from_dict(raw)
        weight = dequant_linear_entry(entry, dtype=dtype)

        m = _EXPERT_KEY_RE.match(key)
        if m is not None:
            li, expert_idx, proj = int(m.group(1)), int(m.group(2)), m.group(3)
            if li != layer_idx:
                continue
            if fused_gate_up is None or fused_down is None:
                rel = _quantizer_rel_name(key, layer_idx)
                _set_param_on_module(layer, rel + ".weight", weight)
            else:
                pending_fused[(expert_idx, proj)] = weight
            updated += 1
            continue

        rel = _quantizer_rel_name(key, layer_idx)
        _set_param_on_module(layer, rel + ".weight", weight)
        updated += 1

    if pending_fused and fused_gate_up is not None and fused_down is not None:
        for (expert_idx, proj), weight in pending_fused.items():
            _set_expert_slice(fused_gate_up.data, fused_down.data, expert_idx, proj, weight.to(fused_gate_up.dtype))

    return updated


def _set_param_on_module(layer: nn.Module, rel_name: str, weight: torch.Tensor) -> None:
    parts = rel_name.split(".")
    target = layer
    for part in parts[:-1]:
        target = getattr(target, part)
    param = getattr(target, parts[-1])
    if isinstance(param, nn.Parameter):
        param.data.copy_(weight.to(device=param.device, dtype=param.dtype))
    else:
        raise TypeError(f"Expected Parameter at '{rel_name}', got {type(param)}")


@torch.no_grad()
def _pack_layer_blob(
    blob: dict,
    source: str | Path,
    block_prefix: str,
) -> dict[str, Int4LinearEntry]:
    state = blob["state_dict"]
    layer_idx = blob["layer_index"]
    prefix = f"{block_prefix}.{layer_idx}."
    entries: dict[str, Int4LinearEntry] = {}
    for key, quantizer in blob["quantizers"].items():
        relative_name = (
            key[len(prefix) :]
            if key.startswith(prefix)
            else key.split(f".{layer_idx}.", 1)[-1]
        )
        weight_key = relative_name + ".weight"
        if weight_key not in state:
            raise KeyError(f"Missing weight '{weight_key}' in {source}")
        entries[key] = pack_linear_weight(state[weight_key], quantizer)
    return entries


@torch.no_grad()
def pack_layer_from_checkpoint(
    layer_path: str | Path,
    block_prefix: str = "model.layers",
) -> dict[str, Int4LinearEntry]:
    """Pack every quantizer in one ``layers/layer_XXXX.pt`` checkpoint."""
    blob = torch.load(layer_path, map_location="cpu", weights_only=False)
    return _pack_layer_blob(blob, layer_path, block_prefix)


@torch.no_grad()
def pack_model_from_layer_dir(
    fake_quant_dir: str | Path,
    output_dir: str | Path,
    layers_subdir: str = "layers",
) -> Path:
    """Pack int4 weights from incremental layer checkpoints (no full model load).

    The online transforms of a locally rotated run are copied along and named in the manifest: a model that
    receives these weights needs them, too (``LocalRotation.load(...).wrap_model()``). So are QuaRot's online Hadamard
    transforms, which have no file: ``wrap_online_hadamard_for_inference(model, down_proj=..., cross_head=...)`` with
    ``online_compensation`` and ``cross_head_hadamard`` of ``rotation`` in the manifest. The manifest also tells which
    layer files were packed (:func:`stale_int4_problem`).
    """
    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE, stored_description
    from auto_quant.algorithms.transforms.rotation.record import SETTINGS_FILE, online_hadamard_record

    fake_quant_dir = Path(fake_quant_dir)
    output_dir = Path(output_dir)
    layers_dir = fake_quant_dir / layers_subdir
    layer_files = sorted(layers_dir.glob("layer_*.pt"))
    if not layer_files:
        raise FileNotFoundError(f"No layer checkpoints under {layers_dir}")
    if (problem := _other_run_problem(layer_files, fake_quant_dir)) is not None:
        raise RuntimeError(f"Cannot pack {fake_quant_dir}: {problem}. Pack the directory of the run that wrote them.")
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "format": "autoquant-int4-v1",
        "source": str(fake_quant_dir),
        "bits": 4,
        "sym": True,
        "layers": [],
        "packed_from": {path.name: _stamp(path) for path in layer_files},
    }
    total = 0
    entry_symmetries: set[bool] = set()
    for layer_file in layer_files:
        blob = torch.load(layer_file, map_location="cpu", weights_only=False)
        block_prefix = blob.get("block_prefix", "model.layers")
        entries = _pack_layer_blob(blob, layer_file, block_prefix)
        entry_symmetries.update(entry.sym for entry in entries.values())
        out_file = output_dir / layer_file.name.replace("layer_", "int4_")
        torch.save(
            {
                "layer_index": blob["layer_index"],
                "block_prefix": block_prefix,
                "entries": {
                    key: entry_to_dict(entry)
                    for key, entry in entries.items()
                },
            },
            out_file,
        )
        total += len(entries)
        manifest["layers"].append(out_file.name)
        logger.info("packed %s (%d entries)", out_file.name, len(entries))

    if entry_symmetries:
        manifest["sym"] = (
            next(iter(entry_symmetries))
            if len(entry_symmetries) == 1
            else None
        )
    # What the layer files were made with, or, for a run of an earlier release, what their checkpoint says.
    recorded = next((path for path in (layers_dir, fake_quant_dir) if (path / SETTINGS_FILE).is_file()), None)
    if (layers_dir / STATE_FILE).is_file():
        shutil.copy2(layers_dir / STATE_FILE, output_dir / STATE_FILE)
        manifest["rotation"] = {"file": STATE_FILE, **stored_description(output_dir / STATE_FILE)}
    else:
        (output_dir / STATE_FILE).unlink(missing_ok=True)
        if recorded is not None:
            manifest["rotation"] = online_hadamard_record(recorded)
        elif (layers_dir / "non_block.pt").is_file():
            logger.warning(
                "%s holds rotated weights without a record of the online transforms they need (earlier releases wrote it "
                "with the assembled checkpoint only), so the manifest cannot name them.", layers_dir,
            )
    (output_dir / "int4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("packed %d int4 entries -> %s", total, output_dir)
    return output_dir


@torch.no_grad()
def _other_run_problem(layer_files: list[Path], fake_quant_dir: Path) -> str | None:
    """Why the checkpoint next to the layer files was not assembled from them, or ``None`` (also before it is assembled).

    An export from memory into the directory of an earlier disk-layerwise run replaces its checkpoint and leaves its layer
    files. One matrix of every layer is compared.
    """
    from safetensors import safe_open

    if not (stored := weight_map(fake_quant_dir)):
        return None
    for path in layer_files:
        blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        prefix = f"{blob.get('block_prefix', 'model.layers')}.{blob['layer_index']}."
        weights = [(prefix + name, tensor) for name, tensor in blob["state_dict"].items() if tensor.dim() == 2]
        name, weight = next(((name, tensor) for name, tensor in weights if name in stored), (None, None))
        if name is None:
            continue
        with safe_open(str(fake_quant_dir / stored[name]), framework="pt") as handle:
            other = handle.get_tensor(name)
        if other.shape != weight.shape or not torch.equal(other, weight.to(other.dtype)):
            return f"the weights of its checkpoint are not those in {path.parent}, which another run left there"
    return None


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def stale_int4_problem(int4_dir: str | Path, fake_quant_dir: str | Path, layers_subdir: str = "layers") -> str | None:
    """Why the packed weights in ``int4_dir`` are not those of the checkpoint ``fake_quant_dir``, or ``None``.

    A later run in the same directory replaces the layer files and the checkpoint, not what was packed before. If the
    layer files are gone, only the online transforms are compared.
    """
    from auto_quant.algorithms.transforms.rotation.record import (
        hadamard_sites,
        marked_rotation,
        online_hadamard_record,
    )

    int4_dir, fake_quant_dir = Path(int4_dir), Path(fake_quant_dir)
    try:
        manifest = json.loads((int4_dir / "int4_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return f"its manifest cannot be read ({error})"
    layer_files = sorted((fake_quant_dir / layers_subdir).glob("layer_*.pt"))
    if layer_files and manifest.get("packed_from") != {path.name: _stamp(path) for path in layer_files}:
        return f"it was not packed from the present files in {fake_quant_dir / layers_subdir}"
    if (problem := _other_run_problem(layer_files, fake_quant_dir)) is not None:
        return problem
    packed, online = manifest.get("rotation") or {}, online_hadamard_record(fake_quant_dir)
    if packed.get("digest") != (marked_rotation(fake_quant_dir) or {}).get("digest"):
        return "its weights are rotated differently"
    # No entry: packed before the checkpoint was assembled, or before 25 December 2026.
    if "rotation" in manifest and "digest" not in packed and hadamard_sites(packed) != hadamard_sites(online):
        return "the two need different online Hadamard transforms (rotation.online_compensation, rotation.cross_head_hadamard)"
    return None


@torch.no_grad()
def apply_int4_dir_to_model(
    model: nn.Module,
    int4_dir: str | Path,
    layer_indices: Iterable[int] | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Load per-layer int4 shards and write dequantized weights into ``model``.

    Weights that were packed with online transforms (``rotation`` in the manifest) need them afterwards.
    """
    int4_dir = Path(int4_dir)
    files = sorted(int4_dir.glob("int4_*.pt"))
    if not files:
        raise FileNotFoundError(f"No int4_*.pt shards under {int4_dir}")
    want = set(layer_indices) if layer_indices is not None else None
    total = 0
    for path in files:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        layer_idx = int(blob["layer_index"])
        if want is not None and layer_idx not in want:
            continue
        entries = {k: entry_from_dict(v) for k, v in blob["entries"].items()}
        n = apply_int4_entries_to_layer(model, layer_idx, entries, dtype=dtype)
        total += n
        logger.info("applied int4 layer %d (%d entries)", layer_idx, n)
    return total


@torch.no_grad()
def apply_int4_from_quantizers(
    model: nn.Module,
    quantizers: dict,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Pack fake-quant weights currently in ``model`` to int4 and write back dequantized values."""
    from auto_quant.export.exporter import plain_linears

    block_prefix = _ckpt_block_prefix(model)
    by_layer: dict[int, dict[str, Int4LinearEntry]] = {}
    name_to_module: dict[str, nn.Linear] = {}

    with plain_linears(model):  # quantizers go by the names of the linears, not of what wraps them
        for layer_idx, layer in enumerate(ModelAnalyzer(model).get_layers()):
            for name, mod in layer.named_modules():
                if isinstance(mod, nn.Linear):
                    full = f"{block_prefix}.{layer_idx}.{name}" if name else f"{block_prefix}.{layer_idx}"
                    name_to_module[full] = mod

    for key, quantizer in quantizers.items():
        m = re.match(rf"^{re.escape(block_prefix)}\.(\d+)\.(.+)$", key)
        if m is None:
            continue
        layer_idx = int(m.group(1))
        rel = m.group(2)
        mod = name_to_module.get(key)
        if mod is None:
            continue
        entry = pack_linear_weight(mod.weight.data, quantizer)
        by_layer.setdefault(layer_idx, {})[key] = entry

    total = 0
    for layer_idx, entries in sorted(by_layer.items()):
        total += apply_int4_entries_to_layer(model, layer_idx, entries, dtype=dtype)
    return total
