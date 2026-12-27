"""Disk-layerwise model streaming for block-wise PTQ.

The model starts as a ``meta`` skeleton. Each decoder block is hydrated from the
source safetensors checkpoint just before quantization, saved as an incremental
``layers/layer_XXXX.pt`` checkpoint, then released back to ``meta``. The final
HF checkpoint is assembled by streaming those per-layer checkpoints together
with untouched non-block tensors from the source checkpoint.

Resume points are committed generations recorded in
``checkpoint_manifest.json`` next to ``layers/`` and ``activations/`` (see
:mod:`auto_quant.modeling.resume_checkpoints`); activation banks are streamed
to ``activations/layer_XXXX_acts_rank{r}.bin`` through a bounded staging
buffer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from auto_quant.modeling.resume_checkpoints import (
    LEGACY_ATTEMPT,
    MANIFEST_NAME,
    STATUS_FATAL,
    STATUS_OK,
    ActivationCheckpoint,
    Generation,
    Manifest,
    ManifestError,
    Problem,
    identity_changes,
    read_layer_attempt,
    read_layer_header,
    read_manifest,
    unverified_identity_fields,
    worst_status,
    write_manifest,
)
from auto_quant.utils import distributed as dp
from auto_quant.utils.atomic_io import atomic_torch_save, checkpoint_fsync_enabled
from auto_quant.utils.checkpoint_files import WEIGHTS_FILE, WEIGHTS_INDEX, replaced_checkpoint, weight_map
from auto_quant.utils.tensor_stream import write_tensor_file

logger = logging.getLogger("auto_quant")

# The in-memory MoE replacement uses per-expert linears, while the HF checkpoint
# stores ``<experts>.gate_up_proj`` / ``<experts>.down_proj`` fused tensors.
_EXPERT_LINEAR_RE = re.compile(r"^(.*\bexperts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

_AUX_SKIP_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


class ShardedSafetensorsLoader:
    """Random access to tensors of a (sharded) safetensors HF checkpoint.

    ``resolve`` maps in-memory parameter names to checkpoint keys, covering the
    multimodal wrapper convention where ``AutoModelForCausalLM`` builds the
    text-only model (``model.layers...``) from a composite checkpoint that
    stores ``model.language_model.layers...`` (e.g. Qwen3.5-MoE).
    """

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.weight_map = weight_map(self.model_dir)
        if not self.weight_map:
            raise FileNotFoundError(
                f"No model.safetensors(.index.json) under {self.model_dir}; "
                "disk-layerwise loading requires a safetensors checkpoint."
            )
        self._handles: dict[tuple[str, str], object] = {}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def resolve(self, name: str) -> Optional[str]:
        """Checkpoint key for the in-memory parameter ``name`` (or ``None``)."""
        if name in self.weight_map:
            return name
        if name.startswith("model."):
            alt = "model.language_model." + name[len("model."):]
            if alt in self.weight_map:
                return alt
        return None

    def _handle(self, shard: str, device: str):
        from safetensors import safe_open

        key = (shard, device)
        if key not in self._handles:
            self._handles[key] = safe_open(str(self.model_dir / shard), framework="pt", device=device)
        return self._handles[key]

    def load(self, key: str, device: torch.device | str = "cpu") -> torch.Tensor:
        shard = self.weight_map[key]
        return self._handle(shard, str(device)).get_tensor(key)

    def close(self) -> None:
        self._handles.clear()

    def content_identity(self) -> dict:
        """Identity of the checkpoint contents, for resume compatibility.

        Each weight shard contributes its size, its whole safetensors header
        (tensor names, dtypes, shapes, offsets) and a strided sample of its
        data (:data:`_SOURCE_SAMPLE_BLOCKS` blocks of
        :data:`_SOURCE_SAMPLE_BYTES`; shards with less data are read whole);
        ``config.json`` and the shard index are hashed whole. At most about
        1 MiB is read per shard. Paths and modification times are left out,
        so ranks reading node-local copies of one checkpoint agree, and a
        checkpoint copied or rewritten with the same bytes keeps its identity.
        """
        shards = []
        for name in sorted(set(self.weight_map.values())):
            path = self.model_dir / name
            shards.append([name, path.stat().st_size, _sampled_file_digest(path)])
        meta = {}
        for name in _SOURCE_META_FILES:
            path = self.model_dir / name
            if path.is_file():
                meta[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"shards": shards, "files": meta}


# Strided data sample per shard read by :meth:`ShardedSafetensorsLoader.content_identity`.
_SOURCE_SAMPLE_BLOCKS = 16
_SOURCE_SAMPLE_BYTES = 64 * 2**10
_SOURCE_META_FILES = ("config.json", WEIGHTS_INDEX)


def _sampled_file_digest(path: Path) -> str:
    """SHA-256 of a safetensors file's header plus a strided sample of its data."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with open(path, "rb") as f:
        prefix = f.read(8)
        h.update(prefix)
        header = int.from_bytes(prefix, "little") if len(prefix) == 8 else 0
        header = max(0, min(header, size - len(prefix)))
        h.update(f.read(header))
        start = len(prefix) + header
        data = size - start
        if data <= _SOURCE_SAMPLE_BLOCKS * _SOURCE_SAMPLE_BYTES:
            h.update(f.read(data))
        else:
            step = (data - _SOURCE_SAMPLE_BYTES) / (_SOURCE_SAMPLE_BLOCKS - 1)
            for k in range(_SOURCE_SAMPLE_BLOCKS):
                f.seek(start + int(k * step))
                h.update(f.read(_SOURCE_SAMPLE_BYTES))
    return h.hexdigest()


def build_meta_model(model_path: str | Path, dtype: torch.dtype = torch.bfloat16):
    """Build the causal-LM skeleton on the ``meta`` device (no weights loaded).

    Qwen3.5 builds the text-only class (no vision tower) with its MTP head.
    """
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    from auto_quant.modeling.qwen35_mtp import install_qwen35_mtp_support

    install_qwen35_mtp_support()
    config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    model.eval()
    # Preserve the source path for calibration-cache naming etc.
    model.config._name_or_path = str(model_path)
    return model


def _owner_and_leaf(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    owner = root
    for p in parts[:-1]:
        owner = getattr(owner, p)
    return owner, parts[-1]


def _set_param(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
    owner, leaf = _owner_and_leaf(root, dotted)
    owner._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)


def _set_buffer(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
    owner, leaf = _owner_and_leaf(root, dotted)
    owner._buffers[leaf] = tensor


def _prepare_hydrated_tensor(
    tensor: torch.Tensor,
    device: torch.device | str,
    dtype: Optional[torch.dtype],
) -> torch.Tensor:
    target_dtype = (
        dtype if dtype is not None and tensor.is_floating_point() else tensor.dtype
    )
    return tensor.to(device=device, dtype=target_dtype)


def _fused_expert_slice(
    loader: ShardedSafetensorsLoader,
    full_experts_prefix: str,
    expert_idx: int,
    proj: str,
    device,
    cache: dict,
) -> Optional[torch.Tensor]:
    """Slice one expert linear out of the fused checkpoint tensors.

    Checkpoint layout (Qwen3.5-MoE): ``gate_up_proj [E, 2*inter, hidden]``,
    ``down_proj [E, hidden, inter]`` -- matching
    ``SequentialQwen3_5MoeExperts._materialize_weights``.
    """
    if proj == "down_proj":
        key = loader.resolve(f"{full_experts_prefix}.down_proj")
        if key is None:
            return None
        if key not in cache:
            cache[key] = loader.load(key, device=device)
        return cache[key][expert_idx].contiguous()

    key = loader.resolve(f"{full_experts_prefix}.gate_up_proj")
    if key is None:
        return None
    if key not in cache:
        cache[key] = loader.load(key, device=device)
    gate_up = cache[key][expert_idx]
    inter = gate_up.shape[0] // 2
    part = gate_up[:inter] if proj == "gate_proj" else gate_up[inter:]
    return part.contiguous()


@torch.no_grad()
def hydrate_module_(
    module: nn.Module,
    loader: ShardedSafetensorsLoader,
    prefix: str,
    device: torch.device | str,
    dtype: Optional[torch.dtype] = None,
) -> None:
    """Fill every parameter (and meta buffer) of ``module`` from the checkpoint.

    ``prefix`` is the in-memory name prefix (e.g. ``model.layers.7.``);
    unfused per-expert linears are sliced from the fused checkpoint tensors.
    """
    fused_cache: dict = {}
    for name, param in list(module.named_parameters()):
        full = prefix + name
        ckpt_key = loader.resolve(full)
        if ckpt_key is not None:
            tensor = loader.load(ckpt_key, device=device)
        else:
            m = _EXPERT_LINEAR_RE.match(full)
            tensor = None
            if m:
                tensor = _fused_expert_slice(
                    loader, m.group(1), int(m.group(2)), m.group(3), device, fused_cache
                )
            if tensor is None:
                if param.is_meta:
                    raise KeyError(f"Cannot hydrate '{full}': key not found in checkpoint.")
                continue  # already-real parameter with no checkpoint key: keep it
        _set_param(module, name, _prepare_hydrated_tensor(tensor, device, dtype))
    fused_cache.clear()

    for name, buf in list(module.named_buffers()):
        owner, leaf = _owner_and_leaf(module, name)
        if not buf.is_meta and leaf in owner._non_persistent_buffers_set:
            continue
        # A persistent buffer the model computed itself is still the checkpoint's to define.
        ckpt_key = loader.resolve(prefix + name)
        if ckpt_key is not None:
            _set_buffer(module, name, loader.load(ckpt_key, device=device))
        elif buf.is_meta:
            raise KeyError(f"Cannot hydrate meta buffer '{prefix + name}': not in checkpoint.")


@torch.no_grad()
def hydrate_non_block_modules_(
    model: nn.Module,
    loader: ShardedSafetensorsLoader,
    device: torch.device | str = "cpu",
    dtype: Optional[torch.dtype] = None,
) -> None:
    """Hydrate everything outside the decoder-block list (embeddings, final
    norm, lm_head, ...) and re-tie weights if the config ties them."""
    from auto_quant.modeling.analyzer import ModelAnalyzer

    block_prefix = ModelAnalyzer(model).block_path + "."
    for name, param in list(model.named_parameters()):
        if name.startswith(block_prefix):
            continue
        ckpt_key = loader.resolve(name)
        if ckpt_key is None:
            continue  # e.g. tied lm_head -- handled by tie_weights below
        tensor = loader.load(ckpt_key, device=device)
        _set_param(model, name, _prepare_hydrated_tensor(tensor, device, dtype))

    for name, buf in list(model.named_buffers()):
        if name.startswith(block_prefix) or not buf.is_meta:
            continue
        ckpt_key = loader.resolve(name)
        if ckpt_key is None:
            raise KeyError(f"Cannot hydrate meta buffer '{name}': not in checkpoint.")
        _set_buffer(model, name, loader.load(ckpt_key, device=device))

    if hasattr(model, "tie_weights"):
        model.tie_weights()

    mtp = getattr(model, "mtp", None)
    if mtp is not None and any(p.is_meta for p in mtp.parameters()):
        logger.warning("%s has no complete mtp.* weights; dropping the MTP head.", loader.model_dir)
        model.mtp = None

    missing = [
        n for n, p in model.named_parameters()
        if not n.startswith(block_prefix) and p.is_meta
    ]
    if missing:
        raise RuntimeError(f"Non-block parameters left on meta after hydration: {missing[:5]}")


def release_module_(module: nn.Module) -> None:
    """Free a hydrated block's memory by moving it back to the meta device."""
    module.to_empty(device="meta")


def save_quantized_layer(
    save_dir: str | Path,
    layer_idx: int,
    layer: nn.Module,
    quantizers,
    block_prefix: str = "model.layers",
    *,
    attempt: str | None = None,
    durable: bool = False,
) -> Path:
    """Persist one quantized block (state dict + its weight quantizers) to disk.

    ``attempt`` tags the file with the run attempt that wrote it, so resume
    can tell it apart from a file another attempt left at the same path.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    # OnlineHadamardLinear nests weights under ``.module``; flatten so refuse /
    # HF assemble sees standard ``down_proj.weight`` keys.
    state = {}
    for k, v in layer.state_dict().items():
        flat = k.replace(".module.", ".")
        if flat.endswith(".module.weight"):
            flat = flat[: -len(".module.weight")] + ".weight"
        elif flat.endswith(".module.bias"):
            flat = flat[: -len(".module.bias")] + ".bias"
        state[flat] = v.detach().to("cpu").contiguous()
    layer_prefix = f"model.layers.{layer_idx}."
    layer_quantizers = {}
    for key in list(quantizers.keys()):
        if not key.startswith(layer_prefix):
            continue
        q = quantizers[key]
        flat_key = key.replace(".module.", ".")
        layer_quantizers[flat_key] = q.cpu() if hasattr(q, "cpu") else q
    path = save_dir / f"layer_{layer_idx:04d}.pt"
    payload = {
        "layer_index": layer_idx,
        "block_prefix": block_prefix,
        "state_dict": state,
        "quantizers": layer_quantizers,
    }
    if attempt is not None:
        payload["attempt"] = attempt
    return atomic_torch_save(payload, path, durable=durable)


def _activation_policy_value(value, env: str, default: int, label: str) -> int:
    if value is None:
        value = os.environ.get(env, "").strip() or default
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"disk-layerwise {label} must be a positive integer, got {value!r}") from None
    if value < 1:
        raise ValueError(
            f"disk-layerwise {label} must be >= 1 (got {value}); activation "
            "checkpoints cannot be disabled while resume is supported."
        )
    return value


_ACT_FILE_RE = r"^layer_(\d+)_(?:acts_rank{rank}\.bin|inps_rank{rank}\.pt)$"


class DiskLayerwiseContext:
    """Hooks the block-wise driver into disk streaming and resumable checkpoints.

    * :meth:`load_block` -- hydrate block ``i`` from the source checkpoint onto
      the compute device (no-op ``.to(dev)`` if already hydrated).
    * :meth:`finalize_block` -- save the quantized block to the incremental
      checkpoint (rank 0 only under data-parallel) and release it to ``meta``.
    * :meth:`checkpoint_boundary` -- make the boundary after block ``i`` a
      committed resume point: each rank streams its shard of the block-input
      activations to disk, then rank 0 records the generation in the manifest
      (see :mod:`auto_quant.modeling.resume_checkpoints`).
    * :meth:`plan_resume` -- agree across ranks on the newest committed
      boundary that validates everywhere and restart after it.

    Activation retention: ``act_keep`` (env ``AUTOQUANT_ACT_KEEP``, default 2)
    is the number of committed generations kept, and ``act_every`` (env
    ``AUTOQUANT_ACT_EVERY``, default 1) the cadence: boundaries after layers
    ``k * act_every - 1`` (and the last layer) are committed. Files are pruned
    only after a commit or an agreed resume, and only when no retained
    generation references them; under data parallelism at least two
    generations are kept. ``stage_bytes`` (env ``AUTOQUANT_ACT_STAGE_BYTES``,
    default 64 MiB) bounds the host staging buffer used to write and restore
    activation banks (at least one calibration window).
    """

    def __init__(
        self,
        model_path: str | Path,
        model: nn.Module,
        save_dir: str | Path | None,
        dtype: torch.dtype = torch.bfloat16,
        resume: bool = False,
        streaming_rotation=None,
        act_keep: int | None = None,
        act_every: int | None = None,
        stage_bytes: int | None = None,
    ):
        from auto_quant.modeling.analyzer import ModelAnalyzer
        from auto_quant.modeling.ngram_embedding import stream_ngram_tables_

        self.model_path = Path(model_path)
        self.loader = ShardedSafetensorsLoader(model_path)
        self.block_prefix = ModelAnalyzer(model).block_path
        stream_ngram_tables_(model, self.loader)
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self.act_dir = (self.save_dir.parent / "activations") if self.save_dir is not None else None
        self.dtype = dtype
        self.resume = bool(resume)
        self.rank = dp.get_rank()
        self.world_size = dp.get_world_size()
        self.start_layer = 0
        self.streaming_rotation = streaming_rotation
        self.act_keep = _activation_policy_value(act_keep, "AUTOQUANT_ACT_KEEP", 2, "act_keep")
        self.act_every = _activation_policy_value(act_every, "AUTOQUANT_ACT_EVERY", 1, "act_every")
        self.stage_bytes = _activation_policy_value(
            stage_bytes, "AUTOQUANT_ACT_STAGE_BYTES", 64 * 2**20, "stage_bytes"
        )
        if self.world_size > 1 and self.act_keep < 2:
            logger.warning(
                "disk-layerwise: act_keep=%d would let data-parallel ranks prune "
                "their only common resume boundary; keeping 2.",
                self.act_keep,
            )
            self.act_keep = 2
        self.durable = checkpoint_fsync_enabled()
        #: Identity of the run (set by the driver before :meth:`plan_resume`;
        #: stored in the manifest and every activation file, checked on resume).
        self.run_identity = None
        #: Optional ``(saved, current, changed) -> str`` appended to the error
        #: raised when a manifest belongs to a different run (set by the driver).
        self.identity_hint = None
        #: Why checkpoints that record no run identity are not resumed by this
        #: run (set by the driver; ``None``: they are resumed with a warning).
        self.requires_identity = None
        #: Token of this attempt (rank 0's, shared in :meth:`plan_resume`).
        self.attempt = uuid.uuid4().hex
        self.needs_activations = True
        #: This rank's copy of the committed generations.
        self.manifest: Manifest | None = None
        #: Activation checkpoint validated for the agreed resume boundary.
        self.resume_checkpoint: ActivationCheckpoint | None = None
        self._layer_records: dict[int, dict] = {}
        self.act_bytes_written = 0
        self.act_seconds = 0.0
        self._source_identity: dict | None = None

    def source_identity(self) -> dict:
        """Content identity of the source checkpoint (computed once per context)."""
        if self._source_identity is None:
            self._source_identity = self.loader.content_identity()
        return self._source_identity

    def close(self) -> None:
        """Release cached safetensor shard handles."""
        self.loader.close()

    @staticmethod
    def _is_meta(module: nn.Module) -> bool:
        return any(p.is_meta for p in module.parameters())

    @property
    def manifest_path(self) -> Path | None:
        return self.save_dir.parent / MANIFEST_NAME if self.save_dir is not None else None

    def load_block(self, layers, i: int, dev) -> nn.Module:
        layer = layers[i]
        if self._is_meta(layer):
            if self.streaming_rotation is not None and self.streaming_rotation.has_rotated(i):
                raise RuntimeError(
                    f"block {i} was released after its rotation; hydrating it again would return unrotated source weights"
                )
            hydrate_module_(layer, self.loader, f"{self.block_prefix}.{i}.", dev, self.dtype)
            logger.debug("disk-layerwise: hydrated block %d onto %s", i, dev)
        else:
            layer = layer.to(dev)
        if self.streaming_rotation is not None:
            self.streaming_rotation.apply_block(layer, i, dev)
        layers[i] = layer
        return layer

    def finalize_block(self, layers, i: int, layer: nn.Module, quantizers) -> None:
        if self.save_dir is not None and dp.is_main():
            path = save_quantized_layer(
                self.save_dir,
                i,
                layer,
                quantizers,
                block_prefix=self.block_prefix,
                attempt=self.attempt,
                durable=self.durable,
            )
            self._layer_records[i] = {
                "file": path.name,
                "bytes": path.stat().st_size,
                "attempt": self.attempt,
            }
        release_module_(layer)
        layers[i] = layer

    def layer_path(self, i: int) -> Path:
        return self._layer_file(i)

    def _layer_file(self, i: int) -> Path:
        return self.save_dir / f"layer_{i:04d}.pt"

    def _act_file(self, i: int) -> Path:
        return self.act_dir / f"layer_{i:04d}_acts_rank{self.rank}.bin"

    def _legacy_act_file(self, i: int) -> Path:
        return self.act_dir / f"layer_{i:04d}_inps_rank{self.rank}.pt"

    def activation_path(self, i: int) -> Path:
        """This rank's activation checkpoint for the boundary after block ``i``.

        Prefers the streamed file; falls back to a legacy ``torch.save`` file
        when only that exists.
        """
        path = self._act_file(i)
        if not path.exists() and self._legacy_act_file(i).exists():
            return self._legacy_act_file(i)
        return path

    def load_activation_checkpoint(self, i: int) -> ActivationCheckpoint:
        """Open this rank's activation checkpoint saved after block ``i`` (header only)."""
        return ActivationCheckpoint.open(self.activation_path(i))

    def load_activations(self, i: int):
        """Load this rank's activation shard saved after block ``i``.

        Returns ``(inps_shard, fp_inps_shard, indices)``; either tensor may be
        ``None`` when the algorithm did not use it.
        """
        ckpt = self.load_activation_checkpoint(i)
        return ckpt.read("inps"), ckpt.read("fp_inps"), ckpt.get("indices")

    # -- commit ---------------------------------------------------------------

    def _write_activations(self, i: int, inps, fp_inps, sample_ids, state=None) -> dict:
        """Stream this rank's banks (and ``state``) for the boundary after block ``i`` to disk."""
        path = self._act_file(i)
        header = {
            "kind": "activations",
            "layer_index": i,
            "rank": self.rank,
            "indices": [int(j) for j in sample_ids],
            "run_identity": self.run_identity,
            "attempt": self.attempt,
        }
        t0 = time.time()
        meta = write_tensor_file(
            path,
            header,
            {"inps": inps, "fp_inps": fp_inps, **(state or {})},
            chunk_bytes=self.stage_bytes,
            durable=self.durable,
        )
        elapsed = time.time() - t0
        nbytes = meta["data_bytes"]
        self.act_bytes_written += nbytes
        self.act_seconds += elapsed
        logger.debug(
            "disk-layerwise: saved activations after block %d (rank %d): %.1f MiB in %.2fs "
            "(run total %.1f MiB, %.1fs)",
            i,
            self.rank,
            nbytes / 2**20,
            elapsed,
            self.act_bytes_written / 2**20,
            self.act_seconds,
        )
        return {"rank": self.rank, "file": path.name, "bytes": path.stat().st_size}

    def _ensure_manifest(self) -> Manifest:
        """Rank 0's manifest; adopted from disk only if it belongs to this run."""
        if self.manifest is None:
            existing = None
            try:
                existing = read_manifest(self.manifest_path)
            except ManifestError:
                existing = None
            if (
                existing is not None
                and existing.world_size == self.world_size
                and existing.run_identity == self.run_identity
            ):
                self.manifest = existing
            else:
                self.manifest = Manifest(self.run_identity, self.world_size, self.needs_activations)
        return self.manifest

    def checkpoint_boundary(self, i: int, inps=None, fp_inps=None, sample_ids=None, *, final: bool = False, state=None):
        """Commit the boundary after block ``i`` as a resume point (collective under DP).

        Off-cadence boundaries are skipped unless ``final``. With activations,
        every rank first publishes its file; rank 0 then commits the
        generation only if all ranks succeeded, and files outside the
        retained generations are pruned only after that commit. The final
        boundary records completion without activations (no block consumes
        them). ``state`` names further tensors the blocks behind depend on; they
        are stored, checksummed and committed with the banks. Returns the committed :class:`Generation` (``None`` if skipped).
        """
        if self.save_dir is None:
            return None
        with_activations = self.needs_activations and not final
        if with_activations and ((i + 1) % self.act_every or inps is None):
            return None
        # Runs with activation files commit collectively so every rank prunes
        # against the same generations; layers-only runs are rank 0's alone.
        collective = self.needs_activations and self.world_size > 1
        if not collective and not dp.is_main():
            return None

        entries = None
        if with_activations:
            error = None
            entry = None
            try:
                entry = self._write_activations(i, inps, fp_inps, sample_ids, state)
            except Exception as exc:  # noqa: BLE001 - re-raised after the collective
                error = exc
            gathered = dp.all_gather_objects(
                {"rank": self.rank, "entry": entry, "error": repr(error) if error else None}
            )
            if error is not None:
                raise error
            failed = [g["rank"] for g in gathered if g["error"]]
            if failed:
                raise RuntimeError(
                    f"disk-layerwise: rank(s) {failed} failed to save activations after "
                    f"block {i}; the boundary was not committed."
                )
            entries = sorted((g["entry"] for g in gathered), key=lambda e: e["rank"])

        outcome = None
        if dp.is_main():
            try:
                manifest = self._ensure_manifest()
                manifest.layers.update({str(k): v for k, v in self._layer_records.items()})
                keep = self.act_keep if self.needs_activations else 1
                manifest.commit(Generation(i, self.attempt, entries, final), keep)
                write_manifest(self.manifest_path, manifest, durable=self.durable)
                outcome = manifest.to_json()
            except Exception as exc:  # noqa: BLE001 - reported to every rank
                if not collective:
                    raise
                outcome = repr(exc)
        if collective:
            outcome = dp.broadcast_object(outcome)
        if isinstance(outcome, str):
            raise RuntimeError(
                f"disk-layerwise: rank 0 could not commit the boundary after block {i}: {outcome}"
            )
        self.manifest = Manifest.from_json(outcome)
        self._prune_activation_files(self.manifest.generations)
        return self.manifest.generation(i)

    def save_activations(self, i: int, inps, fp_inps, sample_ids):
        """Save and commit this boundary's activations (see :meth:`checkpoint_boundary`)."""
        return self.checkpoint_boundary(i, inps, fp_inps, sample_ids)

    def _prune_activation_files(self, generations) -> list[Path]:
        """Delete this rank's activation files no retained generation references.

        Also removes this rank's leftover temporary files. Other ranks' and
        unrelated files are never touched. Returns the removed paths.
        """
        if self.act_dir is None or not self.act_dir.is_dir():
            return []
        referenced = set()
        for gen in generations:
            entry = gen.entry_for(self.rank)
            if entry is not None:
                referenced.add(entry["file"])
        pattern = re.compile(_ACT_FILE_RE.format(rank=self.rank))
        temp_markers = (f"_acts_rank{self.rank}.bin.", f"_inps_rank{self.rank}.pt.")
        removed: list[Path] = []
        for entry in self.act_dir.iterdir():
            if not entry.is_file():
                continue
            if pattern.match(entry.name):
                if entry.name not in referenced:
                    removed.append(entry)
            elif (
                entry.name.startswith(".layer_")
                and entry.name.endswith(".tmp")
                and any(marker in entry.name for marker in temp_markers)
            ):
                removed.append(entry)
        for path in removed:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        return removed

    # -- resume ---------------------------------------------------------------

    def _contiguous_layer_prefix(self, n_layers: int) -> int:
        """Number of leading blocks 0..k-1 that already have a layer checkpoint."""
        k = 0
        while k < n_layers and self._layer_file(k).exists():
            k += 1
        return k

    def _validate_layers(self, boundary: int, manifest: Manifest | None) -> list[Problem]:
        problems = []
        for k in range(boundary + 1):
            path = self._layer_file(k)
            if not path.is_file():
                problems.append(Problem(f"layer checkpoint {path.name} is missing"))
                continue
            if manifest is None:
                continue
            record = manifest.layers.get(str(k))
            if record is None:
                problems.append(Problem(f"layer {k} was never recorded as committed"))
            elif path.stat().st_size != record.get("bytes"):
                problems.append(Problem(f"layer checkpoint {path.name} changed size since its commit"))
            else:
                try:
                    attempt = read_layer_attempt(path)
                except Exception as exc:  # noqa: BLE001 - unreadable file: older boundary
                    problems.append(Problem(f"layer checkpoint {path.name} is unreadable ({exc})"))
                    continue
                if attempt != record.get("attempt"):
                    problems.append(
                        Problem(f"layer checkpoint {path.name} was rewritten by another attempt")
                    )
        return problems

    def _validate_activations(
        self, boundary: int, gen: Generation | None, validate
    ) -> tuple[list[Problem], ActivationCheckpoint | None]:
        if gen is not None:
            entry = gen.entry_for(self.rank)
            if entry is None:
                return [Problem(f"rank {self.rank} has no activation file in the generation")], None
            path = self.act_dir / entry["file"]
        else:
            path = self.activation_path(boundary)
        if not path.is_file():
            return [Problem(f"activation checkpoint {path.name} is missing")], None
        if gen is not None and path.stat().st_size != entry.get("bytes"):
            return [Problem(f"activation checkpoint {path.name} changed size since its commit")], None
        try:
            ckpt = ActivationCheckpoint.open(path)
            if gen is not None and ckpt.get("attempt") != gen.file_attempt:
                return [Problem(f"activation checkpoint {path.name} was written by another attempt")], None
            ckpt.verify(chunk_bytes=self.stage_bytes)
        except Exception as exc:  # noqa: BLE001 - incomplete / corrupt file: older boundary
            return [Problem(f"activation checkpoint {path.name} is unreadable ({exc})")], None
        problems = list(validate(boundary, ckpt)) if validate is not None else []
        return problems, ckpt

    def _validate_boundary(self, boundary: int, manifest: Manifest | None, validate):
        gen = manifest.generation(boundary) if manifest is not None else None
        problems = self._validate_layers(boundary, manifest) if dp.is_main() else []
        ckpt = None
        if self.needs_activations and not (gen is not None and gen.final):
            act_problems, ckpt = self._validate_activations(boundary, gen, validate)
            problems += act_problems
        return problems, ckpt

    def _check_manifest(self, manifest: Manifest) -> None:
        changed = identity_changes(manifest.run_identity, self.run_identity)
        if manifest.world_size != self.world_size:
            changed = sorted(set(changed) | {"world_size"})
        if changed:
            hint = getattr(self, "identity_hint", None)
            explanation = hint(manifest.run_identity, self.run_identity, changed) if hint else ""
            raise RuntimeError(
                f"disk-layerwise resume: {self.manifest_path} was produced by a different run "
                f"(changed: {changed}).{explanation} Resume requires the same world size, "
                "calibration set and settings; remove the checkpoints to restart."
            )
        if manifest.run_identity is None and self.run_identity is not None:
            logger.warning(
                "disk-layerwise resume: %s has no run identity; resuming without "
                "checking calibration tokens / settings.",
                self.manifest_path,
            )
        unverified = unverified_identity_fields(manifest.run_identity, self.run_identity)
        if unverified:
            logger.warning(
                "disk-layerwise resume: %s was written by an older release; resuming "
                "without checking %s.",
                self.manifest_path,
                unverified,
            )

    def _legacy_candidates(self, n_layers: int) -> list[int]:
        prefix = self._contiguous_layer_prefix(n_layers)
        if not self.needs_activations:
            return [prefix - 1] if prefix else []
        return list(range(prefix - 1, -1, -1))

    def _adopt(self, manifest: Manifest | None, boundary: int) -> Manifest:
        """Make ``boundary`` (``-1``: none) the newest generation on every rank."""
        legacy = []
        if manifest is None and self.needs_activations and boundary >= 0:
            # Legacy directories: every rank lists its retained legacy files.
            for b in range(boundary, -1, -1):
                path = self.activation_path(b)
                if path.is_file():
                    legacy.append({"boundary": b, "rank": self.rank, "file": path.name, "bytes": path.stat().st_size})
            legacy = dp.all_gather_objects(legacy)
        outcome = None
        if dp.is_main():
            try:
                if manifest is None:
                    manifest = Manifest(self.run_identity, self.world_size, self.needs_activations)
                    for k in range(boundary + 1):
                        path = self._layer_file(k)
                        manifest.layers[str(k)] = {
                            "file": path.name,
                            "bytes": path.stat().st_size,
                            "attempt": read_layer_attempt(path),
                        }
                    if self.needs_activations and boundary >= 0:
                        common = None
                        for files in legacy:
                            bounds = {e["boundary"] for e in files}
                            common = bounds if common is None else common & bounds
                        for b in sorted(common or ()):
                            entries = sorted(
                                (e for files in legacy for e in files if e["boundary"] == b),
                                key=lambda e: e["rank"],
                            )
                            manifest.generations.append(
                                Generation(
                                    b,
                                    LEGACY_ATTEMPT,
                                    [{k: e[k] for k in ("rank", "file", "bytes")} for e in entries],
                                )
                            )
                    elif boundary >= 0:
                        manifest.generations.append(Generation(boundary, LEGACY_ATTEMPT))
                manifest.run_identity = self.run_identity
                manifest.needs_activations = self.needs_activations
                manifest.truncate(boundary, self.act_keep if self.needs_activations else 1)
                write_manifest(self.manifest_path, manifest, durable=self.durable)
                outcome = manifest.to_json()
            except Exception as exc:  # noqa: BLE001 - reported to every rank
                outcome = repr(exc)
        outcome = dp.broadcast_object(outcome)
        if isinstance(outcome, str):
            raise RuntimeError(f"disk-layerwise resume: rank 0 could not record the resume state: {outcome}")
        adopted = Manifest.from_json(outcome)
        self._layer_records = {int(k): v for k, v in adopted.layers.items()} if dp.is_main() else {}
        return adopted

    def plan_resume(self, n_layers: int, needs_activations: bool, validate=None) -> int:
        """Return the block index to (re)start quantization from.

        Without ``resume`` a fresh manifest is started (no generation). With
        ``resume``, committed generations are tried from the newest; a
        boundary is used only when it validates on every rank: layer files
        (rank 0), this rank's activation file (presence, size, attempt,
        checksums) and ``validate(boundary, checkpoint)``, the driver's
        shape / sample / run-identity checks returning :class:`Problem`
        items. Incomplete boundaries fall back to an older one; an
        incompatible run raises on every rank. Directories from before
        manifests are scanned by filename like earlier releases. Files are
        pruned only after the agreement.
        """
        self.needs_activations = bool(needs_activations)
        self.attempt = dp.broadcast_object(self.attempt)
        self.resume_checkpoint = None
        if self.save_dir is None:
            self.start_layer = 0
            return 0
        if not self.resume:
            outcome = None
            if dp.is_main():
                self.manifest = Manifest(self.run_identity, self.world_size, self.needs_activations)
                write_manifest(self.manifest_path, self.manifest, durable=self.durable)
                outcome = self.manifest.to_json()
            self.manifest = Manifest.from_json(dp.broadcast_object(outcome))
            self._layer_records = {}
            self.start_layer = 0
            return 0

        outcome = None
        if dp.is_main():
            try:
                manifest = read_manifest(self.manifest_path)
                outcome = {
                    "manifest": manifest.to_json() if manifest is not None else None,
                    "legacy": self._legacy_candidates(n_layers) if manifest is None else None,
                }
            except ManifestError as exc:
                outcome = repr(exc)
        outcome = dp.broadcast_object(outcome)
        if isinstance(outcome, str):
            raise RuntimeError(f"disk-layerwise resume: unusable manifest {self.manifest_path}: {outcome}")
        manifest = Manifest.from_json(outcome["manifest"]) if outcome["manifest"] else None
        unidentified = manifest.run_identity is None if manifest is not None else bool(outcome["legacy"])
        if unidentified and self.requires_identity:
            raise RuntimeError(
                f"disk-layerwise resume: the checkpoints under {self.save_dir.parent} record no "
                f"run identity: {self.requires_identity}"
            )
        if manifest is not None:
            self._check_manifest(manifest)
            candidates = [g.boundary for g in reversed(manifest.generations)]
        else:
            if outcome["legacy"]:
                logger.warning(
                    "disk-layerwise resume: %s has no checkpoint manifest; validating "
                    "files found by name (written before committed generations).",
                    self.save_dir.parent,
                )
            candidates = outcome["legacy"]

        chosen, chosen_ckpt = -1, None
        for boundary in candidates:
            problems, ckpt = self._validate_boundary(boundary, manifest, validate)
            status = dp.all_reduce_min_int(worst_status(problems))
            if status == STATUS_OK:
                chosen, chosen_ckpt = boundary, ckpt
                break
            reasons = "; ".join(p.message for p in problems) or "another rank rejected it"
            if status == STATUS_FATAL:
                raise RuntimeError(
                    f"disk-layerwise resume: the checkpoint after block {boundary} (rank {self.rank}) "
                    f"cannot seed block {boundary + 1}: {reasons}. Resume requires the same "
                    "world size, calibration set and settings; remove the activation / layer "
                    "checkpoints to restart."
                )
            logger.warning(
                "disk-layerwise resume: skipping the boundary after block %d: %s",
                boundary,
                reasons,
            )
        if candidates and chosen < 0:
            logger.warning("disk-layerwise resume: no complete committed boundary; restarting from block 0.")

        self.manifest = self._adopt(manifest, chosen)
        if self.needs_activations:
            self._prune_activation_files(self.manifest.generations)
        self.resume_checkpoint = chosen_ckpt
        self.start_layer = chosen + 1
        if self.start_layer > 0:
            logger.info(
                "disk-layerwise resume: skipping blocks 0..%d, restarting at block %d.",
                self.start_layer - 1,
                self.start_layer,
            )
        return self.start_layer

    def release_hydrated_below(self, layers, start: int) -> None:
        """Release any block below ``start`` that was hydrated for kwarg capture."""
        for j in range(min(start, len(layers))):
            if not self._is_meta(layers[j]):
                release_module_(layers[j])


class _ShardWriter:
    """Streams tensors into <=``max_shard_bytes`` safetensors shards + index."""

    def __init__(self, out_dir: Path, max_shard_bytes: int = 4 * 1024**3):
        self.out_dir = out_dir
        self.max_shard_bytes = max_shard_bytes
        self._current: dict[str, torch.Tensor] = {}
        self._current_bytes = 0
        self._shards: list[tuple[str, list[str]]] = []
        self._total_bytes = 0

    def add(self, key: str, tensor: torch.Tensor) -> None:
        tensor = tensor.detach().to("cpu").contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if self._current and self._current_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._current[key] = tensor
        self._current_bytes += nbytes
        self._total_bytes += nbytes

    def _flush(self) -> None:
        if not self._current:
            return
        from safetensors.torch import save_file

        tmp_name = f".tmp_shard_{len(self._shards):05d}.safetensors"
        save_file(self._current, str(self.out_dir / tmp_name))
        self._shards.append((tmp_name, list(self._current)))
        self._current = {}
        self._current_bytes = 0

    def finalize(self) -> None:
        self._flush()
        n = len(self._shards)
        files: dict[str, str] = {}
        for idx, (tmp_name, keys) in enumerate(self._shards):
            final = (
                WEIGHTS_FILE
                if n == 1
                else f"model-{idx + 1:05d}-of-{n:05d}.safetensors"
            )
            os.replace(self.out_dir / tmp_name, self.out_dir / final)
            files.update(dict.fromkeys(keys, final))
        if n > 1:
            index = {"metadata": {"total_size": self._total_bytes}, "weight_map": files}
            (self.out_dir / WEIGHTS_INDEX).write_text(json.dumps(index, indent=2), encoding="utf-8")


def _refuse_layer_entries(
    loader: ShardedSafetensorsLoader, layer_idx: int, state: dict, block_prefix: str = "model.layers"
) -> dict:
    """Map a saved block state dict to checkpoint keys, re-fusing MoE experts."""
    entries: dict[str, torch.Tensor] = {}
    fused: dict[str, dict[tuple[int, str], torch.Tensor]] = {}
    mem_prefix = f"{block_prefix}.{layer_idx}."
    for rel, tensor in state.items():
        mem_key = mem_prefix + rel
        ckpt_key = loader.resolve(mem_key)
        if ckpt_key is not None:
            entries[ckpt_key] = tensor
            continue
        m = _EXPERT_LINEAR_RE.match(mem_key)
        if m is None:
            raise KeyError(f"No checkpoint key for quantized tensor '{mem_key}'.")
        fused.setdefault(m.group(1), {})[(int(m.group(2)), m.group(3))] = tensor

    for experts_prefix, parts in fused.items():
        n_experts = max(e for e, _ in parts) + 1
        gate_up_key = loader.resolve(f"{experts_prefix}.gate_up_proj")
        down_key = loader.resolve(f"{experts_prefix}.down_proj")
        if gate_up_key is None or down_key is None:
            raise KeyError(f"Cannot re-fuse experts for '{experts_prefix}': fused keys missing.")
        entries[gate_up_key] = torch.stack(
            [
                torch.cat([parts[(e, "gate_proj")], parts[(e, "up_proj")]], dim=0)
                for e in range(n_experts)
            ]
        ).contiguous()
        entries[down_key] = torch.stack(
            [parts[(e, "down_proj")] for e in range(n_experts)]
        ).contiguous()
    return entries


#: Rotated tensors outside the decoder blocks, next to the layer files of a run whose residual stream is rotated.
NON_BLOCK_FILE = "non_block.pt"


def save_rotated_non_block(
    model: nn.Module,
    save_dir: str | Path,
    loader: ShardedSafetensorsLoader,
    residual_rotation: torch.Tensor | None = None,
) -> Path:
    """Persist rotated embed / norm / lm_head (everything outside decoder blocks).

    With ``residual_rotation`` the vision tensors that write into the residual
    stream, which a text-only model does not hold, are added in the rotated basis.

    ``assemble_hf_checkpoint`` prefers this file over the source checkpoint for
    matching keys so streaming rotation survives export. ``mtp`` records
    whether the model held an MTP head (all its ``mtp.*`` tensors are here,
    never refilled from the source) and whether it was rotation-adapted.
    """
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from auto_quant.modeling.qwen35_mtp import mtp_rotation_adapted

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    block_prefix = ModelAnalyzer(model).block_path + "."
    state: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if name.startswith(block_prefix):
            continue
        ckpt_key = loader.resolve(name)
        if ckpt_key is None:
            # Untied lm_head may only exist in-memory; store under the in-memory name
            # and also try the usual lm_head checkpoint key.
            ckpt_key = name
        state[ckpt_key] = param.detach().to("cpu").contiguous()
    if residual_rotation is not None:
        from auto_quant.algorithms.transforms.rotation.transform import rotated_vision_writers

        missing = [key for key in loader.weight_map if key not in state]
        state.update(rotated_vision_writers(missing, loader.load, residual_rotation))
    path = save_dir / NON_BLOCK_FILE
    tmp = save_dir / f".{NON_BLOCK_FILE}.tmp"
    mtp = {
        "attached": getattr(model, "mtp", None) is not None,
        "rotation_adapter": mtp_rotation_adapted(model),
    }
    torch.save({"state_dict": state, "mtp": mtp, "vision": residual_rotation is not None}, tmp)
    os.replace(tmp, path)
    logger.info("Saved rotated non-block tensors (%d) -> %s", len(state), path)
    return path


def _expected_layer_count(model_path: Path) -> int | None:
    """``num_hidden_layers`` of the source config (text config of composite models)."""
    try:
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for section in (config, config.get("text_config") or {}):
        value = section.get("num_hidden_layers") if isinstance(section, dict) else None
        if isinstance(value, int) and value > 0:
            return value
    return None


def committed_layer_files(layers_dir: str | Path, model_path: str | Path) -> list[tuple[Path, str | None]]:
    """The layer files of a completed run, validated against its manifest.

    Requires the newest committed generation to be the final one and to cover
    every decoder layer of the source (``num_hidden_layers`` when the source
    config names it), each layer recorded as committed with an unchanged
    file (size, index, attempt token). Directories written before manifests
    existed are accepted only with the complete contiguous layer set, and
    with a warning that commits cannot be verified. Raises before anything
    is written; there is no partial-export mode (resume the run first).
    Returns ``(path, attempt)`` per layer, in order.
    """
    layers_dir, model_path = Path(layers_dir), Path(model_path)
    expected = _expected_layer_count(model_path)
    manifest_path = layers_dir.parent / MANIFEST_NAME
    try:
        manifest = read_manifest(manifest_path)
    except ManifestError as exc:
        raise RuntimeError(
            f"Cannot export {layers_dir}: its checkpoint manifest is unusable ({exc})."
        ) from exc
    problems: list[str] = []
    files: list[tuple[Path, str | None]] = []
    if manifest is not None:
        newest = manifest.generations[-1] if manifest.generations else None
        if newest is None or not newest.final:
            raise RuntimeError(
                f"Cannot export {layers_dir}: {manifest_path.name} records no completed run "
                f"(newest committed boundary: {newest.boundary if newest else None}). "
                "Resume the run to completion first."
            )
        count = newest.boundary + 1
        if expected is not None and count != expected:
            raise RuntimeError(
                f"Cannot export {layers_dir}: the completed run covers {count} layer(s), "
                f"the source has {expected}."
            )
        for k in range(count):
            record = manifest.layers.get(str(k))
            if record is None:
                problems.append(f"layer {k} was never recorded as committed")
                continue
            path = layers_dir / str(record.get("file") or f"layer_{k:04d}.pt")
            if not path.is_file():
                problems.append(f"{path.name} is missing")
                continue
            if path.stat().st_size != record.get("bytes"):
                problems.append(f"{path.name} changed size since its commit")
                continue
            try:
                index, attempt = read_layer_header(path)
            except Exception as exc:  # noqa: BLE001 - reported below
                problems.append(f"{path.name} is unreadable ({exc})")
                continue
            if index != k or attempt != record.get("attempt"):
                problems.append(f"{path.name} was rewritten after its commit")
            files.append((path, attempt))
    else:
        found = {}
        for path in layers_dir.glob("layer_*.pt"):
            match = re.fullmatch(r"layer_(\d+)\.pt", path.name)
            if match:
                found[int(match.group(1))] = path
        count = expected if expected is not None else (max(found) + 1 if found else 0)
        if count == 0:
            raise FileNotFoundError(f"No incremental layer checkpoints under {layers_dir}.")
        missing = [k for k in range(count) if k not in found]
        if missing:
            problems.append(f"layer checkpoint(s) {missing} are missing")
        for k in range(count):
            if k in found:
                index, attempt = read_layer_header(found[k])
                if index != k:
                    problems.append(f"{found[k].name} holds layer {index}")
                files.append((found[k], attempt))
        if not problems:
            logger.warning(
                "%s has no checkpoint manifest (written before committed generations): "
                "exporting the complete layer set 0..%d without commit verification.",
                layers_dir.parent,
                count - 1,
            )
    if problems:
        raise RuntimeError(f"Cannot export {layers_dir}: " + "; ".join(problems) + ".")
    extra = sorted(p.name for p in layers_dir.glob("layer_*.pt") if p not in {f for f, _ in files})
    if extra:
        logger.warning("Ignoring layer files outside the completed run: %s", extra)
    return files


def _recorded_settings(layers_dir: Path, quant_config, format: str | None) -> dict:
    """The settings of the run that wrote ``layers_dir``, which the weights are of no use without.

    The run left them in ``quant_config.json`` next to its layers. Earlier releases did not; for their directories the
    caller has the executed ``quant_config``, or resumes the run, which records it.
    """
    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE, stored_description
    from auto_quant.algorithms.transforms.rotation.record import SETTINGS_FILE, checkpoint_settings
    from auto_quant.export.exporter import quant_settings, rotation_record

    path = layers_dir / SETTINGS_FILE
    local = stored_description(layers_dir / STATE_FILE) if (layers_dir / STATE_FILE).is_file() else None
    given = None
    if quant_config is not None:
        given = quant_settings(format or "auto_quant", quant_config, rotation_record(quant_config, local))
    if not path.is_file():
        if given is None and (local is not None or (layers_dir / NON_BLOCK_FILE).is_file()):
            raise RuntimeError(
                f"Cannot export {layers_dir}: its weights are rotated, and {SETTINGS_FILE}, which says what they need at "
                "inference, is missing (earlier releases did not write it). Resume the run, which records it, or pass "
                "quant_config=, the configuration as it was executed."
            )
        if given is None:
            logger.warning(
                "%s has no %s (earlier releases did not write it): the checkpoint will not say how its weights were quantized, "
                "nor whether activations or the K cache are to be quantized. Pass quant_config= to record it.", layers_dir, SETTINGS_FILE,
            )
        return given or {}
    checkpoint_settings(layers_dir)  # that it can be read
    settings = json.loads(path.read_text(encoding="utf-8"))
    if given is not None and {**given, "format": None} != {**settings, "format": None}:
        differing = sorted(key for key in given.keys() | settings.keys() if given.get(key) != settings.get(key) and key != "format")
        raise RuntimeError(
            f"Cannot export {layers_dir}: quant_config= is not the configuration of the run that wrote it, which left {path} "
            f"behind (they differ in {', '.join(differing)})."
        )
    if (settings["rotation"].get("digest") if settings["rotation"].get("scheme") == "local" else None) != (local or {}).get("digest"):
        raise RuntimeError(f"Cannot export {layers_dir}: {SETTINGS_FILE} and {STATE_FILE} are of different runs.")
    return {**settings, "format": format or settings["format"]}


def assemble_hf_checkpoint(
    model_path: str | Path,
    layers_dir: str | Path,
    out_dir: str | Path,
    max_shard_bytes: int = 4 * 1024**3,
    *,
    format: str | None = None,
    quant_config=None,
) -> None:
    """Assemble the final HF checkpoint from the incremental layer checkpoints.

    The layer files must form a completed run (:func:`committed_layer_files`,
    checked before anything is written). The checkpoint says what its weights
    need at inference (:func:`_recorded_settings`); one that could not is
    refused. It takes the place of a checkpoint that is in ``out_dir`` once
    it is complete.

    Streams one layer at a time:
    quantized blocks come from ``layers/layer_XXXX.pt`` (per-expert weights
    re-fused into the checkpoint's stacked format); every other tensor
    (embeddings, norm, lm_head, vision / MTP towers of multimodal
    checkpoints, block tensors the in-memory model never held such as Qwen4's
    n-gram table shards, ...) is copied
    from ``non_block.pt`` when present (rotated embed/head, vision tower, adapted MTP head),
    otherwise verbatim from the source shards. An MTP head saved in
    ``non_block.pt`` is never refilled from the source. The online transforms
    of a locally rotated run (``online_rotation.safetensors``) go along with
    the weights they belong to. Aux files
    (config/tokenizer/...) are copied as-is, except those that say how the
    source itself was quantized; ``config.json`` additionally
    records the MTP rotation adapter and online transforms the weights need.
    """
    layer_files = committed_layer_files(layers_dir, model_path)
    settings = _recorded_settings(Path(layers_dir), quant_config, format)
    logger.info("Assembling HF checkpoint from %d layer checkpoint(s) -> %s", len(layer_files), out_dir)
    with replaced_checkpoint(out_dir, settings) as staged:
        _write_assembled(Path(model_path), Path(layers_dir), layer_files, staged, max_shard_bytes, settings)
    logger.info("Assembled quantized HF checkpoint at %s", out_dir)


def _write_assembled(
    model_path: Path, layers_dir: Path, layer_files, out_dir: Path, max_shard_bytes: int, settings: dict
) -> None:
    """Write the checkpoint of :func:`assemble_hf_checkpoint` into the empty directory ``out_dir``."""
    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE as LOCAL_ROTATION_FILE
    from auto_quant.algorithms.transforms.rotation.record import (
        RUN_RECORDS,
        SETTINGS_FILE,
        SPINQUANT_FILE,
        write_settings,
    )
    from auto_quant.algorithms.transforms.rotation.transform import towers

    loader = ShardedSafetensorsLoader(model_path)
    writer = _ShardWriter(out_dir, max_shard_bytes=max_shard_bytes)
    emitted: set[str] = set()
    quantizers: dict = {}
    block_prefix = "model.layers"
    for f, attempt in layer_files:
        blob = torch.load(f, map_location="cpu", weights_only=False)
        if blob.get("attempt") != attempt:
            raise RuntimeError(f"{f} changed while the checkpoint was assembled")
        block_prefix = blob.get("block_prefix", block_prefix)
        entries = _refuse_layer_entries(loader, blob["layer_index"], blob["state_dict"], block_prefix=block_prefix)
        for key, tensor in entries.items():
            writer.add(key, tensor)
            emitted.add(key)
        quantizers.update(blob.get("quantizers", {}))
        del blob, entries

    non_block_path = layers_dir / NON_BLOCK_FILE
    non_block: dict[str, torch.Tensor] = {}
    mtp_meta: dict = {}
    if non_block_path.is_file():
        payload = torch.load(non_block_path, map_location="cpu", weights_only=False)
        non_block = payload["state_dict"]
        mtp_meta = payload.get("mtp") or {}
        logger.info("Using rotated non-block tensors from %s (%d keys)", non_block_path, len(non_block))
        if "mtp" not in payload and any(k.startswith("mtp.") for k in loader.weight_map):
            logger.warning(
                "%s predates MTP rotation support: mtp.* tensors are copied from the source "
                "and do not match a residual-rotated model. Resume the run to regenerate it.",
                non_block_path,
            )
        if "vision" not in payload and any(towers(loader.weight_map).values()):
            logger.warning(
                "%s predates the rotation of vision towers: image features stay in the source basis "
                "and do not match a residual-rotated model. Resume the run to regenerate it.",
                non_block_path,
            )

    resolved_non_block: dict[str, torch.Tensor] = {}
    for key, tensor in non_block.items():
        resolved_non_block.setdefault(loader.resolve(key) or key, tensor)
    # Exact checkpoint keys take precedence over aliases that resolve to them.
    resolved_non_block.update(non_block)

    if non_block:  # DeepSeek-V3, GLM-4.5: the draft layer follows the last block; transformers never builds it
        number = re.compile(rf"(?:^|\.){re.escape(block_prefix.rsplit('.', 1)[-1])}\.(\d+)\.")
        stems = {key[: m.start(1)] for key in emitted if (m := number.search(key))}
        draft = [
            key for key in loader.weight_map
            if (m := number.search(key)) and key[: m.start(1)] in stems and int(m.group(1)) >= len(layer_files)
        ]
        if draft:
            logger.warning(
                "%d tensor(s) behind the last block (e.g. %s) are copied from the source and do not match the rotated "
                "residual stream: do not draft with these layers, or quantize with --no-rotate.", len(draft), draft[0],
            )

    for key in loader.weight_map:
        if key in emitted:
            continue
        if key in resolved_non_block:
            writer.add(key, resolved_non_block[key])
            emitted.add(key)
            continue
        if mtp_meta.get("attached") and key.startswith("mtp."):
            raise RuntimeError(
                f"{non_block_path} holds the MTP head but not '{key}'; refusing to fall back to "
                "the source tensor, which does not match the adapted head."
            )
        writer.add(key, loader.load(key, device="cpu"))

    # A tied head is no parameter of its own, so this one is not tied (any more).
    own_head = any(key.endswith("lm_head.weight") for key in non_block)
    # Untied lm_head (or other extras) present only in non_block.
    for key, tensor in non_block.items():
        if key in emitted:
            continue
        resolved = loader.resolve(key) or key
        if resolved in emitted:
            continue
        if resolved in loader.weight_map or key.endswith("lm_head.weight") or key.startswith("mtp."):
            writer.add(resolved if resolved in loader.weight_map else key, tensor)
            emitted.add(resolved)

    writer.finalize()
    loader.close()

    if quantizers:
        # One merged dict (compact group metadata); per-layer copies stay in layers/.
        atomic_torch_save(quantizers, out_dir / "quantizers.pt")

    of_the_source = {WEIGHTS_INDEX, SETTINGS_FILE, SPINQUANT_FILE, "qk_refinement.json", MANIFEST_NAME, *RUN_RECORDS}
    for item in model_path.iterdir():
        if item.is_file() and not item.name.endswith(_AUX_SKIP_SUFFIXES) and item.name not in of_the_source:
            shutil.copy2(item, out_dir / item.name)
    if (layers_dir / LOCAL_ROTATION_FILE).is_file():
        shutil.copy2(layers_dir / LOCAL_ROTATION_FILE, out_dir / LOCAL_ROTATION_FILE)
    write_settings(out_dir, settings)
    config_path = out_dir / "config.json"
    if own_head:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        tied = [part for part in (config, config.get("text_config")) if isinstance(part, dict) and part.get("tie_word_embeddings")]
        if tied:  # loaders would put the embeddings in its place
            for part in (config, *tied):
                part["tie_word_embeddings"] = False
            config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if mtp_meta.get("rotation_adapter"):
        from auto_quant.modeling.qwen35_mtp import set_rotation_flag_in_config_dict

        config = set_rotation_flag_in_config_dict(json.loads(config_path.read_text(encoding="utf-8")))
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
