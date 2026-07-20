"""Disk-layerwise model streaming for block-wise PTQ.

The model starts as a ``meta`` skeleton. Each decoder block is hydrated from the
source safetensors checkpoint just before quantization, saved as an incremental
``layers/layer_XXXX.pt`` checkpoint, then released back to ``meta``. The final
HF checkpoint is assembled by streaming those per-layer checkpoints together
with untouched non-block tensors from the source checkpoint.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from auto_quant.utils import distributed as dp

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
        index_file = self.model_dir / "model.safetensors.index.json"
        if index_file.is_file():
            self.weight_map: dict[str, str] = json.loads(index_file.read_text())["weight_map"]
        else:
            single = self.model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(
                    f"No model.safetensors(.index.json) under {self.model_dir}; "
                    "disk-layerwise loading requires a safetensors checkpoint."
                )
            from safetensors import safe_open

            with safe_open(str(single), framework="pt") as f:
                self.weight_map = {k: single.name for k in f.keys()}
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


def build_meta_model(model_path: str | Path, dtype: torch.dtype = torch.bfloat16):
    """Build the causal-LM skeleton on the ``meta`` device (no weights loaded)."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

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
        if not buf.is_meta:
            continue
        ckpt_key = loader.resolve(prefix + name)
        if ckpt_key is None:
            raise KeyError(f"Cannot hydrate meta buffer '{prefix + name}': not in checkpoint.")
        _set_buffer(module, name, loader.load(ckpt_key, device=device))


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
    quantizers: dict,
    block_prefix: str = "model.layers",
) -> Path:
    """Persist one quantized block (state dict + its weight quantizers) to disk."""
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
    for key, q in quantizers.items():
        if not key.startswith(layer_prefix):
            continue
        flat_key = key.replace(".module.", ".")
        try:
            q = q.cpu()
        except Exception:  # noqa: BLE001
            pass
        layer_quantizers[flat_key] = q
    path = save_dir / f"layer_{layer_idx:04d}.pt"
    tmp = save_dir / f".layer_{layer_idx:04d}.pt.tmp"
    torch.save(
        {
            "layer_index": layer_idx,
            "block_prefix": block_prefix,
            "state_dict": state,
            "quantizers": layer_quantizers,
        },
        tmp,
    )
    os.replace(tmp, path)
    return path


class DiskLayerwiseContext:
    """Hooks the block-wise driver into disk streaming.

    * :meth:`load_block` -- hydrate block ``i`` from the source checkpoint onto
      the compute device (no-op ``.to(dev)`` if already hydrated).
    * :meth:`finalize_block` -- save the quantized block to the incremental
      checkpoint (rank 0 only under data-parallel) and release it to ``meta``.
    * :meth:`save_activations` / :meth:`load_activations` -- persist each rank's
      shard of the block-input activations so a crashed run can restart at the
      next layer instead of re-capturing from block 0.
    * :meth:`plan_resume` -- pick the layer to restart from (agreed across ranks).
    """

    #: Keep at most this many activation checkpoints per rank (latest boundaries)
    #: so resuming does not accumulate unbounded intermediate tensors on disk.
    #: Overridable via ``AUTOQUANT_ACT_KEEP`` (e.g. to retain every boundary).
    _ACT_KEEP = int(os.environ.get("AUTOQUANT_ACT_KEEP", "2"))

    def __init__(
        self,
        model_path: str | Path,
        model: nn.Module,
        save_dir: str | Path | None,
        dtype: torch.dtype = torch.bfloat16,
        resume: bool = False,
        streaming_rotation=None,
    ):
        from auto_quant.modeling.analyzer import ModelAnalyzer

        self.model_path = Path(model_path)
        self.loader = ShardedSafetensorsLoader(model_path)
        self.block_prefix = ModelAnalyzer(model).block_path
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self.act_dir = (self.save_dir.parent / "activations") if self.save_dir is not None else None
        self.dtype = dtype
        self.resume = bool(resume)
        self.rank = dp.get_rank()
        self.start_layer = 0
        self.streaming_rotation = streaming_rotation

    def close(self) -> None:
        """Release cached safetensor shard handles."""
        self.loader.close()

    @staticmethod
    def _is_meta(module: nn.Module) -> bool:
        return any(p.is_meta for p in module.parameters())

    def load_block(self, layers, i: int, dev) -> nn.Module:
        layer = layers[i]
        if self._is_meta(layer):
            hydrate_module_(layer, self.loader, f"{self.block_prefix}.{i}.", dev, self.dtype)
            logger.debug("disk-layerwise: hydrated block %d onto %s", i, dev)
        else:
            layer = layer.to(dev)
        if self.streaming_rotation is not None:
            self.streaming_rotation.apply_block(layer, i, dev)
        layers[i] = layer
        return layer

    def finalize_block(self, layers, i: int, layer: nn.Module, quantizers: dict) -> None:
        if self.save_dir is not None and dp.is_main():
            save_quantized_layer(self.save_dir, i, layer, quantizers, block_prefix=self.block_prefix)
        release_module_(layer)
        layers[i] = layer

    def _layer_file(self, i: int) -> Path:
        return self.save_dir / f"layer_{i:04d}.pt"

    def _act_file(self, i: int) -> Path:
        return self.act_dir / f"layer_{i:04d}_inps_rank{self.rank}.pt"

    def _contiguous_layer_prefix(self, n_layers: int) -> int:
        """Number of leading blocks 0..k-1 that already have a layer checkpoint."""
        k = 0
        while k < n_layers and self._layer_file(k).exists():
            k += 1
        return k

    def plan_resume(self, n_layers: int, needs_activations: bool) -> int:
        """Return the block index to (re)start quantization from.

        Restarts after the largest contiguous prefix of saved layer checkpoints,
        but only as far as the matching input-activation checkpoint exists (when
        the algorithm consumes activations). Under data-parallel every rank must
        agree, so the earliest safe start across ranks wins.
        """
        if not self.resume or self.save_dir is None:
            self.start_layer = 0
            return 0
        start = self._contiguous_layer_prefix(n_layers)
        if needs_activations:
            while start > 0 and not self._act_file(start - 1).exists():
                start -= 1
        start = dp.all_reduce_min_int(start)
        self.start_layer = start
        if start > 0:
            logger.info("disk-layerwise resume: skipping blocks 0..%d, restarting at block %d.", start - 1, start)
        return start

    def save_activations(self, i: int, inps, fp_inps, indices) -> None:
        """Persist this rank's activation shard that feeds block ``i + 1``."""
        if self.act_dir is None or inps is None:
            return
        self.act_dir.mkdir(parents=True, exist_ok=True)
        idx = list(indices)
        payload = {
            "layer_index": i,
            "rank": self.rank,
            "indices": idx,
            "inps": inps[idx].detach().to("cpu").contiguous(),
            "fp_inps": fp_inps[idx].detach().to("cpu").contiguous() if fp_inps is not None else None,
        }
        path = self._act_file(i)
        tmp = path.with_name(f".{path.name}.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        stale = self._act_file(i - self._ACT_KEEP)
        if stale.exists():
            stale.unlink()

    def load_activations(self, i: int):
        """Load this rank's activation shard saved after block ``i``.

        Returns ``(inps_shard, fp_inps_shard, indices)``; either tensor may be
        ``None`` when the algorithm did not use it.
        """
        blob = torch.load(self._act_file(i), map_location="cpu", weights_only=False)
        return blob["inps"], blob["fp_inps"], blob["indices"]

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
        weight_map: dict[str, str] = {}
        for idx, (tmp_name, keys) in enumerate(self._shards):
            final = (
                "model.safetensors"
                if n == 1
                else f"model-{idx + 1:05d}-of-{n:05d}.safetensors"
            )
            os.replace(self.out_dir / tmp_name, self.out_dir / final)
            for k in keys:
                weight_map[k] = final
        if n > 1:
            index = {"metadata": {"total_size": self._total_bytes}, "weight_map": weight_map}
            (self.out_dir / "model.safetensors.index.json").write_text(
                json.dumps(index, indent=2), encoding="utf-8"
            )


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


def save_rotated_non_block(
    model: nn.Module,
    save_dir: str | Path,
    loader: ShardedSafetensorsLoader,
) -> Path:
    """Persist rotated embed / norm / lm_head (everything outside decoder blocks).

    ``assemble_hf_checkpoint`` prefers this file over the source checkpoint for
    matching keys so streaming rotation survives export.
    """
    from auto_quant.modeling.analyzer import ModelAnalyzer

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
    path = save_dir / "non_block.pt"
    tmp = save_dir / ".non_block.pt.tmp"
    torch.save({"state_dict": state}, tmp)
    os.replace(tmp, path)
    logger.info("Saved rotated non-block tensors (%d) -> %s", len(state), path)
    return path


def assemble_hf_checkpoint(
    model_path: str | Path,
    layers_dir: str | Path,
    out_dir: str | Path,
    max_shard_bytes: int = 4 * 1024**3,
) -> None:
    """Assemble the final HF checkpoint from the incremental layer checkpoints.

    Streams one layer at a time: quantized blocks come from
    ``layers/layer_XXXX.pt`` (per-expert weights re-fused into the checkpoint's
    stacked format); every other tensor (embeddings, norm, lm_head, vision /
    MTP towers of multimodal checkpoints, ...) is copied from ``non_block.pt``
    when present (rotated embed/head), otherwise verbatim from the source shards.
    Aux files (config/tokenizer/...) are copied as-is.
    """
    model_path = Path(model_path)
    layers_dir = Path(layers_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = ShardedSafetensorsLoader(model_path)
    layer_files = sorted(layers_dir.glob("layer_*.pt"))
    if not layer_files:
        raise FileNotFoundError(f"No incremental layer checkpoints under {layers_dir}.")
    logger.info("Assembling HF checkpoint from %d layer checkpoint(s) -> %s", len(layer_files), out_dir)

    writer = _ShardWriter(out_dir, max_shard_bytes=max_shard_bytes)
    emitted: set[str] = set()
    quantizers: dict = {}
    for f in layer_files:
        blob = torch.load(f, map_location="cpu", weights_only=False)
        entries = _refuse_layer_entries(
            loader, blob["layer_index"], blob["state_dict"],
            block_prefix=blob.get("block_prefix", "model.layers"),
        )
        for key, tensor in entries.items():
            writer.add(key, tensor)
            emitted.add(key)
        quantizers.update(blob.get("quantizers", {}))
        del blob, entries

    non_block_path = layers_dir / "non_block.pt"
    non_block: dict[str, torch.Tensor] = {}
    if non_block_path.is_file():
        non_block = torch.load(non_block_path, map_location="cpu", weights_only=False)["state_dict"]
        logger.info("Using rotated non-block tensors from %s (%d keys)", non_block_path, len(non_block))

    resolved_non_block: dict[str, torch.Tensor] = {}
    for key, tensor in non_block.items():
        resolved_non_block.setdefault(loader.resolve(key) or key, tensor)
    # Exact checkpoint keys take precedence over aliases that resolve to them.
    resolved_non_block.update(non_block)

    for key in loader.weight_map:
        if key in emitted:
            continue
        if key in resolved_non_block:
            writer.add(key, resolved_non_block[key])
            emitted.add(key)
            continue
        writer.add(key, loader.load(key, device="cpu"))

    # Untied lm_head (or other extras) present only in non_block.
    for key, tensor in non_block.items():
        if key in emitted:
            continue
        resolved = loader.resolve(key) or key
        if resolved in emitted:
            continue
        if resolved in loader.weight_map or key.endswith("lm_head.weight"):
            writer.add(resolved if resolved in loader.weight_map else key, tensor)
            emitted.add(resolved)

    writer.finalize()
    loader.close()

    if quantizers:
        torch.save(quantizers, out_dir / "quantizers.pt")

    for item in model_path.iterdir():
        if not item.is_file():
            continue
        if item.name.endswith(_AUX_SKIP_SUFFIXES) or item.name == "model.safetensors.index.json":
            continue
        target = out_dir / item.name
        if target.resolve() == item.resolve():
            continue
        shutil.copy2(item, target)
    logger.info("Assembled quantized HF checkpoint at %s", out_dir)
