"""Block-wise PTQ driver.

Runs the calibration / quantization loop (GPTQ / GPTAQ / RTN) on top of a
generic :class:`~auto_quant.modeling.analyzer.ModelAnalyzer`, keeping the
per-block math architecture-generic (dense + MoE).
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace
from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn

from auto_quant.kernels.gptaq import GPTAQ
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.hessian import cleanup_memory, configure_hessian_device
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import (
    FPInputsCache,
    GPTQReQuant,
    _execute_gptq_phase1_shape_batched,
    _execute_requant_jobs,
    requant_layer,
)
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.utils import distributed as dp
from auto_quant.utils.logging import get_progress_bar

logger = logging.getLogger("auto_quant")


def _act_quant_active(config) -> bool:
    return int(getattr(config, "a_bits", 16)) < 16 or int(getattr(config, "v_bits", 16)) < 16


def _install_act_quant(layer: nn.Module, config) -> int:
    """Wrap the block like GPTQ_plus ``add_actquant`` + ``configure_actquant_from_args``."""
    if not _act_quant_active(config):
        return 0
    from auto_quant.algorithms.quantization.act import (
        configure_block_actquant,
        wrap_block_actquant,
    )

    n = wrap_block_actquant(layer)
    configure_block_actquant(
        layer,
        a_bits=int(getattr(config, "a_bits", 16)),
        a_asym=bool(getattr(config, "a_asym", True)),
        a_clip_ratio=float(getattr(config, "a_clip_ratio", 0.9)),
        a_groupsize=int(getattr(config, "a_groupsize", -1)),
        v_bits=int(getattr(config, "v_bits", 16)),
        v_asym=bool(getattr(config, "v_asym", False)),
        v_clip_ratio=float(getattr(config, "v_clip_ratio", 1.0)),
        v_groupsize=int(getattr(config, "v_groupsize", -1)),
    )
    return n


def _remove_act_quant(layer: nn.Module) -> None:
    """Drop ActQuant wrappers before the block is saved as a plain HF layer."""
    from auto_quant.algorithms.quantization.act import unwrap_block_actquant

    unwrap_block_actquant(layer)


def _resolve_device(device) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _parse_device_map(device_map):
    """Parse ``device_map`` into ``(gpu_devices, offload)``.

    Accepted forms:
      * ``"0,1,2,3"`` / ``[0,1]`` / ``"cuda:0,cuda:1"`` -> those GPUs
      * ``"auto"``  -> every visible CUDA device
      * a form containing ``"cpu"`` / ``"offload"`` -> CPU-offload streaming
    """
    if isinstance(device_map, (list, tuple)):
        items = [str(x).strip() for x in device_map]
    else:
        items = [s.strip() for s in str(device_map).replace(" ", "").split(",")]

    offload = False
    devices: list[torch.device] = []
    for it in items:
        if it in ("", None):
            continue
        if it in ("cpu", "offload"):
            offload = True
        elif it == "auto":
            devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        elif it.isdigit():
            devices.append(torch.device(f"cuda:{it}"))
        else:
            devices.append(torch.device(it))
    if not devices:
        devices = [torch.device("cuda:0" if torch.cuda.is_available() else "cpu")]
    return devices, offload


class _Placement:
    """Per-block device plan for the block-wise driver.

    ``compute[i]``  : device block *i* is quantized on (Hessians + GPTQ math).
    ``home[i]``     : device block *i* resides on between quant steps
                      (a GPU for *spread*, CPU for *offload*).
    ``primary``     : device for the pre-block modules + the block-0 input capture.
    ``inps_device`` : where the streamed activations live between blocks.

    Because block-wise GPTQ is sequential (block i's quantized output feeds block
    i+1), multi-GPU only changes *where tensors live*, not the math order. On
    identical GPUs the per-block CUDA kernels are bit-identical, so results match
    the single-GPU path exactly (verified in tests).
    """

    def __init__(self, compute, home, primary, inps_device, mode):
        self.compute = compute
        self.home = home
        self.primary = primary
        self.inps_device = inps_device
        self.mode = mode


def _resolve_acts_device(pref, primary: torch.device, *, multi_or_offload: bool) -> torch.device:
    """Resolve ``acts_device`` preference to a concrete ``torch.device``."""
    p = "auto" if pref is None else str(pref).strip().lower()
    if p in ("", "auto"):
        return torch.device("cpu") if multi_or_offload else primary
    if p == "cpu":
        return torch.device("cpu")
    if p in ("gpu", "cuda"):
        if primary.type == "cuda":
            return primary
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        raise ValueError("acts_device=cuda/gpu requested but CUDA is unavailable")
    return torch.device(pref)


def _plan_placement(n_layers, device, device_map, acts_device: str = "auto") -> _Placement:
    if not device_map:
        dev = _resolve_device(device)
        inps = _resolve_acts_device(acts_device, dev, multi_or_offload=False)
        return _Placement([dev] * n_layers, [dev] * n_layers, dev, inps, "single")

    devices, offload = _parse_device_map(device_map)
    primary = devices[0]
    cpu = torch.device("cpu")
    if offload or primary.type == "cpu":
        gpu = next((d for d in devices if d.type != "cpu"), primary)
        inps = _resolve_acts_device(acts_device, gpu, multi_or_offload=True)
        return _Placement([gpu] * n_layers, [cpu] * n_layers, gpu, inps, "offload")
    if len(devices) == 1:
        dev = devices[0]
        inps = _resolve_acts_device(acts_device, dev, multi_or_offload=False)
        return _Placement([dev] * n_layers, [dev] * n_layers, dev, inps, "single")
    home = [devices[i % len(devices)] for i in range(n_layers)]
    inps = _resolve_acts_device(acts_device, primary, multi_or_offload=True)
    return _Placement(list(home), list(home), primary, inps, "spread")


def _to_dev(obj, dev):
    """Move tensors (recursively through tuples/lists/dicts) to ``dev``; pass through the rest.

    ``.to(same_device)`` returns the identical tensor (no copy), so the single-device
    path is unaffected.
    """
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_to_dev(o, dev) for o in obj)
    if isinstance(obj, list):
        return [_to_dev(o, dev) for o in obj]
    if isinstance(obj, dict):
        return {k: _to_dev(v, dev) for k, v in obj.items()}
    return obj


def _apply_placement(analyzer, plan: _Placement, layers) -> None:
    """Move pre-block modules to ``primary`` and each block to its ``home`` device."""
    for module in analyzer.get_pre_block_modules():
        module.to(plan.primary)
    for i, layer in enumerate(layers):
        layer.to(plan.home[i])


def _group_size(config) -> int:
    gs = getattr(config, "group_size", -1)
    if gs is None or gs <= 0:
        return -1
    return gs


def _maybe_rotate(model, config, device, device_map=None, calib_batches=None) -> None:
    rotation = getattr(config, "rotation", None)
    if rotation is None or not getattr(rotation, "enabled", False):
        return
    from auto_quant.algorithms.transforms.rotation.transform import RotationTransform

    # ``device`` is the primary compute GPU. When ``device_map`` names several
    # GPUs the rotation spreads its (independent) per-block matmuls across them,
    # each block staged to a GPU for its fp64 rotation and returned to its home
    # device, so a CPU-resident multi-GPU model is rotated without fitting the
    # whole model in one GPU. Results are bit-identical to the single-GPU path.
    gpus = None
    if device_map is not None:
        devs, _offload = _parse_device_map(device_map)
        gpus = [d for d in devs if d.type == "cuda"]
    mode = getattr(rotation, "mode", "quarot")
    logger.info(
        "Applying %s rotation before quantization (compute=%s, gpus=%s).",
        mode,
        device,
        [str(g) for g in gpus] if gpus else "1",
    )
    RotationTransform(rotation).apply(
        model,
        device=device,
        compute_devices=gpus,
        calib_batches=calib_batches,
    )


_STANDARD_ATTN_ATTRS = {None, "self_attn", "attn", "attention", "self_attention"}


def _hybrid_reason(analyzer) -> Optional[str]:
    """Return a human-readable reason if the decoder is hybrid / non-standard-attn.

    A homogeneous full-attention stack returns ``None`` (block-0 forward kwargs can
    be replayed for every block). Hybrid decoders (Qwen3.5-MoE: interleaved
    linear/SSM GatedDeltaNet + full attention) return a description of *why* they
    need per-layer-type forward kwargs.
    """
    import torch.nn as _nn

    layers = analyzer.get_layers()
    if not layers:
        return None
    attn_attrs = set()
    has_conv = False
    for block in layers:
        attr, mod = analyzer.get_attn_module(block)
        attn_attrs.add(attr)
        if mod is not None and any(isinstance(m, _nn.Conv1d) for m in mod.modules()):
            has_conv = True

    if len([a for a in attn_attrs if a is not None]) > 1:
        return f"heterogeneous attention modules across blocks ({sorted(str(a) for a in attn_attrs)})"
    non_std = [a for a in attn_attrs if a not in _STANDARD_ATTN_ATTRS]
    if non_std:
        return f"non-standard attention module '{non_std[0]}' (linear/SSM attention)"
    if has_conv:
        return "convolutional SSM / linear-attention layers present"
    layer_types = getattr(analyzer.text_config, "layer_types", None)
    if layer_types and len(set(layer_types)) > 1:
        return f"mixed config.layer_types ({sorted(set(layer_types))})"
    return None


def _block_layer_types(analyzer) -> list[str]:
    """Per-block layer-type key (e.g. ``'linear_attention'`` / ``'full_attention'``).

    Prefers the block's own ``layer_type`` attr (Qwen3.5-MoE), then
    ``config.layer_types[i]``, then the attention module attr name.
    """
    layers = analyzer.get_layers()
    cfg_types = getattr(analyzer.text_config, "layer_types", None)
    types: list[str] = []
    for i, block in enumerate(layers):
        t = getattr(block, "layer_type", None)
        if t is None and cfg_types is not None and i < len(cfg_types):
            t = cfg_types[i]
        if t is None:
            attr, _ = analyzer.get_attn_module(block)
            t = str(attr)
        types.append(str(t))
    return types


@torch.no_grad()
def _capture_per_type_kwargs(model, analyzer, batch, dev, layer_types):
    """Capture the per-layer-type ``attention_mask`` (+ shared forward kwargs).

    Runs ONE forward on a single calibration sample with ``use_cache=False``,
    hooking the first block of each distinct layer type. All full-attention blocks
    share one causal mask and all linear/SSM blocks share one mask (``None`` for
    unpadded calibration), so capturing one block per type is sufficient. The
    forward stops at the last needed block, so only that prefix is materialized on
    ``dev`` (e.g. blocks 0..3 for Qwen3.5-MoE with ``full_attention_interval=4``).

    Returns ``(per_type_mask, shared_kwargs, extra_args)`` where ``shared_kwargs``
    excludes ``attention_mask`` (swapped in per block).
    """
    layers = analyzer.get_layers()
    first_of_type: dict[str, int] = {}
    for i, t in enumerate(layer_types):
        first_of_type.setdefault(t, i)
    last = max(first_of_type.values())

    orig_device = next(model.parameters()).device
    for module in analyzer.get_pre_block_modules():
        module.to(dev)
    for i in range(last + 1):
        layers[i] = layers[i].to(dev)

    per_type: dict[str, object] = {}
    shared: dict[str, object] = {}
    box: dict[str, tuple] = {}

    def _make(idx, t):
        def _pre(_mod, args, kwargs):
            per_type[t] = kwargs.get("attention_mask")
            if not shared:
                shared.update({k: v for k, v in kwargs.items() if k != "attention_mask"})
                box["extra"] = tuple(args[1:])
            if idx == last:
                raise _StopForward
            return None

        return _pre

    handles = [layers[i].register_forward_pre_hook(_make(i, t), with_kwargs=True)
               for t, i in first_of_type.items()]
    try:
        model(batch.to(dev), use_cache=False)
    except _StopForward:
        pass
    finally:
        for h in handles:
            h.remove()
        for i in range(last + 1):
            layers[i] = layers[i].to(orig_device)
        for module in analyzer.get_pre_block_modules():
            module.to(orig_device)
        cleanup_memory()
    return per_type, shared, box.get("extra", ())


def _resize_batch_context(value, source_batch_size: int, batch_size: int):
    """Slice captured per-batch forward context for a smaller final batch."""
    if torch.is_tensor(value):
        if value.ndim > 0 and value.shape[0] == source_batch_size:
            return value[:batch_size]
        return value
    if isinstance(value, tuple):
        return tuple(
            _resize_batch_context(item, source_batch_size, batch_size) for item in value
        )
    if isinstance(value, list):
        return [
            _resize_batch_context(item, source_batch_size, batch_size) for item in value
        ]
    if isinstance(value, dict):
        return {
            key: _resize_batch_context(item, source_batch_size, batch_size)
            for key, item in value.items()
        }
    return value


class _BlockContext:
    """Per-block forward kwargs for the calibration re-forwards.

    * Homogeneous full-attention: a single shared block-0 context, returned
      unchanged (bit-identical to the legacy path).
    * Hybrid decoder: swaps the per-layer-type ``attention_mask`` (full-attention
      causal mask vs linear/SSM mask) while keeping ``position_embeddings`` /
      ``position_ids`` shared.
    """

    def __init__(
        self,
        extra_args,
        kwargs,
        per_type=None,
        layer_types=None,
        batch_size=1,
    ):
        self.extra_args = extra_args
        self._kwargs = kwargs
        self.batch_size = batch_size
        self._per_type = per_type
        self._layer_types = layer_types
        self.hybrid = per_type is not None

    def kwargs(self, i):
        if not self.hybrid:
            return self._kwargs
        kw = dict(self._kwargs)
        kw["attention_mask"] = self._per_type.get(self._layer_types[i])
        return kw

    def resized(self, i, batch_size):
        return (
            _resize_batch_context(self.extra_args, self.batch_size, batch_size),
            _resize_batch_context(self.kwargs(i), self.batch_size, batch_size),
        )


def _build_block_context(
    model,
    analyzer,
    batches,
    device,
    extra_args,
    kwargs,
    disk_ctx=None,
) -> _BlockContext:
    """Build shared or per-layer-type kwargs for calibration re-forwards."""
    reason = _hybrid_reason(analyzer)
    batch_size = batches[0].shape[0]
    if reason is None:
        return _BlockContext(extra_args, kwargs, batch_size=batch_size)

    layer_types = _block_layer_types(analyzer)
    if disk_ctx is not None:
        first_of_type: dict[str, int] = {}
        for layer_idx, layer_type in enumerate(layer_types):
            first_of_type.setdefault(layer_type, layer_idx)
        layers = analyzer.get_layers()
        for layer_idx in range(max(first_of_type.values()) + 1):
            disk_ctx.load_block(layers, layer_idx, device)

    per_type, shared_kwargs, captured_args = _capture_per_type_kwargs(
        model,
        analyzer,
        batches[0],
        device,
        layer_types,
    )
    logger.info(
        "Hybrid decoder detected (%s); using per-layer-type calibration "
        "kwargs (types: %s).",
        reason,
        sorted(set(layer_types)),
    )
    return _BlockContext(
        captured_args,
        shared_kwargs,
        per_type,
        layer_types,
        batch_size=batch_size,
    )


def _warn_fused_experts(analyzer) -> None:
    layers = analyzer.get_layers()
    if len(layers) == 0:
        return
    fused = analyzer.find_fused_expert_params(layers[0])
    if fused:
        logger.warning(
            "Detected %d fused MoE expert weight(s) in each block (e.g. %s). These are "
            "packed multi-expert tensors with no per-expert nn.Linear, so they are left "
            "in full precision. Unfuse them before quantizing via "
            "auto_quant.modeling.moe_unfuse.patch_fused_moe_loading(model_path) (call it "
            "BEFORE from_pretrained) or unfuse_loaded_experts(model) -- scripts/"
            "run_quantization.py wires this automatically. Unfusing is only available for "
            "supported architectures (Qwen3-MoE, GLM-4-MoE, DeepSeek-V3, "
            "Ernie-4.5-MoE, Qwen3-Next, GPT-OSS, Llama4, ...).",
            len(fused),
            ", ".join(sorted(fused)[:3]),
        )


def _skip(name: str, config) -> bool:
    if "lm_head" in name:
        return True
    # Qwen3.5 multi-token head stays full precision and is exported as ``mtp.*``.
    if name.startswith("mtp.") or ".mtp." in name:
        return True
    # MoE router / gating linears (e.g. ``mlp.gate``, ``block_sparse_moe.gate``,
    # Qwen2-MoE ``mlp.shared_expert_gate``) are tiny and accuracy-critical; keep
    # them in full precision like the reference recipes do.
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("gate", "router", "shared_expert_gate"):
        return True
    return any(skip in name for skip in getattr(config, "ignore_layers", ()))


def _fp_cache_names(sequential: Sequence[Sequence[str]]) -> list[str]:
    """Linears whose full-precision inputs are consumed by dXXT.

    Routed experts deliberately use H-only ReQuant/GPTQ because FP and quantized
    routing may select different token subsets, so caching their FP inputs is
    both unused and expensive.
    """
    return [
        name
        for group in sequential
        for name in group
        if ".experts." not in name
    ]


def _capture_fp_block_inputs(
    layer: nn.Module,
    linears: dict[str, nn.Module],
    sequential: Sequence[Sequence[str]],
    fp_inps: torch.Tensor,
    input_indices: Sequence[int],
    ctx: _BlockContext,
    layer_idx: int,
    compute_device: torch.device,
    cache_device: torch.device,
) -> FPInputsCache:
    """Advance FP activations while caching inputs consumed by dXXT."""
    cache = FPInputsCache(
        sequential,
        device=cache_device,
        names=_fp_cache_names(sequential),
    )
    cache.add_hook(linears)
    try:
        _forward_calibration_batches(
            layer,
            fp_inps,
            input_indices,
            ctx,
            layer_idx,
            compute_device,
            update=True,
        )
    finally:
        cache.clear_hook()
    return cache


def _clone_requant_fp_weights(
    full: dict[str, nn.Module],
    layer_idx: int,
    config,
    dpc: dp.DPContext,
    expert_parallel_solve: bool,
    keep_all: Optional[Callable[[str], bool]] = None,
) -> dict[str, torch.Tensor]:
    """Clone only weights this rank will use as ReQuant FP anchors.

    ``keep_all(name)`` marks linears every rank clones even under expert-parallel
    solve.
    """
    fp_weights = {}
    for name, module in full.items():
        if _skip(name, config):
            continue
        if (
            expert_parallel_solve
            and dpc.owner_for_linear(name) != dpc.rank
            and not (keep_all is not None and keep_all(name))
        ):
            continue
        key = f"model.layers.{layer_idx}.{name}"
        fp_weights[key] = module.weight.data.to(dtype=torch.float32, copy=True)
    return fp_weights


def _solve_group_owner(names: Sequence[str], dpc: dp.DPContext) -> int:
    """Assign a sequential group to one rank, preferring its routed expert id."""
    routed_name = next((name for name in names if ".experts." in name), None)
    return dpc.owner_for_linear(routed_name or names[0])


class _Catcher(nn.Module):
    """Captures the input (and forward kwargs) of the first decoder block."""

    def __init__(self, module, store):
        super().__init__()
        self.module = module
        self._store = store
        if hasattr(module, "attention_type"):
            self.attention_type = module.attention_type

    def forward(self, *args, **kwargs):
        if args:
            hidden = args[0]
            rest = args[1:]
        else:
            hidden = kwargs.pop("hidden_states")
            rest = ()
        idx = self._store["i"]
        next_idx = idx + hidden.shape[0]
        self._store["inps"][idx:next_idx] = hidden.to(self._store["dst"])
        self._store["i"] = next_idx
        if not self._store["context_captured"]:
            self._store["args"] = rest
            self._store["kwargs"] = kwargs
            self._store["context_captured"] = True
        raise _StopForward


class _StopForward(Exception):
    pass


@torch.no_grad()
def _capture_block_inputs(model, analyzer, batches, seqlen, dev, inps_device=None):
    """Capture block-0 inputs (+ forward kwargs) on ``dev``.

    ``inps_device`` is where the captured activations are stored (defaults to
    ``dev``; the multi-GPU / offload paths stage them on CPU). The forward kwargs
    (position_ids, position_embeddings, attention_mask, ...) are kept on ``dev``
    as captured and re-homed per block later by :func:`_run_block`.
    """
    if inps_device is None:
        inps_device = dev
    layers = analyzer.get_layers()
    orig_device = next(model.parameters()).device
    for module in analyzer.get_pre_block_modules():
        module.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    nsamples = sum(batch.shape[0] for batch in batches)
    hidden_size = analyzer.hidden_size
    inps = torch.zeros(
        (nsamples, seqlen, hidden_size), dtype=dtype, device=inps_device
    )
    store = {
        "i": 0,
        "inps": inps,
        "args": (),
        "kwargs": {},
        "dst": inps_device,
        "context_captured": False,
    }

    layers[0] = _Catcher(layers[0], store)
    for batch in batches:
        try:
            model(batch.to(dev))
        except _StopForward:
            pass
    layers[0] = layers[0].module
    layers[0] = layers[0].to(orig_device)
    for module in analyzer.get_pre_block_modules():
        module.to(orig_device)
    cleanup_memory()
    return inps, store["args"], store["kwargs"]


def _run_block(layer, hidden, extra_args, kwargs, dev):
    # Re-home the captured forward context onto this block's device (needed when
    # blocks are spread across GPUs; a no-op copy-free move on the single-GPU path).
    extra_args = _to_dev(extra_args, dev)
    kwargs = _to_dev(kwargs, dev)
    if hidden.dim() == 2:
        hidden = hidden.unsqueeze(0)
    return layer(hidden.to(dev), *extra_args, **kwargs)[0]


def _iter_index_batches(indices: Sequence[int], batch_size: int):
    indices = list(indices)
    for start in range(0, len(indices), batch_size):
        yield indices[start : start + batch_size]


def _forward_calibration_batches(
    layer,
    activations,
    input_indices,
    ctx,
    layer_idx,
    dev,
    *,
    update=False,
):
    """Forward one rank's calibration shard in configured-size batches."""
    for indices in _iter_index_batches(input_indices, ctx.batch_size):
        extra_args, kwargs = ctx.resized(layer_idx, len(indices))
        output = _run_block(layer, activations[indices], extra_args, kwargs, dev)
        if update:
            activations[indices] = output.to(activations.device)


def _make_quantizer(config, *, weight_groupsize: int = -1) -> WeightQuantizer:
    """Build a per-channel :class:`WeightQuantizer` from ``config``.

    Args:
        config: Quantization config (``bits``, ``sym``, ``clip_scale_search``, …).
        weight_groupsize: Group size for group-wise scale search; ``-1`` means
            per-channel (same as ``QuantConfig.group_size <= 0``).

    Returns:
        A configured but not-yet-fitted quantizer (call ``find_params`` next).
    """
    q = WeightQuantizer()
    q.configure(
        config.bits,
        perchannel=True,
        sym=config.sym,
        clip_scale_search=bool(getattr(config, "clip_scale_search", True)),
        weight_groupsize=weight_groupsize,
        clip_scale_search_chunk=int(getattr(config, "clip_scale_search_chunk", 16)),
    )
    return q


def _fasterquant(
    wrapper,
    config,
    *,
    defer_requant: bool = False,
    linear_name: str = "",
):
    common = dict(
        blocksize=getattr(config, "block_size", 128),
        percdamp=getattr(config, "damp_percent", 0.01),
        groupsize=_group_size(config),
        actorder=getattr(config, "act_order", False),
        static_groups=getattr(config, "static_groups", False),
    )
    # Match ReQuant's GPTQ launcher: static_groups tracks act_order. No-op
    # when group_size=-1; required when grouped + act_order.
    common["static_groups"] = bool(
        common["static_groups"] or common["actorder"]
    )
    use_requant = bool(getattr(config, "use_requant", False))
    if isinstance(wrapper, GPTQReQuant) or (
        isinstance(wrapper, GPTQ) and use_requant
    ):
        rq = config.requant
        kwargs = dict(
            **common,
            requant_sweeps=rq.num_sweeps,
            requant_candidates=rq.num_candidates,
            requant_anchor_lambda=rq.lambda_anchor,
            requant_beta=rq.beta,
            requant_min_gain_eps=rq.min_gain_eps,
            requant_early_stop_consecutive_cols=rq.early_stop_consecutive_cols,
            defer_requant=defer_requant,
            linear_name=linear_name,
        )
        if isinstance(wrapper, GPTQReQuant):
            kwargs["alpha"] = getattr(config, "alpha", 0.25)
        wrapper.fasterquant(**kwargs)
    elif isinstance(wrapper, GPTAQ):
        wrapper.fasterquant(**common, alpha=getattr(config, "alpha", 0.25))
    else:
        wrapper.fasterquant(**common)


def _is_routed_expert_group(names: Sequence[str]) -> bool:
    return any(".experts." in n for n in names)


def _partition_sequential_groups(sequential: Sequence[Sequence[str]]):
    """Yield ``('serial', [group])`` or ``('expert_batch', [group, ...])``.

    Consecutive routed-expert groups are batched so their Hessians can be
    collected in one forward and owned solves can run with
    ``solve_intra_parallel``. Non-expert groups stay strictly serial.
    """
    batch: list[list[str]] = []
    for names in sequential:
        if _is_routed_expert_group(names):
            batch.append(list(names))
            continue
        if batch:
            yield "expert_batch", batch
            batch = []
        yield "serial", [list(names)]
    if batch:
        yield "expert_batch", batch


def _run_owned_fasterquant_parallel(
    owned_groups: Sequence[tuple[Sequence[str], dict]],
    *,
    config,
    workers: int,
    device: torch.device,
    defer_requant: bool = False,
) -> None:
    """Solve owned GPTQ-family groups on this rank.

    Preferred path for MoE experts: shape-batched Phase-1 (stack same-shaped
    linears on a batch dim, like ReQuant Phase-2). Falls back to ThreadPool +
    CUDA streams when shape-batching is unsupported (act-order / GPTAQ P / …).
    """
    if not owned_groups:
        return
    device = torch.device(device)
    flat: list[tuple[str, object]] = []
    for names, wrappers in owned_groups:
        for name in names:
            flat.append((name, wrappers[name]))

    # Shape-batched GPTQ Phase-1 (matrix parallel / batch-dim), same idea as
    # ReQuant's ``requant_from_config_batched``.
    if all(isinstance(wr, GPTQReQuant) for _n, wr in flat):
        if _execute_gptq_phase1_shape_batched(
            flat,  # type: ignore[arg-type]
            config=config,
            defer_requant=defer_requant,
            workers=workers,
            device=device,
        ):
            return
        if bool(getattr(config, "act_order", False)):
            logger.warning(
                "gptq Phase-1 shape-batch skipped because act_order=True; "
                "falling back to ThreadPool/serial. Use --no-act-order or "
                "quant.act_order=false to enable MoE same-shape expert batching."
            )

    resolved = dp.resolve_solve_intra_parallel(workers, len(owned_groups), cap=16)

    def _solve_group(names, wrappers):
        for name in names:
            _fasterquant(
                wrappers[name],
                config,
                defer_requant=defer_requant,
                linear_name=name,
            )

    if resolved <= 1 or len(owned_groups) <= 1:
        for names, wrappers in owned_groups:
            _solve_group(names, wrappers)
        return

    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.synchronize(device)
        streams = [torch.cuda.Stream(device=device) for _ in range(resolved)]
        current = torch.cuda.current_stream(device)
        for stream in streams:
            stream.wait_stream(current)
    else:
        streams = [None] * resolved

    def _worker(item, stream):
        names, wrappers = item
        if use_cuda:
            with torch.cuda.device(device), torch.cuda.stream(stream), torch.no_grad():
                _solve_group(names, wrappers)
        else:
            with torch.no_grad():
                _solve_group(names, wrappers)

    logger.info(
        "gptq Phase-1 intra-rank parallel (fallback): %d expert groups, "
        "%d workers on %s",
        len(owned_groups),
        resolved,
        device,
    )
    with ThreadPoolExecutor(max_workers=resolved) as pool:
        futures = {
            pool.submit(_worker, owned_groups[i], streams[i % resolved]): owned_groups[i][0]
            for i in range(len(owned_groups))
        }
        for fut in as_completed(futures):
            names = futures[fut]
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"solve_intra_parallel failed for group {list(names)}: {exc}"
                ) from exc
    if use_cuda:
        torch.cuda.synchronize(device)


def _collect_pending_requant_jobs(
    owned_groups: Sequence[tuple[Sequence[str], dict]],
) -> list:
    jobs = []
    for names, wrappers in owned_groups:
        for name in names:
            wrapper = wrappers.get(name)
            if wrapper is None or not hasattr(wrapper, "take_pending_requant_job"):
                continue
            job = wrapper.take_pending_requant_job()
            if job is not None:
                if not job.name:
                    job.name = name
                jobs.append(job)
    return jobs


def _free_group_wrappers(wrappers: dict, *, empty_cache: bool = False) -> None:
    for wrapper in wrappers.values():
        if isinstance(wrapper, GPTQReQuant):
            wrapper.free(empty_cache=False)
        elif hasattr(wrapper, "free"):
            wrapper.free()
        else:
            wrapper.H = None
            if hasattr(wrapper, "dXXT"):
                wrapper.dXXT = None
    if empty_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _assert_disk_ctx_supported(config, disk_ctx) -> None:
    if disk_ctx is None:
        return
    # Rotation is supported via StreamingRotation (rotate-on-hydrate). SpinQuant
    # still requires a fully materialised model.
    rotation = getattr(config, "rotation", None)
    if (
        rotation is not None
        and getattr(rotation, "enabled", False)
        and getattr(rotation, "mode", "quarot") == "spinquant"
    ):
        raise NotImplementedError(
            "disk-layerwise streaming does not support SpinQuant rotation; "
            "use mode='quarot' or disable disk-layerwise."
        )


def _setup_streaming_rotation(model, config, device, disk_ctx) -> None:
    """Attach StreamingRotation to ``disk_ctx`` and rotate non-block modules."""
    rotation = getattr(config, "rotation", None)
    if rotation is None or not getattr(rotation, "enabled", False):
        return
    if disk_ctx is None:
        return
    if getattr(disk_ctx, "streaming_rotation", None) is not None:
        return
    from auto_quant.algorithms.transforms.rotation.transform import StreamingRotation
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from auto_quant.modeling.disk_layerwise import save_rotated_non_block

    analyzer = ModelAnalyzer(model)
    if not analyzer.supports_rotation():
        raise NotImplementedError(
            "Rotation currently supports RMSNorm causal LMs with the Llama/Qwen "
            "layout; this model is not supported under disk-layerwise streaming."
        )
    stream = StreamingRotation(analyzer, rotation, seed=rotation.seed)
    stream.apply_non_block(device)
    disk_ctx.streaming_rotation = stream
    if disk_ctx.save_dir is not None and dp.is_main():
        save_rotated_non_block(model, disk_ctx.save_dir, disk_ctx.loader)
    logger.info("disk-layerwise: streaming QuaRot rotation enabled (rotate-on-hydrate).")


def _restore_inps(disk_ctx, start_layer, inps, fp_inps, local_js) -> None:
    """Overwrite this rank's activation shard from the saved resume checkpoint.

    The block-0 capture already populated ``inps`` for kwargs; here we replace
    this rank's samples with the activations that fed block ``start_layer`` on
    the interrupted run so quantization continues bit-for-bit from there.
    """
    saved_inps, saved_fp, saved_idx = disk_ctx.load_activations(start_layer - 1)
    if list(saved_idx) != list(local_js):
        raise RuntimeError(
            "disk-layerwise resume: saved activation shard (rank %d) covers %d "
            "samples but this run expects %d; resume requires the same "
            "world size and calibration set."
            % (disk_ctx.rank, len(saved_idx), len(local_js))
        )
    if saved_inps is not None:
        inps[local_js] = saved_inps.to(inps.dtype).to(inps.device)
    if fp_inps is not None and saved_fp is not None:
        fp_inps[local_js] = saved_fp.to(fp_inps.dtype).to(fp_inps.device)


@torch.no_grad()
def run_gptq_family(
    model,
    config,
    batches,
    *,
    device=None,
    seqlen=2048,
    device_map=None,
    disk_ctx=None,
    acts_device: str = "auto",
    hessian_device: str = "auto",
    expert_parallel_solve: str = "false",
    solve_intra_parallel: int = 1,
):
    """GPTQ / GPTAQ / GPTQ+ReQuant / GPTAQ+ReQuant block-wise driver.

    ``device_map`` enables multi-GPU / CPU-offload quantization (see
    :func:`_plan_placement`).  It only changes where blocks/activations live, not
    the per-block math, so results are identical to the single-GPU path.

    ``acts_device`` / ``hessian_device``: ``auto`` | ``cpu`` | ``cuda`` (or ``gpu``).

    ``expert_parallel_solve`` assigns each sequential group to one rank under
    torchrun and synchronizes its weights/quantizer state before the next group.

    ``solve_intra_parallel`` runs owned expert-group solves concurrently on this
    rank (threads + CUDA streams). Non-expert sequential groups stay serial.

    ``disk_ctx`` (a :class:`~auto_quant.modeling.disk_layerwise.DiskLayerwiseContext`)
    enables disk streaming: blocks start on the ``meta`` device, are hydrated from
    the source checkpoint right before quantization, saved to an incremental
    per-layer checkpoint right after, and released again.
    """
    _assert_disk_ctx_supported(config, disk_ctx)
    configure_hessian_device(hessian_device)
    analyzer = ModelAnalyzer(model)
    layers = analyzer.get_layers()
    plan = _plan_placement(len(layers), device, device_map, acts_device=acts_device)
    dev = plan.primary
    dpc = dp.DPContext.current()
    ep_solve = dp.expert_parallel_enabled(
        expert_parallel_solve,
        dpc.world_size,
    )
    # Phase-1: owned expert groups are independent and run between Hessian merge
    # and weight sync (no NCCL inside the solve), so intra-rank streams are safe
    # under EP. Forcing serial left each 4090 solving ~32 experts one-by-one and
    # sat at ~15% util. Phase-2 stays shape-batched (bit-exact, no ThreadPool).
    gptq_intra_workers = solve_intra_parallel
    gptq_requant_workers = solve_intra_parallel
    # Shape-batched Phase-1/2: auto = all same-shaped owned linears on this rank.
    phase1_auto = dp.resolve_solve_intra_parallel(
        gptq_intra_workers, 64, cap=None
    )
    phase2_auto = dp.resolve_solve_intra_parallel(
        gptq_requant_workers, 64, cap=None
    )
    if dp.is_main():
        logger.info(
            "Placement: mode=%s acts_device=%s hessian_device=%s "
            "expert_parallel_solve=%s (enabled=%s) solve_intra_parallel=%s "
            "(gptq_phase1_shape_batch_auto=%s gptq_phase2_shape_batch_auto=%s)",
            plan.mode,
            plan.inps_device,
            hessian_device,
            expert_parallel_solve,
            ep_solve,
            solve_intra_parallel,
            phase1_auto,
            phase2_auto,
        )
    if disk_ctx is None:
        _maybe_rotate(
            model, config, dev, device_map=device_map, calib_batches=batches
        )
    else:
        _setup_streaming_rotation(model, config, dev, disk_ctx)
    analyzer = ModelAnalyzer(model)
    _warn_fused_experts(analyzer)
    layers = analyzer.get_layers()
    if disk_ctx is None:
        _apply_placement(analyzer, plan, layers)

    use_requant = bool(getattr(config, "use_requant", False))
    use_phase1_dxxt = config.algorithm == "gptaq"
    collect_dxxt = use_phase1_dxxt or use_requant
    needs_fp = collect_dxxt

    use_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = False

    if disk_ctx is not None:
        disk_ctx.load_block(layers, 0, dev)
    inps, extra_args, kwargs = _capture_block_inputs(
        model, analyzer, batches, seqlen, dev, inps_device=plan.inps_device
    )
    ctx = _build_block_context(
        model,
        analyzer,
        batches,
        dev,
        extra_args,
        kwargs,
        disk_ctx,
    )
    nsamples = inps.shape[0]
    # Data-parallel sample shard for this rank (full range single-GPU). Each rank
    # accumulates a partial Hessian on its shard; the per-rank Hessians are merged
    # before the solve so weights match a single-GPU run and stay in sync.
    local_js = dpc.shard(nsamples)
    if dpc.enabled:
        logger.info(
            "DP rank %d/%d handling %d/%d calibration samples.",
            dpc.rank, dpc.world_size, len(local_js), nsamples,
        )
    fp_inps = inps.clone() if needs_fp else None

    n_layers = len(layers)
    start_layer = 0
    if disk_ctx is not None:
        start_layer = disk_ctx.plan_resume(n_layers, needs_activations=True)
        if start_layer > 0:
            _restore_inps(disk_ctx, start_layer, inps, fp_inps, local_js)
            disk_ctx.release_hydrated_below(layers, start_layer)
            cleanup_memory()

    quantizers = {}
    progress = get_progress_bar()
    progress.start()
    _task = progress.add_task(
        "Quantizing · %s%s" % (config.algorithm, "+ReQuant" if use_requant else ""),
        total=n_layers - start_layer,
    )
    for i in range(start_layer, n_layers):
        _t0 = time.time()
        dev = plan.compute[i]
        if disk_ctx is not None:
            layer = disk_ctx.load_block(layers, i, dev)
        else:
            layer = layers[i].to(dev)
        n_aq = _install_act_quant(layer, config)
        if n_aq and dpc.is_main and i == start_layer:
            logger.info(
                "ActQuant on %d linears (a_bits=%d a_asym=%s clip=%.3f v_bits=%d)",
                n_aq,
                int(getattr(config, "a_bits", 16)),
                bool(getattr(config, "a_asym", True)),
                float(getattr(config, "a_clip_ratio", 0.9)),
                int(getattr(config, "v_bits", 16)),
            )
        full = analyzer.find_block_linears(layer)
        sequential = analyzer.get_sequential_groups(layer)
        block_kwargs = ctx.kwargs(i)

        fp_cache = None
        if needs_fp:
            from auto_quant.algorithms.quantization.act import (
                disable_act_quant,
                enable_act_quant,
            )

            bits_config = disable_act_quant(layer) if n_aq else None
            fp_cache = _capture_fp_block_inputs(
                layer,
                full,
                sequential,
                fp_inps,
                local_js,
                ctx,
                i,
                dev,
                plan.inps_device,
            )
            if bits_config is not None:
                enable_act_quant(layer, bits_config)

        filtered_sequential = []
        for names in sequential:
            names = [n for n in names if not _skip(n, config) and full.get(n) is not None]
            if names:
                filtered_sequential.append(names)

        def _make_group_wrappers(names, *, routed_expert: bool):
            name_collect_dxxt = collect_dxxt and not routed_expert
            name_phase1_dxxt = use_phase1_dxxt and not routed_expert
            wrappers = {}
            for name in names:
                mod = full[name]
                # GPTQ+ReQuant keeps the GPTQ Phase-1 class so the ablation is
                # "same GPTQ, then requant". GPTAQ+ReQuant still uses GPTQReQuant
                # because Phase-1 needs the GPTAQ P correction.
                if name_phase1_dxxt and use_requant:
                    wrappers[name] = GPTQReQuant(
                        mod, use_dxxt=name_collect_dxxt, use_phase1_dxxt=True
                    )
                elif name_phase1_dxxt:
                    wrappers[name] = GPTAQ(mod)
                else:
                    wrappers[name] = GPTQ(mod, use_dxxt=name_collect_dxxt)
                wrappers[name].quantizer = _make_quantizer(config)
            first = names[0]
            # ReQuant DP shares one Hessian for the group (q/k/v, gate/up).
            shared = isinstance(wrappers[first], (GPTAQ, GPTQReQuant)) or (
                isinstance(wrappers[first], GPTQ)
                and getattr(wrappers[first], "use_dxxt", False)
            )
            if name_collect_dxxt and fp_cache is not None:
                for name in names:
                    cached = fp_cache.fp_cache.get(name)
                    if cached is not None and hasattr(wrappers[name], "fp_inp"):
                        wrappers[name].fp_inp = cached
            return wrappers, shared, name_collect_dxxt

        def _attach_hooks(names, wrappers, shared):
            def _hook(name):
                def tmp(_m, inp, out):
                    wrappers[name].add_batch(inp[0].data, out.data)

                return tmp

            from auto_quant.algorithms.quantization.act import unwrap_weight_module

            handles = []
            if shared:
                handles.append(
                    unwrap_weight_module(full[names[0]]).register_forward_hook(
                        _hook(names[0])
                    )
                )
            else:
                for name in names:
                    handles.append(
                        unwrap_weight_module(full[name]).register_forward_hook(
                            _hook(name)
                        )
                    )
            return handles

        def _merge_group_hessians(names, wrappers, shared, name_collect_dxxt):
            first = names[0]
            if shared:
                dpc.merge_hessian_(
                    wrappers[first].H,
                    getattr(wrappers[first], "dXXT", None) if name_collect_dxxt else None,
                    wrappers[first].nsamples,
                    device=dev,
                )
                for name in names:
                    if name == first:
                        continue
                    wrappers[name].H = wrappers[first].H
                    if hasattr(wrappers[name], "dXXT"):
                        wrappers[name].dXXT = getattr(wrappers[first], "dXXT", None)
            else:
                for name in names:
                    dpc.merge_hessian_(
                        wrappers[name].H,
                        getattr(wrappers[name], "dXXT", None)
                        if name_collect_dxxt
                        else None,
                        wrappers[name].nsamples,
                        device=dev,
                    )

        for kind, groups in _partition_sequential_groups(filtered_sequential):
            if kind == "serial":
                names = groups[0]
                routed_expert = _is_routed_expert_group(names)
                wrappers, shared, name_collect_dxxt = _make_group_wrappers(
                    names, routed_expert=routed_expert
                )
                handles = _attach_hooks(names, wrappers, shared)
                _forward_calibration_batches(layer, inps, local_js, ctx, i, dev)
                for h in handles:
                    h.remove()
                _merge_group_hessians(names, wrappers, shared, name_collect_dxxt)

                group_owner = _solve_group_owner(names, dpc)
                group_owners = {name: group_owner for name in names}
                group_qkeys = {}
                owned = (not ep_solve) or group_owner == dpc.rank
                for name in names:
                    q_key = f"model.layers.{i}.{name}"
                    group_qkeys[name] = q_key
                    quantizers[q_key] = wrappers[name].quantizer
                    if owned:
                        _fasterquant(
                            wrappers[name],
                            config,
                            defer_requant=use_requant,
                            linear_name=name,
                        )
                    else:
                        if hasattr(wrappers[name], "drop_solve_buffers"):
                            wrappers[name].drop_solve_buffers()
                        else:
                            wrappers[name].H = None
                            if hasattr(wrappers[name], "dXXT"):
                                wrappers[name].dXXT = None

                if ep_solve:
                    # With ReQuant, skip Phase-1 weight traffic (Phase-2 overwrites);
                    # still sync quantizer. Without ReQuant, sync both once.
                    dpc.sync_solved_state_(
                        full,
                        names,
                        group_owners,
                        quantizers=quantizers,
                        qkeys_by_name=group_qkeys,
                        include_weight=not use_requant,
                        include_quantizer=True,
                        device=dev,
                        label=f"layer{i}.gptq-p1",
                    )

                if use_requant:
                    jobs = _collect_pending_requant_jobs([(names, wrappers)]) if owned else []
                    if jobs:
                        _execute_requant_jobs(
                            jobs, workers=gptq_requant_workers, device=dev
                        )
                if use_requant and ep_solve:
                    dpc.sync_solved_state_(
                        full,
                        names,
                        group_owners,
                        include_weight=True,
                        include_quantizer=False,
                        device=dev,
                        label=f"layer{i}.gptq-p2",
                    )

                _free_group_wrappers(wrappers, empty_cache=False)
                continue

            # expert_batch: one forward collects H for every routed expert group,
            # then owned groups run Phase-1 (intra-rank parallel) + deferred Phase-2.
            group_states = []
            handles = []
            for names in groups:
                wrappers, shared, name_collect_dxxt = _make_group_wrappers(
                    names, routed_expert=True
                )
                handles.extend(_attach_hooks(names, wrappers, shared))
                group_states.append((names, wrappers, shared, name_collect_dxxt))

            _forward_calibration_batches(layer, inps, local_js, ctx, i, dev)
            for h in handles:
                h.remove()

            # One packed all_reduce per Hessian shape instead of per-expert NCCL.
            # Flush cached blocks first: after layer N-1 the allocator is often
            # fragmented, and a full expert stack (256×2048²×4B) needs a large
            # contiguous slab even though chunked merge caps the temp peak.
            merge_entries = []
            for names, wrappers, shared, name_collect_dxxt in group_states:
                if shared:
                    first = names[0]
                    dXXT = (
                        getattr(wrappers[first], "dXXT", None)
                        if name_collect_dxxt
                        else None
                    )
                    merge_entries.append(
                        (
                            wrappers[first].H,
                            dXXT,
                            float(wrappers[first].nsamples),
                        )
                    )
                else:
                    for name in names:
                        merge_entries.append(
                            (
                                wrappers[name].H,
                                getattr(wrappers[name], "dXXT", None)
                                if name_collect_dxxt
                                else None,
                                float(wrappers[name].nsamples),
                            )
                        )
            if len(merge_entries) > 1:
                cleanup_memory(collect=False, empty_cache=True)
            dpc.merge_hessians_batched_(merge_entries, device=dev)
            for names, wrappers, shared, name_collect_dxxt in group_states:
                if not shared:
                    continue
                first = names[0]
                for name in names[1:]:
                    wrappers[name].H = wrappers[first].H
                    if hasattr(wrappers[name], "dXXT"):
                        wrappers[name].dXXT = getattr(
                            wrappers[first], "dXXT", None
                        )

            owned_solve_jobs = []
            sync_names = []
            sync_owners = {}
            sync_qkeys = {}
            for names, wrappers, shared, name_collect_dxxt in group_states:
                group_owner = _solve_group_owner(names, dpc)
                for name in names:
                    q_key = f"model.layers.{i}.{name}"
                    sync_names.append(name)
                    sync_owners[name] = group_owner
                    sync_qkeys[name] = q_key
                    quantizers[q_key] = wrappers[name].quantizer
                if not ep_solve or group_owner == dpc.rank:
                    owned_solve_jobs.append((names, wrappers))
                else:
                    for wrapper in wrappers.values():
                        if hasattr(wrapper, "drop_solve_buffers"):
                            wrapper.drop_solve_buffers()
                        else:
                            wrapper.H = None
                            if hasattr(wrapper, "dXXT"):
                                wrapper.dXXT = None

            _run_owned_fasterquant_parallel(
                owned_solve_jobs,
                config=config,
                workers=gptq_intra_workers,
                device=dev,
                defer_requant=use_requant,
            )

            if ep_solve and sync_names:
                dpc.sync_solved_state_(
                    full,
                    sync_names,
                    sync_owners,
                    quantizers=quantizers,
                    qkeys_by_name=sync_qkeys,
                    include_weight=not use_requant,
                    include_quantizer=True,
                    device=dev,
                    label=f"layer{i}.gptq-p1",
                )

            if use_requant:
                jobs = _collect_pending_requant_jobs(owned_solve_jobs)
                if jobs:
                    logger.debug(
                        "gptq Phase-2 shape-batched ReQuant: %d jobs on rank %d "
                        "(workers=%s)",
                        len(jobs),
                        dpc.rank,
                        gptq_requant_workers,
                    )
                    _execute_requant_jobs(
                        jobs, workers=gptq_requant_workers, device=dev
                    )
                if ep_solve and sync_names:
                    dpc.sync_solved_state_(
                        full,
                        sync_names,
                        sync_owners,
                        include_weight=True,
                        include_quantizer=False,
                        device=dev,
                        label=f"layer{i}.gptq-p2",
                    )

            for _, wrappers, _, _ in group_states:
                _free_group_wrappers(wrappers, empty_cache=False)

        _forward_calibration_batches(
            layer, inps, local_js, ctx, i, dev, update=True
        )

        if fp_cache is not None:
            fp_cache.clear_cache()
        if n_aq:
            _remove_act_quant(layer)
        if disk_ctx is not None:
            disk_ctx.finalize_block(layers, i, layer, quantizers)
            disk_ctx.save_activations(i, inps, fp_inps, local_js)
        else:
            layers[i] = layer.to(plan.home[i])
        del layer
        # Drop finished-layer quantizer tensors off GPU so they do not pile up
        # across the 40-block pass (RTN path already does this).
        layer_prefix = f"model.layers.{i}."
        for q_key, q in list(quantizers.items()):
            if q_key.startswith(layer_prefix) and hasattr(q, "cpu"):
                try:
                    quantizers[q_key] = q.cpu()
                except Exception:  # noqa: BLE001
                    pass
        # Chunked Hessian merge no longer needs a 4 GiB slab; avoid empty_cache
        # every layer (stalls early EP ranks). Flush every 4 layers / last.
        if (not ep_solve) or ((i - start_layer + 1) % 4 == 0) or (i + 1 == n_layers):
            cleanup_memory(collect=False, empty_cache=True)
        progress.advance(_task)
        if dpc.is_main:
            logger.info(
                "%s%s: layer %d/%d done on %s (%d groups) in %.1fs",
                config.algorithm, "+requant" if use_requant else "",
                i + 1, n_layers, dev, len(sequential), time.time() - _t0,
            )
    progress.stop()

    if use_cache is not None:
        model.config.use_cache = use_cache
    return quantizers


@torch.no_grad()
def run_rtn(
    model,
    config,
    batches=None,
    *,
    device=None,
    seqlen=2048,
    device_map=None,
    disk_ctx=None,
    acts_device: str = "auto",
    hessian_device: str = "auto",
    expert_parallel_solve: str = "false",
    solve_intra_parallel: int = 1,
):
    """RTN / RTN+ReQuant block-wise driver.

    ``device_map`` enables multi-GPU / CPU-offload placement (see
    :func:`_plan_placement`); the per-layer quantization math is unchanged.

    ``acts_device`` / ``hessian_device``: ``auto`` | ``cpu`` | ``cuda`` (or ``gpu``).
    ``expert_parallel_solve``: ``false`` | ``true`` | ``auto`` — shard RTN/ReQuant
    solve across torchrun ranks by expert id (scheme A).
    ``solve_intra_parallel``: within-rank concurrent owned solves (threads +
    CUDA streams); ``0`` means auto.

    ``disk_ctx`` (a :class:`~auto_quant.modeling.disk_layerwise.DiskLayerwiseContext`)
    enables disk streaming: blocks start on the ``meta`` device, are hydrated from
    the source checkpoint right before quantization, saved to an incremental
    per-layer checkpoint right after, and released again.
    """
    _assert_disk_ctx_supported(config, disk_ctx)
    configure_hessian_device(hessian_device)
    analyzer = ModelAnalyzer(model)
    layers = analyzer.get_layers()
    plan = _plan_placement(len(layers), device, device_map, acts_device=acts_device)
    dev = plan.primary
    dpc = dp.DPContext.current()
    ep_solve = dp.expert_parallel_enabled(expert_parallel_solve, dpc.world_size)
    if dp.is_main():
        logger.info(
            "Placement: mode=%s acts_device=%s hessian_device=%s "
            "expert_parallel_solve=%s (enabled=%s) solve_intra_parallel=%s",
            plan.mode,
            plan.inps_device,
            hessian_device,
            expert_parallel_solve,
            ep_solve,
            solve_intra_parallel,
        )
    if disk_ctx is None:
        _maybe_rotate(
            model, config, dev, device_map=device_map, calib_batches=batches
        )
    else:
        _setup_streaming_rotation(model, config, dev, disk_ctx)
    analyzer = ModelAnalyzer(model)
    _warn_fused_experts(analyzer)
    layers = analyzer.get_layers()
    if disk_ctx is None:
        _apply_placement(analyzer, plan, layers)

    use_requant = bool(getattr(config, "use_requant", False)) and getattr(
        config.requant if hasattr(config, "requant") else config, "num_sweeps", 0
    ) > 0
    gs = _group_size(config)

    inps = fp_inps = None
    ctx = None
    local_js = None
    use_cache = getattr(model.config, "use_cache", None)
    if use_requant:
        # RTN itself needs no calibration, but ReQuant runs block forwards.
        if batches is None:
            raise ValueError("RTN+ReQuant requires calibration batches.")
        model.config.use_cache = False
        if disk_ctx is not None:
            disk_ctx.load_block(layers, 0, dev)
        inps, extra_args, kwargs = _capture_block_inputs(
            model, analyzer, batches, seqlen, dev, inps_device=plan.inps_device
        )
        ctx = _build_block_context(
            model,
            analyzer,
            batches,
            dev,
            extra_args,
            kwargs,
            disk_ctx,
        )
        fp_inps = inps.clone()
        nsamples = inps.shape[0]
        # Data-parallel: this rank owns a contiguous shard of the samples. It runs
        # block forwards only on its shard (fp + quant statistics); ``requant_layer``
        # merges the per-rank Hessians so every rank applies the same update and
        # keeps its own inps shard in sync for the next block. Single-GPU -> full range.
        local_js = dpc.shard(nsamples)
        if dpc.enabled:
            logger.info(
                "DP rank %d/%d handling %d/%d calibration samples.",
                dpc.rank, dpc.world_size, len(local_js), nsamples,
            )
        rq = config.requant
        rq_args = SimpleNamespace(
            requant_sweeps=rq.num_sweeps,
            requant_candidates=rq.num_candidates,
            requant_beta=rq.beta,
            requant_min_gain_eps=rq.min_gain_eps,
            requant_early_stop_consecutive_cols=getattr(
                rq, "early_stop_consecutive_cols", 0
            ),
            solve_intra_parallel=solve_intra_parallel,
            percdamp=getattr(config, "damp_percent", 0.01),
        )

    n_layers = len(layers)
    start_layer = 0
    if disk_ctx is not None:
        start_layer = disk_ctx.plan_resume(n_layers, needs_activations=use_requant)
        if start_layer > 0:
            if use_requant:
                _restore_inps(disk_ctx, start_layer, inps, fp_inps, local_js)
            disk_ctx.release_hydrated_below(layers, start_layer)
            cleanup_memory()

    quantizers = {}
    progress = get_progress_bar()
    progress.start()
    _task = progress.add_task(
        "Quantizing · RTN%s" % ("+ReQuant" if use_requant else ""), total=n_layers - start_layer
    )
    for i in range(start_layer, n_layers):
        _t0 = time.time()
        t_fp_fwd = t_rtn = t_rtn_sync = t_requant = t_inps_upd = t_save = 0.0
        dev = plan.compute[i]
        if disk_ctx is not None:
            layer = disk_ctx.load_block(layers, i, dev)
        else:
            layer = layers[i].to(dev)
        n_aq = _install_act_quant(layer, config)
        if n_aq and dpc.is_main and i == start_layer:
            logger.info(
                "ActQuant on %d linears (a_bits=%d a_asym=%s clip=%.3f v_bits=%d)",
                n_aq,
                int(getattr(config, "a_bits", 16)),
                bool(getattr(config, "a_asym", True)),
                float(getattr(config, "a_clip_ratio", 0.9)),
                int(getattr(config, "v_bits", 16)),
            )
        full = analyzer.find_block_linears(layer)
        sequential = analyzer.get_sequential_groups(layer)

        fp_cache = None
        fp_weights = None
        block_kwargs = None
        if use_requant:
            from auto_quant.algorithms.quantization.act import (
                disable_act_quant,
                enable_act_quant,
            )

            block_kwargs = ctx.kwargs(i)
            _t = time.time()
            bits_config = disable_act_quant(layer) if n_aq else None
            fp_cache = _capture_fp_block_inputs(
                layer,
                full,
                sequential,
                fp_inps,
                local_js,
                ctx,
                i,
                dev,
                plan.inps_device,
            )
            if bits_config is not None:
                enable_act_quant(layer, bits_config)
            fp_weights = _clone_requant_fp_weights(
                full,
                i,
                config,
                dpc,
                ep_solve,
            )
            t_fp_fwd = time.time() - _t

        # Phase-1 RTN: fit scale/zero (optional clip_scale_search grid), then
        # overwrite weights with fake-quant. Phase-2 ReQuant (below) only moves
        # integer codes and keeps these scales fixed.
        layer_dtype = next(iter(layer.parameters())).dtype
        sync_names: list[str] = []
        qkeys_by_name: dict[str, str] = {}
        name_to_owner: dict[str, int] = {}
        _t = time.time()
        for name, mod in full.items():
            if _skip(name, config):
                continue
            q_key = f"model.layers.{i}.{name}"
            owner = dpc.owner_for_linear(name) if ep_solve else dpc.rank
            sync_names.append(name)
            qkeys_by_name[name] = q_key
            name_to_owner[name] = owner
            quantizer = _make_quantizer(config, weight_groupsize=gs)
            if (not ep_solve) or owner == dpc.rank:
                weight = mod.weight.data
                quantizer.find_params(weight)
                q_weight, _, _ = quantizer.fake_quantize(weight)
                mod.weight.data = q_weight.to(layer_dtype)
            quantizers[q_key] = quantizer
        t_rtn = time.time() - _t

        if ep_solve and sync_names:
            _t = time.time()
            dpc.sync_module_weights_(
                full, sync_names, name_to_owner, device=dev
            )
            dpc.sync_quantizer_state_(
                quantizers,
                qkeys_by_name,
                name_to_owner,
                modules_by_name=full,
                device=dev,
            )
            t_rtn_sync = time.time() - _t

        if use_requant:
            _t = time.time()
            dev_kwargs = _to_dev(block_kwargs, dev)
            requant_layer(
                layer, full, sequential, i, quantizers, fp_weights,
                inps, dev_kwargs.get("attention_mask"), dev_kwargs.get("position_ids"),
                dev_kwargs.get("position_embeddings"), rq_args, dev,
                input_indices=local_js,
                group=dpc.group,
                fp_inputs_cache=fp_cache.fp_cache,
                expert_parallel_solve=ep_solve,
                forward_batch_size=ctx.batch_size,
                context_batch_size=ctx.batch_size,
            )
            fp_cache.clear_cache()
            for name in sync_names:
                q_key = qkeys_by_name[name]
                quantizers[q_key] = quantizers[q_key].cpu()
            t_requant = time.time() - _t
            _t = time.time()
            _forward_calibration_batches(
                layer, inps, local_js, ctx, i, dev, update=True
            )
            t_inps_upd = time.time() - _t
        else:
            for name in sync_names:
                q_key = qkeys_by_name[name]
                quantizers[q_key] = quantizers[q_key].cpu()

        if n_aq:
            _remove_act_quant(layer)
        _t = time.time()
        if disk_ctx is not None:
            disk_ctx.finalize_block(layers, i, layer, quantizers)
            if use_requant:
                disk_ctx.save_activations(i, inps, fp_inps, local_js)
        else:
            layers[i] = layer.to(plan.home[i])
        t_save = time.time() - _t
        del layer
        cleanup_memory(collect=False, empty_cache=True)
        progress.advance(_task)
        if dpc.is_main:
            logger.info(
                "RTN%s layer %d/%d done on %s (%d groups) in %.1fs "
                "(fp=%.1f rtn=%.1f rtn_sync=%.1f requant=%.1f inps=%.1f save=%.1f)",
                "+requant" if use_requant else "", i + 1, n_layers, dev,
                len(sequential), time.time() - _t0,
                t_fp_fwd, t_rtn, t_rtn_sync, t_requant, t_inps_upd, t_save,
            )
    progress.stop()

    if use_requant and use_cache is not None:
        model.config.use_cache = use_cache
    return quantizers
