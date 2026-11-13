"""Block-wise PTQ driver.

Runs the calibration / quantization loop (GPTQ / GPTAQ / RTN) on top of a
generic :class:`~auto_quant.modeling.analyzer.ModelAnalyzer`, keeping the
per-block math architecture-generic (dense + MoE).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Sequence

import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import (
    configure_block_actquant,
    disable_act_quant,
    enable_act_quant,
    unwrap_block_actquant,
    unwrap_weight_module,
    wrap_block_actquant,
)
from auto_quant.calibration.qk_phase2 import (
    GLAReadoutStep,
    JointQKSettings,
    JointQKStep,
    describe as _describe_joint_qk,
    find_gla_pair,
    find_qk_pair,
    joint_qk_requested,
    joint_qk_settings,
)
from auto_quant.calibration.quantizer_store import QuantizerStore
from auto_quant.kernels.gptaq import GPTAQ
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.hessian import cleanup_memory, configure_hessian_device
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import (
    FPInputsCache,
    GPTQReQuant,
    _execute_gptq_phase1_shape_batched,
    _execute_requant_jobs,
    _share_group_statistics,
    requant_layer,
)
from auto_quant.modeling.analyzer import ModelAnalyzer
# Block capture / replay lives in a shared module (evaluation uses it too);
# the private aliases keep existing imports from this module working.
from auto_quant.modeling.block_replay import (
    BlockContext as _BlockContext,
    ModulePlacement,
    StopForward as _StopForward,
    block_layer_types as _block_layer_types,
    capture_per_type_kwargs as _capture_per_type_kwargs,
    hybrid_reason as _hybrid_reason,
    run_block as _run_block,
    to_device as _to_dev,
)
from auto_quant.modeling.resume_checkpoints import (
    ActivationCheckpoint,
    Problem,
    identity_changes,
    unverified_identity_fields,
)
from auto_quant.utils import distributed as dp
from auto_quant.utils.fingerprint import model_semantics
from auto_quant.utils.logging import get_progress_bar

logger = logging.getLogger("auto_quant")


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


def _build_block_context(
    model,
    analyzer,
    batches,
    device,
    extra_args,
    kwargs,
) -> _BlockContext:
    """Build shared or per-layer-type kwargs for calibration re-forwards.

    Per-type kwargs are recorded by stand-in blocks (see
    :func:`~auto_quant.modeling.block_replay.capture_per_type_kwargs`), so no
    decoder block is hydrated or moved for context discovery, including
    streamed ``meta`` blocks under disk-layerwise.
    """
    reason = _hybrid_reason(analyzer)
    batch_size = batches[0].shape[0]
    if reason is None:
        return _BlockContext(extra_args, kwargs, batch_size=batch_size)

    layer_types = _block_layer_types(analyzer)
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

    Members of a sequential group share one input, and every consumer (the
    shared GPTAQ / GPTQ+ReQuant wrapper, ``requant_layer``'s statistics hook)
    reads it from the group's first linear, so only that one is cached; pass
    the groups as their consumers see them (after skip filtering). Routed
    experts deliberately use H-only ReQuant/GPTQ because FP and quantized
    routing may select different token subsets, so caching their FP inputs is
    both unused and expensive.
    """
    return [
        group[0]
        for group in sequential
        if group and ".experts." not in group[0]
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
) -> dict[str, torch.Tensor]:
    """Clone only weights this rank will use as ReQuant FP anchors.

    Clones keep the weight dtype (half the residency of fp32 for bf16 / fp16
    models); ``requant_layer`` upcasts them to fp32 exactly when it builds a
    job.
    """
    fp_weights = {}
    for name, module in full.items():
        if _skip(name, config):
            continue
        if expert_parallel_solve and dpc.owner_for_linear(name) != dpc.rank:
            continue
        key = f"model.layers.{layer_idx}.{name}"
        fp_weights[key] = module.weight.data.clone()
    return fp_weights


def _solve_group_owner(names: Sequence[str], dpc: dp.DPContext) -> int:
    """Assign a sequential group to one rank, preferring its routed expert id."""
    routed_name = next((name for name in names if ".experts." in name), None)
    return dpc.owner_for_linear(routed_name or names[0])


class _Catcher(nn.Module):
    """Captures the inputs (and forward kwargs) of the first decoder block.

    ``store["rows"]`` is ``(batch_rows, bank_rows)`` slices for the windows of
    the current batch that this rank keeps, or ``None`` when the batch only
    runs to capture the forward context.
    """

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
        rows = self._store["rows"]
        if rows is not None:
            batch_rows, bank_rows = rows
            self._store["inps"][bank_rows] = hidden[batch_rows].to(self._store["dst"])
        if not self._store["context_captured"]:
            self._store["args"] = rest
            self._store["kwargs"] = kwargs
            self._store["context_captured"] = True
        raise _StopForward


def _contiguous_range(sample_ids: Sequence[int]) -> tuple[int, int]:
    ids = list(sample_ids)
    start = ids[0] if ids else 0
    if ids != list(range(start, start + len(ids))):
        raise ValueError("calibration sample ids must be a contiguous ascending range")
    return start, start + len(ids)


@torch.no_grad()
def _capture_block_inputs(
    model, analyzer, batches, seqlen, dev, inps_device=None, sample_ids=None
):
    """Capture block-0 inputs (+ forward kwargs) on ``dev``.

    ``inps_device`` is where the captured activations are stored (defaults to
    ``dev``; the multi-GPU / offload paths stage them on CPU). The forward kwargs
    (position_ids, position_embeddings, attention_mask, ...) are kept on ``dev``
    as captured and re-homed per block later by :func:`_run_block`.

    ``sample_ids`` is the contiguous range of global window ids this rank owns
    (default: every window). The bank holds only those rows, in order, so a
    data-parallel rank never allocates the global bank. Batches without owned
    windows are skipped, except the first batch, which always runs so every
    rank captures the same forward context. The capture wrapper and every
    module's placement are restored even when a forward fails.
    """
    if inps_device is None:
        inps_device = dev
    nsamples = sum(batch.shape[0] for batch in batches)
    if sample_ids is None:
        sample_ids = range(nsamples)
    lo, hi = _contiguous_range(sample_ids)
    layers = analyzer.get_layers()
    dtype = next(iter(model.parameters())).dtype
    hidden_size = analyzer.hidden_size
    inps = torch.zeros((hi - lo, seqlen, hidden_size), dtype=dtype, device=inps_device)
    store = {
        "rows": None,
        "inps": inps,
        "args": (),
        "kwargs": {},
        "dst": inps_device,
        "context_captured": False,
    }

    block0 = layers[0]
    placement = ModulePlacement([*analyzer.get_pre_block_modules(), block0])
    try:
        placement.move(dev)
        layers[0] = _Catcher(block0, store)
        start = 0
        for batch in batches:
            stop = start + batch.shape[0]
            first, last = max(start, lo), min(stop, hi)
            owned = first < last
            if owned or not store["context_captured"]:
                store["rows"] = (
                    (slice(first - start, last - start), slice(first - lo, last - lo))
                    if owned
                    else None
                )
                try:
                    model(batch.to(dev))
                except _StopForward:
                    pass
            start = stop
    finally:
        layers[0] = block0
        placement.restore()
        cleanup_memory()
    return inps, store["args"], store["kwargs"]



def _iter_index_batches(indices: Sequence[int], batch_size: int):
    indices = list(indices)
    for start in range(0, len(indices), batch_size):
        yield indices[start : start + batch_size]


def _bank_rows(indices: Sequence[int]):
    """A slice for a contiguous ascending run of bank rows, else the row list."""
    first = indices[0]
    if list(indices) == list(range(first, first + len(indices))):
        return slice(first, first + len(indices))
    return indices


def _bank_batch(activations: torch.Tensor, rows, dev: torch.device) -> torch.Tensor:
    """Rows ``rows`` of an activation bank as a tensor the block may own.

    A slice is a view, so a bank on another device than ``dev`` is copied once
    (by the block's ``.to(dev)``) instead of gathered first and copied again.
    On ``dev`` itself the view is cloned, like the gather it replaces, so a
    block that writes into its input cannot corrupt the bank.
    """
    if not isinstance(rows, slice):
        return activations[rows]
    batch = activations[rows]
    return batch.clone() if batch.device == dev else batch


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
        rows = _bank_rows(indices)
        output = _run_block(layer, _bank_batch(activations, rows, dev), extra_args, kwargs, dev)
        if update:
            if isinstance(rows, slice):
                # Straight into the bank (one device-to-host copy, no temporary).
                activations[rows].copy_(output)
            else:
                activations[rows] = output.to(activations.device)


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


def _static_groups(config) -> bool:
    if getattr(config, "static_groups", False):
        return True
    # ReQuant DP: static_groups follows act_order when group quantization is on.
    # group_size=-1 must stay false (range(..., -1) would skip all groups).
    return bool(getattr(config, "act_order", False) and _group_size(config) != -1)


def _fasterquant(
    wrapper,
    config,
    *,
    defer_requant: bool = False,
    linear_name: str = "",
    phase2: bool = True,
):
    """Phase-1 solve of one wrapper (plus its ReQuant Phase-2 job when ``phase2``).

    ``phase2=False`` (q_proj / k_proj under joint Q/K refinement) runs Phase-1
    only: no ReQuant job is created, so ordinary ReQuant can never touch the
    linear; its Phase-1 weights are published to the module.
    """
    common = dict(
        blocksize=getattr(config, "block_size", 128),
        percdamp=getattr(config, "damp_percent", 0.01),
        groupsize=_group_size(config),
        actorder=getattr(config, "act_order", False),
        static_groups=_static_groups(config),
    )
    if isinstance(wrapper, GPTQReQuant):
        rq = config.requant
        wrapper.fasterquant(
            **common,
            alpha=getattr(config, "alpha", 0.25),
            requant_sweeps=rq.num_sweeps if phase2 else 0,
            requant_candidates=rq.num_candidates,
            requant_anchor_lambda=rq.lambda_anchor,
            requant_beta=rq.beta,
            requant_min_gain_eps=rq.min_gain_eps,
            requant_early_stop_consecutive_cols=rq.early_stop_consecutive_cols,
            defer_requant=defer_requant,
            linear_name=linear_name,
            requant_strategy=str(getattr(rq, "strategy", "cyclic")),
        )
    elif isinstance(wrapper, GPTAQ):
        wrapper.fasterquant(**common, alpha=getattr(config, "alpha", 0.25))
    else:
        wrapper.fasterquant(**common)


def _solved_quantizer(wrapper, config, *, owned: bool):
    """Quantizer to record (and EP-sync) for ``wrapper`` after its solve.

    Grouped solves (``group_size > 0``, including static groups) replace
    ``wrapper.quantizer`` with one carrying every group's parameters (compact
    ``[out, n_groups]``, plus ``g_idx`` for dynamic act-order groups), so the
    reference must be read after the solve. Non-owner ranks never solve; they
    get an empty receiver with the owner's layout so every rank builds the
    same packed-broadcast plan.
    """
    groupsize = _group_size(config)
    if groupsize <= 0:
        return wrapper.quantizer
    if not owned:
        receiver = _make_quantizer(config, weight_groupsize=groupsize)
        # Same static-groups rule as ``_fasterquant``: the owner's solve decides
        # whether a ``g_idx`` exists, and the receiver must mirror that layout.
        dynamic_act_order = getattr(config, "act_order", False) and not _static_groups(config)
        if dynamic_act_order:
            receiver.g_idx = torch.zeros(wrapper.columns, dtype=torch.long)
        return receiver
    # Park the solved group parameters on CPU like ReQuant jobs.
    return wrapper.quantizer.cpu()


def _is_routed_expert_group(names: Sequence[str]) -> bool:
    return any(".experts." in n for n in names)


_ROUTED_EXPERT_PREFIX_RE = re.compile(r"^(.*\.experts\.\d+)\.")


def _routed_expert_key(names: Sequence[str]) -> str:
    """Module prefix identifying the routed expert a sequential group belongs to."""
    name = next(n for n in names if ".experts." in n)
    match = _ROUTED_EXPERT_PREFIX_RE.match(name)
    return match.group(1) if match else name.rsplit(".", 1)[0]


def _expert_dependency_stages(groups: Sequence[list[str]]) -> list[list[list[str]]]:
    """Split a run of routed-expert groups into dependency stages.

    Stage ``k`` holds the ``k``-th group of every expert in the run (e.g. all
    gate/up projections, then all down projections). Experts do not feed each
    other, so the groups of one stage are independent, while stage ``k + 1``
    reads the outputs of stage ``k``.
    """
    depth: dict[str, int] = {}
    stages: list[list[list[str]]] = []
    for names in groups:
        expert = _routed_expert_key(names)
        stage = depth.get(expert, 0)
        depth[expert] = stage + 1
        if stage == len(stages):
            stages.append([])
        stages[stage].append(names)
    return stages


def _partition_sequential_groups(sequential: Sequence[Sequence[str]]):
    """Yield ``('serial', [group])`` or ``('expert_batch', [group, ...])``.

    Consecutive routed-expert groups are batched per dependency stage (see
    :func:`_expert_dependency_stages`): one forward collects the Hessians of a
    stage and owned solves can run with ``solve_intra_parallel``. Each stage's
    forward runs after the previous stage is solved and synchronized, so a
    down projection sees its quantized gate/up inputs exactly as in strictly
    sequential calibration. Non-expert groups stay strictly serial.
    """
    batch: list[list[str]] = []
    for names in sequential:
        if _is_routed_expert_group(names):
            batch.append(list(names))
            continue
        if batch:
            for stage in _expert_dependency_stages(batch):
                yield "expert_batch", stage
            batch = []
        yield "serial", [list(names)]
    if batch:
        for stage in _expert_dependency_stages(batch):
            yield "expert_batch", stage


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
    linears on a batch dim, like ReQuant Phase-2) for plain GPTQ and
    GPTQ+ReQuant wrappers; plain GPTQ never runs ReQuant there. Falls back to
    ThreadPool + CUDA streams when shape-batching is unsupported (grouped /
    act-order / GPTAQ P / ``solve_intra_parallel=1``).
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
    if all(isinstance(wr, (GPTQ, GPTQReQuant)) for _n, wr in flat):
        if _execute_gptq_phase1_shape_batched(
            flat,  # type: ignore[arg-type]
            config=config,
            defer_requant=defer_requant,
            workers=workers,
            device=device,
        ):
            return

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
    """Deferred Phase-2 jobs of the owned groups (members share equal statistics)."""
    jobs = []
    for names, wrappers in owned_groups:
        group_jobs = []
        for name in names:
            wrapper = wrappers.get(name)
            if wrapper is None or not isinstance(wrapper, GPTQReQuant):
                continue
            job = wrapper.take_pending_requant_job()
            if job is not None:
                if not job.name:
                    job.name = name
                group_jobs.append(job)
        _share_group_statistics(group_jobs)
        jobs.extend(group_jobs)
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


# Bump when the checkpoint run identity gains or changes fields. v2 adds the
# source checkpoint contents, the model semantics and the execution dtype;
# v1 identities are compared on their own fields (see ``identity_changes``).
_RUN_IDENTITY_VERSION = 2


def _config_fingerprint(config) -> str:
    if dataclasses.is_dataclass(config):
        payload = dataclasses.asdict(config)
    else:
        payload = dict(vars(config))
    requant = payload.get("requant")
    if isinstance(requant, dict) and str(requant.get("strategy", "cyclic")) == "cyclic":
        # Added after checkpoints existed: at its default the fingerprint stays
        # what it was, so runs started before the field can still resume.
        requant.pop("strategy", None)
    if isinstance(requant, dict) and str((requant.get("qk") or {}).get("mode", "independent")) == "independent":
        # Same for the q_proj / k_proj solver: ``independent`` is the original
        # behavior, and its rounds / radius / block are unused.
        requant.pop("qk", None)
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _checkpoint_run_identity(
    model, config, batches, seqlen, world_size, *, source=None, dtype=None
) -> dict:
    """What a resume checkpoint depends on besides its layer index.

    Resuming from layers / activations produced with other calibration
    tokens, source weights, model configuration, quantization / rotation
    settings, execution dtype, ``seqlen`` or world size would silently
    continue a different computation, so the identity is stored in the
    generation manifest and every activation checkpoint and compared on
    resume. ``source`` is the content identity of the checkpoint the blocks
    are read from (:meth:`DiskLayerwiseContext.source_identity`); the model
    name alone does not change when the files at a path are replaced.
    ``batches`` is ``None`` for runs that consume no calibration data.
    """
    tokens = hashlib.sha256()
    for batch in batches or ():
        tokens.update(batch.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes())
    model_config = getattr(model, "config", None)
    return {
        "version": _RUN_IDENTITY_VERSION,
        "model": str(getattr(model_config, "_name_or_path", "") or ""),
        "revision": str(getattr(model_config, "_commit_hash", "") or ""),
        "config": _config_fingerprint(config),
        "seqlen": int(seqlen),
        "world_size": int(world_size),
        "nsamples": int(sum(batch.shape[0] for batch in batches or ())),
        "calibration_tokens": tokens.hexdigest(),
        "source": source,
        "model_semantics": model_semantics(model),
        "dtype": str(dtype) if dtype is not None else None,
    }


def _describe_ids(ids: Sequence[int]) -> str:
    ids = list(ids)
    if not ids:
        return "[]"
    if ids == list(range(ids[0], ids[0] + len(ids))):
        return f"[{ids[0]}..{ids[-1]}] ({len(ids)} samples)"
    return f"{ids[:4]}... ({len(ids)} samples)"


def _activation_checkpoint_problems(
    checkpoint, boundary, rank, inps, fp_inps, sample_ids, run_identity=None
) -> list[Problem]:
    """Why ``checkpoint`` cannot seed block ``boundary + 1`` on this rank.

    Checks the boundary, rank, exact sample ids, every tensor this run needs
    (quantized activations always; FP activations whenever this run keeps an
    FP bank) with matching shapes, and the run identity. Different sample
    ids or run identity mean an incompatible run (fatal); the rest marks the
    checkpoint incomplete, so resume may fall back to an older boundary.
    """
    problems = []
    saved_layer = checkpoint.get("layer_index", boundary)
    if saved_layer != boundary:
        problems.append(Problem(f"it was saved after layer {saved_layer}, expected {boundary}"))
    saved_rank = checkpoint.get("rank", rank)
    if saved_rank != rank:
        problems.append(Problem(f"it belongs to rank {saved_rank}"))
    saved_ids = list(checkpoint.get("indices") or [])
    if saved_ids != list(sample_ids):
        problems.append(
            Problem(
                f"it covers calibration windows {_describe_ids(saved_ids)} but this run "
                f"owns {_describe_ids(sample_ids)}",
                fatal=True,
            )
        )
    for key, bank, label in (("inps", inps, "quantized"), ("fp_inps", fp_inps, "FP")):
        if bank is None:
            continue
        info = checkpoint.tensor_info(key)
        if info is None:
            problems.append(Problem(f"the required {label} activations are missing"))
        elif info[1] is None or not info[1].is_floating_point:
            problems.append(Problem(f"the {label} activations are not a floating-point tensor"))
        elif tuple(info[0]) != tuple(bank.shape):
            problems.append(
                Problem(
                    f"the {label} activations are shaped {tuple(info[0])}, "
                    f"expected {tuple(bank.shape)}"
                )
            )
    changed = identity_changes(checkpoint.get("run_identity"), run_identity)
    if changed:
        problems.append(Problem(f"it was produced by a different run (changed: {changed})", fatal=True))
    return problems


def _restore_inps(
    disk_ctx, start_layer, inps, fp_inps, sample_ids, run_identity=None
) -> None:
    """Overwrite this rank's activation banks from the agreed resume checkpoint.

    The block-0 capture already populated ``inps`` for kwargs; here we replace
    the banks with the activations that fed block ``start_layer`` on the
    interrupted run so quantization continues bit-for-bit from there. Bank row
    ``r`` holds global calibration window ``sample_ids[r]``.

    The checkpoint (normally the one :meth:`plan_resume` validated) is checked
    again with :func:`_activation_checkpoint_problems` before either bank
    changes, and copied through a bounded staging buffer. An FP tensor in the
    checkpoint is ignored when this run has no FP bank. Checkpoints written
    before run identities existed are accepted with a warning.
    """
    boundary = start_layer - 1
    checkpoint = getattr(disk_ctx, "resume_checkpoint", None)
    if checkpoint is None or checkpoint.get("layer_index", boundary) != boundary:
        checkpoint = disk_ctx.load_activation_checkpoint(boundary)
    if isinstance(checkpoint, dict):
        checkpoint = ActivationCheckpoint.from_payload(checkpoint, disk_ctx.activation_path(boundary))
    where = f"{checkpoint.path or disk_ctx.activation_path(boundary)} (rank {disk_ctx.rank})"
    problems = _activation_checkpoint_problems(
        checkpoint, boundary, disk_ctx.rank, inps, fp_inps, sample_ids, run_identity
    )
    if run_identity is not None and checkpoint.get("run_identity") is None:
        logger.warning(
            "disk-layerwise resume: %s predates run identities; resuming "
            "without checking calibration tokens / settings.",
            where,
        )
    unverified = unverified_identity_fields(checkpoint.get("run_identity"), run_identity)
    if unverified:
        logger.warning(
            "disk-layerwise resume: %s was written by an older release; resuming "
            "without checking %s.",
            where,
            unverified,
        )
    if problems:
        raise RuntimeError(
            "disk-layerwise resume: activation checkpoint %s cannot seed block %d: "
            "%s. Resume requires the same world size, calibration set and "
            "settings; remove the activation / layer checkpoints to restart."
            % (where, start_layer, "; ".join(p.message for p in problems))
        )
    chunk_bytes = getattr(disk_ctx, "stage_bytes", 64 * 2**20)
    checkpoint.copy_into_("inps", inps, chunk_bytes=chunk_bytes)
    if fp_inps is not None:
        checkpoint.copy_into_("fp_inps", fp_inps, chunk_bytes=chunk_bytes)


@contextmanager
def _removing_hooks(handles: list):
    """Remove every hook handle in ``handles`` (appended while active) on exit."""
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()
        handles.clear()


@contextmanager
def _calibration_session(model):
    """Own the temporary state of one calibration run.

    Disables ``config.use_cache`` for the block forwards and yields the run's
    progress bar; on every exit (including exceptions) the progress bar is
    stopped and ``use_cache`` restored. Weights are not rolled back: a failure
    mid-layer can leave that block partly quantized, so a retry must start
    from a reloaded model or a committed disk-layerwise boundary.
    """
    config = getattr(model, "config", None)
    saved = getattr(config, "use_cache", None)
    progress = get_progress_bar()
    try:
        if saved is not None:
            config.use_cache = False
        yield progress
    finally:
        progress.stop()
        if saved is not None:
            config.use_cache = saved


# -- Run lifecycle shared by the drivers ---------------------------------------
#
# A run is: open the session (placement, rotation, device policy), capture
# block-0 calibration inputs, resume from a committed boundary, then for each
# block: open it, quantize it, persist it. Each stage owns the references it
# creates; a block's wrappers, caches and solve jobs end with its stage.


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value not in ("0", "false", "off", "no")


class _StageTimer:
    """Host wall-clock seconds per calibration stage, plus statistics-forward counts.

    CUDA work is asynchronous: without synchronization a stage's device time
    is billed to whichever later stage synchronizes first (a Hessian merge,
    a Cholesky, a ``.cpu()``). ``AUTOQUANT_STAGE_TIMING_SYNC=1`` synchronizes
    the compute device at every stage boundary for exact attribution, at the
    cost of the host/device overlap it removes.
    """

    STAGES = ("load", "fp", "stats", "merge", "solve", "sync", "requant", "qk", "update", "persist")

    def __init__(self, device: torch.device | None = None):
        self.seconds = dict.fromkeys(self.STAGES, 0.0)
        #: Statistics-only block forwards, and how many of them stopped early.
        self.forwards = 0
        self.early_stopped = 0
        self._device = device
        self._synchronize = (
            device is not None
            and device.type == "cuda"
            and _env_flag("AUTOQUANT_STAGE_TIMING_SYNC", False)
        )

    @contextmanager
    def stage(self, name: str):
        if self._synchronize:
            torch.cuda.synchronize(self._device)
        start = time.perf_counter()
        try:
            yield
        finally:
            if self._synchronize:
                torch.cuda.synchronize(self._device)
            self.seconds[name] += time.perf_counter() - start

    def add(self, other: "_StageTimer") -> None:
        for name, seconds in other.seconds.items():
            self.seconds[name] += seconds
        self.forwards += other.forwards
        self.early_stopped += other.early_stopped

    def summary(self) -> str:
        stages = " ".join(f"{name}={seconds:.2f}" for name, seconds in self.seconds.items())
        return f"{stages} stats_fwd={self.forwards} (early-stopped {self.early_stopped})"


@dataclasses.dataclass
class _Session:
    """State shared by every block of one calibration run."""

    model: nn.Module
    config: object
    analyzer: ModelAnalyzer
    layers: nn.ModuleList
    plan: _Placement
    dpc: dp.DPContext
    ep_solve: bool
    disk_ctx: object
    quantizers: QuantizerStore
    # Calibration state; ``None`` when the algorithm runs no block forwards.
    inps: torch.Tensor | None = None
    fp_inps: torch.Tensor | None = None
    ctx: _BlockContext | None = None
    #: Global calibration window ids held by this rank's banks (row r -> local_js[r]).
    local_js: list | None = None
    #: Bank rows iterated by block forwards.
    local_rows: list | None = None
    start_layer: int = 0

    @property
    def n_layers(self) -> int:
        return len(self.layers)


@dataclasses.dataclass
class _Block:
    """One decoder block while it is quantized (dropped after :func:`_persist_block`)."""

    index: int
    dev: torch.device
    layer: nn.Module
    linears: dict
    sequential: list
    #: ``sequential`` without skipped / missing linears (what the GPTQ wrappers consume).
    groups: list
    #: Quantizer keys recorded for this block.
    qkeys: list = dataclasses.field(default_factory=list)
    fp_cache: FPInputsCache | None = None
    timer: _StageTimer = dataclasses.field(default_factory=_StageTimer)
    #: A joint Q/K step whose solve waits for later groups it does not affect (GLA gates).
    pending_qk: tuple | None = None


def _quantizer_key(layer_idx: int, name: str) -> str:
    return f"model.layers.{layer_idx}.{name}"


def _open_session(
    model,
    config,
    batches,
    *,
    device,
    device_map,
    disk_ctx,
    acts_device,
    hessian_device,
    expert_parallel_solve,
    solve_intra_parallel,
    log_details: str = "",
    log_args: tuple = (),
) -> _Session:
    """Placement, device policy and rotation (before any block forward)."""
    _assert_disk_ctx_supported(config, disk_ctx)
    configure_hessian_device(hessian_device)
    analyzer = ModelAnalyzer(model)
    layers = analyzer.get_layers()
    plan = _plan_placement(len(layers), device, device_map, acts_device=acts_device)
    dpc = dp.DPContext.current()
    ep_solve = dp.expert_parallel_enabled(expert_parallel_solve, dpc.world_size)
    if dp.is_main():
        logger.info(
            "Placement: mode=%s acts_device=%s hessian_device=%s "
            "expert_parallel_solve=%s (enabled=%s) solve_intra_parallel=%s" + log_details,
            plan.mode,
            plan.inps_device,
            hessian_device,
            expert_parallel_solve,
            ep_solve,
            solve_intra_parallel,
            *log_args,
        )
    if disk_ctx is None:
        _maybe_rotate(model, config, plan.primary, device_map=device_map, calib_batches=batches)
    else:
        _setup_streaming_rotation(model, config, plan.primary, disk_ctx)
    analyzer = ModelAnalyzer(model)
    _warn_fused_experts(analyzer)
    layers = analyzer.get_layers()
    if disk_ctx is None:
        _apply_placement(analyzer, plan, layers)
    return _Session(
        model=model,
        config=config,
        analyzer=analyzer,
        layers=layers,
        plan=plan,
        dpc=dpc,
        ep_solve=ep_solve,
        disk_ctx=disk_ctx,
        quantizers=QuantizerStore(),
    )


def _capture_calibration(session: _Session, batches, seqlen, *, keep_fp: bool) -> None:
    """Shard the calibration windows and capture this rank's block-0 inputs.

    Data-parallel: each rank owns a contiguous shard of the samples and
    accumulates partial statistics on it; the per-rank Hessians are merged
    before every solve, so weights match a single-GPU run and stay in sync.
    The activation banks hold only this shard (single-GPU: the full range).
    """
    dpc = session.dpc
    nsamples = sum(batch.shape[0] for batch in batches)
    session.local_js = dpc.shard(nsamples)
    session.local_rows = list(range(len(session.local_js)))
    if dpc.enabled:
        logger.info(
            "DP rank %d/%d handling %d/%d calibration samples.",
            dpc.rank, dpc.world_size, len(session.local_js), nsamples,
        )
    dev = session.plan.primary
    if session.disk_ctx is not None:
        session.disk_ctx.load_block(session.layers, 0, dev)
    inps, extra_args, kwargs = _capture_block_inputs(
        session.model,
        session.analyzer,
        batches,
        seqlen,
        dev,
        inps_device=session.plan.inps_device,
        sample_ids=session.local_js,
    )
    session.ctx = _build_block_context(session.model, session.analyzer, batches, dev, extra_args, kwargs)
    session.inps = inps
    session.fp_inps = inps.clone() if keep_fp else None


def _resume_session(session: _Session, batches, seqlen, *, needs_activations: bool) -> None:
    """Agree on a committed disk-layerwise boundary and restore the banks from it."""
    disk_ctx = session.disk_ctx
    if disk_ctx is None:
        return
    disk_ctx.run_identity = _checkpoint_run_identity(
        session.model,
        session.config,
        batches if needs_activations else None,
        seqlen,
        session.dpc.world_size,
        source=disk_ctx.source_identity(),
        dtype=disk_ctx.dtype,
    )
    validate = None
    if needs_activations:

        def validate(boundary, checkpoint):
            return _activation_checkpoint_problems(
                checkpoint,
                boundary,
                disk_ctx.rank,
                session.inps,
                session.fp_inps,
                session.local_js,
                disk_ctx.run_identity,
            )

    start = disk_ctx.plan_resume(session.n_layers, needs_activations=needs_activations, validate=validate)
    session.start_layer = start
    if start == 0:
        return
    if needs_activations and start < session.n_layers:
        _restore_inps(
            disk_ctx, start, session.inps, session.fp_inps, session.local_js, disk_ctx.run_identity
        )
    disk_ctx.release_hydrated_below(session.layers, start)
    cleanup_memory()
    if disk_ctx.save_dir is not None:
        # Committed blocks are not re-solved; serve their quantizers from disk.
        for i in range(start):
            path = disk_ctx.layer_path(i)
            if path.is_file():
                session.quantizers.adopt_layer_file(path)


def _open_block(session: _Session, i: int, *, actquant: bool = False) -> _Block:
    """Hydrate / move block ``i`` to its compute device and list its linears."""
    dev = session.plan.compute[i]
    timer = _StageTimer(dev)
    with timer.stage("load"):
        if session.disk_ctx is not None:
            layer = session.disk_ctx.load_block(session.layers, i, dev)
        else:
            layer = session.layers[i].to(dev)
    if actquant:
        n_aq = wrap_block_actquant(layer)
        a_bits = int(getattr(session.config, "a_bits", 16))
        configure_block_actquant(
            layer,
            a_bits=a_bits,
            a_asym=bool(getattr(session.config, "a_asym", True)),
            a_clip_ratio=float(getattr(session.config, "a_clip_ratio", 0.9)),
            a_groupsize=int(getattr(session.config, "a_groupsize", -1)),
        )
        if session.dpc.is_main and n_aq:
            logger.info(
                "layer %d: wrapped %d linears with ActQuant (a_bits=%d%s)",
                i, n_aq, a_bits, ", identity" if a_bits >= 16 else "",
            )
    linears = session.analyzer.find_block_linears(layer)
    sequential = session.analyzer.get_sequential_groups(layer)
    groups = []
    for names in sequential:
        names = [n for n in names if not _skip(n, session.config) and linears.get(n) is not None]
        if names:
            groups.append(names)
    return _Block(i, dev, layer, linears, sequential, groups, timer=timer)


def _persist_block(session: _Session, block: _Block) -> None:
    """Store the quantized block and release what it owned.

    Disk-layerwise: save the layer checkpoint, commit the resume boundary and
    serve the block's quantizers from its file afterwards. In memory: return
    the block to its home device. Either way the block's quantizers are moved
    off the compute device.
    """
    i = block.index
    if block.fp_cache is not None:
        block.fp_cache.clear_cache()
        block.fp_cache = None
    disk_ctx = session.disk_ctx
    if disk_ctx is not None:
        disk_ctx.finalize_block(session.layers, i, block.layer, session.quantizers)
        disk_ctx.checkpoint_boundary(
            i,
            session.inps,
            session.fp_inps,
            session.local_js,
            final=i + 1 == session.n_layers,
        )
    else:
        session.layers[i] = block.layer.to(session.plan.home[i])
    block.layer = None
    for key in block.qkeys:
        quantizer = session.quantizers[key]
        if hasattr(quantizer, "cpu"):
            session.quantizers[key] = quantizer.cpu()
    if disk_ctx is not None and disk_ctx.save_dir is not None:
        session.quantizers.persist(block.qkeys, disk_ctx.layer_path(i))


# -- GPTQ family ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _GPTQPolicy:
    """Algorithm switches of one GPTQ-family run."""

    use_requant: bool
    #: GPTAQ: the Phase-1 solve consumes the dXXT cross term.
    use_phase1_dxxt: bool
    #: Collect dXXT (GPTAQ Phase-1 and / or ReQuant Phase-2); needs an FP bank.
    collect_dxxt: bool
    #: Raw ``solve_intra_parallel`` preference of the Phase-1 / Phase-2 solves.
    workers: object
    #: Plain GPTQ: one Hessian per sequential group (its members read one
    #: input). ``AUTOQUANT_GPTQ_SHARE_HESSIAN=0`` restores one per linear.
    share_plain_hessian: bool = True
    #: Stop statistics-only forwards once their hooked linears have fired
    #: (``AUTOQUANT_STATS_EARLY_STOP=0`` disables). See :class:`_StatisticsPass`.
    early_stop: bool = True
    #: Joint Q/K refinement replaces ReQuant Phase-2 of q_proj / k_proj
    #: (``requant.qk.mode=alternating``); ``None`` keeps ordinary ReQuant.
    joint_qk: JointQKSettings | None = None


def _make_group_wrappers(session: _Session, policy: _GPTQPolicy, block: _Block, names, *, routed_expert: bool):
    """Statistics / solve wrappers of one sequential group.

    Returns ``(wrappers, shared, collect_dxxt)``. A ``shared`` group collects
    statistics once, on its first linear (from the group's FP inputs when
    dXXT is collected), and its other members solve from that Hessian: always
    for GPTAQ / GPTQ+ReQuant, and for plain GPTQ unless
    ``policy.share_plain_hessian`` is off. Members of a sequential group read
    one input (checked during collection, see :class:`_StatisticsPass`), so a
    shared Hessian equals each member's own, bit for bit. Routed experts are
    H-only.
    """
    collect_dxxt = policy.collect_dxxt and not routed_expert
    phase1_dxxt = policy.use_phase1_dxxt and not routed_expert
    wrappers = {}
    for name in names:
        mod = block.linears[name]
        if policy.use_requant:
            wrappers[name] = GPTQReQuant(
                mod,
                use_dxxt=collect_dxxt,
                use_phase1_dxxt=phase1_dxxt,
                use_phase2_dxxt=collect_dxxt and not policy.use_phase1_dxxt,
            )
        elif phase1_dxxt:
            wrappers[name] = GPTAQ(mod)
        else:
            wrappers[name] = GPTQ(mod)
        wrappers[name].quantizer = _make_quantizer(session.config)
    first = names[0]
    shared = isinstance(wrappers[first], (GPTAQ, GPTQReQuant)) or policy.share_plain_hessian
    if shared:
        # The other members are pointed at the first one's statistics after
        # the merge; drop the accumulators they would never fill.
        for name in names[1:]:
            wrappers[name].H = None
            if getattr(wrappers[name], "dXXT", None) is not None:
                wrappers[name].dXXT = None
    if collect_dxxt and block.fp_cache is not None:
        wrappers[first].fp_inp = block.fp_cache.fp_cache[first]
    return wrappers, shared, collect_dxxt


class _StopStatistics(BaseException):
    """Ends a statistics-only block forward once every hooked linear has fired.

    A ``BaseException`` so model code that catches ``Exception`` around a
    projection (e.g. a kernel fallback) cannot swallow it and repeat the call.
    """


class _StatisticsPass:
    """Statistics hooks and block forwards of one solve step.

    A step is one sequential group or one routed-expert dependency stage
    (``group_states`` holds ``(names, wrappers, shared, collect_dxxt)`` per
    group). Every batch:

    * each hooked linear (a shared group's first member, every member
      otherwise) feeds its wrapper;
    * the members of a shared group must receive the first member's input
      (the same tensor, or equal values) equally often; anything else would
      make the shared Hessian wrong, so the pass raises.

    With ``early_stop`` the first batch runs the whole block and counts the
    hooked linears' calls. If each was called exactly once, later batches stop
    the block right after the last hooked linear fires: nothing computed after
    that point feeds the statistics, so they are unchanged while the rest of
    the block (attention, the MoE, ...) is skipped. Data-dependent call
    patterns (routed experts) must not use it.
    """

    def __init__(self, linears, group_states, *, early_stop: bool, handles: list | None = None):
        # Hook handles are appended to ``handles`` (owned by the caller's
        # removal context) as they are registered.
        self.handles: list = [] if handles is None else handles
        self.forwards = 0
        self.early_stopped = 0
        self._early_stop_wanted = early_stop
        self._early_stop = False
        self._probed = False
        self._stopped = False
        self._calls: dict[str, int] = {}
        # Shared-input witness, per group: each member's call count and, per
        # call round, the first input seen (released when the round is full).
        self._member_calls: dict[tuple, dict[str, int]] = {}
        self._rounds: dict[tuple, list] = {}
        for names, wrappers, shared, _collect_dxxt in group_states:
            for name in names[:1] if shared else names:
                self._calls[name] = 0
                self.handles.append(
                    unwrap_weight_module(linears[name]).register_forward_hook(
                        self._statistics_hook(name, wrappers[name])
                    )
                )
            if shared and len(names) > 1:
                group = tuple(names)
                for name in names:
                    self.handles.append(
                        unwrap_weight_module(linears[name]).register_forward_pre_hook(
                            self._input_witness(group, name)
                        )
                    )

    def _statistics_hook(self, name, wrapper):
        def hook(_module, inp, out):
            if self._stopped:
                # The stop was swallowed and the call repeated: count it once.
                return
            wrapper.add_batch(inp[0].data, out.data)
            self._calls[name] += 1
            if self._early_stop and all(self._calls.values()):
                self._stopped = True
                raise _StopStatistics

        return hook

    def _input_witness(self, group, name):
        def hook(_module, args):
            if not args:
                return
            inp = args[0]
            calls = self._member_calls.setdefault(group, {})
            k = calls.get(name, 0)
            calls[name] = k + 1
            rounds = self._rounds.setdefault(group, [])
            if k == len(rounds):
                rounds.append([inp, name, 1])
                return
            reference, first_name, seen = rounds[k]
            if reference is not inp and not (
                reference.shape == inp.shape and torch.equal(reference, inp)
            ):
                raise RuntimeError(
                    f"{first_name} and {name} are grouped to share one Hessian but "
                    "received different inputs. For plain GPTQ set "
                    "AUTOQUANT_GPTQ_SHARE_HESSIAN=0; GPTAQ / ReQuant require "
                    "ModelAnalyzer.get_sequential_groups to group only linears "
                    "that read the same input."
                )
            rounds[k][2] = seen + 1
            if seen + 1 == len(group):
                rounds[k][0] = None

        return hook

    def _check_complete_forward(self) -> None:
        for group, calls in self._member_calls.items():
            counts = {name: calls.get(name, 0) for name in group}
            if len(set(counts.values())) > 1:
                raise RuntimeError(
                    f"Linears {list(group)} share one Hessian but were called "
                    f"{counts} times in one block forward. For plain GPTQ set "
                    "AUTOQUANT_GPTQ_SHARE_HESSIAN=0."
                )

    def run(self, layer, activations, input_indices, ctx, layer_idx, dev) -> None:
        for indices in _iter_index_batches(input_indices, ctx.batch_size):
            self._calls = dict.fromkeys(self._calls, 0)
            self._member_calls.clear()
            self._rounds.clear()
            self._stopped = False
            extra_args, kwargs = ctx.resized(layer_idx, len(indices))
            batch = _bank_batch(activations, _bank_rows(indices), dev)
            self.forwards += 1
            try:
                _run_block(layer, batch, extra_args, kwargs, dev)
            except _StopStatistics:
                self.early_stopped += 1
            else:
                if not self._stopped:
                    self._check_complete_forward()
            del batch
            if not self._probed:
                self._probed = True
                self._early_stop = self._early_stop_wanted and all(
                    count == 1 for count in self._calls.values()
                )
        self._rounds.clear()


def _collect_statistics(session: _Session, block: _Block, group_states, *, early_stop: bool) -> None:
    """Run the statistics forwards of one solve step over this rank's shard."""
    with _removing_hooks([]) as handles:
        stats = _StatisticsPass(block.linears, group_states, early_stop=early_stop, handles=handles)
        stats.run(block.layer, session.inps, session.local_rows, session.ctx, block.index, block.dev)
    block.timer.forwards += stats.forwards
    block.timer.early_stopped += stats.early_stopped


def _share_first_statistics(names, wrappers) -> None:
    """Point the other members of a shared group at the first linear's statistics."""
    first = names[0]
    for name in names[1:]:
        wrappers[name].H = wrappers[first].H
        wrappers[name].nsamples = wrappers[first].nsamples
        if hasattr(wrappers[name], "dXXT"):
            wrappers[name].dXXT = getattr(wrappers[first], "dXXT", None)


def _merge_group_hessians(dpc, names, wrappers, shared, collect_dxxt, dev) -> None:
    first = names[0]
    if shared:
        dpc.merge_hessian_(
            wrappers[first].H,
            getattr(wrappers[first], "dXXT", None) if collect_dxxt else None,
            wrappers[first].nsamples,
            device=dev,
        )
        _share_first_statistics(names, wrappers)
    else:
        for name in names:
            dpc.merge_hessian_(wrappers[name].H, None, wrappers[name].nsamples, device=dev)


def _merge_stage_hessians(dpc, group_states, dev) -> None:
    """One packed all-reduce per Hessian shape for a whole expert stage."""
    merge_entries = []
    for names, wrappers, shared, collect_dxxt in group_states:
        if shared:
            first = names[0]
            dXXT = getattr(wrappers[first], "dXXT", None) if collect_dxxt else None
            merge_entries.append((wrappers[first].H, dXXT, float(wrappers[first].nsamples)))
        else:
            for name in names:
                merge_entries.append((wrappers[name].H, None, float(wrappers[name].nsamples)))
    # Flush cached blocks first: after layer N-1 the allocator is often
    # fragmented, and a full expert stack (256×2048²×4B) needs a large
    # contiguous slab even though chunked merge caps the temp peak. Without
    # DP the merge is a no-op, so the flush would only cost re-allocations.
    if dpc.enabled and len(merge_entries) > 1:
        cleanup_memory(collect=False, empty_cache=True)
    dpc.merge_hessians_batched_(merge_entries, device=dev)
    for names, wrappers, shared, _ in group_states:
        if shared:
            _share_first_statistics(names, wrappers)


def _drop_solve_buffers(wrappers) -> None:
    """Release statistics on a rank that will not solve these wrappers."""
    for wrapper in wrappers.values():
        if isinstance(wrapper, GPTQReQuant):
            wrapper.drop_solve_buffers()
        else:
            wrapper.H = None
            if hasattr(wrapper, "dXXT"):
                wrapper.dXXT = None


def _sync_phase1(session: _Session, policy: _GPTQPolicy, block: _Block, names, owners, qkeys) -> None:
    """EP: broadcast each owner's quantizer (and weight unless ReQuant overwrites it)."""
    if session.ep_solve and names:
        session.dpc.sync_solved_state_(
            block.linears,
            names,
            owners,
            quantizers=session.quantizers,
            qkeys_by_name=qkeys,
            include_weight=not policy.use_requant,
            include_quantizer=True,
            device=block.dev,
            label=f"layer{block.index}.gptq-p1",
        )


def _sync_phase2(session: _Session, policy: _GPTQPolicy, block: _Block, names, owners) -> None:
    """EP: broadcast the ReQuant-refined weights."""
    if policy.use_requant and session.ep_solve and names:
        session.dpc.sync_solved_state_(
            block.linears,
            names,
            owners,
            include_weight=True,
            include_quantizer=False,
            device=block.dev,
            label=f"layer{block.index}.gptq-p2",
        )


def _joint_qk_step(session: _Session, policy: _GPTQPolicy, block: _Block, names) -> JointQKStep | None:
    """The joint Q/K step of this group, or ``None`` (not joint mode / no q_proj, k_proj here)."""
    if policy.joint_qk is None or _is_routed_expert_group(names):
        return None
    gla = policy.joint_qk.gla
    pair = (find_gla_pair if gla else find_qk_pair)(block.layer, block.linears, names)
    if pair is None:
        return None
    if block.fp_cache is None:
        raise RuntimeError("joint Q/K refinement needs the full-precision input cache (ReQuant dXXT)")
    return (GLAReadoutStep if gla else JointQKStep)(
        pair,
        block.linears,
        policy.joint_qk,
        layer_idx=block.index,
        dev=block.dev,
        store_device=session.plan.inps_device,
        dpc=session.dpc,
    )


def _solve_serial_group(session: _Session, policy: _GPTQPolicy, block: _Block, names) -> None:
    """Collect, merge, solve and synchronize one sequential group.

    Under joint Q/K refinement the group holding ``q_proj`` / ``k_proj`` also
    records the teacher (before Phase-1) and student inputs of the pair, runs
    their Phase-1 without a ReQuant job, and refines them jointly on every
    rank after the group's ordinary ReQuant jobs, before the next group.
    """
    dpc, config, timer = session.dpc, session.config, block.timer
    if block.pending_qk is not None and not block.pending_qk[0].defers_past(names):
        _finish_joint_qk(session, block)
    routed_expert = _is_routed_expert_group(names)
    joint = _joint_qk_step(session, policy, block, names)
    joint_names = set(joint.names) if joint is not None else set()
    wrappers, shared, collect_dxxt = _make_group_wrappers(
        session, policy, block, names, routed_expert=routed_expert
    )
    if joint is not None:
        with timer.stage("qk"):
            # The FP cache list is consumed by the statistics forward; keep the entries.
            joint.prepare(
                block.fp_cache.fp_cache[names[0]],
                session.ctx,
                len(session.local_rows),
                session.inps.shape[1],
            )
    with timer.stage("stats"):
        with joint.capture_student() if joint is not None else nullcontext():
            _collect_statistics(
                session,
                block,
                [(names, wrappers, shared, collect_dxxt)],
                early_stop=policy.early_stop and not routed_expert,
            )
    with timer.stage("merge"):
        _merge_group_hessians(dpc, names, wrappers, shared, collect_dxxt, block.dev)

    owner = _solve_group_owner(names, dpc)
    owners = {name: owner for name in names}
    qkeys = {name: _quantizer_key(block.index, name) for name in names}
    owned = (not session.ep_solve) or owner == dpc.rank
    with timer.stage("solve"):
        for name in names:
            if owned:
                _fasterquant(
                    wrappers[name],
                    config,
                    defer_requant=policy.use_requant,
                    linear_name=name,
                    # q / k under joint mode: Phase-1 only (the joint solver is their Phase-2).
                    **({"phase2": False} if name in joint_names else {}),
                )
            else:
                _drop_solve_buffers({name: wrappers[name]})
            session.quantizers[qkeys[name]] = _solved_quantizer(wrappers[name], config, owned=owned)
    block.qkeys.extend(qkeys.values())

    # With ReQuant, skip Phase-1 weight traffic (Phase-2 overwrites); still
    # sync the quantizer. Without ReQuant, sync both once.
    with timer.stage("sync"):
        _sync_phase1(session, policy, block, names, owners, qkeys)
        if joint is not None and session.ep_solve:
            # Every rank refines q / k on its own shard: all need the Phase-1 codes.
            dpc.sync_solved_state_(
                block.linears,
                list(joint.names),
                owners,
                include_weight=True,
                include_quantizer=False,
                device=block.dev,
                label=f"layer{block.index}.qk-p1",
            )
    if policy.use_requant and owned:
        jobs = _collect_pending_requant_jobs([(names, wrappers)])
        if jobs:
            with timer.stage("requant"):
                _execute_requant_jobs(jobs, workers=policy.workers, device=block.dev)
    with timer.stage("sync"):
        # Before the joint step, so its attention-output guard sees the final v_proj on
        # every rank; q / k need no sync (every rank takes the same decisions).
        _sync_phase2(session, policy, block, [n for n in names if n not in joint_names], owners)
    if joint is not None:
        block.pending_qk = (joint, qkeys[joint.pair.q], qkeys[joint.pair.k])
        if not joint.deferrable:
            _finish_joint_qk(session, block)
    _free_group_wrappers(wrappers, empty_cache=False)


def _finish_joint_qk(session: _Session, block: _Block) -> None:
    """Run the pending joint Q/K solve of ``block``.

    Softmax attention solves right after its group. A GLA step waits until
    the later groups whose inputs do not depend on the readout (the output
    and forget gate projections) are quantized, so its student gates are the
    deployed ones, and still finishes before ``o_proj`` statistics.
    """
    joint, q_key, k_key = block.pending_qk
    block.pending_qk = None
    with block.timer.stage("qk"):
        stats = joint.solve(session.quantizers[q_key], session.quantizers[k_key])
    if session.dpc.is_main:
        logger.info("layer %d: joint Q/K refinement %s", block.index, _describe_joint_qk(stats))


def _solve_expert_stage(session: _Session, policy: _GPTQPolicy, block: _Block, groups) -> None:
    """One forward collects H for every routed expert group of a dependency stage.

    Owned groups then run Phase-1 (intra-rank parallel) and the deferred
    Phase-2 before the next stage's forward. Routing decides which experts a
    forward calls, so these forwards always run the whole block.
    """
    dpc, config, timer = session.dpc, session.config, block.timer
    group_states = []
    for names in groups:
        wrappers, shared, collect_dxxt = _make_group_wrappers(
            session, policy, block, names, routed_expert=True
        )
        group_states.append((names, wrappers, shared, collect_dxxt))
    with timer.stage("stats"):
        _collect_statistics(session, block, group_states, early_stop=False)
    with timer.stage("merge"):
        _merge_stage_hessians(dpc, group_states, block.dev)

    owned_groups = []
    sync_names = []
    owners = {}
    qkeys = {}
    for names, wrappers, _, _ in group_states:
        owner = _solve_group_owner(names, dpc)
        for name in names:
            sync_names.append(name)
            owners[name] = owner
            qkeys[name] = _quantizer_key(block.index, name)
        if not session.ep_solve or owner == dpc.rank:
            owned_groups.append((names, wrappers))
        else:
            _drop_solve_buffers(wrappers)

    with timer.stage("solve"):
        _run_owned_fasterquant_parallel(
            owned_groups,
            config=config,
            workers=policy.workers,
            device=block.dev,
            defer_requant=policy.use_requant,
        )
        for names, wrappers, _, _ in group_states:
            for name in names:
                owned = (not session.ep_solve) or owners[name] == dpc.rank
                session.quantizers[qkeys[name]] = _solved_quantizer(wrappers[name], config, owned=owned)
    block.qkeys.extend(qkeys[name] for name in sync_names)

    with timer.stage("sync"):
        _sync_phase1(session, policy, block, sync_names, owners, qkeys)
    if policy.use_requant:
        jobs = _collect_pending_requant_jobs(owned_groups)
        if jobs:
            logger.debug(
                "gptq Phase-2 shape-batched ReQuant: %d jobs on rank %d (workers=%s)",
                len(jobs),
                dpc.rank,
                policy.workers,
            )
            with timer.stage("requant"):
                _execute_requant_jobs(jobs, workers=policy.workers, device=block.dev)
        with timer.stage("sync"):
            _sync_phase2(session, policy, block, sync_names, owners)
    for _, wrappers, _, _ in group_states:
        _free_group_wrappers(wrappers, empty_cache=False)


def _quantize_gptq_block(session: _Session, policy: _GPTQPolicy, block: _Block) -> None:
    """Quantize every group of ``block``, then advance the quantized activations."""
    timer = block.timer
    if policy.collect_dxxt:
        # Cache names come from the filtered groups the wrappers consume.
        with timer.stage("fp"):
            bits_config = disable_act_quant(block.layer) if policy.use_requant else None
            try:
                block.fp_cache = _capture_fp_block_inputs(
                    block.layer,
                    block.linears,
                    block.groups,
                    session.fp_inps,
                    session.local_rows,
                    session.ctx,
                    block.index,
                    block.dev,
                    session.plan.inps_device,
                )
            finally:
                if bits_config is not None:
                    enable_act_quant(block.layer, bits_config)
    for kind, groups in _partition_sequential_groups(block.groups):
        if kind == "serial":
            _solve_serial_group(session, policy, block, groups[0])
        else:
            if block.pending_qk is not None:
                _finish_joint_qk(session, block)
            _solve_expert_stage(session, policy, block, groups)
    if block.pending_qk is not None:
        _finish_joint_qk(session, block)
    with timer.stage("update"):
        _forward_calibration_batches(
            block.layer, session.inps, session.local_rows, session.ctx, block.index, block.dev, update=True
        )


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

    ``solve_intra_parallel`` is the width of owned expert-group solves on this
    rank: shape-batched Phase-1 / Phase-2 for GPTQ+ReQuant wrappers, a thread +
    CUDA-stream fallback otherwise (act-order, GPTAQ ``P``). Non-expert
    sequential groups stay serial.

    ``disk_ctx`` (a :class:`~auto_quant.modeling.disk_layerwise.DiskLayerwiseContext`)
    enables disk streaming: blocks start on the ``meta`` device, are hydrated from
    the source checkpoint right before quantization, saved to an incremental
    per-layer checkpoint right after, and released again. Every committed
    boundary is a resume point, and the returned mapping then serves committed
    blocks' quantizers from their layer files (see
    :class:`~auto_quant.calibration.quantizer_store.QuantizerStore`).

    Temporary run state (``use_cache``, hooks, capture wrappers, progress) is
    restored when the run fails; see :func:`_calibration_session` for what a
    retry has to reload.
    """
    with _calibration_session(model) as progress:
        return _run_gptq_family(
            model,
            config,
            batches,
            progress,
            device=device,
            seqlen=seqlen,
            device_map=device_map,
            disk_ctx=disk_ctx,
            acts_device=acts_device,
            hessian_device=hessian_device,
            expert_parallel_solve=expert_parallel_solve,
            solve_intra_parallel=solve_intra_parallel,
        )


def _run_gptq_family(
    model,
    config,
    batches,
    progress,
    *,
    device,
    seqlen,
    device_map,
    disk_ctx,
    acts_device,
    hessian_device,
    expert_parallel_solve,
    solve_intra_parallel,
):
    # Phase-1: owned expert groups are independent and run between Hessian merge
    # and weight sync (no NCCL inside the solve), so intra-rank streams are safe
    # under EP. Forcing serial left each 4090 solving ~32 experts one-by-one and
    # sat at ~15% util. Phase-2 stays shape-batched (bit-exact, no ThreadPool).
    # Shape-batched Phase-1/2: auto = all same-shaped owned linears on this rank.
    phase1_auto = dp.resolve_solve_intra_parallel(solve_intra_parallel, 64, cap=None)
    phase2_auto = dp.resolve_solve_intra_parallel(solve_intra_parallel, 64, cap=None)
    # Validate before any rotation / capture work.
    joint_qk = joint_qk_settings(config, driver="gptq_family")
    session = _open_session(
        model,
        config,
        batches,
        device=device,
        device_map=device_map,
        disk_ctx=disk_ctx,
        acts_device=acts_device,
        hessian_device=hessian_device,
        expert_parallel_solve=expert_parallel_solve,
        solve_intra_parallel=solve_intra_parallel,
        log_details=" (gptq_phase1_shape_batch_auto=%s gptq_phase2_shape_batch_auto=%s)",
        log_args=(phase1_auto, phase2_auto),
    )
    use_requant = bool(getattr(config, "use_requant", False))
    use_phase1_dxxt = config.algorithm == "gptaq"
    policy = _GPTQPolicy(
        use_requant=use_requant,
        use_phase1_dxxt=use_phase1_dxxt,
        collect_dxxt=use_phase1_dxxt or use_requant,
        workers=solve_intra_parallel,
        share_plain_hessian=_env_flag("AUTOQUANT_GPTQ_SHARE_HESSIAN", True),
        early_stop=_env_flag("AUTOQUANT_STATS_EARLY_STOP", True),
        joint_qk=joint_qk,
    )
    if session.dpc.is_main:
        logger.info(
            "GPTQ calibration: share_plain_hessian=%s stats_early_stop=%s",
            policy.share_plain_hessian,
            policy.early_stop,
        )
        a_bits = int(getattr(config, "a_bits", 16))
        if a_bits < 16 and use_requant:
            dxxt_kind = "same-residual AQ"
        elif use_requant:
            dxxt_kind = "A16 two-stream residual"
        elif policy.collect_dxxt:
            dxxt_kind = "GPTAQ phase-1 two-stream"
        else:
            dxxt_kind = "off"
        logger.info(
            "ReQuant alignment: collect_dxxt=%s phase2_dxxt=%s a_bits=%d (%s)",
            policy.collect_dxxt, use_requant and not use_phase1_dxxt, a_bits, dxxt_kind,
        )
        rq = getattr(config, "requant", None)
        if use_requant and rq is not None:
            logger.info(
                "ReQuant Phase-2: q_proj/k_proj -> %s; other linears -> ordinary ReQuant "
                "(strategy=%s sweeps=%s candidates=%s min_gain_eps=%s)",
                ("GLA readout Q/K (objective=%s metric=%s order=%s tau=%g verify=%s bound_factor=%g radius=%d "
                 "block=%d, one sweep, commit only dL < -tau)"
                 % (joint_qk.objective, joint_qk.readout_metric, joint_qk.order, joint_qk.tau, joint_qk.verify,
                    joint_qk.bound_factor, joint_qk.radius, joint_qk.block))
                if joint_qk is not None and joint_qk.gla else
                "joint alternating Q/K (objective=%s acceptance=%s topk=%s proj_weight=%g guard=%s rounds=%d "
                "radius=%d block=%d, strict decrease)"
                % (joint_qk.objective, joint_qk.acceptance, joint_qk.topk, joint_qk.proj_weight, joint_qk.guard,
                   joint_qk.rounds, joint_qk.radius, joint_qk.block)
                if joint_qk is not None else "ordinary ReQuant",
                getattr(rq, "strategy", "cyclic"), getattr(rq, "num_sweeps", None),
                getattr(rq, "num_candidates", None), getattr(rq, "min_gain_eps", None),
            )
    _capture_calibration(session, batches, seqlen, keep_fp=policy.collect_dxxt)
    _resume_session(session, batches, seqlen, needs_activations=True)

    n_layers = session.n_layers
    progress.start()
    task = progress.add_task(
        "Quantizing · %s%s%s" % (
            config.algorithm, "+ReQuant" if use_requant else "", "+jointQK" if joint_qk else ""
        ),
        total=n_layers - session.start_layer,
    )
    totals = _StageTimer()
    for i in range(session.start_layer, n_layers):
        started = time.perf_counter()
        block = _open_block(session, i, actquant=use_requant)
        try:
            _quantize_gptq_block(session, policy, block)
        finally:
            if use_requant:
                unwrap_block_actquant(block.layer)
        with block.timer.stage("persist"):
            _persist_block(session, block)
            # Chunked Hessian merge no longer needs a 4 GiB slab; avoid empty_cache
            # every layer (stalls early EP ranks). Flush every 4 layers / last.
            if (not session.ep_solve) or ((i - session.start_layer + 1) % 4 == 0) or (i + 1 == n_layers):
                cleanup_memory(collect=False, empty_cache=True)
        progress.advance(task)
        totals.add(block.timer)
        if session.dpc.is_main:
            logger.info(
                "%s%s: layer %d/%d done on %s (%d groups) in %.1fs (%s)",
                config.algorithm, "+requant" if use_requant else "",
                i + 1, n_layers, block.dev, len(block.sequential),
                time.perf_counter() - started, block.timer.summary(),
            )
        del block
    if session.dpc.is_main and n_layers > session.start_layer:
        logger.info(
            "%s%s: stage totals over %d layers (s): %s",
            config.algorithm, "+requant" if use_requant else "",
            n_layers - session.start_layer, totals.summary(),
        )
    return session.quantizers.result()


# -- RTN ---------------------------------------------------------------------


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
    ``solve_intra_parallel``: width of the within-rank shape-batched ReQuant
    solves (same-shaped owned linears stacked on a batch dim); ``0`` means
    auto. ``AUTOQUANT_REQUANT_CHUNK_BYTES`` additionally bounds one batch's
    estimated peak device bytes.

    ``disk_ctx`` (a :class:`~auto_quant.modeling.disk_layerwise.DiskLayerwiseContext`)
    enables disk streaming: blocks start on the ``meta`` device, are hydrated from
    the source checkpoint right before quantization, saved to an incremental
    per-layer checkpoint right after, and released again (see
    :func:`run_gptq_family` for resume points and the returned mapping).

    Temporary run state is restored when the run fails (see
    :func:`_calibration_session`).
    """
    with _calibration_session(model) as progress:
        return _run_rtn(
            model,
            config,
            batches,
            progress,
            device=device,
            seqlen=seqlen,
            device_map=device_map,
            disk_ctx=disk_ctx,
            acts_device=acts_device,
            hessian_device=hessian_device,
            expert_parallel_solve=expert_parallel_solve,
            solve_intra_parallel=solve_intra_parallel,
        )


def _requant_args(config, solve_intra_parallel) -> SimpleNamespace:
    rq = config.requant
    return SimpleNamespace(
        requant_sweeps=rq.num_sweeps,
        requant_candidates=rq.num_candidates,
        requant_beta=rq.beta,
        requant_min_gain_eps=rq.min_gain_eps,
        requant_early_stop_consecutive_cols=getattr(rq, "early_stop_consecutive_cols", 0),
        requant_strategy=str(getattr(rq, "strategy", "cyclic")),
        solve_intra_parallel=solve_intra_parallel,
        percdamp=getattr(config, "damp_percent", 0.01),
    )


def _run_rtn(
    model,
    config,
    batches,
    progress,
    *,
    device,
    seqlen,
    device_map,
    disk_ctx,
    acts_device,
    hessian_device,
    expert_parallel_solve,
    solve_intra_parallel,
):
    if joint_qk_requested(config):
        # Raises: joint Q/K refinement is a GPTQ-family Phase-2 solver.
        joint_qk_settings(config, driver="rtn")
    session = _open_session(
        model,
        config,
        batches,
        device=device,
        device_map=device_map,
        disk_ctx=disk_ctx,
        acts_device=acts_device,
        hessian_device=hessian_device,
        expert_parallel_solve=expert_parallel_solve,
        solve_intra_parallel=solve_intra_parallel,
    )
    dpc, quantizers = session.dpc, session.quantizers
    use_requant = bool(getattr(config, "use_requant", False)) and getattr(
        config.requant if hasattr(config, "requant") else config, "num_sweeps", 0
    ) > 0
    gs = _group_size(config)

    rq_args = None
    if use_requant:
        # RTN itself needs no calibration, but ReQuant runs block forwards;
        # ``requant_layer`` merges the per-rank Hessians so every rank applies
        # the same update and keeps its own bank shard in sync.
        if batches is None:
            raise ValueError("RTN+ReQuant requires calibration batches.")
        _capture_calibration(session, batches, seqlen, keep_fp=True)
        rq_args = _requant_args(config, solve_intra_parallel)
    _resume_session(session, batches, seqlen, needs_activations=use_requant)

    n_layers = session.n_layers
    progress.start()
    task = progress.add_task(
        "Quantizing · RTN%s" % ("+ReQuant" if use_requant else ""), total=n_layers - session.start_layer
    )
    for i in range(session.start_layer, n_layers):
        _t0 = time.time()
        t_fp_fwd = t_rtn = t_rtn_sync = t_requant = t_inps_upd = t_save = 0.0
        block = _open_block(session, i)
        layer, full, sequential, dev = block.layer, block.linears, block.sequential, block.dev

        fp_weights = None
        if use_requant:
            _t = time.time()
            # RTN Phase-2 is H-only; it needs no two-stream FP input cache.
            fp_weights = _clone_requant_fp_weights(full, i, config, dpc, session.ep_solve)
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
            q_key = _quantizer_key(i, name)
            owner = dpc.owner_for_linear(name) if session.ep_solve else dpc.rank
            sync_names.append(name)
            qkeys_by_name[name] = q_key
            name_to_owner[name] = owner
            quantizer = _make_quantizer(config, weight_groupsize=gs)
            if (not session.ep_solve) or owner == dpc.rank:
                weight = mod.weight.data
                quantizer.find_params(weight)
                q_weight, _, _ = quantizer.fake_quantize(weight)
                mod.weight.data = q_weight.to(layer_dtype)
            quantizers[q_key] = quantizer
        block.qkeys.extend(qkeys_by_name.values())
        t_rtn = time.time() - _t

        if session.ep_solve and sync_names:
            _t = time.time()
            dpc.sync_module_weights_(full, sync_names, name_to_owner, device=dev)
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
            dev_kwargs = _to_dev(session.ctx.kwargs(i), dev)
            requant_layer(
                layer, full, sequential, i, quantizers, fp_weights,
                session.inps, dev_kwargs.get("attention_mask"), dev_kwargs.get("position_ids"),
                dev_kwargs.get("position_embeddings"), rq_args, dev,
                input_indices=session.local_rows,
                group=dpc.group,
                fp_inputs_cache=None,
                expert_parallel_solve=session.ep_solve,
                forward_batch_size=session.ctx.batch_size,
                context_batch_size=session.ctx.batch_size,
            )
            del fp_weights
            for name in sync_names:
                q_key = qkeys_by_name[name]
                quantizers[q_key] = quantizers[q_key].cpu()
            t_requant = time.time() - _t
            _t = time.time()
            _forward_calibration_batches(
                layer, session.inps, session.local_rows, session.ctx, i, dev, update=True
            )
            t_inps_upd = time.time() - _t
        else:
            for name in sync_names:
                q_key = qkeys_by_name[name]
                quantizers[q_key] = quantizers[q_key].cpu()

        _t = time.time()
        del layer, full
        _persist_block(session, block)
        t_save = time.time() - _t
        cleanup_memory(collect=False, empty_cache=True)
        progress.advance(task)
        if dpc.is_main:
            logger.info(
                "RTN%s layer %d/%d done on %s (%d groups) in %.1fs "
                "(fp=%.1f rtn=%.1f rtn_sync=%.1f requant=%.1f inps=%.1f save=%.1f)",
                "+requant" if use_requant else "", i + 1, n_layers, dev,
                len(sequential), time.time() - _t0,
                t_fp_fwd, t_rtn, t_rtn_sync, t_requant, t_inps_upd, t_save,
            )
        del block
    return quantizers.result()
