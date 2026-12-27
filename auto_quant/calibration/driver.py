"""Block-wise PTQ driver.

Runs the calibration / quantization loop (GPTQ / GPTAQ / RTN) on top of a
generic :class:`~auto_quant.modeling.analyzer.ModelAnalyzer`, keeping the
per-block math architecture-generic (dense + MoE).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import itertools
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
    act_quantizers,
    check_act_quant_settings,
    configure_block_actquant,
    disable_act_quant,
    enable_act_quant,
    unwrap_block_actquant,
    unwrap_weight_module,
    wrap_block_actquant,
)
from auto_quant.algorithms.quantization.key_cache import check_key_cache, key_cache_settings, wrap_block_key_cache
from auto_quant.calibration.bank_reader import BankReader
from auto_quant.calibration.mlp_replay import MLPReplay, split_routed, statistics_budget
from auto_quant.calibration.qk_phase2 import (
    JointQKSettings,
    JointQKStep,
    describe as _describe_joint_qk,
    find_qk_pair,
    joint_qk_requested,
    joint_qk_settings,
)
from auto_quant.calibration.quantizer_store import QuantizerStore
from auto_quant.calibration.residual_targets import ResidualTargets, find_residual_sites
from auto_quant.calibration.run_settings import effective_settings
from auto_quant.algorithms.transforms.rotation import exactness
from auto_quant.algorithms.transforms.rotation.config import check_mode
from auto_quant.algorithms.transforms.rotation.local import STATE_FILE as LOCAL_ROTATION_FILE
from auto_quant.algorithms.transforms.rotation.local import LocalRotation, parse_sites
from auto_quant.algorithms.transforms.rotation.record import refuse_rotated_source
from auto_quant.algorithms.transforms.rotation.transform import (
    available_rotation,
    refuse_second_rotation,
)
from auto_quant.export.exporter import write_quant_settings
from auto_quant.kernels.hessian import (
    accumulate_target_,
    configure_residual_arithmetic,
    get_residual_arithmetic,
    residual_arithmetic,
    target_residual,
)
from auto_quant.kernels import requant_diag
from auto_quant.kernels.token_mask import CumulativeTokenMask
from auto_quant.config import OBJECTIVE_SETTINGS, REQUANT_COMPENSATION, check_quant_config_supported, resolve_requant_policy
from auto_quant.kernels.gptaq import GPTAQ
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.hessian import cleanup_memory, configure_hessian_device
from auto_quant.kernels.quant_primitives import WeightQuantizer, replace_weight_
from auto_quant.kernels.requant import (
    FPInputsCache,
    GPTQReQuant,
    SolverTally,
    StopAfterRecording,
    StopStatistics,
    _ablation_arm,
    _execute_gptq_phase1_shape_batched,
    _execute_requant_jobs,
    _share_group_statistics,
    reference_scope_arm,
    requant_layer,
    solver_tally,
    stored_weight_dtype,
)
from auto_quant.modeling.analyzer import ModelAnalyzer, is_control_linear
from auto_quant.modeling.dependency import (
    ForwardOrderWitness,
    dependency_stages,
    forward_order_check_enabled,
    projection_site,
)
# Block capture / replay lives in a shared module (evaluation uses it too);
# the private aliases keep existing imports from this module working.
from auto_quant.modeling.block_replay import (
    BlockContext as _BlockContext,
    ContextRecorder,
    ModulePlacement,
    StopForward as _StopForward,
    block_layer_types as _block_layer_types,
    capture_per_type_kwargs as _capture_per_type_kwargs,
    has_window_tensor,
    hybrid_reason as _hybrid_reason,
    keep_window_tensors,
    run_block as _run_block,
    to_device as _to_dev,
)
from auto_quant.modeling.disk_layerwise import NON_BLOCK_FILE, release_module_, save_rotated_non_block
from auto_quant.modeling.ngram_embedding import pin_ngram_tables_
from auto_quant.modeling.resume_checkpoints import (
    ActivationCheckpoint,
    ManifestError,
    Problem,
    identity_changes,
    read_manifest,
    unverified_identity_fields,
)
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.utils import distributed as dp
from auto_quant.utils.fingerprint import model_semantics
from auto_quant.utils.host_memory import host_bank, release_unused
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


def _rotation_asked_for(rotation) -> bool:
    """Whether this rotation was chosen, not only on by default: a run then never goes on without it."""
    return (
        getattr(rotation, "required", True)
        or str(_plain(getattr(rotation, "scheme", "auto"))) == "local"
        or str(_plain(getattr(rotation, "mode", "quarot"))) != "quarot"
    )


def _rotation_scheme(analyzer, config) -> str | None:
    """How this run rotates the model: ``global``, ``local`` or, for an unrotated run, ``None``.

    The rotation is on by default. A model it does not support is quantized unrotated with a warning, and
    ``config.rotation.enabled`` is cleared so that the checkpoint says so; a rotation asked for explicitly
    (:func:`_rotation_asked_for`) raises instead. In the same way ``config.rotation`` loses the online transforms
    this model does not get (:func:`available_rotation`).
    """
    rotation = getattr(config, "rotation", None)
    if rotation is None or not getattr(rotation, "enabled", False):
        return None
    asked, mode = (str(_plain(getattr(rotation, key, value))) for key, value in (("scheme", "auto"), ("mode", "quarot")))
    check_mode(mode)
    hyper = analyzer.has_hyper_connections
    if asked == "local" and mode != "quarot":
        raise AutoQuantConfigurationError(f"rotation.scheme={asked} is a scheme of rotation.mode=quarot.")
    if hyper and (asked == "global" or mode == "spinquant"):
        raise AutoQuantConfigurationError(
            "A model with hyper-connections has no rotation of its residual stream: every coordinate passes a gate of "
            "its own that changes with the token, and only permutations and signs commute with such gates. "
            "rotation.mode=quarot with rotation.scheme=auto or local rotates around the quantized linears instead."
        )
    if hyper or asked == "local":  # its transforms are those of ``local_sites``
        config.rotation = dataclasses.replace(rotation, online_compensation=False, cross_head_hadamard=False)
        config.rotation.applied = {"scheme": "local"}
        return "local"
    if analyzer.supports_rotation():
        if mode == "quarot":
            config.rotation = available_rotation(analyzer, rotation)
        return "global"
    problem = (
        f"{exactness.rotation_name(rotation)} supports RMSNorm causal LMs with the Llama / Qwen layout "
        "(input_layernorm / post_attention_layernorm, self_attn.*, and a dense mlp.{gate,up,down}_proj or an MoE "
        "with experts / shared_expert), which this model does not have"
    )
    if _rotation_asked_for(rotation):
        raise NotImplementedError(f"Rotation was requested, but {problem}. Switch it off with --no-rotate.")
    logger.warning(
        "Quantizing WITHOUT the rotation that is on by default: %s. Pass --no-rotate to choose this explicitly.", problem
    )
    config.rotation = dataclasses.replace(rotation, enabled=False)
    return None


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
        checked=str(_plain(mode)) != "spinquant",  # by _exact_rotation_scheme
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
    if has_window_tensor(kwargs.get("attention_mask")):
        raise RuntimeError("attention masks that differ between calibration windows are not supported in a hybrid decoder.")
    per_type, shared_kwargs, captured_args = _capture_per_type_kwargs(
        model,
        analyzer,
        batches[0],
        device,
        layer_types,
    )
    shared_kwargs = keep_window_tensors(shared_kwargs, kwargs)
    if has_window_tensor(extra_args):
        captured_args = extra_args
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
    # them in full precision like the reference recipes do. Qwen4: also the linears that
    # mix and weight the copies of the residual stream, the projections of the n-gram
    # embedding and the sparse-attention index. They gate or route, hold about 1% of the
    # backbone and stay in full precision, as in the vendor's build.
    if is_control_linear(name):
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
    residual: ResidualTargets | None = None,
) -> FPInputsCache:
    """Advance FP activations while caching inputs consumed by dXXT.

    ``residual`` also records the reference residual sums of every batch
    (the targets of the projections that write the residual stream).
    """
    cache = FPInputsCache(
        sequential,
        device=cache_device,
        names=_fp_cache_names(sequential),
    )
    cache.add_hook(linears)
    try:
        for indices in _iter_index_batches(input_indices, ctx.batch_size):
            rows = _bank_rows(indices)
            # The outputs of the block go to the bank: its sum "y" need not go to the host twice.
            stored = {"y": fp_inps[rows]} if isinstance(rows, slice) else {}
            with residual.teacher(stored=stored) if residual is not None and residual.sites else nullcontext():
                _forward_bank_batch(layer, fp_inps, indices, ctx, layer_idx, compute_device, update=True)
    finally:
        cache.clear_hook()
    return cache


def _clone_requant_fp_weights(
    full: dict[str, nn.Module],
    layer_idx: int,
    config,
    dpc: dp.DPContext,
    expert_parallel_solve: bool,
    keep_paired: bool = False,
) -> dict[str, torch.Tensor]:
    """Clone only weights this rank will use as ReQuant FP anchors.

    With ``expert_parallel_solve`` that is the linears this rank solves;
    otherwise every quantized linear (which is also what a streamed
    reference forward swaps back in, see :class:`_StreamedReference`).
    ``keep_paired`` (``requant.mismatch=paired``) also keeps the linears that
    can be paired (everything but routed experts) on every rank: each rank
    measures their row loss and the residual-target statistics on its own
    shard before the merge.

    Clones keep the weight dtype (half the residency of fp32 for bf16 / fp16
    models); ``requant_layer`` upcasts them to fp32 exactly when it builds a
    job.
    """
    fp_weights = {}
    for name, module in full.items():
        if _skip(name, config):
            continue
        if (
            expert_parallel_solve
            and dpc.owner_for_linear(name) != dpc.rank
            and not (keep_paired and ".experts." not in name)
        ):
            continue
        key = f"model.layers.{layer_idx}.{name}"
        fp_weights[key] = module.weight.data.clone()
    return fp_weights


def _move_routed_originals(fp_weights: dict, device) -> None:
    """Move the original weights of the routed experts (in a sparse MoE nearly the whole block) to ``device``.

    Two things read them: the solve of an expert, which copies them to its
    device, and the one replay of the original block that runs behind its MoE
    branch. In between they wait on the host, beside which the Hessians of all
    experts fit on the GPU.
    """
    for key, weight in fp_weights.items():
        if ".experts." in key and weight.device != torch.device(device):
            fp_weights[key] = weight.to(device)


def _behind_routed(states) -> bool:
    """Whether one of the residual states ``states`` depends on what the routed experts return."""
    return not {"y", "Z"}.isdisjoint(states)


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
        store, rows = self._store, self._store["rows"]
        if store["inps"] is None:
            store["inps"] = store["bank"](hidden.shape[-1])
        if rows is not None:
            batch_rows, bank_rows = rows
            store["inps"][bank_rows] = hidden[batch_rows].to(store["dst"])
        store["context"].observe(rest, kwargs, hidden.shape[0], rows)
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
    data-parallel rank never allocates the global bank; its width is that of
    the stream the blocks pass on (several hidden sizes under
    hyper-connections). Batches without owned windows are skipped, except the
    first batch, which always runs so every rank captures the same forward
    context; arguments that differ between windows are returned per owned
    window (:class:`~auto_quant.modeling.block_replay.ContextRecorder`). The
    capture wrapper and every module's placement are restored even when a
    forward fails.
    """
    if inps_device is None:
        inps_device = dev
    nsamples = sum(batch.shape[0] for batch in batches)
    if sample_ids is None:
        sample_ids = range(nsamples)
    lo, hi = _contiguous_range(sample_ids)
    layers = analyzer.get_layers()
    dtype = next(iter(model.parameters())).dtype
    store = {
        "rows": None,
        "inps": None,
        "bank": lambda width: host_bank((hi - lo, seqlen, width), dtype, inps_device, near=dev).zero_(),
        "dst": inps_device,
        "context": ContextRecorder(hi - lo),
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
            if owned or not store["context"].captured:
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
    inps = store["inps"] if store["inps"] is not None else store["bank"](analyzer.hidden_size)
    return (inps, *store["context"].context())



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


_BANK_READER = BankReader()


def _bank_batch(activations: torch.Tensor, rows, dev: torch.device) -> torch.Tensor:
    """Rows ``rows`` of an activation bank as a tensor the block may own.

    A slice is a view, so a bank on another device than ``dev`` is copied once
    (from the host to a GPU by :class:`BankReader`, else by the block's ``.to(dev)``)
    instead of gathered first and copied again.
    On ``dev`` itself the view is cloned, like the gather it replaces, so a
    block that writes into its input cannot corrupt the bank.
    """
    if not isinstance(rows, slice):
        return activations[rows]
    if activations.device.type == "cpu" and dev.type == "cuda":
        return _BANK_READER.read(activations, rows, dev)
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
        _forward_bank_batch(layer, activations, indices, ctx, layer_idx, dev, update=update)


def _forward_bank_batch(layer, activations, indices, ctx, layer_idx, dev, *, update=False) -> None:
    """Forward the bank rows ``indices`` through ``layer`` (writing the outputs back with ``update``)."""
    extra_args, kwargs = ctx.resized(layer_idx, len(indices), indices)
    rows = _bank_rows(indices)
    output = _run_block(layer, _bank_batch(activations, rows, dev), extra_args, kwargs, dev)
    if update:
        if isinstance(rows, slice):
            _BANK_READER.written(activations, rows)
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
        clip_scale_search_dtype=str(getattr(config, "clip_scale_search_dtype", None) or "weight"),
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
    park: torch.device | None = None,
):
    """Phase-1 solve of one wrapper (plus its ReQuant Phase-2 job when ``phase2``, waiting on ``park``: the CPU by default).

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
        rq, policy = config.requant, resolve_requant_policy(config)
        wrapper.fasterquant(
            **common,
            alpha=getattr(config, "alpha", 0.25),
            requant_sweeps=rq.num_sweeps if phase2 else 0,
            requant_candidates=rq.num_candidates,
            requant_anchor_lambda=rq.lambda_anchor,
            requant_min_gain_eps=rq.min_gain_eps,
            requant_early_stop_consecutive_cols=rq.early_stop_consecutive_cols,
            defer_requant=defer_requant,
            linear_name=linear_name,
            requant_strategy=str(getattr(rq, "strategy", "cyclic")),
            requant_threshold=str(getattr(rq, "threshold", "surrogate")),
            requant_compensation=policy.compensation,
            requant_compensation_bound=policy.compensation_bound,
            requant_solve_dtype="float64" if policy.precision in ("high", "mixed") else "float32",
            park=park,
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


def _in_moe(names: Sequence[str]) -> bool:
    """Whether a group belongs to an expert, routed or shared."""
    return all(projection_site(name).moe is not None for name in names)


def _routed_experts(groups: Sequence[Sequence[str]]) -> set[int] | None:
    """The numbers of the routed experts the groups belong to; ``None`` when a group belongs to none."""
    found = [_ROUTED_EXPERT_PREFIX_RE.match(name) for names in groups for name in names]
    return {int(match.group(1).rsplit(".", 1)[1]) for match in found} if found and all(found) else None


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
    park: torch.device | None = None,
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
                **({} if park is None else {"park": park}),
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


def _exact_rotation_scheme(scheme: str | None, model, analyzer, config, dev, disk_ctx) -> str | None:
    """``scheme`` if that rotation cancels on this model (:mod:`...rotation.exactness`), checked before anything is changed.

    If it does not, the model is treated like one without a supported rotation: refused if the rotation was asked
    for, quantized unrotated with a warning if it is only the default, which has to be known to cancel. (SpinQuant,
    never the default, checks itself.)
    """
    rotation = getattr(config, "rotation", None)
    if scheme is None or str(_plain(getattr(rotation, "mode", "quarot"))) == "spinquant":
        return scheme
    problem = _rotation_problem(scheme, model, analyzer, rotation, dev, disk_ctx)
    if problem is None:
        return scheme
    name = exactness.rotation_name(rotation, scheme)
    if _rotation_asked_for(rotation):
        raise NotImplementedError(
            f"Rotation was requested, but {name} is not exact for this model: {problem}. Switch it off with --no-rotate."
        )
    logger.warning(
        "Quantizing WITHOUT the rotation that is on by default: %s may change what this model computes: %s. "
        "Pass --no-rotate to choose this explicitly.", name, problem,
    )
    config.rotation = dataclasses.replace(rotation, enabled=False)
    return None


def _rotation_problem(scheme: str, model, analyzer, rotation, dev, disk_ctx) -> str | None:
    """:func:`exactness.find_problem`, found out by the main rank for all of them."""
    problem = None
    if dp.is_main():
        try:
            problem = exactness.find_problem(
                model, analyzer, rotation, scheme, dev, disk_ctx, asked=_rotation_asked_for(rotation)
            )
        except AutoQuantConfigurationError as error:
            problem = error  # raised below, on every rank
    problem = dp.broadcast_object(problem)
    if isinstance(problem, AutoQuantConfigurationError):
        raise problem
    return problem


def _settle_qk_rotation(model, analyzer, config, dev, disk_ctx) -> None:
    """Rotate the queries and keys of a quantized K cache (R3) only if the attention scores of this model do not see it.

    Otherwise the keys are quantized as they are, with a warning, or not at all if the rotation is ``required``.
    """
    settings, rotation = key_cache_settings(config), getattr(config, "rotation", None)
    if settings["k_bits"] >= 16 or not settings["hadamard"]:
        return
    problem = _rotation_problem("queries_keys", model, analyzer, rotation, dev, disk_ctx)
    if problem is None:
        return
    if rotation.required:
        raise NotImplementedError(
            f"rotation.qk_hadamard, the R3 of QuaRot, is not exact for this model: {problem}. "
            "--no-qk-hadamard quantizes the K cache without it."
        )
    logger.warning("Quantizing the K cache WITHOUT the rotation of queries and keys (R3), on by default: %s.", problem)
    rotation.qk_hadamard = False  # an object of this run: ``_rotation_scheme`` made it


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

    analyzer = ModelAnalyzer(model)
    if not analyzer.supports_rotation():
        raise NotImplementedError(
            "Rotation currently supports RMSNorm causal LMs with the Llama/Qwen "
            "layout; this model is not supported under disk-layerwise streaming."
        )
    stream = StreamingRotation(analyzer, rotation, seed=rotation.seed)
    stream.apply_non_block(device)
    disk_ctx.streaming_rotation = stream
    logger.info("disk-layerwise: streaming rotation enabled (rotate-on-hydrate): %s.", exactness.rotation_name(rotation))


def _store_settings(session: _Session) -> None:
    """Write what the checkpoint needs besides its layer files next to them, and nothing of another run's.

    That is all ``assemble_hf_checkpoint`` has to go by: the tensors and online transforms of the rotation, and in
    ``quant_config.json`` the configuration as it is executed, with the rotation the model really gets.
    Called once the run may continue in this directory: a refused one must not leave its files behind.
    """
    disk_ctx = session.disk_ctx
    if disk_ctx is None or disk_ctx.save_dir is None or not dp.is_main():
        return
    rotation = disk_ctx.streaming_rotation
    local = isinstance(rotation, LocalRotation)
    for name, own in ((LOCAL_ROTATION_FILE, local), (NON_BLOCK_FILE, rotation is not None and not local)):
        path = disk_ctx.save_dir / name
        if not own and path.is_file():
            logger.warning("Removing %s: it belongs to a run with another rotation.", path)
            path.unlink()
    if local:
        rotation.save(disk_ctx.save_dir)
    elif rotation is not None:
        R1 = None if rotation.skip_r1 else rotation.R1
        save_rotated_non_block(session.model, disk_ctx.save_dir, disk_ctx.loader, residual_rotation=R1)
    disk_ctx.save_dir.mkdir(parents=True, exist_ok=True)
    write_quant_settings(disk_ctx.save_dir, "auto_quant", session.config, rotation if local else None)


def _setup_local_rotation(model, config, batches, seqlen, device, disk_ctx) -> LocalRotation:
    """Rotate the inputs of the quantized linears (:class:`LocalRotation`): now, or block by block as they are read."""
    rotation, analyzer = config.rotation, ModelAnalyzer(model)
    sites, windows = parse_sites(rotation.local_sites), int(rotation.local_windows)
    choice = {"equalize": bool(rotation.local_equalize), "center": bool(rotation.local_center)}
    origin = {"seed": int(rotation.seed), "equalized": choice["equalize"], "centered": choice["center"]}
    if any(choice.values()):
        if not batches and not rotation.local_state_path:
            raise AutoQuantConfigurationError(
                "rotation.local_equalize and rotation.local_center measure the activations of the original model on "
                "calibration windows, and this run has none. Pass calibration data or rotation.local_state_path, or set "
                "both to false."
            )
        if batches:
            tokens = torch.cat([batch.detach().cpu() for batch in batches])[:windows]
            origin.update(windows=len(tokens), tokens=hashlib.sha256(tokens.long().numpy().tobytes()).hexdigest())
    run_dir = None if disk_ctx is None else disk_ctx.save_dir
    local = None
    if rotation.local_state_path:
        local = LocalRotation.load(analyzer, rotation.local_state_path)
        if local.sites != sites:
            raise AutoQuantConfigurationError(
                f"{rotation.local_state_path} holds the transforms of {','.join(local.sites)}, "
                f"rotation.local_sites asks for {','.join(sites)}."
            )
    elif disk_ctx is not None and disk_ctx.resume and run_dir is not None and LocalRotation.stored_in(run_dir):
        # An interrupted run continues with its own transforms.
        saved = LocalRotation.load(analyzer, run_dir)
        local = saved if saved.sites == sites and saved.origin == origin else None
    if local is None:
        local = LocalRotation.random(analyzer, sites, rotation.seed)
        if any(choice.values()):
            parts = list(tokens.split(batches[0].shape[0]))
            _fit_local_rotation(local, model, parts, seqlen, device, disk_ctx, **choice)
        local.origin = origin
        # One result for all ranks: they measured the same windows, but not necessarily to the last bit.
        local.scales, local.means, local.offsets = dp.broadcast_object((local.scales, local.means, local.offsets))
    if disk_ctx is None:
        local.apply_model(device)
        model._local_rotation = local
    else:
        disk_ctx.streaming_rotation = local
    made = [name for name in ("equalized", "centered") if local.origin.get(name)]
    logger.info(
        "Local rotation: online Hadamard transforms at %s (%s). The checkpoint needs them at inference: its weights are "
        "stored in rotated coordinates (%s).",
        ", ".join(sites), f"{' and '.join(made)} on {local.origin.get('windows')} calibration windows" if made
        else "random signs", LOCAL_ROTATION_FILE,
    )
    return local


def _fit_local_rotation(local: LocalRotation, model, batches, seqlen, dev, disk_ctx, **choice) -> None:
    """Fit every block of ``local`` on a pass of the original model over ``batches``, one block at a time."""
    started = time.time()
    analyzer, layers = local.analyzer, local.analyzer.get_layers()
    if disk_ctx is not None:
        disk_ctx.load_block(layers, 0, dev)
    bank, extra_args, kwargs = _capture_block_inputs(
        model, analyzer, batches, seqlen, dev, inps_device=torch.device("cpu")
    )
    ctx = _build_block_context(model, analyzer, batches, dev, extra_args, kwargs)
    rows = list(range(len(bank)))
    for i in range(len(layers)):
        home = None if disk_ctx is not None else next(layers[i].parameters()).device
        layer = layers[i].to(dev) if disk_ctx is None else disk_ctx.load_block(layers, i, dev)
        local.fit(layer, i, lambda: _forward_calibration_batches(layer, bank, rows, ctx, i, dev, update=True), **choice)
        if disk_ctx is None:
            layer.to(home)
        else:
            release_module_(layer)
        cleanup_memory(collect=False, empty_cache=True)
    logger.info("Local rotation: measured %d windows in %d blocks in %.1fs.", len(rows), len(layers), time.time() - started)


# Bump when the checkpoint run identity gains or changes fields. v2 adds the
# source checkpoint contents, the model semantics and the execution dtype;
# v1 identities are compared on their own fields (see ``identity_changes``).
# v3 adds ``requant_objective`` (effective Phase-2 objective and calibration
# policy); for older checkpoints the config fingerprint alone decides.
# v4 adds ``config_effective`` (a fingerprint equal for configurations that
# compute the same thing) and ``phase2_statistics`` (see below).
# v5 adds ``phase2_stored_weights`` (see ``_PHASE2_STORED_WEIGHTS``).
# v6 adds ``calibration_order`` (see :func:`_calibration_order_identity`).
# v7: ordinary Phase-2 has no compensation coefficient (``requant.beta`` is
# gone from the configuration and from every fingerprint), its paired
# objective uses residual-sum targets, and RTN + ReQuant always collects by
# dependency stage. Checkpoints of earlier versions are not resumed
# (:func:`_pre_coefficient_free_resume_problem`).
# v8: the paired objective compensates ``requant.compensation`` (by default
# ``REQUANT_COMPENSATION``, 0.5) of the mismatch, recorded as
# ``requant_objective["compensation"]``; v7 checkpoints that refined paired
# linears fitted the full reference targets and are resumed only by a run
# that computes the same (:func:`_coefficient_free_identity`), otherwise
# refused (:func:`_full_compensation_resume_problem`). Runs that never read
# the reference stream compute what they did and still resume.
_RUN_IDENTITY_VERSION = 8
#: First identity version without the ReQuant compensation coefficient.
_COEFFICIENT_FREE_IDENTITY_VERSION = 7
#: First identity version that records the compensation of its paired objective.
_FIXED_COMPENSATION_IDENTITY_VERSION = 8

#: ``calibration_order`` of a GPTQ / GPTAQ run on a model whose dependency
#: order differs from its module registration order: the groups of a block are
#: solved with every group behind the groups that feed it.
_CALIBRATION_ORDER_DEPENDENCY = "dependency"
#: ``calibration_order`` of RTN + ReQuant: statistics are collected one
#: dependency stage at a time, each after the stages that feed it were refined.
_CALIBRATION_ORDER_RTN_STAGES = "rtn_dependency_stages"
#: ``calibration_order`` of a GPTQ / GPTAQ run whose research scope or arm reads the residual sums, on a model where a
#: gated shared expert writes them next to the routed experts: its ``down_proj`` is solved behind them (see
#: :func:`_writers_last`), and earlier releases solved it before them. The complete objective, new to these
#: initialisers, is told apart by its ``targets``.
_CALIBRATION_ORDER_WRITER_LAST = "dependency_shared_writer_last"

#: How Phase-2 treats a weight dtype coarser than its float32 solve (bfloat16 /
#: float16 models), recorded in the run identity of such refining runs:
#: ``actual`` scores every move with the displacement between the two stored
#: weights. Checkpoints without the field scored the ideal step ``k * scale``
#: and cast afterwards, which could commit a move that raised the stored loss.
#: ``None`` for float32 / float64 weights and for runs without refinement,
#: whose results did not change.
_PHASE2_STORED_WEIGHTS = "actual"

#: Set to 1 to resume a refining bfloat16 / float16 checkpoint written before
#: ``phase2_stored_weights`` existed (see :func:`_pre_fix_resume_problem`).
_PRE_STORED_WEIGHT_RESUME_ENV = "AUTOQUANT_RESUME_PRE_STORED_WEIGHT_FIX"

#: Revision of what ordinary Phase-2 scores against, recorded in the run
#: identity of refining runs. 2: the statistics as collected and the original
#: weight (input channels that are zero on every token keep their codes and
#: their weight still enters the paired target; linears no token reached are
#: not refined). Checkpoints without the field were written by revision 1,
#: which cleared those columns: a layer with such a channel or an unobserved
#: routed expert came out differently.
_PHASE2_STATISTICS_REVISION = 2

#: Set to 1 to resume a refining checkpoint written before
#: ``_PHASE2_STATISTICS_REVISION`` 2 (see :func:`_pre_fix_resume_problem`).
_PRE_FIX_RESUME_ENV = "AUTOQUANT_RESUME_PRE_PHASE2_FIX"

#: How the residual of a reference-stream statistic is formed, recorded in the
#: run identity (``phase2_residuals``) of the runs that form one, unless they
#: ask for ``requant.arithmetic=historical``. Checkpoints without the field scaled
#: both operands before subtracting them; only such a historical run continues
#: them. Runs without a reference mismatch never carry it (their results did
#: not change).
_PHASE2_RESIDUALS = "subtract_before_scaling"


#: Research switches a run reads from the environment and that change what it computes.
_RESEARCH_SWITCHES = (
    "AQ_ABLATION_ARM", "AQ_EXP_DROP_MISMATCH", "AQ_EXP_DROP_MISMATCH_AT", "AQ_EXP_READER_WEIGHT_CLASS",
)


def _research_environment(policy) -> dict:
    """The research switches in force, recorded in the run identity (empty for every ordinary run).

    ``requant.reference_scope`` sets the arm itself for the duration of the
    run and is recorded as the option it is.
    """
    if not policy.enabled:
        return {}
    switches = {name: os.environ.get(name, "").strip() for name in _RESEARCH_SWITCHES}
    if policy.reference_scope != "default":
        del switches["AQ_ABLATION_ARM"]
    if switches["AQ_EXP_DROP_MISMATCH"] != "1":
        del switches["AQ_EXP_DROP_MISMATCH"]
    return {name: value for name, value in switches.items() if value}


def _payload_digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _fingerprints(config, **rotation) -> dict:
    """``config`` and ``config_effective`` of a run identity, with other values for the settings ``rotation`` of its rotation."""
    payloads = _fingerprint_payload(config), _effective_fingerprint_payload(config)
    for payload in payloads:
        _set_rotation(payload, rotation)
    return dict(zip(("config", "config_effective"), map(_payload_digest, payloads)))


def _unread_rotation_settings(config) -> dict:
    """Settings of the rotation that make no difference to a run with ``config``, and what its fingerprint says instead.

    That is a former default, under which older checkpoints were written. They may say either: :func:`_as_written`.
    """
    rotation = getattr(config, "rotation", None)
    applied = getattr(rotation, "applied", None) or {}
    if not getattr(rotation, "enabled", True):
        return {"online_compensation": True, "tie_gating": True}
    if applied.get("scheme") == "local":
        return {"online_compensation": False, "tie_gating": True}
    if applied.get("r1") and not applied["untied_head"]:  # the embeddings of this model are not tied
        return {"tie_gating": True}
    return {}


def _set_rotation(payload: dict, settings: dict) -> None:
    """Change ``settings`` of the rotation in a fingerprint's ``payload``, and drop what is not read along with them.

    The transform across the attention heads and R3 were added after checkpoints existed. A run without them computes
    what it did before, under the fingerprint it had.
    """
    rotation = payload.get("rotation")
    if not isinstance(rotation, dict):
        return
    rotation.update(settings)
    rotates = bool(rotation.get("enabled"))
    if not (rotates and rotation.get("cross_head_hadamard")):
        rotation.pop("cross_head_hadamard", None)
    if not (rotates and "k_bits" in payload):
        rotation.pop("qk_hadamard", None)


def _config_fingerprint(config) -> str:
    return _payload_digest(_fingerprint_payload(config))


def _effective_config_fingerprint(config) -> str:
    """Fingerprint that is equal for configurations computing the same thing.

    :func:`_config_fingerprint` keeps every configured value, so that
    checkpoints written before a field existed stay resumable; two spellings
    of one computation then differ. Here the fields ordinary Phase-2 does not
    read are canonical: the effective ``mismatch`` and calibration policy, and
    no ``alpha`` outside GPTAQ.
    """
    return _payload_digest(_effective_fingerprint_payload(config))


def _effective_fingerprint_payload(config) -> dict:
    payload = _fingerprint_payload(config)
    policy = resolve_requant_policy(config)
    requant = payload.get("requant")
    if isinstance(requant, dict):
        requant["mismatch"] = "paired" if policy.paired else "none"
        requant["calib_act_quant"] = policy.calib_act_quant
        if policy.effective_threshold == "surrogate":
            # Any rule without a paired linear computes what ``surrogate`` does.
            requant.pop("threshold", None)
        for key in (
            "compensation", "residual_compensation", "compensation_bound", "token_weight", "precision",
            "reference_scope", "reader_weight", "token_mask", "token_mask_ratio", "dir_comp_compensation", "dir_comp", "dir_comp_robust", "dir_comp_top_features", "dir_comp_chunk_features",
            "dir_comp_rounds", "dir_comp_refresh", "cross_layer_val",
            "cross_layer_val_tokens", "cross_layer_val_samples",
        ):
            # Experimental controls: canonical where they change nothing.
            if key in policy.non_default():
                requant[key] = policy.non_default()[key]
            else:
                requant.pop(key, None)
    if policy.algorithm != "gptaq":
        payload.pop("alpha", None)
    return payload


def _plain(value):
    """An enum's value, anything else unchanged."""
    return getattr(value, "value", value)


def _fingerprint_payload(config) -> dict:
    """What :func:`_config_fingerprint` hashes.

    Fields added after checkpoints existed are dropped while they keep the
    computation what it was, so runs started before them can still resume.
    """
    if dataclasses.is_dataclass(config):
        payload = dataclasses.asdict(config)
    else:
        payload = dict(vars(config))
    if payload.get("k_bits", 16) >= 16:
        # Added after checkpoints existed; the keys are left alone.
        for key in ("k_bits", "k_asym", "k_clip_ratio", "k_groupsize"):
            payload.pop(key, None)
    if isinstance(payload.get("rotation"), dict):
        # Added after checkpoints existed. The local scheme is recorded by its transforms (``online_rotation``).
        for key in ("required", "scheme", *(key for key in payload["rotation"] if key.startswith("local_"))):
            payload["rotation"].pop(key, None)
        _set_rotation(payload, _unread_rotation_settings(config))
    if payload.get("clip_scale_search_dtype") in (None, "weight") or not payload.get("clip_scale_search", True):
        # Added after checkpoints existed; read by the clip search only.
        payload.pop("clip_scale_search_dtype", None)
    requant = payload.get("requant")
    if isinstance(requant, dict) and str(requant.get("strategy", "cyclic")) == "cyclic":
        # Added after checkpoints existed: at its default the fingerprint stays
        # what it was, so runs started before the field can still resume.
        requant.pop("strategy", None)
    if isinstance(requant, dict) and str(_plain(requant.get("threshold", "surrogate"))) == "surrogate":
        # Same: ``surrogate`` is the rule every earlier checkpoint was written with.
        requant.pop("threshold", None)
    if isinstance(requant, dict):
        # Experimental controls, added after checkpoints existed: at their
        # defaults the fingerprint is what it was.
        if requant.get("compensation") is None or float(requant["compensation"]) == REQUANT_COMPENSATION:
            requant.pop("compensation", None)
        resolved, scope = resolve_requant_policy(config), str(_plain(requant.get("reference_scope", "default")))
        if requant.get("residual_compensation") is None or (
            resolved.residual_compensation is None and resolved.reference_scope == scope
        ):
            requant.pop("residual_compensation", None)  # unset, or what ``compensation`` says anyway
        if str(_plain(payload.get("algorithm"))) in ("gptq", "gptaq") and (
            scope == "paired"
        ):
            requant.pop("reference_scope")  # what these runs computed before the option; see ``_identity_targets``
        for key, default in (("compensation_bound", "none"), ("token_weight", "none"), ("precision", "default"),
                             ("reference_scope", "default"), ("reader_weight", "none"), ("token_mask", "none"),
                             ("dir_comp", "none"), ("dir_comp_robust", "none"), ("cross_layer_val", "none")):
            if str(_plain(requant.get(key, default))) == default:
                requant.pop(key, None)
        if "token_mask" not in requant:
            requant.pop("token_mask_ratio", None)
        if "dir_comp" not in requant:
            for _k in ("dir_comp_top_features", "dir_comp_chunk_features", "dir_comp_rounds", "dir_comp_refresh"):
                requant.pop(_k, None)
        if "cross_layer_val" not in requant:
            for _k in ("cross_layer_val_tokens", "cross_layer_val_samples"):
                requant.pop(_k, None)
        # The run identity records it where it enters (``_PHASE2_RESIDUALS``).
        requant.pop("arithmetic", None)
    if isinstance(requant, dict) and str((requant.get("qk") or {}).get("mode", "independent")) == "independent":
        # Same for the q_proj / k_proj solver: ``independent`` is the original
        # behavior, and its rounds / radius / block are unused.
        requant.pop("qk", None)
    policy = resolve_requant_policy(config)
    if policy.algorithm == "rtn":
        # ``quant.alpha`` joined the shared schema after RTN checkpoints
        # existed, and RTN never reads it.
        payload.pop("alpha", None)
    if isinstance(requant, dict):
        # ``mismatch`` / ``calib_act_quant`` were added after checkpoints
        # existed. A run that computes what its path always did keeps the old
        # fingerprint (and can resume older checkpoints); any other run
        # records its effective objective, so a checkpoint produced under a
        # different Phase-2 objective or calibration policy is refused.
        if policy.legacy_equivalent:
            requant.pop("mismatch", None)
            requant.pop("calib_act_quant", None)
        else:
            requant["mismatch"] = "paired" if policy.paired else "none"
            requant["calib_act_quant"] = policy.calib_act_quant
    return payload


#: ``requant_objective["targets"]`` of a paired run: what a refined linear is scored against, by where it sits.
#: Residual-stream writers are fitted to the residual sum (True) or, like any other linear, to their paired output.
_PHASE2_TARGETS = {
    True: "branch:paired_output,residual_writer:residual_sum,routed_expert:shared_input",
    False: "branch:paired_output,residual_writer:paired_output,routed_expert:shared_input",
}


def _identity_targets(policy) -> str:
    """The targets of a paired run as its identity names them.

    A research arm or experimental scope is recorded on its own, next to the text its initialiser had when these were
    added: the residual sum for RTN, the paired output for GPTQ and GPTAQ.
    """
    if policy.algorithm == "rtn":
        return _PHASE2_TARGETS[policy.residual_targets]
    return _PHASE2_TARGETS[policy.reference_scope == "default" and not _ablation_arm()]


def _requant_objective_identity(config) -> dict | None:
    """Effective ReQuant objective and calibration policy, as stored in run identities.

    Only what changes the computation: two configurations that request
    different settings but compute the same thing have one identity.
    """
    policy = resolve_requant_policy(config)
    if not policy.use_requant:
        return None
    return {
        "algorithm": policy.algorithm,
        "enabled": policy.enabled,
        "mismatch": "paired" if policy.paired else "none",
        # The reference targets of the paired objective: the paired output
        # inside a branch, the residual sum where a projection writes the
        # residual stream. A solve fits W D + compensation * (T - W D).
        "targets": _identity_targets(policy) if policy.paired else None,
        # Recorded only where it enters (paired runs), so the identities of
        # runs that never read the reference stream are what they were.
        **({"compensation": float(policy.compensation)} if policy.paired else {}),
        "min_gain_eps": policy.min_gain_eps if policy.enabled else None,
        "alpha": policy.alpha,
        "a_bits": policy.a_bits,
        **({"k_bits": policy.k_bits} if policy.k_bits < 16 else {}),
        "calib_act_quant": policy.calib_act_quant,
        # The margin rule, recorded only where it differs from the historical
        # one, so identities of ``surrogate`` runs are what they were.
        **(
            {"threshold": policy.effective_threshold}
            if policy.effective_threshold != "surrogate" else {}
        ),
        # Whatever differs from the default objective. The name is that of the first releases, which checkpoints hold.
        **({"experimental": policy.non_default()} if policy.non_default() else {}),
    }


def _calibration_order_identity(analyzer: ModelAnalyzer, config) -> str | None:
    """How this run orders a block's statistics collection, where that changed results.

    ``None`` when the order cannot matter: plain RTN (no statistics), and
    GPTQ / GPTAQ on a model whose module registration order already is a
    dependency order (Llama, dense Qwen). Otherwise the order is recorded,
    and a checkpoint written without it is refused
    (:func:`_stale_order_resume_problem`).
    """
    policy = resolve_requant_policy(config)
    if policy.algorithm == "rtn":
        return _CALIBRATION_ORDER_RTN_STAGES if policy.staged_rtn else None
    gptq = _gptq_policy(config)
    research = gptq.reads_residual_states and gptq.arm != "S-UR" and (
        policy.reference_scope != "default" or bool(_ablation_arm())
    )
    order = None
    for block in analyzer.get_layers():
        groups = _filtered_groups(analyzer.get_sequential_groups(block), config)
        if research and _writers_last(
            groups, find_residual_sites(analyzer, block, [name for names in groups for name in names])
        ) != groups:
            return _CALIBRATION_ORDER_WRITER_LAST
        if groups != _filtered_groups(analyzer.get_registration_groups(block), config):
            order = _CALIBRATION_ORDER_DEPENDENCY
    return order


def _writers_last(groups, sites) -> list:
    """``groups`` with the writers of a sum that a parallel branch adds to at the end: their targets read what the refined branch adds."""
    last = {name for name, site in sites.items() if site.parallel}
    return sorted(groups, key=lambda names: not last.isdisjoint(names))


def _filtered_groups(sequential, config) -> list:
    """``sequential`` without skipped linears and the groups they leave empty."""
    groups = ([name for name in names if not _skip(name, config)] for names in sequential)
    return [names for names in groups if names]


def _describe_objective(objective: dict | None) -> str:
    if not objective:
        return "ReQuant off"
    text = "%s+ReQuant: mismatch=%s" % (objective.get("algorithm"), objective.get("mismatch"))
    if "residual_writer:residual_sum" in (objective.get("targets") or ""):
        text += ", residual-sum targets"
    if objective.get("mismatch") == "paired":
        if objective.get("compensation") is not None:
            text += ", compensation=%g" % objective["compensation"]
        elif objective.get("beta_eff") is not None:  # identities before v7
            text += ", beta=%g" % objective["beta_eff"]
        else:  # v7: the coefficient-free objective
            text += ", compensation=1 (full reference targets)"
    if objective.get("min_gain_eps") is not None:
        text += ", min_gain_eps=%g" % objective["min_gain_eps"]
    if objective.get("alpha") is not None:
        text += ", alpha=%g" % objective["alpha"]
    if objective.get("threshold", "surrogate") != "surrogate":
        text += ", threshold=%s" % objective["threshold"]
    for key, value in (objective.get("experimental") or {}).items():
        if key != "compensation":  # said above
            text += ", %s%s=%s" % ("" if key in OBJECTIVE_SETTINGS else "experimental ", key, value)
    return text + ", a_bits=%s, calibration act-quant=%s" % (
        objective.get("a_bits"), "on" if objective.get("calib_act_quant") else "off"
    )


def _pre_fix_resume_problem(saved: dict | None, current: dict | None) -> str | None:
    """Why a refining checkpoint written before the Phase-2 statistics fix is not resumed.

    Its committed layers came from revision 1 (see
    ``_PHASE2_STATISTICS_REVISION``). Whether any of them was affected cannot
    be told from the checkpoint, and continuing would combine them with
    corrected layers, so the resume is refused unless the user vouches for it
    (``AUTOQUANT_RESUME_PRE_PHASE2_FIX=1``). Runs without refinement are not
    concerned.
    """
    if not saved or not current or current.get("phase2_statistics") is None:
        return None
    if saved.get("phase2_statistics") is not None:
        # A different revision shows up as an identity change; what is left is
        # the stored-weight rule of low-precision models.
        return _pre_stored_weight_resume_problem(saved, current)
    if os.environ.get(_PRE_FIX_RESUME_ENV, "").strip() == "1":
        logger.warning(
            "%s=1: resuming a ReQuant checkpoint written before the Phase-2 statistics fix. "
            "Its committed layers are kept as they are; they differ from a fresh run only "
            "where a quantized-stream input channel was zero on every calibration token or a "
            "routed expert received no calibration token.",
            _PRE_FIX_RESUME_ENV,
        )
        return None
    return (
        "it was written by a ReQuant refinement that cleared the weight and statistics of "
        "input channels that are zero on every calibration token, and zeroed routed experts "
        "no calibration token reached. Refinement now keeps both (the paired target was wrong "
        "there), so the committed layers may differ from what this run would produce and are "
        "not mixed with corrected ones. Remove the checkpoints to restart; or, if no committed "
        f"layer had such a channel or expert, set {_PRE_FIX_RESUME_ENV}=1 to continue from it"
    )


def _pre_stored_weight_resume_problem(saved: dict, current: dict) -> str | None:
    """Why a refining bfloat16 / float16 checkpoint from before the stored-weight rule is not resumed."""
    if current.get("phase2_stored_weights") is None or "phase2_stored_weights" in saved:
        return None
    if os.environ.get(_PRE_STORED_WEIGHT_RESUME_ENV, "").strip() == "1":
        logger.warning(
            "%s=1: resuming a ReQuant checkpoint of a %s model written before Phase-2 scored "
            "moves on the stored weights. Its committed layers are kept as they are.",
            _PRE_STORED_WEIGHT_RESUME_ENV, current.get("dtype"),
        )
        return None
    return (
        f"it was written by a ReQuant refinement of a {current.get('dtype')} model that scored "
        "moves with the ideal grid step and cast the result to the weight dtype afterwards. "
        "Refinement now scores the displacement between the stored weights, so its committed "
        "layers differ from what this run would produce and are not mixed with corrected ones. "
        f"Remove the checkpoints to restart, or set {_PRE_STORED_WEIGHT_RESUME_ENV}=1 to "
        "continue from them"
    )


#: Why a run whose calibration order is recorded does not resume checkpoints
#: that carry no run identity at all (``DiskLayerwiseContext.requires_identity``).
_UNIDENTIFIED_ORDER_RESUME = (
    "this run collects each block's statistics in forward dependency order (stage by stage for "
    "RTN + ReQuant); earlier releases used the module registration order or one block-wide "
    "pass, and nothing tells which wrote these checkpoints. Start from an empty checkpoint "
    "directory."
)

#: The same for any other run that refines with ReQuant: its objective changed with the
#: removal of ``requant.beta`` and again with the default compensation, and an unidentified
#: directory cannot be told apart.
_UNIDENTIFIED_OBJECTIVE_RESUME = (
    "this run refines with ReQuant, whose objective changed when the compensation coefficient "
    "requant.beta was removed and again when the default compensation became "
    f"{REQUANT_COMPENSATION:g}, and nothing tells which objective wrote these checkpoints. "
    "Start from an empty checkpoint directory."
)


def _stale_order_resume_problem(saved: dict | None, current: dict | None) -> str | None:
    """Why a checkpoint written before the calibration order was recorded is not resumed.

    Only for a run that records one (see :func:`_calibration_order_identity`):
    its committed layers would have been calibrated in another order than
    this run uses, and the two are not mixed.
    """
    if not saved or not current or current.get("calibration_order") is None:
        return None
    if "calibration_order" in saved:
        return None  # a differing value shows up as an identity change
    if current["calibration_order"] == _CALIBRATION_ORDER_RTN_STAGES:
        return (
            "it was written by a release that collected the statistics of a whole RTN block "
            "at once, before any refinement. RTN + ReQuant now collects them one dependency "
            "stage at a time and does not mix the two. Start from an empty checkpoint directory"
        )
    return (
        "it was written by a release that solved a block's projections in module registration "
        "order. In this model an output projection is registered before the input projections "
        "it reads (e.g. Qwen3.5 linear_attn.out_proj before in_proj_*), so its committed layers "
        "were calibrated on the inputs of unquantized predecessors. This run solves them in "
        "forward dependency order and does not mix the two. Start from an empty checkpoint "
        "directory"
    )


def _identity_version(identity: dict) -> int:
    """Version of a run identity; 1 when it was written before versions existed."""
    try:
        return int(identity.get("version", 1))
    except (TypeError, ValueError):
        return 1


def _pre_coefficient_free_resume_problem(saved: dict | None, current: dict | None) -> str | None:
    """Why a checkpoint written before ``requant.beta`` was removed is not resumed.

    Its configuration fingerprint covers the removed option, so it cannot be
    matched to a configuration of this release; and where it refined, it did
    so under an objective (a coefficient-weighted paired target, block-wide
    RTN statistics) that no longer exists.
    """
    if not saved or not current:
        return None
    version = _identity_version(saved)
    if version >= _COEFFICIENT_FREE_IDENTITY_VERSION:
        return None
    return (
        f"it was written by an earlier release (run identity v{version}) whose configuration "
        "still had the ReQuant compensation coefficient requant.beta. The option was removed "
        f"(Phase-2 now compensates {REQUANT_COMPENSATION:g} of the mismatch unless "
        "requant.compensation says otherwise), so its fingerprint cannot be matched to this "
        "release and its layers are not mixed with new ones. Start from an empty checkpoint "
        "directory"
    )


def _full_compensation_resume_problem(saved: dict | None, current: dict | None) -> str | None:
    """Why a coefficient-free (v7) checkpoint that refined paired linears is not resumed.

    It fitted every paired linear to its full reference target; this release
    fits ``W D + requant.compensation (T - W D)``, by default with 0.5. A v7
    run that never read the reference stream (no refinement,
    ``mismatch=none``) computed what this release computes and is not
    concerned, nor is a run that adopted the v7 identity because it computes
    the full target the same way (:func:`_coefficient_free_identity`).
    """
    if not saved or not current:
        return None
    version = _identity_version(saved)
    if not _COEFFICIENT_FREE_IDENTITY_VERSION <= version < _FIXED_COMPENSATION_IDENTITY_VERSION:
        return None
    if _identity_version(current) < _FIXED_COMPENSATION_IDENTITY_VERSION:
        return None
    objective = saved.get("requant_objective") or {}
    if objective.get("mismatch") != "paired" or not objective.get("enabled", True):
        return None
    return (
        f"it was written by the coefficient-free release (run identity v{version}), which fitted "
        "every paired linear to its full reference target; this release compensates "
        f"{REQUANT_COMPENSATION:g} of the mismatch by default, so its layers are not mixed with new "
        "ones. Set requant.compensation=1 and requant.arithmetic=historical (--requant-compensation 1 "
        "--requant-arithmetic historical) to compute what that release did and continue the "
        "checkpoint, or start from an empty checkpoint directory"
    )


def _coefficient_free_identity(identity: dict, config, **rotation) -> dict | None:
    """``identity`` as the coefficient-free release (v7) recorded the same computation, if it had it (``rotation``: see :func:`_fingerprints`).

    That release fitted the full reference target of every paired linear, and scaled both streams
    before subtracting them. ``requant.compensation=1`` with ``requant.arithmetic=historical`` is
    the same computation, bit for bit; ``None`` for every other run.
    """
    policy = resolve_requant_policy(config)
    if (
        not policy.paired
        or policy.compensation != 1.0
        or policy.effective_arithmetic != "historical"
        or set(policy.non_default()) != {"compensation"}
        or _research_environment(policy)
    ):
        return None
    configured, effective = _fingerprint_payload(config), _effective_fingerprint_payload(config)
    if not isinstance(configured.get("requant"), dict):
        return None  # a namespace: its fingerprint does not list the fields
    for payload in (configured, effective):
        payload["requant"].pop("compensation", None)
        _set_rotation(payload, rotation)
    return dict(
        identity,
        version=_COEFFICIENT_FREE_IDENTITY_VERSION,
        config=_payload_digest(configured),
        config_effective=_payload_digest(effective),
        requant_objective={
            key: value for key, value in identity["requant_objective"].items()
            if key not in ("compensation", "experimental")
        },
    )


def _saved_run_identity(disk_ctx) -> dict | None:
    """Run identity of the generation manifest ``disk_ctx`` would resume from, if any."""
    path = getattr(disk_ctx, "manifest_path", None)
    if path is None or not getattr(disk_ctx, "resume", True):
        return None
    try:
        manifest = read_manifest(path)
    except (ManifestError, OSError, ValueError):
        return None  # ``plan_resume`` reports unreadable manifests
    return manifest.run_identity if manifest is not None else None


def _with_empty_strategy(config) -> list:
    """``config`` as releases before 27 December 2026 kept ``requant.strategy: null``: as it is, or as the text "None".

    Only for a run that does not refine and so never reads the strategy. A refining one stopped at such a value.
    """
    if resolve_requant_policy(config).enabled or not dataclasses.is_dataclass(getattr(config, "requant", None)):
        return []
    spelled = []
    for strategy in (None, "None"):
        spelled.append(copy.copy(config))
        spelled[-1].requant = copy.copy(config.requant)
        spelled[-1].requant.strategy = strategy
    return spelled


def _as_written(disk_ctx, identity: dict, config) -> tuple[dict, dict | None]:
    """``identity`` and :func:`_coefficient_free_identity`, in the words of the checkpoint ``disk_ctx`` would resume from.

    Fingerprints also cover settings of the rotation that a run does not read (:func:`_unread_rotation_settings`), like
    ``rotation.online_compensation`` without a rotation. It used to be on in the configuration class and off on the
    command line, so older checkpoints say either. Without refinement the same goes for an empty ``requant.strategy``.
    """
    saved, unread = _saved_run_identity(disk_ctx) or {}, _unread_rotation_settings(config)
    for spelled in (config, *_with_empty_strategy(config)):
        for values in itertools.product(*((value, not value) for value in unread.values())):
            rotation = dict(zip(unread, values))
            own = dict(identity, **_fingerprints(spelled, **rotation))
            both = own, _coefficient_free_identity(own, spelled, **rotation)
            if any(each and each["config_effective"] == saved.get("config_effective") for each in both):
                return both
    return identity, _coefficient_free_identity(identity, config)


#: Fields of the run identity that are only written where they apply, and what wrote a checkpoint without them.
_COMPUTED_OTHERWISE = {
    "online_rotation": "a run without rotations around the quantized linears",
    "rotated_value_bias": "a release whose rotation left out the bias of v_proj, which changes the model",
    "rotated_window_values": (
        "a release that did not rotate the values (R2) of sliding-window attention when it read the blocks from disk, and "
        "gave the other blocks other matrices than the same run in memory"
    ),
    "unquantized_inputs": (
        "a release that also quantized the activations that the gates, hyper-connection mixers and routers read"
    ),
}


def _computed_otherwise_resume_problem(saved: dict, current: dict) -> str | None:
    """Why a checkpoint that lacks a field of :data:`_COMPUTED_OTHERWISE` is not resumed, whatever its identity version."""
    for field, writer in _COMPUTED_OTHERWISE.items():
        if field in current and field not in saved:
            return (
                f"it was written by {writer}. Its layers are not mixed with new ones. Start from an empty checkpoint "
                "directory"
            )
    return None


def _reconcile_resume_identity(disk_ctx, identity: dict, coefficient_free: dict | None = None) -> dict:
    """Check ``identity`` against the manifest on disk before the generic comparison.

    * A checkpoint of the coefficient-free release is continued under its own
      identity by a run that computes the same (``coefficient_free``, from
      :func:`_coefficient_free_identity`).
    * A checkpoint written before the calibration order was recorded is refused
      by a run whose order differs from the historical one
      (:func:`_stale_order_resume_problem`).
    * A refining checkpoint from before the Phase-2 statistics fix is refused
      with an explanation (:func:`_pre_fix_resume_problem`).
    * A checkpoint written under another spelling of the same computation
      (equal ``config_effective``) is adopted: the run continues under the checkpoint's
      ``config`` fingerprint, so every later equality check holds. Anything
      else that differs is still refused by those checks.
    """
    saved = _saved_run_identity(disk_ctx)
    if not saved:
        return identity
    if coefficient_free is not None and _full_compensation_resume_problem(saved, identity):
        if dp.is_main():
            logger.info(
                "disk-layerwise resume: the checkpoint was written by the coefficient-free release; "
                "requant.compensation=1 with requant.arithmetic=historical computes the same, continuing it."
            )
        identity = coefficient_free
    problem = _pre_coefficient_free_resume_problem(saved, identity) or _full_compensation_resume_problem(
        saved, identity
    )
    if problem:
        raise RuntimeError(f"disk-layerwise resume: {disk_ctx.manifest_path} cannot be resumed: {problem}.")
    effective = identity.get("config_effective")
    if effective and saved.get("config_effective") == effective and saved.get("config") != identity.get("config"):
        if dp.is_main():
            logger.info(
                "disk-layerwise resume: the checkpoint was written with a different spelling of "
                "the same computation (equal effective configuration: %s); continuing it.",
                _describe_objective(identity.get("requant_objective")),
            )
        identity = dict(identity, config=saved["config"])
    if set(identity_changes(saved, identity)) - set(_COMPUTED_OTHERWISE):
        return identity  # another run altogether: the generic check explains what changed
    problem = (
        _computed_otherwise_resume_problem(saved, identity)
        or _stale_order_resume_problem(saved, identity) or _pre_fix_resume_problem(saved, identity)
    )
    if problem:
        raise RuntimeError(f"disk-layerwise resume: {disk_ctx.manifest_path} cannot be resumed: {problem}.")
    return identity


def _describe_residuals(identity: dict) -> str:
    return (
        "subtracts the streams before scaling them (corrected)"
        if identity.get("phase2_residuals") == _PHASE2_RESIDUALS
        else "scales and rounds both streams before subtracting them (historical)"
    )


def _dir_comp_coefficient_hint(saved: dict, current: dict) -> str:
    """Why direction-aware checkpoints of a non-default coefficient cannot be told apart from the default's."""
    options = [
        (identity.get("requant_objective") or {}).get("experimental") or {} for identity in (saved, current)
    ]
    if not all("dir_comp" in option for option in options):
        return ""
    if "dir_comp_compensation" not in options[1] or "dir_comp_compensation" in options[0]:
        return ""
    return (
        " Releases that did not record dir_comp_compensation ran the directional step with the default "
        f"coefficient {REQUANT_COMPENSATION:g} whatever requant.compensation asked for."
    )


def _changed_default_hint(saved: dict, current: dict, config) -> str:
    """How to continue a checkpoint that differs from this run by a default of an earlier release."""
    hints = []
    if config is not None and dataclasses.is_dataclass(config) and saved.get("config") != current.get("config"):
        def written_with(**rotation) -> bool:
            return all(saved.get(key) == value for key, value in _fingerprints(config, **rotation).items())

        parts, either = ("online_compensation", "tie_gating", "cross_head_hadamard"), (True, False)
        combinations = [dict(zip(parts, values)) for values in itertools.product(either, repeat=len(parts))]
        read = set(parts) - set(_unread_rotation_settings(config))
        if config.rotation.enabled and any(written_with(enabled=False, **settings) for settings in combinations):
            hints.append(
                "It was written without rotation, once the default: --no-rotate (rotation.enabled=false) continues it."
            )
        elif config.rotation.enabled and (settings := next((s for s in combinations if written_with(**s)), None)):
            other = {name: value for name, value in settings.items() if name in read and getattr(config.rotation, name) != value}
            names = {"online_compensation": "r4"}
            options = " ".join(
                f"--{'' if value else 'no-'}{names.get(name, name).replace('_', '-')}" for name, value in other.items()
            )
            fields = ", ".join(f"rotation.{name}={str(value).lower()}" for name, value in other.items())
            hints.append(
                f"It was written with other parts of the rotation, whose defaults have changed: {options} ({fields}) "
                "continues it."
            )
    targets = [(identity.get("requant_objective") or {}).get("targets") for identity in (saved, current)]
    if targets == [_PHASE2_TARGETS[False], _PHASE2_TARGETS[True]]:
        hints.append(
            "It refined the residual-stream writers against their own paired output, once the default of GPTQ / GPTAQ + "
            "ReQuant: --requant-reference-scope paired (requant.reference_scope=paired) continues it."
        )
    return "".join(f" {hint}" for hint in hints)


def _identity_hint(saved: dict | None, current: dict | None, changed, config=None) -> str:
    """Explain a refused resume: a default that changed, or the ReQuant objective where that is (or may be) the reason."""
    if not saved or not current:
        return ""
    return _changed_default_hint(saved, current, config) + _objective_hint(saved, current, changed)


def _objective_hint(saved: dict, current: dict, changed) -> str:
    objective = current.get("requant_objective")
    if "calibration_order" in changed:
        return (
            " The calibration order differs: the checkpoint was written with "
            f"[{saved.get('calibration_order') or 'registration order / single pass'}], this run "
            f"uses [{current.get('calibration_order') or 'registration order / single pass'}]; "
            "layers calibrated in different orders are not mixed."
        )
    if "requant_objective" in changed:
        return (
            " The ReQuant objective differs: the checkpoint was written with "
            f"[{_describe_objective(saved.get('requant_objective'))}], this run uses "
            f"[{_describe_objective(objective)}]." + _dir_comp_coefficient_hint(saved, current)
        )
    if "phase2_residuals" in changed:
        return (
            " The arithmetic of the reference-stream statistics differs: the checkpoint "
            + _describe_residuals(saved) + ", this run " + _describe_residuals(current)
            + ". The two are not mixed. Set requant.arithmetic="
            + ("corrected" if saved.get("phase2_residuals") == _PHASE2_RESIDUALS else "historical")
            + " (--requant-arithmetic) to continue the checkpoint, or start from an empty checkpoint directory."
        )
    if "research_environment" in changed:
        describe = lambda identity: ", ".join(  # noqa: E731
            f"{name}={value}" for name, value in (identity.get("research_environment") or {}).items()
        ) or "none"
        return (
            " The research switches of the environment differ: the checkpoint was written with "
            f"[{describe(saved)}], this run has [{describe(current)}]."
        )
    problem = _pre_coefficient_free_resume_problem(saved, current) or _full_compensation_resume_problem(
        saved, current
    )
    if problem:
        return " The checkpoint cannot be continued: " + problem + "."
    return ""


def _checkpoint_run_identity(
    model, config, batches, seqlen, world_size, *, source=None, dtype=None, calibration_order=None, otherwise=None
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
    ``batches`` is ``None`` for runs that consume no calibration data, and
    ``otherwise`` what :func:`_computed_otherwise` returns.
    """
    tokens = hashlib.sha256()
    for batch in batches or ():
        tokens.update(batch.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes())
    model_config = getattr(model, "config", None)
    policy = resolve_requant_policy(config)
    research = _research_environment(policy)
    return {
        "version": _RUN_IDENTITY_VERSION,
        "model": str(getattr(model_config, "_name_or_path", "") or ""),
        "revision": str(getattr(model_config, "_commit_hash", "") or ""),
        **_fingerprints(config),
        "requant_objective": _requant_objective_identity(config),
        "phase2_statistics": _PHASE2_STATISTICS_REVISION if policy.enabled else None,
        "phase2_stored_weights": (
            _PHASE2_STORED_WEIGHTS
            if policy.enabled
            and dtype is not None
            and stored_weight_dtype(dtype, torch.float32) is not None
            else None
        ),
        "seqlen": int(seqlen),
        "world_size": int(world_size),
        "nsamples": int(sum(batch.shape[0] for batch in batches or ())),
        "calibration_tokens": tokens.hexdigest(),
        "source": source,
        "model_semantics": model_semantics(model),
        "dtype": str(dtype) if dtype is not None else None,
        "calibration_order": calibration_order,
        **({"phase2_residuals": _PHASE2_RESIDUALS} if policy.effective_arithmetic == "corrected" else {}),
        **({"research_environment": research} if research else {}),
        **(otherwise or {}),
    }


def _computed_otherwise(analyzer: ModelAnalyzer, config, rotation=None) -> dict:
    """The fields of :data:`_COMPUTED_OTHERWISE` that apply to a run; ``rotation`` is the object that rotates its blocks, if any."""
    fields = {}
    if isinstance(rotation, LocalRotation):
        fields["online_rotation"] = rotation.describe()
    elif rotation is not None:
        rotated = [block for block, R2 in zip(analyzer.get_layers(), rotation.R2s) if R2 is not None]
        values = (analyzer.get_v_proj(block) for block in rotated if not analyzer.is_gated_attention(block))
        if any(getattr(value, "bias", None) is not None for value in values):
            fields["rotated_value_bias"] = True
        if rotation.differs_from_earlier_releases():
            fields["rotated_window_values"] = True
    policy = resolve_requant_policy(config)
    if policy.use_requant and policy.calib_act_quant and policy.a_bits < 16 and analyzer.has_hyper_connections:
        fields["unquantized_inputs"] = "control"
    return fields


def _describe_ids(ids: Sequence[int]) -> str:
    ids = list(ids)
    if not ids:
        return "[]"
    if ids == list(range(ids[0], ids[0] + len(ids))):
        return f"[{ids[0]}..{ids[-1]}] ({len(ids)} samples)"
    return f"{ids[:4]}... ({len(ids)} samples)"


#: Name of ``CumulativeTokenMask.mask`` among the tensors of an activation checkpoint.
_TOKEN_MASK = "token_mask"


def _activation_checkpoint_problems(
    checkpoint, boundary, rank, inps, fp_inps, sample_ids, run_identity=None, token_mask=None
) -> list[Problem]:
    """Why ``checkpoint`` cannot seed block ``boundary + 1`` on this rank.

    Checks the boundary, rank, exact sample ids, every tensor this run needs
    (quantized activations always; FP activations whenever this run keeps an
    FP bank; the token mask of a run with one) with matching shapes, and the run identity. Different sample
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
    if token_mask is not None:
        expected = tuple(token_mask.mask.shape), token_mask.mask.dtype
        info = checkpoint.tensor_info(_TOKEN_MASK)
        if info is None or (tuple(info[0] or ()), info[1]) != expected:
            problems.append(Problem("the token mask of requant.token_mask is missing or has another shape"))
    changed = identity_changes(checkpoint.get("run_identity"), run_identity)
    if changed:
        hint = _identity_hint(checkpoint.get("run_identity"), run_identity, changed)
        problems.append(
            Problem(f"it was produced by a different run (changed: {changed}).{hint}", fatal=True)
        )
    pre_fix = _stale_order_resume_problem(
        checkpoint.get("run_identity"), run_identity
    ) or _pre_fix_resume_problem(checkpoint.get("run_identity"), run_identity)
    if pre_fix:
        problems.append(Problem(pre_fix, fatal=True))
    return problems


def _restore_inps(
    disk_ctx, start_layer, inps, fp_inps, sample_ids, run_identity=None, token_mask=None
) -> None:
    """Overwrite this rank's activation banks (and ``token_mask``) from the agreed resume checkpoint.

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
        checkpoint, boundary, disk_ctx.rank, inps, fp_inps, sample_ids, run_identity, token_mask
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
    if token_mask is not None:
        token_mask.restore_(checkpoint.read(_TOKEN_MASK))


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
    stopped, ``use_cache`` restored and the residual arithmetic the session
    selects (:func:`_open_session`) put back. Weights are not rolled back: a
    failure mid-layer can leave that block partly quantized, so a retry must
    start from a reloaded model or a committed disk-layerwise boundary.
    """
    config = getattr(model, "config", None)
    saved = getattr(config, "use_cache", None)
    progress = get_progress_bar()
    try:
        if saved is not None:
            config.use_cache = False
        with residual_arithmetic(None):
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


#: What became of the linears ordinary Phase-2 was asked to refine (keys of
#: :attr:`_Block.objectives`): solved against the paired target, solved H-only
#: (``residual``: against the reference residual sum, for the projections
#: that write the residual stream), solved H-only (``h_only_routed``: routed
#: experts, by design), or skipped because no calibration token reached them
#: on any rank (``unobserved``).
_OBJECTIVES = ("paired", "residual", "h_only", "h_only_routed", "unobserved")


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
    #: Candidate selection of ``requant.cross_layer_val`` with its validation streams.
    cross_layer_validator: object = None
    #: Tokens left out of the compensation so far (``requant.token_mask``).
    token_mask: CumulativeTokenMask | None = None
    #: One record per block refined by ``requant.dir_comp``.
    dir_comp_logs: list = dataclasses.field(default_factory=list)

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
    #: Linears whose final weights are written back (and synchronized): the
    #: statistics of what they feed may be collected.
    finalized: set = dataclasses.field(default_factory=set)
    fp_cache: FPInputsCache | None = None
    timer: _StageTimer = dataclasses.field(default_factory=_StageTimer)
    #: Ordinary Phase-2 jobs of this rank by objective (see :func:`_count_objectives`).
    objectives: dict = dataclasses.field(default_factory=lambda: dict.fromkeys(_OBJECTIVES, 0))
    #: Token-weighted linears whose reference state has no scale: refined H-only
    #: (:meth:`ResidualTargets.zero_scale`).
    zero_scale: set = dataclasses.field(default_factory=set)
    #: The inputs of the block's MLP while its routed experts are solved (see :func:`_expert_replay`).
    mlp_replay: MLPReplay | None = None


def _quantizer_key(layer_idx: int, name: str) -> str:
    return f"model.layers.{layer_idx}.{name}"


def _count_objectives(block: _Block, jobs, *, paired: bool, owned_groups=()) -> None:
    """Record the objective every ordinary Phase-2 job of ``block`` solves.

    ``paired`` jobs carry the cross term (target ``W X``).
    Routed experts are H-only by design. With ``paired`` policy any other
    H-only job means a required statistic was lost, which is an error rather
    than a silent fallback. Linears of ``owned_groups`` that got no job
    because no token reached them on any rank are counted as ``unobserved``:
    skipped, not solved. Token-weighted linears without a reference scale
    (``block.zero_scale``) are H-only on purpose and counted as well.
    """
    for _names, wrappers in owned_groups:
        block.objectives["unobserved"] += sum(
            getattr(wrapper, "requant_skipped", None) == "unobserved" for wrapper in wrappers.values()
        )
    for job in jobs:
        if getattr(job, "cross", None) is not None:
            key = "residual"
        elif job.dXXT is not None:
            key = "paired"
        elif _is_routed_expert_group([job.name]):
            key = "h_only_routed"
        elif job.name in block.zero_scale:
            key = "h_only"
            block.objectives["zero_scale"] = block.objectives.get("zero_scale", 0) + 1
        else:
            key = "h_only"
            if paired and _ablation_arm() not in ("R", "W"):
                raise RuntimeError(
                    f"layer {block.index} {job.name}: requant.mismatch=paired, but its Phase-2 "
                    "job has no paired-input statistic. Refusing to fall back to H-only silently."
                )
        block.objectives[key] += 1


def _describe_objectives(objectives: dict) -> str:
    return (
        "phase2 jobs: paired=%d residual=%d h_only=%d routed_h_only=%d; "
        "skipped (no calibration token on any rank)=%d"
    ) % (
        objectives["paired"], objectives.get("residual", 0), objectives["h_only"],
        objectives["h_only_routed"], objectives["unobserved"],
    ) + (
        "; h_only because the reference state has no scale (zero median energy)=%d" % objectives["zero_scale"]
        if objectives.get("zero_scale") else ""
    )


def _add_objectives(total: dict, counts) -> None:
    for key, count in (counts or {}).items():
        total[key] = total.get(key, 0) + count


def _check_hyper_connections(analyzer, config) -> None:
    """Refuse the options that are defined for a plain residual stream only (Qwen4 has gated copies of it)."""
    layers = analyzer.get_layers()
    if not len(layers) or analyzer.get_hyper_connections(layers[0]) is None:
        return
    policy = resolve_requant_policy(config)
    refused = []
    if policy.enabled:
        refused += [
            f"requant.{name}={value}"
            for name in ("token_weight", "reader_weight", "dir_comp", "cross_layer_val")
            if (value := getattr(policy, name)) not in ("none", "mismatch" if name == "token_weight" else "none")
        ]
        if policy.paired and _ablation_arm() in ("R", "RP") and policy.effective_arithmetic == "historical":
            refused.append("the incoming stream error with requant.arithmetic=historical")
        if policy.token_weight != "none" and _ablation_arm() in ("U", "S-U"):
            refused.append(f"requant.token_weight={policy.token_weight} of writers scored against their paired output")
        if joint_qk_requested(config):
            refused.append("requant.qk.mode=alternating (its attention scores do not model the token index)")
    if refused:
        raise AutoQuantConfigurationError("not available for a model with hyper-connections: " + "; ".join(refused) + ".")


def _check_local_rotation(config) -> None:
    """Refuse the refinements that do not know the transforms in front of the linears, or a rotated branch output."""
    policy = resolve_requant_policy(config)
    if policy.enabled and joint_qk_requested(config):
        raise AutoQuantConfigurationError(
            "requant.qk.mode=alternating is not available with the local rotation: it rebuilds the attention scores from "
            "the weights and the input of the attention, without the transforms in front of q_proj / k_proj."
        )
    if policy.enabled and policy.dir_comp != "none" and config.rotation.local_center:
        raise AutoQuantConfigurationError(
            f"requant.dir_comp={policy.dir_comp} is not available with a centred local rotation, which gives gate_proj / "
            "up_proj an offset. Leave the centring out (rotation.local_center=false, --no-rotation-center)."
        )
    if "branch_output" in parse_sites(config.rotation.local_sites) and policy.enabled and policy.paired:
        raise AutoQuantConfigurationError(
            "rotation.local_sites=branch_output is not available with requant.mismatch=paired: its targets are sums in the "
            "residual stream, which this site leaves in other coordinates than the weights that write it."
        )


def _open_session(
    model,
    config,
    batches,
    seqlen,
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
    configure_residual_arithmetic(resolve_requant_policy(config).effective_arithmetic)
    refuse_rotated_source(model)
    analyzer = ModelAnalyzer(model)
    keys = key_cache_settings(config)
    check_key_cache(analyzer.get_layers(), **{key: value for key, value in keys.items() if key != "hadamard"})
    if getattr(getattr(config, "rotation", None), "enabled", False):
        refuse_second_rotation(model)
    for layer in analyzer.get_layers():  # an evaluation may have left its quantizers; no run calibrates behind those
        unwrap_block_actquant(layer)
    scheme = _rotation_scheme(analyzer, config)
    _check_hyper_connections(analyzer, config)
    if scheme == "local":
        _check_local_rotation(config)
    if disk_ctx is None:
        pin_ngram_tables_(model)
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
    scheme = _exact_rotation_scheme(scheme, model, analyzer, config, plan.primary, disk_ctx)
    _settle_qk_rotation(model, analyzer, config, plan.primary, disk_ctx)
    if dp.is_main():
        logger.info("Settings of this run:%s", "".join(f"\n    {name}: {value}" for name, value in effective_settings(config).items()))
    if scheme == "local":
        _setup_local_rotation(model, config, batches, seqlen, plan.primary, disk_ctx)
    elif disk_ctx is None:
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
    session.fp_inps = host_bank(inps.shape, inps.dtype, inps.device, near=dev).copy_(inps) if keep_fp else None


def _resume_session(session: _Session, batches, seqlen, *, needs_activations: bool) -> None:
    """Agree on a committed disk-layerwise boundary and restore the banks from it."""
    disk_ctx = session.disk_ctx
    if disk_ctx is None:
        return
    disk_ctx.identity_hint = functools.partial(_identity_hint, config=session.config)
    calibration_order = _calibration_order_identity(session.analyzer, session.config)
    if calibration_order is not None:
        disk_ctx.requires_identity = _UNIDENTIFIED_ORDER_RESUME
    elif resolve_requant_policy(session.config).enabled:
        disk_ctx.requires_identity = _UNIDENTIFIED_OBJECTIVE_RESUME
    identity = _checkpoint_run_identity(
        session.model,
        session.config,
        batches if needs_activations else None,
        seqlen,
        session.dpc.world_size,
        source=disk_ctx.source_identity(),
        dtype=disk_ctx.dtype,
        calibration_order=calibration_order,
        otherwise=_computed_otherwise(session.analyzer, session.config, disk_ctx.streaming_rotation),
    )
    disk_ctx.run_identity = _reconcile_resume_identity(disk_ctx, *_as_written(disk_ctx, identity, session.config))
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
                session.token_mask,
            )

    start = disk_ctx.plan_resume(session.n_layers, needs_activations=needs_activations, validate=validate)
    session.start_layer = start
    _store_settings(session)
    if start == 0:
        return
    if needs_activations and start < session.n_layers:
        _restore_inps(
            disk_ctx, start, session.inps, session.fp_inps, session.local_js, disk_ctx.run_identity,
            session.token_mask,
        )
    disk_ctx.release_hydrated_below(session.layers, start)
    cleanup_memory()
    if disk_ctx.save_dir is not None:
        # Committed blocks are not re-solved; serve their quantizers from disk.
        for i in range(start):
            path = disk_ctx.layer_path(i)
            if path.is_file():
                session.quantizers.adopt_layer_file(path)


def _open_block(
    session: _Session, i: int, *, actquant: bool = False, calib_act_quant: bool = True
) -> _Block:
    """Hydrate / move block ``i`` to its compute device and list its linears.

    ``actquant`` wraps the block's linears with activation fake-quant
    (the caller unwraps them once the block is returned, also on failure).
    The wrappers quantize at ``config.a_bits`` when ``calib_act_quant``, and
    are identity otherwise. The same goes for the keys in the cache and
    ``config.k_bits``. The settings are validated before anything is wrapped,
    and a failure in here removes the wrappers it installed, so the block never
    keeps wrappers the caller does not know about.
    """
    if actquant:
        _check_act_quant(session.config)
    dev = session.plan.compute[i]
    timer = _StageTimer(dev)
    with timer.stage("load"):
        if session.disk_ctx is not None:
            layer = session.disk_ctx.load_block(session.layers, i, dev)
        else:
            layer = session.layers[i].to(dev)
    try:
        if actquant:
            n_aq = wrap_block_actquant(layer)
            a_bits = int(getattr(session.config, "a_bits", 16)) if calib_act_quant else 16
            configure_block_actquant(
                layer,
                a_bits=a_bits,
                a_asym=bool(getattr(session.config, "a_asym", True)),
                a_clip_ratio=float(getattr(session.config, "a_clip_ratio", 0.9)),
                a_groupsize=int(getattr(session.config, "a_groupsize", -1)),
            )
            if calib_act_quant:
                wrap_block_key_cache(layer, **key_cache_settings(session.config))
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
    except BaseException:
        if actquant:
            unwrap_block_actquant(layer)
        raise
    return _Block(i, dev, layer, linears, sequential, groups, timer=timer)


def _check_act_quant(config) -> None:
    """Validate the activation-quant settings of a run that wraps its blocks."""
    check_act_quant_settings(
        a_bits=int(getattr(config, "a_bits", 16)),
        a_asym=bool(getattr(config, "a_asym", True)),
        a_clip_ratio=float(getattr(config, "a_clip_ratio", 0.9)),
        a_groupsize=int(getattr(config, "a_groupsize", -1)),
    )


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
            state=None if session.token_mask is None else {_TOKEN_MASK: session.token_mask.mask},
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
    #: GPTAQ: the Phase-1 solve consumes the dXXT cross term (strength ``alpha``).
    use_phase1_dxxt: bool
    #: Ordinary ReQuant Phase-2 scores eligible linears against the paired
    #: target ``W X`` (``requant.mismatch=paired``), whatever the initialiser.
    #: Independent of ``use_phase1_dxxt``.
    use_phase2_dxxt: bool
    #: Collect dXXT: either stage needs it.
    collect_dxxt: bool
    #: Keep an FP bank and capture each block's FP inputs (dXXT or joint Q/K).
    needs_fp: bool
    #: The quantized calibration stream is activation fake-quantized.
    calib_act_quant: bool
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
    #: ``requant.threshold=exact`` is in effect: paired linears collect their
    #: per-row mismatch energy with the statistics.
    exact_threshold: bool = False
    #: Experimental token weights of the residual-target solves (``none``: off).
    token_weight: str = "none"
    #: Experimental token weights of Phase-2's paired input-side statistics (``none``: off).
    reader_weight: str = "none"
    #: What the residual writers are refined against: a research arm (:func:`_ablation_arm`), or ``UR`` (the residual
    #: sums) and ``""`` (their paired output) where none is asked for.
    arm: str = ""
    #: Shares of a residual writer's mismatch that are compensated, ``(its own, the incoming stream error)``, where
    #: they differ (``requant.residual_compensation``).
    shares: tuple[float, float] | None = None

    @property
    def reads_residual_states(self) -> bool:
        """Phase-2 records the states of the residual stream: for the targets of its writers, or for token weights."""
        return self.use_requant and self.use_phase2_dxxt and (
            self.arm in ("UR", "R", "W", "RP", "S-UR") or _weighted_paired_sites(self, self.arm)
            or self.reader_weight != "none"
        )


def _gptq_policy(config, workers=1, joint_qk: JointQKSettings | None = None) -> _GPTQPolicy:
    """The switches of a GPTQ-family run, resolved from its configuration."""
    # GPTAQ's Phase-1 correction is ``alpha * (...)``: at ``alpha = 0`` it is
    # exactly zero and the solve is GPTQ's, so the statistic is not collected
    # for it (bit-identical, tested).
    use_phase1_dxxt = config.algorithm == "gptaq" and float(getattr(config, "alpha", 0.25)) != 0.0
    # One Phase-2 objective for every initialiser: whether refinement scores
    # the paired-input statistic follows from ``requant.mismatch``, not from
    # the algorithm. GPTAQ's Phase-1 use (``alpha``) is independent.
    # With neither consumer (and no joint Q/K solver) there is no reference
    # capture and no FP bank.
    rq_policy = resolve_requant_policy(config)
    collect_dxxt = use_phase1_dxxt or rq_policy.paired
    return _GPTQPolicy(
        use_requant=bool(getattr(config, "use_requant", False)),
        use_phase1_dxxt=use_phase1_dxxt,
        use_phase2_dxxt=rq_policy.paired,
        collect_dxxt=collect_dxxt,
        needs_fp=collect_dxxt or joint_qk is not None,
        calib_act_quant=rq_policy.calib_act_quant,
        workers=workers,
        share_plain_hessian=_env_flag("AUTOQUANT_GPTQ_SHARE_HESSIAN", True),
        early_stop=_env_flag("AUTOQUANT_STATS_EARLY_STOP", True),
        joint_qk=joint_qk,
        exact_threshold=rq_policy.row_constant,
        token_weight=rq_policy.effective_token_weight,
        reader_weight=rq_policy.effective_reader_weight,
        arm=_ablation_arm() or ("UR" if rq_policy.residual_targets else ""),
        shares=(
            None if rq_policy.residual_compensation is None
            else (rq_policy.compensation, rq_policy.residual_compensation)
        ),
    )


def _make_group_wrappers(session: _Session, policy: _GPTQPolicy, block: _Block, names, *, routed_expert: bool):
    """Statistics / solve wrappers of one sequential group.

    Returns ``(wrappers, shared, collect_dxxt)``. A ``shared`` group collects
    statistics once, on its first linear (from the group's FP inputs when
    dXXT is collected), and its other members solve from that Hessian: always
    for GPTAQ / GPTQ+ReQuant, and for plain GPTQ unless
    ``policy.share_plain_hessian`` is off. Members of a sequential group read
    one input (checked during collection, see :class:`_StatisticsPass`), so a
    shared Hessian equals each member's own, bit for bit. Routed experts are
    H-only in both phases: the two streams route different token subsets to
    an expert, so its inputs cannot be paired.
    """
    collect_dxxt = policy.collect_dxxt and not routed_expert
    phase1_dxxt = policy.use_phase1_dxxt and not routed_expert
    phase2_dxxt = policy.use_phase2_dxxt and not routed_expert
    wrappers = {}
    for name in names:
        mod = block.linears[name]
        if policy.use_requant:
            wrappers[name] = GPTQReQuant(
                mod,
                use_dxxt=collect_dxxt,
                use_phase1_dxxt=phase1_dxxt,
                use_phase2_dxxt=phase2_dxxt,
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
    if collect_dxxt:
        if block.fp_cache is None or first not in block.fp_cache.fp_cache:
            raise RuntimeError(
                f"layer {block.index} {first}: the paired-input statistic is required "
                "(GPTAQ Phase-1 or requant.mismatch=paired) but its full-precision inputs "
                "were not captured."
            )
        entries = block.fp_cache.fp_cache[first]
        # One reference batch per statistics forward, checked before any forward
        # (and so before the solve): a short or long cache would pair the wrong
        # tokens. Shapes are checked batch by batch during accumulation.
        forwards = len(range(0, len(session.local_rows), session.ctx.batch_size))
        if len(entries) != forwards:
            raise RuntimeError(
                f"layer {block.index} {first}: {len(entries)} full-precision input batches for "
                f"{forwards} statistics forwards; the streams are not paired."
            )
        wrappers[first].fp_inp = entries
        if phase2_dxxt and policy.exact_threshold:
            # requant.threshold=exact: the collecting wrapper also folds each
            # member's row loss constant from the batches it pairs.
            wrappers[first].track_row_energy([wrappers[name] for name in names])
    return wrappers, shared, collect_dxxt


def _check_paired_statistics(block: _Block, group_states) -> None:
    """Every statistics batch of a dXXT-collecting wrapper must have had its FP input."""
    for names, wrappers, _shared, collect_dxxt in group_states:
        wrapper = wrappers[names[0]]
        if not collect_dxxt:
            continue
        if getattr(wrapper, "fp_inp", None):
            raise RuntimeError(
                f"layer {block.index} {names[0]}: {len(wrapper.fp_inp)} full-precision input "
                "batches were left unconsumed by the statistics forwards; the streams are not paired."
            )
        if not isinstance(wrapper, GPTQReQuant):
            continue
        if wrapper.paired_batches != wrapper.batches:
            raise RuntimeError(
                f"layer {block.index} {names[0]}: {wrapper.batches} statistics forwards but "
                f"only {wrapper.paired_batches} paired full-precision inputs; the cross term "
                "would be incomplete."
            )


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

    def __init__(
        self, linears, group_states, *, early_stop: bool, handles: list | None = None,
        witness: ForwardOrderWitness | None = None, where: str = "", on_batch=None,
    ):
        # Hook handles are appended to ``handles`` (owned by the caller's
        # removal context) as they are registered.
        self.handles: list = [] if handles is None else handles
        #: Checks the first forward (always a whole-block one) against the
        #: schedule: nothing still to be solved may feed a hooked linear.
        self._witness, self._where = witness, where
        #: Called with a hooked linear's name once its batch is accumulated.
        self._on_batch = on_batch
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
        self._experts = _routed_experts([state[0] for state in group_states])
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
            if self._on_batch is not None:
                self._on_batch(name)
            if self._early_stop and all(self._calls.values()):
                self._stopped = True
                raise StopStatistics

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

    def run(self, layer, activations, input_indices, ctx, layer_idx, dev, *, recorder=None, replay=None) -> None:
        """``recorder`` (a ``ResidualTargets`` with kept reference batches): every statistics
        forward is recorded as a quantized-stream forward and paired with the next reference
        batch, so hooks may read both streams' residual states (reader weights)."""
        if recorder is not None:
            recorder.rewind()
        if replay is not None and replay.ready:
            # The order of this stage was checked in an earlier forward, a complete one.
            for indices in _iter_index_batches(input_indices, ctx.batch_size):
                self._member_calls.clear()
                self._rounds.clear()
                replay(indices, self._experts)
                self.forwards += 1
                self._check_complete_forward()
            self._rounds.clear()
            return
        for indices in _iter_index_batches(input_indices, ctx.batch_size):
            self._calls = dict.fromkeys(self._calls, 0)
            self._member_calls.clear()
            self._rounds.clear()
            self._stopped = False
            extra_args, kwargs = ctx.resized(layer_idx, len(indices), indices)
            batch = _bank_batch(activations, _bank_rows(indices), dev)
            self.forwards += 1
            witness = self._witness if not self._probed else None
            try:
                with witness if witness is not None else nullcontext():
                    with recorder.student() if recorder is not None else nullcontext(), (
                        replay.recording(indices) if replay is not None else nullcontext()
                    ):
                        _run_block(layer, batch, extra_args, kwargs, dev)
            except StopStatistics:
                self.early_stopped += 1
            else:
                if not self._stopped:
                    self._check_complete_forward()
                if witness is not None:
                    witness.check(self._where)
            if recorder is not None:
                recorder.advance()
            del batch
            if not self._probed:
                self._probed = True
                self._early_stop = self._early_stop_wanted and all(
                    count == 1 for count in self._calls.values()
                )
        self._rounds.clear()


def _order_witness(block: _Block, collected: Sequence[str]) -> ForwardOrderWitness | None:
    """Forward-order check of a step that collects ``collected`` (``None`` when disabled).

    Everything in ``block.groups`` that is neither collected now nor finalized
    is still to be solved: it must not feed what is collected.
    """
    if not forward_order_check_enabled():
        return None
    collected = set(collected)
    modules = {
        name: unwrap_weight_module(block.linears[name])
        for names in block.groups
        for name in names
        if name in collected or name not in block.finalized
    }
    return ForwardOrderWitness(
        {name: module for name, module in modules.items() if name in collected},
        {name: module for name, module in modules.items() if name not in collected},
    )


def _collect_statistics(
    session: _Session, block: _Block, group_states, *, early_stop: bool, recorder=None, replay: MLPReplay | None = None,
) -> None:
    """Run the statistics forwards of one solve step over this rank's shard.

    ``replay`` (routed experts): run the MLP alone once its inputs are stored, else store them.
    """
    collected = [name for names, _wrappers, _shared, _dxxt in group_states for name in names]
    with _removing_hooks([]) as handles:
        stats = _StatisticsPass(
            block.linears, group_states, early_stop=early_stop, handles=handles,
            witness=_order_witness(block, collected), where=f"layer {block.index}: ",
        )
        stats.run(
            block.layer, session.inps, session.local_rows, session.ctx, block.index, block.dev,
            recorder=recorder, replay=replay,
        )
    block.timer.forwards += stats.forwards
    block.timer.early_stopped += stats.early_stopped


def _share_first_statistics(names, wrappers) -> None:
    """Point the other members of a shared group at the first linear's statistics."""
    first = names[0]
    for name in names[1:]:
        wrappers[name].H = wrappers[first].H
        wrappers[name].nsamples = wrappers[first].nsamples
        wrappers[name].global_samples = getattr(wrappers[first], "global_samples", None)
        if hasattr(wrappers[name], "dXXT"):
            wrappers[name].dXXT = getattr(wrappers[first], "dXXT", None)
        if getattr(wrappers[first], "phase2_H", None) is not None:
            # Reader weights: the group's token-weighted Phase-2 statistics.
            wrappers[name].phase2_H = wrappers[first].phase2_H
            wrappers[name].phase2_dXXT = wrappers[first].phase2_dXXT


def _merge_row_energy(dpc, wrapper, dev) -> None:
    """Token-weighted merge of the row energies ``wrapper`` collected (``threshold=exact``).

    The reduction of ``H`` applied to one vector per member; every rank holds
    the same members, so the collectives line up. A no-op without them.
    """
    for acc, _layer in getattr(wrapper, "_energy_members", ()) or ():
        dpc.merge_hessian_(acc, None, wrapper.nsamples, device=dev)


def _merge_group_hessians(dpc, names, wrappers, shared, collect_dxxt, dev) -> None:
    """Merge a group's statistics across ranks and record the global token counts.

    ``wrapper.global_samples`` (the same number on every rank) is what tells
    an unobserved linear from one this rank merely has no tokens for.
    """
    first = names[0]
    if getattr(wrappers[first], "residual_cross", None) is not None:
        # The residual-target problem of a writer of the residual stream.
        writer = wrappers[first]
        for acc in (writer.residual_cross, writer.residual_energy, writer.residual_H):
            if acc is not None:
                dpc.merge_hessian_(acc, None, float(writer.residual_n_acc), device=dev)
    if shared:
        _merge_row_energy(dpc, wrappers[first], dev)
        wrappers[first].global_samples = dpc.merge_hessian_(
            wrappers[first].H,
            getattr(wrappers[first], "dXXT", None) if collect_dxxt else None,
            wrappers[first].nsamples,
            device=dev,
        )
        if getattr(wrappers[first], "phase2_H", None) is not None:
            dpc.merge_hessian_(
                wrappers[first].phase2_H, wrappers[first].phase2_dXXT, wrappers[first].phase2_nsamples,
                device=dev,
            )
        _share_first_statistics(names, wrappers)
    else:
        for name in names:
            wrappers[name].global_samples = dpc.merge_hessian_(
                wrappers[name].H, None, wrappers[name].nsamples, device=dev
            )


def _merge_stage_hessians(dpc, group_states, dev) -> None:
    """One packed all-reduce per Hessian shape for a whole expert stage."""
    merge_entries = []
    merged = []
    for names, wrappers, shared, collect_dxxt in group_states:
        if shared:
            first = names[0]
            dXXT = getattr(wrappers[first], "dXXT", None) if collect_dxxt else None
            merge_entries.append((wrappers[first].H, dXXT, float(wrappers[first].nsamples)))
            merged.append(wrappers[first])
        else:
            for name in names:
                merge_entries.append((wrappers[name].H, None, float(wrappers[name].nsamples)))
                merged.append(wrappers[name])
    # Flush cached blocks first: after layer N-1 the allocator is often
    # fragmented, and a full expert stack (256×2048²×4B) needs a large
    # contiguous slab even though chunked merge caps the temp peak. Without
    # DP the merge is a no-op, so the flush would only cost re-allocations.
    if dpc.enabled and len(merge_entries) > 1:
        cleanup_memory(collect=False, empty_cache=True)
    for wrapper in merged:
        _merge_row_energy(dpc, wrapper, dev)
    # Global token counts (the same on every rank): see ``_merge_group_hessians``.
    for wrapper, n_total in zip(merged, dpc.merge_hessians_batched_(merge_entries, device=dev)):
        wrapper.global_samples = n_total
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
    pair = find_qk_pair(block.layer, block.linears, names)
    if pair is None:
        return None
    if block.fp_cache is None:
        raise RuntimeError("joint Q/K refinement needs the full-precision input cache (ReQuant dXXT)")
    return JointQKStep(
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
    arm = policy.arm
    res_obj = getattr(block, "_ablation_residual", None)
    paired_site = _weighted_paired_sites(policy, arm)
    res_site = (
        res_obj.site_for(names)
        if (
            res_obj is not None and policy.use_requant and not routed_expert
            and (arm in ("UR", "R", "W", "RP") or paired_site)
        )
        else None
    )
    if paired_site and res_site is not None and (res_site.scaled or res_site.parallel):
        raise AutoQuantConfigurationError(
            f"layer {block.index} {names[0]}: two-stream token weights of a paired-only GPTQ / GPTAQ "
            "solve are implemented for ungated residual writers only (experimental)."
        )
    if arm in ("R", "W") and policy.use_requant and res_site is None:
        for w in wrappers.values():
            if hasattr(w, "use_phase2_dxxt"):
                w.use_phase2_dxxt = False
    reader_state = None
    if (
        policy.reader_weight != "none" and res_obj is not None and res_site is None
        and policy.use_requant and policy.use_phase2_dxxt and collect_dxxt
        and not routed_expert and arm not in ("R", "W")
    ):
        # Paired input-side projections of a branch with a verified site:
        # Phase-2 gets its own token-weighted statistics, Phase-1 is untouched.
        reader_state = res_obj.input_state(names)
    scale_state = None
    if res_site is not None and policy.token_weight != "none":
        if res_obj.weight_base(policy.token_weight) is not None and not res_obj.is_norm_residual(policy.token_weight):
            scale_state = res_site.end
    elif reader_state is not None and policy.reader_weight == "mismatch":
        scale_state = reader_state
    if scale_state is not None and res_obj.zero_scale(scale_state):
        # As in RTN + ReQuant: no reference scale, so Phase-2 is H-only here.
        logger.warning(
            "layer %d %s: the calibration-wide median token energy of reference state %r is 0, so its "
            "mismatch has no scale; refined H-only (unweighted H, compensation cleared)",
            block.index, "/".join(names), scale_state,
        )
        res_site = reader_state = None
        for wrapper in wrappers.values():
            wrapper.use_phase2_dxxt = False
        block.zero_scale.update(names)
    if reader_state is not None:
        wrappers[names[0]].enable_phase2_weights(
            functools.partial(res_obj.input_weights, reader_state, mode=policy.reader_weight)
        )
    with timer.stage("stats"):
        if res_site is not None:
            first_name = names[0]
            w_obj = wrappers[first_name]
            mod_inner = unwrap_weight_module(block.linears[first_name])
            W_orig_ref = mod_inner.weight.data.detach().clone()
            hdev = w_obj.H.device
            w_obj.residual_cross = torch.zeros(W_orig_ref.shape[0], W_orig_ref.shape[1], device=hdev)
            w_obj.residual_energy = torch.zeros(W_orig_ref.shape[0], device=hdev)
            w_obj.residual_n_acc = 0
            H_target = torch.zeros_like(w_obj.H)
            if policy.token_weight != "none" or res_site.scaled:
                # The H of weighted tokens, or of features scaled by a shared expert's gate or
                # the stream's injection weights, is another one than Phase-1's: Phase-2 gets its own.
                w_obj.residual_H = H_target
            # ``T - W D`` once for the weights and the statistics (the historical
            # control lets each form its own).
            corrected = get_residual_arithmetic() == "corrected"
            stream_only = arm in ("R", "RP")  # the target is the own output plus the incoming stream error
            shares = None if stream_only or paired_site else policy.shares
            if shares is not None:
                w_obj.residual_compensation = 1.0  # the residual of the statistics is the compensated one
            fp_x_list = (
                list(block.fp_cache.fp_cache[first_name])
                if (((stream_only and not corrected) or paired_site) and block.fp_cache is not None) else None
            )
            if paired_site and fp_x_list is None:
                raise RuntimeError(
                    f"layer {block.index} {first_name}: the paired output of a weighted writer needs "
                    "its full-precision inputs, but none were captured."
                )
            res_obj.rewind()
            pending_box = {}
            def _cap_in(_m, inp):
                pending_box["in"] = inp[0].detach()
            h_res = mod_inner.register_forward_pre_hook(_cap_in)
            # A forward may end behind the writer, unless parallel branches add to its sum after it.
            stop = StopAfterRecording()
            stop.expect(
                [first_name, *(key for key in (res_site.start, res_site.inject) if key)],
                eligible=policy.early_stop and not (res_site.parallel or res_site.gated),
            )
            res_obj.on_state["student"] = stop.seen
            try:
                with _removing_hooks([]) as handles:
                    stats_pass = _StatisticsPass(
                        block.linears, [(names, wrappers, shared, collect_dxxt)],
                        early_stop=False, handles=handles,
                        witness=_order_witness(block, list(names)), where=f"layer {block.index}: ",
                        on_batch=stop.seen,
                    )
                    b_idx = 0
                    for indices in _iter_index_batches(session.local_rows, session.ctx.batch_size):
                        stats_pass._calls = dict.fromkeys(stats_pass._calls, 0)
                        stats_pass._member_calls.clear()
                        stats_pass._rounds.clear()
                        stats_pass._stopped = False
                        extra_args, kwargs = session.ctx.resized(block.index, len(indices), indices)
                        batch = _bank_batch(session.inps, _bank_rows(indices), block.dev)
                        stats_pass.forwards += 1
                        with res_obj.student(), stop.forward():
                            _run_block(block.layer, batch, extra_args, kwargs, block.dev)
                        feat, target = res_obj.target(res_site, pending_box.pop("in"))
                        gap = None
                        if corrected:
                            gap = (
                                res_obj.stream_gap(res_site) if stream_only
                                else target_residual(feat, target, W_orig_ref, torch.float32)
                            )
                        elif stream_only:
                            W_f = W_orig_ref.to(device=feat.device, dtype=torch.float32)
                            feat_2d = feat.reshape(-1, W_f.shape[1]).float()
                            x_f_2d = fp_x_list[b_idx].t().to(device=feat.device, dtype=torch.float32)
                            tgt_2d = target.reshape(-1, W_f.shape[0]).float()
                            target = (tgt_2d - (x_f_2d - feat_2d) @ W_f.t()).reshape_as(target).to(target.dtype)
                        token_weight = (
                            res_obj.token_weights(
                                res_site, policy.token_weight, feat=feat, target=target, weight=W_orig_ref,
                                **({} if gap is None else {"gap": gap}),
                            )
                            if policy.token_weight != "none" else None
                        )
                        radial = (
                            res_obj.radial_direction(res_site)
                            if policy.token_weight != "none" and res_obj.projects(policy.token_weight) else None
                        )
                        if paired_site:
                            # Scored against the paired output W X; the residual-sum
                            # target above was read for the token weights only.
                            W_f = W_orig_ref.to(device=feat.device, dtype=torch.float32)
                            x_f_2d = fp_x_list[b_idx].t().to(device=feat.device, dtype=torch.float32)
                            target = (x_f_2d @ W_f.t()).reshape_as(target).to(target.dtype)
                            if corrected:  # W (X_f - X_q), not the difference of two projections
                                gap = (x_f_2d - feat.reshape(-1, W_f.shape[1]).float()) @ W_f.t()
                        if shares is not None:
                            gap = res_obj.compensated(res_site, gap, *shares)
                        if requant_diag.capture_layer() or requant_diag.token_dir():
                            ref_end, student_start = res_obj.states(res_site)
                            if gap is not None and (stream_only or shares is not None):
                                # The records keep the target the solve fits, not the raw residual sum.
                                target = feat @ W_orig_ref.to(device=feat.device, dtype=feat.dtype).t() + gap
                            requant_diag.statistics_batch(
                                first_name, feat=feat, target=target, weight=W_orig_ref,
                                ref_end=ref_end, student_start=student_start, token_weight=token_weight,
                            )
                        w_obj.residual_n_acc = accumulate_target_(
                            H_target, w_obj.residual_cross, w_obj.residual_energy,
                            w_obj.residual_n_acc, feat, target, W_orig_ref,
                            **({} if token_weight is None else {"token_weight": token_weight}),
                            **({} if radial is None else {"radial": radial}),
                            **({} if gap is None else {"residual": gap}),
                        )
                        res_obj.advance()
                        b_idx += 1
                        del batch
                    block.timer.forwards += stats_pass.forwards
                    block.timer.early_stopped += stop.stopped
            finally:
                h_res.remove()
                res_obj.on_state["student"] = None
                del H_target
        else:
            with joint.capture_student() if joint is not None else nullcontext():
                _collect_statistics(
                    session,
                    block,
                    [(names, wrappers, shared, collect_dxxt)],
                    early_stop=policy.early_stop and not routed_expert,
                    # Reader weights only: the default call is the one it always was.
                    **(
                        {"recorder": res_obj} if reader_state is not None
                        else {"replay": _expert_replay(session, block)} if _in_moe(names) else {}
                    ),
                )
    _check_paired_statistics(block, [(names, wrappers, shared, collect_dxxt)])
    with timer.stage("merge"):
        _merge_group_hessians(dpc, names, wrappers, shared, collect_dxxt, block.dev)

    owner = _solve_group_owner(names, dpc)
    owners = {name: owner for name in names}
    qkeys = {name: _quantizer_key(block.index, name) for name in names}
    owned = (not session.ep_solve) or owner == dpc.rank
    options = {}
    if policy.use_requant and not session.ep_solve and _weights_of(names, wrappers) <= _SOLVED_TOGETHER:
        options["park"] = block.dev  # the jobs run next, on this device
    with timer.stage("solve"):
        for name in names:
            if owned:
                _fasterquant(
                    wrappers[name],
                    config,
                    defer_requant=policy.use_requant,
                    linear_name=name,
                    # q / k under joint mode: Phase-1 only (the joint solver is their Phase-2).
                    **options, **({"phase2": False} if name in joint_names else {}),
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
        _count_objectives(block, jobs, paired=policy.use_phase2_dxxt, owned_groups=[(names, wrappers)])
        if jobs:
            with timer.stage("requant"):
                _execute_requant_jobs(jobs, workers=policy.workers, device=block.dev)
    with timer.stage("sync"):
        # Before the joint step, so its attention-output guard sees the final v_proj on
        # every rank; q / k need no sync (every rank takes the same decisions).
        _sync_phase2(session, policy, block, [n for n in names if n not in joint_names], owners)
    if joint is not None:
        with timer.stage("qk"):
            stats = joint.solve(session.quantizers[qkeys[joint.pair.q]], session.quantizers[qkeys[joint.pair.k]])
        if dpc.is_main:
            logger.info("layer %d: joint Q/K refinement %s", block.index, _describe_joint_qk(stats))
    _free_group_wrappers(wrappers, empty_cache=False)


#: Weights that are solved, and wait for Phase-2 on the device, together (32 expert projections of 512 x 2048).
_SOLVED_TOGETHER = 1 << 25


def _weights_of(names, wrappers) -> int:
    return sum(wrappers[name].rows * wrappers[name].columns for name in names)


def _split_expert_stage(session: _Session, block: _Block, groups) -> list:
    """A dependency stage in passes whose routed experts' Hessians fit into memory (every rank forms the same ones)."""
    if sum(map(_is_routed_expert_group, groups)) < 2:
        return [list(groups)]
    budget = min(dp.all_gather_objects(statistics_budget(block.dev)))
    element = 8 if resolve_requant_policy(session.config).precision == "high" else 4

    def size_of(names) -> int:
        columns = unwrap_weight_module(block.linears[names[0]]).weight.shape[1]
        return element * columns**2

    return split_routed(groups, _is_routed_expert_group, size_of, budget)


def _expert_replay(session: _Session, block: _Block) -> MLPReplay | None:
    """The replay of ``block``'s MLP for the passes over its experts, if there are routed ones and what feeds the MLP is final.

    Only for activations on the host: where they are on the GPU a second copy costs more memory than it saves time.
    """
    if (
        block.mlp_replay is None and session.plan.inps_device.type == "cpu" and session.local_rows
        and any(map(_is_routed_expert_group, block.groups))
    ):
        mlp = session.analyzer._mlp(block.layer)
        if mlp is None:
            return None
        inside = {id(module) for module in mlp.modules()}
        for name, module in block.linears.items():
            if id(module) not in inside and not _skip(name, session.config) and name not in block.finalized:
                return None
        block.mlp_replay = MLPReplay(mlp, len(session.local_rows), block.dev, session.plan.inps_device)
    return block.mlp_replay


def _expert_chunks(groups):
    """``groups`` (``(names, wrappers)`` each) in runs of at most ``_SOLVED_TOGETHER`` weights."""
    chunk, size = [], 0
    for names, wrappers in groups:
        weights = _weights_of(names, wrappers)
        if chunk and size + weights > _SOLVED_TOGETHER:
            yield chunk
            chunk, size = [], 0
        chunk.append((names, wrappers))
        size += weights
    if chunk:
        yield chunk


def _refine_expert_groups(policy: _GPTQPolicy, block: _Block, groups) -> None:
    """Phase-2 of solved expert groups."""
    jobs = _collect_pending_requant_jobs(groups)
    _count_objectives(block, jobs, paired=policy.use_phase2_dxxt, owned_groups=groups)
    if jobs:
        with block.timer.stage("requant"):
            _execute_requant_jobs(jobs, workers=policy.workers, device=block.dev)


def _solve_expert_stage(session: _Session, policy: _GPTQPolicy, block: _Block, groups) -> None:
    """One pass collects H for routed expert groups of a dependency stage.

    Owned groups then run Phase-1 (intra-rank parallel) and the deferred
    Phase-2 before the next stage's pass. Routing decides which experts a
    forward calls, so these forwards run the whole block, or its whole MLP on
    the inputs an earlier pass stored (:class:`MLPReplay`).
    """
    dpc, config, timer = session.dpc, session.config, block.timer
    group_states = []
    for names in groups:
        wrappers, shared, collect_dxxt = _make_group_wrappers(
            session, policy, block, names, routed_expert=True
        )
        group_states.append((names, wrappers, shared, collect_dxxt))
    with timer.stage("stats"):
        _collect_statistics(session, block, group_states, early_stop=False, replay=_expert_replay(session, block))
    with timer.stage("merge"):
        _merge_stage_hessians(dpc, group_states, block.dev)

    if not session.ep_solve:
        # Every group is solved here and nothing has to be synchronized: both phases of some experts,
        # then of the next ones. The statistics of an expert never leave the device, and go with it.
        for chunk in _expert_chunks([(names, wrappers) for names, wrappers, _, _ in group_states]):
            with timer.stage("solve"):
                _run_owned_fasterquant_parallel(
                    chunk, config=config, workers=policy.workers, device=block.dev,
                    defer_requant=policy.use_requant, park=block.dev if policy.use_requant else None,
                )
                for names, wrappers in chunk:
                    for name in names:
                        key = _quantizer_key(block.index, name)
                        session.quantizers[key] = _solved_quantizer(wrappers[name], config, owned=True)
                        block.qkeys.append(key)
            if policy.use_requant:
                _refine_expert_groups(policy, block, chunk)
            for _names, wrappers in chunk:
                _free_group_wrappers(wrappers, empty_cache=False)
        return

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
        if owner == dpc.rank:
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
                owned = owners[name] == dpc.rank
                session.quantizers[qkeys[name]] = _solved_quantizer(wrappers[name], config, owned=owned)
    block.qkeys.extend(qkeys[name] for name in sync_names)

    with timer.stage("sync"):
        _sync_phase1(session, policy, block, sync_names, owners, qkeys)
    if policy.use_requant:
        _refine_expert_groups(policy, block, owned_groups)
        with timer.stage("sync"):
            _sync_phase2(session, policy, block, sync_names, owners)
    for _, wrappers, _, _ in group_states:
        _free_group_wrappers(wrappers, empty_cache=False)


def _stream_error_writers(residual_compensation: float | None = None, masks_tokens: bool = False) -> bool:
    """The solves of the residual writers need the incoming stream error by itself, measured from the recorded states.

    (Arms ``R`` / ``RP``, and a share of that error of its own. The historical arithmetic
    recovers it for the arms from the full target and the writer's own reference inputs instead.)
    """
    alone = _ablation_arm() in ("R", "RP")
    return (alone or masks_tokens or residual_compensation is not None) and get_residual_arithmetic() == "corrected"


def _weighted_paired_sites(policy, arm: str) -> bool:
    """Paired-only arm with token weights that read both streams (``*_sym``, ``mismatch``; experimental).

    The residual writers keep their paired objective (``W X``); their Phase-2
    statistics are collected by the residual-site pass with that paired
    output as the target and the tokens weighted by both streams' energies.
    Phase-1 statistics are untouched.
    """
    mode = str(getattr(policy, "token_weight", "none"))
    return (
        arm in ("", "U")
        and bool(getattr(policy, "use_requant", False))
        and bool(getattr(policy, "use_phase2_dxxt", False))
        and mode != "none"
        and ResidualTargets.weight_base(mode) is not None
        and ResidualTargets.reads_student(mode)
        and not ResidualTargets.projects(mode)
        and not ResidualTargets.is_norm_residual(mode)
    )


def _quantize_gptq_block(session: _Session, policy: _GPTQPolicy, block: _Block) -> None:
    """Quantize every group of ``block``, then advance the quantized activations."""
    requant_diag.set_layer(block.index)
    arm = policy.arm
    residual = None
    fp_weights_stale = None
    if policy.use_requant and policy.use_phase2_dxxt and arm in ("S-U", "S-UR"):
        fp_weights_stale = _clone_requant_fp_weights(
            block.linears, block.index, session.config, session.dpc, session.ep_solve, keep_paired=True,
        )
    if policy.reads_residual_states:
        residual = ResidualTargets(
            session.analyzer, block.layer, block.linears,
            [n for g in block.groups for n in g],
            keep=True, store_device=session.plan.inps_device, compute_device=block.dev,
            inputs=policy.reader_weight != "none",
            stream_only=_stream_error_writers(None if policy.shares is None else policy.shares[1]),
            label=f"layer {block.index}: ",
        )
    block._ablation_residual = residual
    try:
        _solve_gptq_block(session, policy, block, residual, fp_weights_stale)
    finally:
        if residual is not None:
            residual.close()
        block._ablation_residual = None
    with block.timer.stage("update"):
        _forward_calibration_batches(
            block.layer, session.inps, session.local_rows, session.ctx, block.index, block.dev, update=True
        )


def _solve_gptq_block(
    session: _Session, policy: _GPTQPolicy, block: _Block, residual: ResidualTargets | None,
    fp_weights_stale: dict | None,
) -> None:
    """Capture the block's reference inputs, then solve its groups in dependency order.

    ``fp_weights_stale``: the original weights of the research arms S-U / S-UR (one Phase 2 on
    the statistics of the finished Phase 1), ``None`` otherwise.
    """
    timer = block.timer
    if policy.needs_fp:
        # Cache names come from the filtered groups the wrappers consume. The
        # reference stream is never activation-quantized.
        with timer.stage("fp"):
            bits_config = disable_act_quant(block.layer) if policy.use_requant else None
            groups = block.groups
            if not policy.collect_dxxt:
                # Only the joint Q/K solver reads FP inputs: cache its groups alone.
                finder = find_qk_pair
                groups = [
                    names for names in groups
                    if not _is_routed_expert_group(names)
                    and finder(block.layer, block.linears, names) is not None
                ]
            try:
                block.fp_cache = _capture_fp_block_inputs(
                    block.layer,
                    block.linears,
                    groups,
                    session.fp_inps,
                    session.local_rows,
                    session.ctx,
                    block.index,
                    block.dev,
                    session.plan.inps_device,
                    residual=residual,
                )
                if residual is not None and residual.sites and (
                    policy.reader_weight != "none"
                    or (policy.token_weight != "none" and residual.weight_base(policy.token_weight) is not None)
                ):
                    # Calibration-wide medians of the kept reference states.
                    residual.observe_kept_end_energy()
                    medians = residual.finish_end_energy(gather=dp.all_gather_objects)
                    if session.dpc.is_main:
                        logger.info(
                            "layer %d: token weights %s, calibration-wide median stream energy %s",
                            block.index,
                            policy.token_weight if policy.reader_weight == "none"
                            else f"{policy.token_weight} (readers: {policy.reader_weight})",
                            {k: round(v, 6) for k, v in medians.items()},
                        )
            finally:
                if bits_config is not None:
                    enable_act_quant(block.layer, bits_config)
    _probe_sites(session, block, residual)

    # ``block.groups`` is in dependency order (see ``ModelAnalyzer.
    # get_sequential_groups``): every step collects its statistics after the
    # steps that feed it have written back and synchronized their weights.
    if fp_weights_stale is not None:
        # Research arms S-U / S-UR: Phase 1 of the whole block, then one Phase 2 on the result.
        p1_policy = dataclasses.replace(
            policy, use_requant=False, use_phase2_dxxt=False, collect_dxxt=policy.use_phase1_dxxt
        )
        fp_cache_for_p2 = (
            {k: list(v) for k, v in block.fp_cache.fp_cache.items()}
            if block.fp_cache is not None else None
        )
        for kind, groups in _partition_sequential_groups(block.groups):
            if kind == "serial":
                _solve_serial_group(session, p1_policy, block, groups[0])
            else:
                _solve_expert_stage(session, p1_policy, block, groups)
            block.finalized.update(name for names in groups for name in names)
        rq_args = _requant_args(session.config, policy.workers)
        with timer.stage("requant"):
            _add_objectives(block.objectives, requant_layer(
                block.layer, block.linears, block.groups, block.index,
                session.quantizers, fp_weights_stale,
                session.inps, None, None, None, rq_args, block.dev,
                forward_batch=lambda indices: _forward_bank_batch(
                    block.layer, session.inps, indices, session.ctx, block.index, block.dev
                ),
                input_indices=session.local_rows,
                group=session.dpc.group,
                fp_inputs_cache=fp_cache_for_p2,
                expert_parallel_solve=session.ep_solve,
                forward_batch_size=session.ctx.batch_size,
                context_batch_size=session.ctx.batch_size,
                require_paired=True,
                residual=residual,
            ))
    else:
        ordered = _writers_last(block.groups, residual.sites if residual is not None else {})
        for kind, groups in _partition_sequential_groups(ordered):
            for part in [groups] if kind == "serial" else _split_expert_stage(session, block, groups):
                if kind == "serial":
                    _solve_serial_group(session, policy, block, part[0])
                else:
                    _solve_expert_stage(session, policy, block, part)
                block.finalized.update(name for names in part for name in names)
        block.mlp_replay = None


def _in_reference_scope(run):
    """Entry-point decorator: ``requant.reference_scope`` holds for the whole calibration (whose host memory goes back after it)."""

    @functools.wraps(run)
    def wrapper(model, config, *args, **kwargs):
        try:
            with reference_scope_arm(resolve_requant_policy(config).reference_scope):
                return run(model, config, *args, **kwargs)
        finally:
            _BANK_READER.close()
            release_unused()

    return wrapper


@torch.no_grad()
@_in_reference_scope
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

    The paired-input statistic ``dXXT`` is collected when either stage needs
    it: GPTAQ's Phase-1 (strength ``alpha``) or ReQuant's Phase-2 with
    ``requant.mismatch=paired`` (independent of
    ``alpha``). Both initialisers get the same Phase-2 objective; routed
    experts are H-only in both phases.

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
    check_quant_config_supported(config)
    joint_qk = joint_qk_settings(config, driver="gptq_family")
    if bool(getattr(config, "use_requant", False)):
        _check_act_quant(config)
    rq_policy = resolve_requant_policy(config)
    policy = _gptq_policy(config, solve_intra_parallel, joint_qk)
    use_requant = policy.use_requant
    if policy.reader_weight != "none" and joint_qk is not None:
        raise AutoQuantConfigurationError(
            "requant.reader_weight is not implemented together with joint Q/K refinement "
            "(the joint solver collects its own, unweighted statistics)."
        )
    if rq_policy.enabled and rq_policy.precision != "default":
        raise AutoQuantConfigurationError(
            f"requant.precision={rq_policy.precision} is implemented for RTN + ReQuant only (the GPTQ "
            "family shares its Phase-1 statistics with Phase-2)."
        )
    if (
        policy.token_weight != "none"
        and policy.arm not in ("UR", "R", "W", "RP")
        and not _weighted_paired_sites(policy, policy.arm)
    ):
        raise AutoQuantConfigurationError(
            "requant.token_weight with GPTQ / GPTAQ is implemented for the residual-target "
            "solves and, with the symmetric or mismatch weights, for the residual "
            "writers of the paired-only arm: the paired-output statistics of the other linears "
            "are shared with Phase-1 and stay unweighted."
        )
    if policy.use_phase2_dxxt and policy.reader_weight != "none" and _ablation_arm() in ("S-U", "S-UR"):
        raise AutoQuantConfigurationError(
            "requant.reader_weight is not implemented for the stale-statistics research arms (S-U, S-UR)."
        )
    session = _open_session(
        model,
        config,
        batches,
        seqlen,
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
    if session.dpc.is_main:
        logger.info(
            "GPTQ calibration: share_plain_hessian=%s stats_early_stop=%s",
            policy.share_plain_hessian,
            policy.early_stop,
        )
        logger.info(
            "Phase-2 objective: %s. Paired statistic dXXT=(X - U)U^T: phase1=%s phase2=%s "
            "(X: full-precision stream, U: quantized stream%s).",
            rq_policy.describe(),
            "alpha=%g" % rq_policy.alpha if policy.use_phase1_dxxt else "unused",
            "used" if policy.use_phase2_dxxt else "unused",
            " after activation fake-quant" if policy.calib_act_quant else "",
        )
        if policy.collect_dxxt:
            logger.info(
                "Routed MoE experts (if any) are H-only in both phases: the two streams "
                "route different token subsets to an expert, so its inputs are not paired."
            )
        rq = getattr(config, "requant", None)
        if use_requant and rq is not None:
            logger.info(
                "ReQuant Phase-2: q_proj/k_proj -> %s; other linears -> ordinary ReQuant "
                "(strategy=%s sweeps=%s candidates=%s min_gain_eps=%s)",
                "joint alternating Q/K (objective=%s acceptance=%s topk=%s proj_weight=%g guard=%s rounds=%d "
                "radius=%d block=%d, strict decrease)"
                % (joint_qk.objective, joint_qk.acceptance, joint_qk.topk, joint_qk.proj_weight, joint_qk.guard,
                   joint_qk.rounds, joint_qk.radius, joint_qk.block)
                if joint_qk is not None else "ordinary ReQuant",
                getattr(rq, "strategy", "cyclic"), getattr(rq, "num_sweeps", None),
                getattr(rq, "num_candidates", None), getattr(rq, "min_gain_eps", None),
            )
    _capture_calibration(session, batches, seqlen, keep_fp=policy.needs_fp)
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
    objectives = dict.fromkeys(_OBJECTIVES, 0)
    for i in range(session.start_layer, n_layers):
        started = time.perf_counter()
        block = _open_block(
            session, i, actquant=use_requant, calib_act_quant=policy.calib_act_quant
        )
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
        _add_objectives(objectives, block.objectives)
        if session.dpc.is_main:
            logger.info(
                "%s%s: layer %d/%d done on %s (%d groups) in %.1fs (%s)%s",
                config.algorithm, "+requant" if use_requant else "",
                i + 1, n_layers, block.dev, len(block.sequential),
                time.perf_counter() - started, block.timer.summary(),
                "; " + _describe_objectives(block.objectives) if rq_policy.enabled else "",
            )
        del block
    if session.dpc.is_main and n_layers > session.start_layer:
        logger.info(
            "%s%s: stage totals over %d layers (s): %s",
            config.algorithm, "+requant" if use_requant else "",
            n_layers - session.start_layer, totals.summary(),
        )
        if rq_policy.enabled:
            logger.info(
                "%s+requant: %s on this rank (%s)",
                config.algorithm, _describe_objectives(objectives), rq_policy.describe(),
            )
    return session.quantizers.result()


# -- RTN ---------------------------------------------------------------------


@torch.no_grad()
@_in_reference_scope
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
    cross_layer_val_batches=None,
):
    """RTN / RTN+ReQuant block-wise driver.

    RTN fixes every linear's grid and starting codes for the whole block.
    ReQuant then refines the block one dependency stage at a time: collect
    the statistics of the stage on the block as refined so far, solve,
    write back, synchronize, and only then collect the next stage
    (:func:`_refine_rtn_block_by_stage`). No projection is refined on inputs
    its predecessors no longer produce.

    With ``requant.mismatch=paired`` (default) two streams are propagated
    block by block: the reference stream through the original weights without
    activation quant, and the quantized stream through the refined block.
    A projection inside a branch is refined against its paired reference
    output ``W X``, a projection that writes the residual stream against the
    reference residual sum minus what the quantized stream already carries
    (:mod:`auto_quant.calibration.residual_targets`); routed experts stay
    H-only. That costs reference forwards and a second activation bank.
    ``requant.mismatch=none`` runs no reference forward and keeps no
    reference bank. Below 16 activation
    bits the quantized stream is activation-quantized during calibration
    unless ``requant.calib_act_quant`` is false; the wrappers are removed
    again, also when the run fails.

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
            cross_layer_val_batches=cross_layer_val_batches,
        )


def _requant_args(config, solve_intra_parallel) -> SimpleNamespace:
    rq, policy = config.requant, resolve_requant_policy(config)
    wide = policy.precision in ("high", "mixed")
    return SimpleNamespace(
        requant_sweeps=rq.num_sweeps,
        requant_candidates=rq.num_candidates,
        requant_min_gain_eps=rq.min_gain_eps,
        requant_early_stop_consecutive_cols=getattr(rq, "early_stop_consecutive_cols", 0),
        requant_strategy=str(getattr(rq, "strategy", "cyclic")),
        requant_threshold=policy.threshold,
        requant_compensation=policy.compensation,
        requant_residual_compensation=policy.residual_compensation,
        requant_compensation_bound=policy.compensation_bound,
        requant_token_weight=policy.token_weight,
        requant_reader_weight=policy.reader_weight,
        requant_solve_dtype="float64" if wide else "float32",
        requant_stats_dtype="float64" if wide else "float32",
        requant_stats_product_dtype="float32" if policy.precision == "mixed" else None,
        requant_arithmetic=policy.effective_arithmetic,
        solve_intra_parallel=solve_intra_parallel,
        percdamp=getattr(config, "damp_percent", 0.01),
    )


def _reference_dtype(rq_args) -> torch.dtype:
    """Dtype residual targets, token energies and token weights are formed in.

    float64 where the statistics' products are (``precision=high``): summing
    float64 products of float32 differences would not make them float64
    statistics. float32 otherwise, and in the historical control.
    """
    double = (
        getattr(rq_args, "requant_arithmetic", "corrected") == "corrected"
        and getattr(rq_args, "requant_stats_dtype", "float32") == "float64"
        and getattr(rq_args, "requant_stats_product_dtype", None) is None
    )
    return torch.float64 if double else torch.float32


@dataclasses.dataclass(frozen=True)
class _RTNPolicy:
    """Switches of one RTN(+ReQuant) run (from :func:`resolve_requant_policy`)."""

    use_requant: bool
    #: Eligible linears are scored against the reference stream (paired
    #: output inside a branch, residual sum for a residual-stream writer).
    paired: bool
    #: The quantized calibration stream is activation fake-quantized.
    calib_act_quant: bool
    #: How the reference inputs ``X`` reach the statistics: ``"stream"``
    #: (one batch alive), ``"cache"`` (whole block, captured before RTN) or
    #: ``"none"`` (H-only: no reference work at all).
    reference: str
    group_size: int
    rq_args: SimpleNamespace | None
    #: Experimental token weights of the residual-stream writers (``none``: off).
    token_weight: str = "none"
    #: Experimental token weights of the paired input-side statistics (``none``: off).
    reader_weight: str = "none"
    #: ``requant.token_mask``: a residual writer reads its reference inputs as well.
    masks_tokens: bool = False
    #: Experimental controls (all ``none`` by default).
    dir_comp: str = "none"
    dir_comp_robust: str = "none"
    dir_comp_top_features: int = 32
    dir_comp_chunk_features: int = 8
    dir_comp_rounds: int = 1
    dir_comp_refresh: bool = True
    cross_layer_val: str = "none"
    cross_layer_val_tokens: str = ""
    cross_layer_val_samples: int = 64


def _rtn_reference_mode(expert_parallel: bool) -> str:
    """``stream`` unless expert-parallel solve (or ``AUTOQUANT_RTN_REFERENCE=cache``).

    Streaming restores the block's full-precision weights for each reference
    forward, so the rank must hold all of them. Under expert-parallel solve a
    rank clones only the linears it owns; the reference inputs are then
    captured once, before RTN overwrites the weights, and cached. Both give
    the same statistics bit for bit.
    """
    pref = os.environ.get("AUTOQUANT_RTN_REFERENCE", "auto").strip().lower()
    if pref not in ("auto", "stream", "cache"):
        raise ValueError(f"AUTOQUANT_RTN_REFERENCE must be auto|stream|cache, got {pref!r}")
    if expert_parallel or pref == "cache":
        return "cache"
    return "stream"


def _reference_groups(block: _Block, config) -> list:
    """Sequential groups whose reference inputs the paired statistic needs.

    As ``requant_layer`` sees them (keyed by the group's first linear): not
    routed experts, and only groups with a linear that is quantized.
    """
    return [
        names
        for names in block.sequential
        if names
        and not _is_routed_expert_group(names)
        and any(not _skip(n, config) and block.linears.get(n) is not None for n in names)
    ]


def _reads_reference_inputs(names, residual: ResidualTargets | None, masks_tokens: bool = False) -> bool:
    """The statistics of the paired group ``names`` read its reference inputs.

    A verified residual writer is scored against the reference sum it writes
    into instead, except that ``requant.token_mask`` ranks its tokens by them. The stream-only arms once took its paired term from its inputs.
    The arms ``R`` and ``W`` solve everything but the writers on shared inputs.
    """
    arm = _ablation_arm()
    if residual is None or residual.site_for(names) is None:
        return arm not in ("R", "W")
    return masks_tokens or (arm in ("R", "RP") and not residual.stream_only)


def _probe_sites(session: _Session, block: _Block, residual: ResidualTargets | None) -> None:
    """Verify the residual writers of ``residual`` on the block's first batch, once per block.

    Every rank checks its own first batch, and a writer that fails on one is dropped on all: its statistics are
    merged across ranks, and a rank without windows has nothing to check it with.
    """
    if residual is None or residual.probed or not residual.sites:
        return
    first = next(iter(_iter_index_batches(session.local_rows, session.ctx.batch_size)), None)
    if first is not None:
        residual.probe(
            lambda: _forward_bank_batch(block.layer, session.inps, first, session.ctx, block.index, block.dev),
            label=f"layer {block.index}: ",
        )
    residual.probed = True
    for failed in dp.all_gather_objects(dict(residual.dropped)):
        for name, error in failed.items():
            if residual.sites.pop(name, None) is not None:
                residual.dropped[name] = error


class _StreamedReference:
    """Reference stream of one RTN block, advanced one batch at a time.

    Called by ``requant_layer`` right before each statistics forward with that
    forward's bank rows. It runs the same rows of the full-precision bank
    through the block with the original weights and activation fake-quant
    off, records the inputs of every paired group (consumed and released by
    the statistics forward that follows) and writes the outputs back to the
    full-precision bank. Then the quantized weights and activation
    quantizers are put back.

    Nothing is copied: the original weights are the clones ReQuant keeps
    anyway, swapped in and out by reference. At most one batch of reference
    inputs is alive, instead of the whole calibration set.

    ``advance=False`` leaves the full-precision bank untouched: the forward
    only records. The reference is replayed once per stage that needs it,
    always from the block's incoming reference states, and exactly one of
    those replays writes the outputs back.

    ``residual`` additionally records the reference residual sums of each
    batch (the stage refines a projection that writes the residual stream),
    those named in ``states`` (``None``: all). A replay that only records ends
    behind the last input or state it is run for (:class:`StopAfterRecording`).
    """

    def __init__(
        self, session: _Session, block: _Block, fp_weights: dict, groups, *,
        advance: bool = True, residual: ResidualTargets | None = None, states=None,
    ):
        self.session, self.block = session, block
        self.advance = advance
        self.residual, self.states = residual, states
        self.cache = FPInputsCache(groups, device=block.dev, names=_fp_cache_names(groups))
        self.cache.recording = False
        self.cache.add_hook(block.linears)
        read = [] if residual is None else residual._kept_states() if states is None else states
        self.stop = StopAfterRecording()
        self.stop.expect([*self.cache.names, *read], eligible=not advance)
        self.cache.on_record = self.stop.seen
        if residual is not None:
            residual.on_state["teacher"] = self.stop.seen
        #: Whether something is read behind the routed experts: the block's output or what they add to it.
        #: Any other replay leaves them as they are (their originals may be on the host).
        self.runs_routed = advance or _behind_routed(read)
        if self.runs_routed:
            _move_routed_originals(fp_weights, block.dev)
        self.swaps = []
        for name, module in block.linears.items():
            if not self.runs_routed and ".experts." in name:
                continue
            key = _quantizer_key(block.index, name)
            weight = fp_weights.get(key)
            if weight is not None:
                self.swaps.append((unwrap_weight_module(module), weight))
            elif key in session.quantizers:
                raise RuntimeError(
                    f"{key}: a streamed reference forward needs its original weight, which this rank did not "
                    "keep. Run without expert_parallel_solve."
                )
        self.act_quantizers = [quantizer for quantizer in act_quantizers(block.layer).values() if quantizer.bits < 16]
        self.seconds = 0.0

    @property
    def inputs(self) -> dict:
        return self.cache.fp_cache

    def __call__(self, indices) -> None:
        started = time.time()
        session, block = self.session, self.block
        quantized = [module.weight.data for module, _ in self.swaps]
        bits = [quantizer.bits for quantizer in self.act_quantizers]
        try:
            for module, weight in self.swaps:
                module.weight.data = weight
            for quantizer in self.act_quantizers:
                quantizer.bits = 16
            self.cache.recording = True
            recording = self.residual.teacher(self.states) if self.residual is not None else nullcontext()
            with recording, self.stop.forward():
                _forward_bank_batch(
                    block.layer, session.fp_inps, indices, session.ctx, block.index, block.dev,
                    update=self.advance,
                )
        finally:
            self.cache.recording = False
            for (module, _), weight in zip(self.swaps, quantized):
                module.weight.data = weight
            for quantizer, value in zip(self.act_quantizers, bits):
                quantizer.bits = value
        self.seconds += time.time() - started

    def close(self) -> None:
        self.cache.clear_hook()
        self.cache.clear_cache()
        if self.residual is not None:
            self.residual.on_state["teacher"] = None


def _rtn_stages(block: _Block, config, last: Sequence[str] = ()) -> list:
    """Dependency stages of the groups RTN + ReQuant refines in ``block``.

    The groups as ``requant_layer`` sees them (``block.sequential``: a group's
    first linear carries the statistics hook), without those that hold no
    quantized linear: they are not refined, so nothing downstream waits for
    them. No group of a stage can feed another group of the same stage (see
    :func:`~auto_quant.modeling.dependency.dependency_stages`).

    ``last`` names single-linear groups that get a stage of their own behind
    all others: a residual writer whose target reads what its parallel
    branches add to the same sum (the shared expert's ``down_proj``: its
    target subtracts the routed sum the committed routed experts produce).
    Nothing in the block reads such a projection's output.
    """
    stages = dependency_stages(
        [
            list(names)
            for names in block.sequential
            if any(not _skip(n, config) and block.linears.get(n) is not None for n in names)
        ]
    )
    for name in last:
        for k, stage in enumerate(stages):
            group = next((names for names in stage if list(names) == [name]), None)
            if group is None:
                continue
            if len(stage) > 1 or k != len(stages) - 1:
                stage.remove(group)
                if not stage:
                    del stages[k]
                stages.append([group])
            break
    return stages


def _stage_reads(stage, policy: _RTNPolicy, paired: set, residual, weight_source) -> tuple:
    """What a stage's statistics read of the streamed reference.

    ``(anything at all, groups whose inputs are read, the ResidualTargets whose states are read)``.
    """
    groups = [names for names in stage if tuple(names) in paired and _reads_reference_inputs(names, residual, policy.masks_tokens)]
    sited = residual is not None and any(residual.site_for(names) is not None for names in stage)
    weighted = weight_source is not None and any(
        (policy.token_weight != "none" and weight_source.site_for(names) is not None)
        or (policy.reader_weight != "none" and weight_source.input_state(names) is not None)
        for names in stage
    )
    return bool(groups or sited or weighted), groups, residual if sited else weight_source if weighted else None


def _refine_rtn_block_by_stage(
    session: _Session, policy: _RTNPolicy, block: _Block, fp_weights: dict, times: dict,
    residual: ResidualTargets | None = None,
    weight_source: ResidualTargets | None = None,
    *,
    advance_fp: bool = True,
) -> dict:
    """ReQuant of an RTN block, one dependency stage at a time.

    The loop is the calibration loop of GPTAQ with RTN as the initialiser and
    ReQuant as the solver: for each stage, in forward dependency order,

    1. replay this rank's calibration shard through the block as refined so
       far, starting from the block's incoming quantized-stream states, and
       collect the statistics of the stage's groups only;
    2. merge them across ranks, refine every eligible linear once, write the
       result back and (expert-parallel solve) synchronize it.

    ``requant_layer`` does both for the groups it is given, so the next stage
    reads the inputs its finalized predecessors produce: ``q/k/v`` (or
    ``in_proj_*``) before the attention output projection, the committed
    attention sum before ``gate/up``, those before ``down_proj``.

    ``residual`` holds the projections that write the residual stream. They
    are verified on one forward of the RTN block first
    (:meth:`ResidualTargets.probe`); a verified one is refined against the
    reference residual sum, and one whose target reads the parallel branches
    of its sum (the shared expert) moves behind them into a last stage.

    Neither bank moves in between:

    * every replay starts from ``session.inps``, the block's incoming
      quantized-stream states; the caller advances that bank once, after the
      last stage;
    * the reference comes either from the pass captured before RTN
      (``reference="cache"``: one reference forward, which advanced the
      full-precision bank) or from one streamed reference replay per stage
      that needs it. Those replays use the original weights and the block's
      incoming reference states; only the last of them writes its outputs to
      the full-precision bank (a block without such a stage gets one plain
      reference forward instead).

    Returns the per-objective job counts of the block.
    """
    config, dpc = session.config, session.dpc
    i, layer, dev = block.index, block.layer, block.dev
    _probe_sites(session, block, residual)
    _probe_sites(session, block, weight_source)  # a weights-only source is another object
    arm = _ablation_arm()
    if weight_source is not None and not weight_source.sites:
        weight_source = None
    reader_weighted = policy.reader_weight != "none"
    if weight_source is not None and (
        reader_weighted
        or (policy.token_weight != "none" and weight_source.weight_base(policy.token_weight) is not None)
    ):
        # Calibration-wide median of every reference end state, before any
        # weighted statistic: one reference pass that only records (stream),
        # or the batches kept by the cached reference pass.
        if policy.reference == "stream":
            probe = _StreamedReference(session, block, fp_weights, [], advance=False, residual=weight_source)
            try:
                for indices in _iter_index_batches(session.local_rows, session.ctx.batch_size):
                    probe(indices)
                    weight_source.observe_end_energy()
            finally:
                probe.close()
                times["ref_fwd"] += probe.seconds
        else:
            weight_source.observe_kept_end_energy()
        medians = weight_source.finish_end_energy(gather=dp.all_gather_objects)
        if dpc.is_main:
            logger.info(
                "layer %d: token weights %s, calibration-wide median stream energy %s",
                i,
                policy.token_weight if not reader_weighted
                else f"{policy.token_weight} (readers: {policy.reader_weight})",
                {k: round(v, 6) for k, v in medians.items()},
            )
    sites = residual.sites if residual is not None else {}
    stages = _rtn_stages(block, config, last=[name for name, site in sites.items() if site.parallel])
    if arm in ("S-U", "S-UR"):
        stages = [[g for st in stages for g in st]]
    else:
        stages = [part for stage in stages for part in _split_expert_stage(session, block, stage)]
    cached = block.fp_cache.fp_cache if block.fp_cache is not None else None
    streamed = policy.reference == "stream"
    paired = {tuple(names) for names in _reference_groups(block, config)} if streamed else set()
    replays = [k for k, stage in enumerate(stages) if _stage_reads(stage, policy, paired, residual, weight_source)[0]]
    advance_at = replays[-1] if replays else None
    objectives = dict.fromkeys(_OBJECTIVES, 0)
    for k, stage in enumerate(stages):
        collected = [name for names in stage for name in names]
        witness = None if arm in ("S-U", "S-UR") else _order_witness(block, collected)
        probed = []
        routed = [_is_routed_expert_group(names) for names in stage]
        later = any(_is_routed_expert_group(names) for other in stages[k + 1 :] for names in other)
        replay = _expert_replay(session, block) if any(routed) and (all(routed) or later) else None

        def statistics_forward(
            indices, witness=witness, probed=probed, replay=replay, experts=_routed_experts(stage), later=later,
        ) -> None:
            if replay is not None and experts is not None and replay.ready:
                replay(indices, experts)
                return
            with replay.recording(indices) if replay is not None and later else nullcontext():
                if witness is None or probed:
                    _forward_bank_batch(layer, session.inps, indices, session.ctx, i, dev)
                    return
                # The stage's first forward is checked against the schedule: nothing
                # that is still to be refined may feed what this stage collects.
                probed.append(True)
                with witness:
                    _forward_bank_batch(layer, session.inps, indices, session.ctx, i, dev)
            witness.check(f"layer {i}: ")

        reference, fp_inputs = None, cached
        _move_routed_originals(fp_weights, "cpu")
        if streamed and k in replays:
            _, groups, recorded = _stage_reads(stage, policy, paired, residual, weight_source)
            reference = _StreamedReference(
                session, block, fp_weights, groups, advance=(advance_fp and k == advance_at),
                residual=recorded, states=None if recorded is None else recorded.states_read(stage),
            )
            fp_inputs = reference.inputs
        try:
            solved = requant_layer(
                layer, block.linears, stage, i, session.quantizers, fp_weights,
                session.inps, None, None, None, policy.rq_args, dev,
                forward_batch=statistics_forward,
                input_indices=session.local_rows,
                group=dpc.group,
                fp_inputs_cache=fp_inputs,
                expert_parallel_solve=session.ep_solve,
                forward_batch_size=session.ctx.batch_size,
                context_batch_size=session.ctx.batch_size,
                require_paired=policy.paired,
                before_batch=reference,
                residual=residual,
                token_weight_source=weight_source,
                early_stop=True,
                token_mask=session.token_mask,
                windows=[session.local_js[row] for row in session.local_rows],
            )
        finally:
            if reference is not None:
                reference.close()
                times["ref_fwd"] += reference.seconds
        _add_objectives(objectives, solved)
        block.finalized.update(collected)
    block.mlp_replay = None
    if streamed and advance_at is None and advance_fp:
        # No stage needed the reference: its stream still advances once.
        reference = _StreamedReference(session, block, fp_weights, [], advance=True)
        try:
            for indices in _iter_index_batches(session.local_rows, session.ctx.batch_size):
                reference(indices)
        finally:
            reference.close()
            times["ref_fwd"] += reference.seconds
    if weight_source is not None and weight_source.class_counts and dpc.is_main:
        logger.info(
            "layer %d: diagnostic AQ_EXP_READER_WEIGHT_CLASS: tokens dropped from the paired reader statistics "
            "(massive in one stream only) / tokens weighted: %s",
            i, {key: f"{dropped}/{seen}" for key, (dropped, seen) in sorted(weight_source.class_counts.items())},
        )
    times["stages"] = len(stages)
    times["sites"] = {name: site.target for name, site in sites.items()}
    return objectives


#: Experts whose weights hold at most this many elements together are rounded together.
_ROUND_TOGETHER = 1 << 22


def _round_to_grid(modules: list[nn.Module], quantizers: list[WeightQuantizer], dtype: torch.dtype) -> None:
    """Fit the grids of weights of one shape and write the rounded weights back.

    Rows share nothing, so stacked weights give the bits of separate ones in fewer kernel launches.

    Nothing here outlives the call: the original weight of a routed expert is a view of the tensor its whole layer
    was loaded as (``disk_layerwise``), and a single reference would keep all of that on the device.
    """
    together, first = len(modules) > 1, quantizers[0]
    weight = torch.cat([module.weight.data for module in modules]) if together else modules[0].weight.data
    first.find_params(weight)
    rounded = first.fake_quantize(weight)[0].to(dtype)
    if not together:
        replace_weight_(modules[0], rounded)
        return
    del weight
    parts = [tensor.chunk(len(modules)) for tensor in (rounded, first.scale, first.zero)]
    for module, quantizer, part, scale, zero in zip(modules, quantizers, *parts):
        replace_weight_(module, part.clone())
        quantizer.maxq, quantizer.scale, quantizer.zero, quantizer.g_idx = first.maxq, scale.clone(), zero.clone(), None


def _round_all_to_grid(linears: list[tuple[str, nn.Module, WeightQuantizer]], dtype: torch.dtype) -> None:
    """RTN on ``(name, module, quantizer)``: routed experts in stacks, every other linear alone."""
    stacks: dict[tuple, list] = {}
    for name, module, quantizer in linears:
        weight = module.weight
        key = (tuple(weight.shape), weight.dtype, weight.device) if ".experts." in name else (name,)
        stack = stacks.setdefault(key, [])
        stack.append((module, quantizer))
        if (len(stack) + 1) * weight.numel() > _ROUND_TOGETHER:
            _round_to_grid(*map(list, zip(*stacks.pop(key))), dtype)
    for stack in stacks.values():
        _round_to_grid(*map(list, zip(*stack)), dtype)


def _quantize_rtn_block(session: _Session, policy: _RTNPolicy, block: _Block) -> dict:
    """RTN one block, refine it with ReQuant and advance the quantized bank.

    RTN initialises the grid and the starting codes of every linear of the
    block. It supplies no activation snapshot: ReQuant then collects, solves
    and commits one dependency stage at a time
    (:func:`_refine_rtn_block_by_stage`), and the quantized bank advances
    exactly once, through the finished block.

    With ``policy.paired`` the reference (full-precision) stream is advanced
    through the original block as well, with activation fake-quant off (see
    :class:`_StreamedReference`; ``reference="cache"`` captures it before RTN
    instead). Without it no reference forward runs and no FP bank exists.
    Returns the stage timings.
    """
    requant_diag.set_layer(block.index)
    config, dpc, quantizers = session.config, session.dpc, session.quantizers
    i, layer, full, dev = block.index, block.layer, block.linears, block.dev
    times = dict.fromkeys(("fp", "rtn", "rtn_sync", "requant", "ref_fwd", "inps"), 0.0)
    times["stages"] = 0
    times["solver"] = SolverTally()

    fp_weights = None
    residual = None
    try:
        if policy.use_requant:
            _t = time.time()
            need_fp_weights = policy.paired or policy.dir_comp != "none" or policy.cross_layer_val != "none"
            # The candidates of cross_layer_val stream their reference and are compared with the
            # original block: there every rank needs all of its weights, routed experts included.
            fp_weights = _clone_requant_fp_weights(
                full, i, config, dpc, session.ep_solve and policy.cross_layer_val == "none",
                keep_paired=need_fp_weights,
            )
            arm = _ablation_arm()
            if policy.paired and (
                arm not in ("U", "S-U") or policy.token_weight != "none" or policy.reader_weight != "none"
            ):
                residual = ResidualTargets(
                    session.analyzer, layer, full, [name for name in full if not _skip(name, config)],
                    keep=policy.reference == "cache", store_device=session.plan.inps_device, compute_device=dev,
                    inputs=policy.reader_weight != "none",
                    stream_only=_stream_error_writers(policy.rq_args.requant_residual_compensation, policy.masks_tokens),
                    work_dtype=_reference_dtype(policy.rq_args), label=f"layer {i}: ",
                )
            if policy.reference == "cache":
                # Before RTN: the block still holds its original weights.
                bits_config = disable_act_quant(layer) if policy.calib_act_quant else None
                try:
                    # Verified first, so that only inputs some statistic reads are kept.
                    _probe_sites(session, block, residual)
                    targets = residual if arm not in ("U", "S-U") else None
                    block.fp_cache = _capture_fp_block_inputs(
                        layer,
                        full,
                        [
                            names for names in _reference_groups(block, config)
                            if _reads_reference_inputs(names, targets, policy.masks_tokens)
                        ],
                        session.fp_inps,
                        session.local_rows,
                        session.ctx,
                        i,
                        dev,
                        session.plan.inps_device,
                        residual=residual,
                    )
                finally:
                    if bits_config is not None:
                        enable_act_quant(layer, bits_config)
            times["fp"] = time.time() - _t

        # Phase-1 RTN: fit scale/zero (optional clip_scale_search grid), then
        # overwrite weights with fake-quant. Phase-2 ReQuant (below) only moves
        # integer codes and keeps these scales fixed.
        layer_dtype = next(iter(layer.parameters())).dtype
        sync_names: list[str] = []
        qkeys_by_name: dict[str, str] = {}
        name_to_owner: dict[str, int] = {}
        _t = time.time()
        own = []
        for name, mod in full.items():
            if _skip(name, config):
                continue
            q_key = _quantizer_key(i, name)
            owner = dpc.owner_for_linear(name) if session.ep_solve else dpc.rank
            sync_names.append(name)
            qkeys_by_name[name] = q_key
            name_to_owner[name] = owner
            quantizer = _make_quantizer(config, weight_groupsize=policy.group_size)
            if (not session.ep_solve) or owner == dpc.rank:
                own.append((name, mod, quantizer))
            quantizers[q_key] = quantizer
        _round_all_to_grid(own, layer_dtype)
        del own
        block.qkeys.extend(qkeys_by_name.values())
        times["rtn"] = time.time() - _t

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
            times["rtn_sync"] = time.time() - _t

        if policy.use_requant:
            _t = time.time()
            with solver_tally() as tally:
                if policy.dir_comp == "none" and policy.cross_layer_val == "none":
                    # Every run without dir_comp and cross_layer_val.
                    targets = residual if arm not in ("U", "S-U") else None
                    block.objectives.update(
                        _refine_rtn_block_by_stage(
                            session, policy, block, fp_weights, times, targets,
                            weight_source=(
                                residual if policy.token_weight != "none" or policy.reader_weight != "none" else None
                            ),
                        )
                    )
                elif policy.dir_comp != "none":
                    from auto_quant.kernels.cross_layer_val import snapshot_block_weights
                    from auto_quant.kernels.dir_comp import refine_block_direction_aware

                    # 1. Matched H-only solution Q0 for every linear of this block.
                    h_rq_args = SimpleNamespace(**vars(policy.rq_args))
                    h_rq_args.requant_token_weight = "none"
                    h_rq_args.requant_reader_weight = "none"
                    h_policy = dataclasses.replace(
                        policy, paired=False, reference="none", rq_args=h_rq_args,
                        token_weight="none", reader_weight="none",
                    )
                    block.objectives.update(
                        _refine_rtn_block_by_stage(session, h_policy, block, fp_weights, times, None, None)
                    )
                    cands = {}
                    if policy.cross_layer_val == "dir_comp":
                        cands["h_only"] = snapshot_block_weights(full)

                    def _snap_after_gate():
                        if policy.cross_layer_val == "dir_comp" and policy.dir_comp == "gate_up":
                            cands["dir_comp_gate"] = snapshot_block_weights(full)

                    def _fwd_batch(lay, bank, idxs, *, update=False):
                        _forward_bank_batch(lay, bank, idxs, session.ctx, i, dev, update=update)

                    dc_summary = refine_block_direction_aware(
                        layer, session.analyzer, full, session.quantizers, fp_weights,
                        i, session.inps, session.fp_inps, session.local_rows, _fwd_batch,
                        batch_size=session.ctx.batch_size, dev=dev,
                        mode=policy.dir_comp, robust=policy.dir_comp_robust,
                        top_features=policy.dir_comp_top_features,
                        chunk_features=policy.dir_comp_chunk_features,
                        rounds=policy.dir_comp_rounds, refresh=policy.dir_comp_refresh,
                        num_sweeps=policy.rq_args.requant_sweeps,
                        num_candidates=policy.rq_args.requant_candidates,
                        min_gain_eps=policy.rq_args.requant_min_gain_eps,
                        gamma=policy.rq_args.requant_compensation,
                        product_dtype=_reference_dtype(policy.rq_args),
                        on_after_gate=_snap_after_gate,
                    )
                    if dc_summary.get("skipped"):
                        # Keep fp_inps synchronized on blocks without standard SwiGLU MLP.
                        ref_adv = _StreamedReference(session, block, fp_weights, [], advance=True)
                        try:
                            for idxs in _iter_index_batches(session.local_rows, session.ctx.batch_size):
                                ref_adv(idxs)
                        finally:
                            ref_adv.close()
                    getattr(session, "dir_comp_logs", []).append(dc_summary)
                    if policy.cross_layer_val == "dir_comp":
                        cands[f"dir_comp_{policy.dir_comp}"] = snapshot_block_weights(full)
                        validator = session.cross_layer_validator
                        next_layer = session.layers[i + 1] if (i + 1) < session.n_layers else None
                        _move_routed_originals(fp_weights, dev)
                        validator.select_candidate(
                            layer_idx=i, layer=layer, next_layer=next_layer,
                            analyzer=session.analyzer, linears=full, fp_weights=fp_weights,
                            candidates=cands, dev=dev, fallback_name="h_only",
                        )
                elif policy.cross_layer_val == "existing":
                    from auto_quant.kernels.cross_layer_val import restore_block_weights, snapshot_block_weights

                    rtn_snap = snapshot_block_weights(full)
                    cands = {}
                    solved = {}  # candidate -> its Phase-2 jobs by objective
                    # Candidate 0: matched H-only fallback
                    h_rq_args = SimpleNamespace(**vars(policy.rq_args))
                    h_rq_args.requant_token_weight = "none"
                    h_rq_args.requant_reader_weight = "none"
                    h_policy = dataclasses.replace(
                        policy, paired=False, reference="none", rq_args=h_rq_args,
                        token_weight="none", reader_weight="none",
                    )
                    solved["h_only"] = _refine_rtn_block_by_stage(
                        session, h_policy, block, fp_weights, times, None, None
                    )
                    cands["h_only"] = snapshot_block_weights(full)
                    # Candidate 1: Original ReQuant (paired, unweighted; do NOT advance fp_inps yet)
                    restore_block_weights(full, rtn_snap)
                    orig_rq_args = SimpleNamespace(**vars(policy.rq_args))
                    orig_rq_args.requant_token_weight = "none"
                    orig_rq_args.requant_reader_weight = "none"
                    orig_policy = dataclasses.replace(
                        policy, paired=True, reference="stream", rq_args=orig_rq_args,
                        token_weight="none", reader_weight="none",
                    )
                    res_orig = ResidualTargets(
                        session.analyzer, layer, full, [n for n in full if not _skip(n, config)],
                        keep=False, store_device=session.plan.inps_device, inputs=False,
                        stream_only=_stream_error_writers(),
                        work_dtype=_reference_dtype(policy.rq_args), label=f"layer {i}: ",
                    )
                    try:
                        solved["orig_requant"] = _refine_rtn_block_by_stage(
                            session, orig_policy, block, fp_weights, times, res_orig, None, advance_fp=False,
                        )
                    finally:
                        res_orig.close()
                    cands["orig_requant"] = snapshot_block_weights(full)
                    # Candidate 2: Existing mismatch weighting (advances fp_inps once!)
                    restore_block_weights(full, rtn_snap)
                    mm_rq_args = SimpleNamespace(**vars(policy.rq_args))
                    mm_rq_args.requant_token_weight = "mismatch"
                    mm_rq_args.requant_reader_weight = "none"
                    mm_policy = dataclasses.replace(
                        policy, paired=True, reference="stream", rq_args=mm_rq_args,
                        token_weight="mismatch", reader_weight="none",
                    )
                    res_mm = ResidualTargets(
                        session.analyzer, layer, full, [n for n in full if not _skip(n, config)],
                        keep=False, store_device=session.plan.inps_device, inputs=False,
                        stream_only=_stream_error_writers(),
                        work_dtype=_reference_dtype(policy.rq_args), label=f"layer {i}: ",
                    )
                    try:
                        solved["mismatch"] = _refine_rtn_block_by_stage(
                            session, mm_policy, block, fp_weights, times, res_mm, res_mm, advance_fp=True,
                        )
                    finally:
                        res_mm.close()
                    cands["mismatch"] = snapshot_block_weights(full)
                    validator = session.cross_layer_validator
                    next_layer = session.layers[i + 1] if (i + 1) < session.n_layers else None
                    _move_routed_originals(fp_weights, dev)
                    winner, _ = validator.select_candidate(
                        layer_idx=i, layer=layer, next_layer=next_layer,
                        analyzer=session.analyzer, linears=full, fp_weights=fp_weights,
                        candidates=cands, dev=dev, fallback_name="h_only",
                    )
                    block.objectives.update(solved[winner])
            times["requant"] = time.time() - _t
            times["solver"] = tally
    finally:
        if residual is not None:
            residual.close()
        del fp_weights
        if block.fp_cache is not None:
            block.fp_cache.clear_cache()
            block.fp_cache = None
    if policy.use_requant:
        _t = time.time()
        _forward_calibration_batches(
            layer, session.inps, session.local_rows, session.ctx, i, dev, update=True
        )
        times["inps"] = time.time() - _t
    for name in sync_names:
        q_key = qkeys_by_name[name]
        quantizers[q_key] = quantizers[q_key].cpu()
    return times


def _load_validation_tokens(policy) -> torch.Tensor:
    """``[windows, tokens]`` of ``requant.cross_layer_val_tokens``."""
    if not policy.cross_layer_val_tokens:
        raise AutoQuantConfigurationError(
            "requant.cross_layer_val requires --requant-cross-layer-val-tokens pointing "
            "to an independent validation token cache (never the final test set)."
        )
    tokens = torch.load(policy.cross_layer_val_tokens, map_location="cpu", weights_only=True)
    if torch.is_tensor(tokens):
        return tokens[: policy.cross_layer_val_samples]
    return torch.stack([window.reshape(-1) for window in list(tokens)[: policy.cross_layer_val_samples]])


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
    cross_layer_val_batches=None,
):
    if joint_qk_requested(config):
        # Raises: joint Q/K refinement is a GPTQ-family Phase-2 solver.
        joint_qk_settings(config, driver="rtn")
    # Before any rotation / capture work.
    check_quant_config_supported(config)
    rq_policy = resolve_requant_policy(config)
    rq_policy.check_supported(config)
    if rq_policy.calib_act_quant:
        _check_act_quant(config)
    if rq_policy.direction_aware and dp.get_world_size() > 1:
        raise AutoQuantConfigurationError(
            "requant.dir_comp runs in one process: its statistics are not merged across ranks, so every rank "
            "would solve on its own share of the calibration windows and keep other weights."
        )
    if rq_policy.enabled and rq_policy.cross_layer_val != "none" and disk_ctx is not None:
        raise AutoQuantConfigurationError(
            "requant.cross_layer_val scores the candidates of a block through the block behind it, which a "
            "disk-layerwise run has not loaded. Run it without --disk-layerwise."
        )
    if rq_policy.paired and ResidualTargets.is_norm_residual(rq_policy.token_weight) and _ablation_arm() in ("U", "S-U"):
        raise AutoQuantConfigurationError(
            f"requant.token_weight={rq_policy.token_weight} changes the residual-sum target of the writers, which "
            f"the paired-only research arm AQ_ABLATION_ARM={_ablation_arm()} does not solve."
        )
    if rq_policy.masks_tokens and _ablation_arm():
        raise AutoQuantConfigurationError(
            f"requant.token_mask is not implemented for the research arm AQ_ABLATION_ARM={_ablation_arm()}."
        )
    validation_tokens = None
    if rq_policy.enabled and rq_policy.cross_layer_val != "none" and cross_layer_val_batches is None:
        validation_tokens = _load_validation_tokens(rq_policy)
    session = _open_session(
        model,
        config,
        batches,
        seqlen,
        device=device,
        device_map=device_map,
        disk_ctx=disk_ctx,
        acts_device=acts_device,
        hessian_device=hessian_device,
        expert_parallel_solve=expert_parallel_solve,
        solve_intra_parallel=solve_intra_parallel,
    )
    dpc = session.dpc
    use_requant = rq_policy.enabled
    # dir_comp and cross_layer_val run the reference forwards of their solves
    # themselves and advance its bank once. A pass that captures the reference
    # up front would advance it a second time, and hand its inputs to the
    # H-only solve they start from.
    own_reference = rq_policy.direction_aware or rq_policy.cross_layer_val != "none"
    policy = _RTNPolicy(
        use_requant=use_requant,
        paired=rq_policy.paired,
        calib_act_quant=rq_policy.calib_act_quant,
        reference=(
            "none" if not rq_policy.paired else "stream" if own_reference else _rtn_reference_mode(session.ep_solve)
        ),
        group_size=_group_size(config),
        rq_args=_requant_args(config, solve_intra_parallel) if use_requant else None,
        token_weight=rq_policy.effective_token_weight,
        reader_weight=rq_policy.effective_reader_weight,
        masks_tokens=rq_policy.masks_tokens,
        dir_comp=rq_policy.dir_comp if use_requant else "none",
        dir_comp_robust=rq_policy.dir_comp_robust if use_requant else "none",
        dir_comp_top_features=rq_policy.dir_comp_top_features,
        dir_comp_chunk_features=rq_policy.dir_comp_chunk_features,
        dir_comp_rounds=rq_policy.dir_comp_rounds,
        dir_comp_refresh=rq_policy.dir_comp_refresh,
        cross_layer_val=rq_policy.cross_layer_val if use_requant else "none",
        cross_layer_val_tokens=rq_policy.cross_layer_val_tokens,
        cross_layer_val_samples=rq_policy.cross_layer_val_samples,
    )
    if use_requant:
        # RTN itself needs no calibration, but ReQuant runs block forwards;
        # ``requant_layer`` merges the per-rank Hessians so every rank applies
        # the same update and keeps its own bank shard in sync.
        if batches is None:
            raise ValueError("RTN+ReQuant requires calibration batches.")
        if dpc.is_main:
            logger.info(
                "Phase-2 objective: %s. Reference inputs: %s.",
                rq_policy.describe(),
                {
                    "stream": "streamed (one batch alive, original weights swapped in per batch)",
                    "cache": "cached per block (reference forward before RTN)",
                    "none": "not needed (no reference forward, no FP bank)",
                }[policy.reference],
            )
            if policy.paired:
                logger.info(
                    "Routed MoE experts (if any) are H-only: the two streams route different "
                    "token subsets to an expert, so its inputs are not paired."
                )
            logger.info(
                "RTN + ReQuant collects per dependency stage: each stage's statistics after "
                "the stages that feed it were refined and written back."
            )
        # The FP bank exists when paired stats, direction-aware comp, or cross-layer val is active.
        _need_fp_bank = policy.paired or policy.dir_comp != "none" or policy.cross_layer_val != "none"
        _capture_calibration(session, batches, seqlen, keep_fp=_need_fp_bank)
        if policy.masks_tokens:
            windows = sum(batch.shape[0] for batch in batches)
            session.token_mask = CumulativeTokenMask(windows, session.inps.shape[1], rq_policy.token_mask_ratio)
        if policy.cross_layer_val != "none":
            from auto_quant.kernels.cross_layer_val import CrossLayerValidator
            val_b = cross_layer_val_batches
            if val_b is None:
                bs_v = max(1, min(session.ctx.batch_size, validation_tokens.shape[0]))
                val_b = list(validation_tokens.split(bs_v))
            val_seqlen = int(val_b[0].shape[1])
            val_inps, val_args, val_kwargs = _capture_block_inputs(
                session.model, session.analyzer, val_b, val_seqlen, session.plan.primary,
                inps_device=torch.device("cpu"),
            )
            val_ctx = _build_block_context(
                session.model, session.analyzer, val_b, session.plan.primary, val_args, val_kwargs
            )
            session.cross_layer_validator = CrossLayerValidator(
                val_inps, val_ctx, batch_size=val_b[0].shape[0], device=session.plan.primary,
            )
            if dpc.is_main:
                logger.info(
                    "Cross-layer validation enabled (%s): %d independent validation windows of length %d.",
                    policy.cross_layer_val, val_inps.shape[0], val_seqlen,
                )
    _resume_session(session, batches, seqlen, needs_activations=use_requant)

    n_layers = session.n_layers
    progress.start()
    task = progress.add_task(
        "Quantizing · RTN%s" % ("+ReQuant" if use_requant else ""), total=n_layers - session.start_layer
    )
    objectives = dict.fromkeys(_OBJECTIVES, 0)
    solver = SolverTally()
    for i in range(session.start_layer, n_layers):
        _t0 = time.time()
        block = _open_block(session, i, actquant=policy.calib_act_quant)
        dev, n_groups = block.dev, len(block.sequential)
        try:
            times = _quantize_rtn_block(session, policy, block)
        finally:
            if policy.calib_act_quant:
                unwrap_block_actquant(block.layer)
        _t = time.time()
        _persist_block(session, block)
        times["save"] = time.time() - _t
        cleanup_memory(collect=False, empty_cache=True)
        progress.advance(task)
        _add_objectives(objectives, block.objectives)
        if use_requant:
            solver.add(times["solver"])
        if dpc.is_main:
            logger.info(
                "RTN%s layer %d/%d done on %s (%d groups) in %.1fs "
                "(fp=%.1f rtn=%.1f rtn_sync=%.1f requant=%.1f inps=%.1f save=%.1f)%s",
                "+requant" if use_requant else "", i + 1, n_layers, dev,
                n_groups, time.time() - _t0,
                times["fp"], times["rtn"], times["rtn_sync"], times["requant"],
                times["inps"], times["save"],
                "; reference forwards %.1fs (within requant); %s%s"
                % (
                    times["ref_fwd"], _describe_objectives(block.objectives),
                    "; %d dependency stages%s%s" % (
                        times["stages"],
                        "; residual targets: " + ", ".join(
                            f"{name} -> {target}" for name, target in times["sites"].items()
                        ) if times.get("sites") else "",
                        "; " + times["solver"].summary() if times["solver"].solves else "",
                    ),
                )
                if use_requant else "",
            )
        del block
    if dpc.is_main and use_requant and n_layers > session.start_layer:
        logger.info(
            "RTN+requant: %s on this rank (%s)", _describe_objectives(objectives), rq_policy.describe()
        )
        if solver.solves:
            logger.info("RTN+requant solver totals (this rank): %s", solver.summary())
        diag_out = os.environ.get("AUTOQUANT_DIAG_OUT_DIR", "").strip()
        if diag_out:
            os.makedirs(diag_out, exist_ok=True)
            dc_logs = session.dir_comp_logs
            if dc_logs:
                with open(os.path.join(diag_out, "dir_comp_diag.json"), "w", encoding="utf-8") as _fh:
                    json.dump(dc_logs, _fh, indent=2)
            clv = session.cross_layer_validator
            if clv is not None and clv.history:
                with open(os.path.join(diag_out, "cross_layer_val.json"), "w", encoding="utf-8") as _fh:
                    json.dump(clv.history, _fh, indent=2)
    return session.quantizers.result()
