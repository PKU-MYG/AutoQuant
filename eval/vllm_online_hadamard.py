"""QuaRot's online Hadamard transforms inside vLLM, for the vLLM accuracy backend.

A checkpoint rotated with QuaRot (the default) stores every MLP down projection
with a Hadamard matrix folded into its input side (``rotation.online_compensation``) and
every attention output projection with one across the heads
(``rotation.cross_head_hadamard``). The eval loader
(:func:`eval.model_loader.load_eval_model`) therefore wraps each of these linears in
``OnlineHadamardLinear``, which transforms the activation ``z`` that enters it: the model
computes ``W' (H z)`` with the stored ``W' = Q(W H^T)``. vLLM loads only the stored
weights; on its own it would compute ``W' z``, another function. The vLLM backend
therefore applies the same transforms inside the engine:

* :func:`online_transform` is the loader's own function (``transform_rows`` of
  ``auto_quant/algorithms/transforms/rotation/hadamard.py``): the same file is
  executed, so normalization, orientation (``x -> H x`` with the non-symmetric factor
  of widths such as 12288 = 12 x 1024), float32 arithmetic and the cast back to
  the activation dtype are those of the HF evaluation by construction. The file is
  loaded on its own, because the vLLM workers run in an environment that need not
  import the ``auto_quant`` package.
* :func:`plan_online_hadamard` resolves what to transform with the loader's own code:
  it builds the checkpoint's model on the meta device, restores the wrappers with
  :func:`eval.model_loader._restore_rotation_wrappers` and reads back every wrapped
  linear and its transform (:class:`OnlineHadamardPlan`).
* :mod:`eval.vllm_online_hadamard_plugin` (imports vLLM) registers the vLLM
  quantization method :data:`METHOD_NAME`, the one ``config.json`` of such a checkpoint
  names. It keeps every weight dense and transforms the input of exactly the
  planned linears, once, inside the linear's own method: between SwiGLU and the down
  GEMM, and between the attention and the output GEMM, for prefill and decode tokens
  alike (each token is a row and is transformed on its own).
* Each worker checks that the engine's transformed layers are exactly the
  planned linears, each with the planned transform (:func:`check_coverage`), before the
  tasks start, and that every one of them transformed the same positive number of
  tokens during the tasks (:func:`check_runtime`). Either failure fails the accuracy
  phase, so a checkpoint is never scored without its transforms, or with them applied
  to something else.

Engine requirements (:func:`online_hadamard_refusals`): ``enforce_eager`` (no
torch.compile or CUDA graphs: the transforms and their counters run as written),
a tensor-parallel size of 1 (a row-parallel linear holds a slice of the
features on each rank, and the transform mixes all of them), replicas as
separate worker processes, and no other ``quantization`` / ``hf_overrides``
engine argument. Mixtures of experts are refused as well: vLLM computes the experts in
fused kernels that no input transform reaches. So are SpinQuant rotations, the rotations
of ``rotation.scheme: local`` and the quantization of activations and of the K cache
(:func:`eval.qa_vllm.check_vllm_qa_support`).

The weights stay dense fake-quant values: this is not packed low-bit
inference, and the report says so.

Standard library and torch only at import time; :func:`plan_online_hadamard`
imports transformers and ``auto_quant`` and runs in the eval process.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

#: vLLM quantization method registered by :mod:`eval.vllm_online_hadamard_plugin`: the one a checkpoint is marked with
#: (``ONLINE_HADAMARD_METHOD`` of :mod:`auto_quant.algorithms.transforms.rotation.record`).
METHOD_NAME = "auto_quant_online_hadamard"
#: ``hf_overrides`` key that replaces the mark in the checkpoint's ``config.json`` by the plan.
OVERRIDE_KEY = "quantization_config"
PLAN_SCHEMA = "autoquant-vllm-online-hadamard-v2"
#: Seconds without a transform call after which the engine writes its counters.
QUIET_S = 0.5

_HADAMARD_FILE = Path(__file__).resolve().parents[1] / "auto_quant/algorithms/transforms/rotation/hadamard.py"
_PACKAGE_NAME = "auto_quant.algorithms.transforms.rotation.hadamard"
_module = None


def hadamard_module():
    """AutoQuant's Hadamard utilities: the package module when it is imported, else its file alone."""
    global _module
    if _module is None:
        module = sys.modules.get(_PACKAGE_NAME)
        if module is None:
            spec = importlib.util.spec_from_file_location("_autoquant_rotation_hadamard", _HADAMARD_FILE)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        _module = module
    return _module


def online_transform(x: torch.Tensor, block: int = 1) -> torch.Tensor:
    """What ``OnlineHadamardLinear`` feeds its linear: ``H x`` per token in float32, cast back to ``x.dtype``.

    ``block``: how many consecutive features ``H`` moves as one, 1 in front of a ``down_proj`` and the size of a head
    in front of an attention output projection, where ``H`` mixes the heads.
    """
    return hadamard_module().transform_rows(x, block=block)


def transform_sketch(features: int, block: int = 1, *, rows: int = 2, directions: int = 8,
                     seed: int = 20261218) -> list[float]:
    """A few numbers that pin the transform of ``features`` features: seeded inputs, seeded projections.

    Computed on CPU in float32, whatever the default device is: the engine builds its model with the GPU as
    the default. A transposed, unnormalized, missing or doubled
    transform and one with another ``block`` change them by order one; arithmetic differences
    between two torch builds change them by rounding only (:func:`sketch_matches`).
    """
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(rows, features, generator=generator, dtype=torch.float32)
        probe = torch.randn(features, directions, generator=generator, dtype=torch.float64)
        return [float(v) for v in (online_transform(x, block).double() @ probe).flatten()]


def sketch_matches(expected: Sequence[float], found: Sequence[float], rtol: float = 1e-4) -> bool:
    if len(expected) != len(found) or not expected:
        return False
    scale = max(abs(float(v)) for v in expected)
    return all(abs(float(a) - float(b)) <= rtol * scale for a, b in zip(expected, found))


def describe_transform(features: int, block: int = 1) -> dict:
    """The transform of ``features`` features in runs of ``block``, as the loader's code builds it."""
    module = hadamard_module()
    order = features // block
    with torch.device("cpu"):
        factor_matrix, factor = module.get_hadK(order)
    return {
        "features": int(features),
        "block": int(block),
        "function": "auto_quant.algorithms.transforms.rotation.hadamard.transform_rows",
        "matrix": "H = (factor x Sylvester) / sqrt(features / block), kron identity(block); x -> H x per token",
        "factor": int(factor),
        "power_of_two": int(order // factor),
        "factor_symmetric": True if factor_matrix is None else bool(torch.equal(factor_matrix, factor_matrix.T)),
        "arithmetic": "float32, result cast to the activation dtype",
        "sketch": transform_sketch(features, block),
    }


# -- The plan: which linears, and which transform each --------------------------------------------


@dataclass(frozen=True)
class OnlineHadamardPlan:
    """What the eval loader wraps for a checkpoint, read back from the restored wrappers."""

    #: One :func:`describe_transform` of the eval process per transform, with ``linears``: the names
    #: (``model.layers.0.mlp.down_proj``, ...) of the linears whose input it acts on.
    transforms: tuple[dict, ...]
    #: The resolved checkpoint settings the plan came from.
    source: dict = field(default_factory=dict)

    @classmethod
    def of(cls, linears: Mapping[str, tuple[int, int]], source: Mapping[str, Any] | None = None) -> "OnlineHadamardPlan":
        """The plan of ``linears``: name -> (input features, ``block`` of :func:`online_transform`)."""
        groups: dict[tuple[int, int], list[str]] = {}
        for name in sorted(linears):
            groups.setdefault(tuple(linears[name]), []).append(name)
        return cls(transforms=tuple({**describe_transform(*key), "linears": groups[key]} for key in sorted(groups)),
                   source=dict(source or {}))

    @functools.cached_property
    def linears(self) -> dict[str, dict]:
        """The transform of every planned linear, by name."""
        return {name: transform for transform in self.transforms for name in transform["linears"]}

    def to_json(self) -> dict:
        return {"schema": PLAN_SCHEMA, "transforms": [dict(t) for t in self.transforms], "source": dict(self.source)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "OnlineHadamardPlan":
        if data.get("schema") != PLAN_SCHEMA:
            raise ValueError(f"unknown online-Hadamard plan schema {data.get('schema')!r}")
        return cls(transforms=tuple(dict(t) for t in data["transforms"]), source=dict(data.get("source") or {}))

    def summary(self) -> dict:
        transforms = [{**{k: v for k, v in t.items() if k != "sketch"}, "linears": len(t["linears"])}
                      for t in self.transforms]
        return {"transformed_linears": len(self.linears), "transforms": transforms, "source": dict(self.source)}


def _meta_model(model_path: str | Path):
    """The checkpoint's model as :func:`eval.model_loader.load_eval_model` builds it, on the meta device."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from auto_quant.modeling.qwen35_mtp import install_qwen35_mtp_support

    install_qwen35_mtp_support()
    config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    model.eval()
    return model


def plan_online_hadamard(model_path: str | Path, ckpt_cfg) -> OnlineHadamardPlan | None:
    """The online Hadamard transforms the eval loader restores for ``model_path`` (``None``: none).

    ``ckpt_cfg`` is the resolved restore configuration
    (:func:`eval.speed.effective_checkpoint_config`). The wrappers are restored
    by the loader's own function on a meta-device copy of the model, so the
    wrapped linears are those of the HF evaluation. Raises ``ValueError`` for a mixture of experts and when
    the loader would wrap nothing.
    """
    if not ckpt_cfg.needs_runtime_hadamard:
        return None
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    from eval.model_loader import _restore_rotation_wrappers

    model = _meta_model(model_path)
    experts = next((name for name, _ in model.named_modules() if name.endswith(".experts")), None)
    if experts is not None:
        raise ValueError(
            f"--qa-backend vllm cannot evaluate {model_path}: vLLM computes the experts of a mixture ({experts}, ...) in "
            "fused kernels, which the online Hadamard in front of their down_proj does not reach. Use --qa-backend hf "
            "(the default)."
        )
    _restore_rotation_wrappers(model, ckpt_cfg, model_path)
    linears = {}
    for name, module in model.named_modules():
        if isinstance(module, OnlineHadamardLinear):
            features, heads = int(module.module.in_features), module.transform.heads
            linears[name] = (features, 1 if heads is None else features // int(heads))
    if not linears:
        raise ValueError(f"{model_path}: its rotation needs online Hadamard transforms, but the eval loader wraps no linear")
    return OnlineHadamardPlan.of(linears, source={
        "rotation_mode": str(ckpt_cfg.rotation_mode),
        "online_compensation": bool(ckpt_cfg.online_compensation),
        "cross_head_hadamard": bool(ckpt_cfg.cross_head_hadamard),
        "resolved_by": "eval.model_loader._restore_rotation_wrappers on a meta-device copy of the model",
    })


def online_hadamard_refusals(cfg) -> list[str]:
    """Why the vLLM engine settings of ``cfg`` (a :class:`eval.qa.QAConfig`) cannot apply a plan.

    The settings are the effective ones: ``--qa-vllm-arg`` engine arguments
    override the dedicated flags in :func:`eval.qa_vllm.adapter_kwargs`, so they
    are read here too.
    """
    problems = []
    engine = dict(cfg.engine_args)
    if not bool(engine.get("enforce_eager", cfg.enforce_eager)):
        problems.append("it needs --qa-enforce-eager (without torch.compile and CUDA graphs the transforms "
                        "and their counters run exactly as written)")
    try:
        _, tp, dp = cfg.topology()
    except (ValueError, RuntimeError):  # GPUs still to be resolved against the visible ones
        tp, dp = cfg.tp_size, cfg.dp_size
    tp = engine.get("tensor_parallel_size", tp)
    if tp is None or int(tp) != 1:
        problems.append(f"it needs --qa-tp-size 1 (got {tp}): a row-parallel linear holds a slice of each "
                        "token's features on every rank, and the transform mixes all of them")
    if int(engine.get("pipeline_parallel_size", 1) or 1) != 1:
        problems.append("it needs one pipeline stage per engine (pipeline_parallel_size 1)")
    if cfg.dp_mode == "harness" and (dp or 1) > 1:
        problems.append("it needs --qa-dp-mode replicas (the harness mode builds its engines in Ray actors)")
    clash = sorted({"quantization", "hf_overrides", "compilation_config"} & set(engine))
    if clash:
        problems.append(f"the engine arguments {clash} would replace the transform method or its eager execution")
    return problems


def engine_payload(plan: OnlineHadamardPlan, record_prefix: str | Path | None) -> dict:
    """The quantization config the engine reads: what the plugin's ``from_config`` receives."""
    return {"quant_method": METHOD_NAME, "plan": plan.to_json(),
            "record_prefix": None if record_prefix is None else str(record_prefix)}


def engine_kwargs(adapter_kwargs: Mapping[str, Any], plan: OnlineHadamardPlan, record_prefix: str | Path) -> dict:
    """``adapter_kwargs`` plus the transform method and its payload."""
    kwargs = dict(adapter_kwargs)
    kwargs["quantization"] = METHOD_NAME
    kwargs["hf_overrides"] = {**(kwargs.get("hf_overrides") or {}), OVERRIDE_KEY: engine_payload(plan, record_prefix)}
    return kwargs


# -- Checks on what the engine did --------------------------------------------------------------


def logical_names(prefix: str, packed: Mapping[str, Sequence[str]]) -> list[str]:
    """The checkpoint linears a vLLM layer stands for (``...gate_up_proj`` -> ``...gate_proj``, ``...up_proj``)."""
    parent, _, leaf = prefix.rpartition(".")
    parts = packed.get(leaf)
    if not parts:
        return [prefix]
    return [f"{parent}.{part}" if parent else part for part in parts]


def layer_decision(plan: OnlineHadamardPlan, prefix: str, packed: Mapping[str, Sequence[str]], *,
                   tp_size: int, input_size: int) -> int | None:
    """The ``block`` of the transform the vLLM linear at ``prefix`` gets (``None``: it gets none).

    Raises when the transform cannot be applied as planned.
    """
    names = logical_names(prefix, packed)
    planned = [name for name in names if name in plan.linears]
    if not planned:
        return None
    if len(planned) != len(names):
        raise ValueError(f"{prefix} fuses {names}, of which only {planned} take the online Hadamard; "
                         "one fused input cannot be both transformed and not")
    if int(tp_size) != 1:
        raise ValueError(f"{prefix}: the online Hadamard needs tensor parallel size 1, got {tp_size} "
                         "(each rank would hold a slice of the features the transform mixes)")
    shapes = {(plan.linears[name]["features"], plan.linears[name]["block"]) for name in names}
    if len(shapes) != 1:
        raise ValueError(f"{prefix} fuses {names}, whose online Hadamard transforms differ")
    features, block = shapes.pop()
    if int(input_size) != int(features):
        raise ValueError(f"{prefix}: the layer has {input_size} input features, the plan transforms {features}")
    return int(block)


def inventory_path(record_prefix: str | Path) -> Path:
    return Path(f"{record_prefix}.inventory.json")


def runtime_path(record_prefix: str | Path) -> Path:
    return Path(f"{record_prefix}.runtime.json")


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def check_coverage(plan: OnlineHadamardPlan, inventory: Mapping[str, Any] | None) -> dict:
    """The engine's transformed layers must be exactly the planned linears, each with its transform; returns the evidence.

    ``inventory`` is what the plugin wrote while vLLM built the model: every
    linear layer with the ``block`` of its transform (``None``: not transformed) and the checkpoint linears
    it stands for, and the transforms the engine process computes.
    """
    if not inventory or not inventory.get("layers"):
        raise RuntimeError("the vLLM engine recorded no layer inventory: the online-Hadamard method was not used")
    found = {(t.get("features"), t.get("block")): t.get("sketch") or [] for t in inventory.get("transforms") or ()}
    for transform in plan.transforms:
        features, block = transform["features"], transform["block"]
        if not sketch_matches(transform.get("sketch") or [], found.get((features, block), [])):
            raise RuntimeError(
                "the engine process computes another transform than the eval loader (its sketch of the Hadamard of "
                f"{features} features in blocks of {block} differs): the two environments do not run the same code"
            )
    planned = set(plan.linears)
    covered: dict[str, dict] = {}
    plain: dict[str, dict] = {}
    for layer in inventory["layers"]:
        target = plain if layer["block"] is None else covered
        for name in layer["logical"]:
            if name in covered or name in plain:
                raise RuntimeError(f"{name} belongs to two vLLM layers")
            target[name] = layer
    missing = sorted(planned - set(covered))
    extra = sorted(set(covered) - planned)
    if missing or extra:
        raise RuntimeError(
            "the vLLM layers with an online Hadamard do not match the linears the eval loader wraps: "
            f"{len(missing)} missing (e.g. {missing[:3]}), {len(extra)} unexpected (e.g. {extra[:3]})"
        )
    wrong = [name for name, layer in sorted(covered.items())
             if (int(layer.get("tp_size", 1)), int(layer.get("input_size", 0)), int(layer["block"]))
             != (1, plan.linears[name]["features"], plan.linears[name]["block"])]
    if wrong:
        raise RuntimeError(f"{len(wrong)} transformed layers are sharded or have another transform (e.g. {wrong[:3]})")
    layers = [layer for layer in inventory["layers"] if layer["block"] is not None]
    return {
        "engine_pid": inventory.get("pid"),
        "vllm_layers_transformed": len(layers),
        "vllm_layers_plain": len(inventory["layers"]) - len(layers),
        "planned_linears": len(planned),
        "layer_kinds": sorted({layer["kind"] for layer in layers}),
        "tensor_parallel_sizes": sorted({int(layer.get("tp_size", 1)) for layer in layers}),
        "transforms_match_the_loader": True,
        "coverage": "exact",
    }


def check_runtime(inventory: Mapping[str, Any], before: Mapping[str, Any] | None,
                  after: Mapping[str, Any] | None) -> dict:
    """Every transformed layer transformed the same positive number of tokens between the snapshots."""
    if not after:
        raise RuntimeError("the vLLM engine wrote no online-Hadamard counters: the transforms did not run")
    layers = [layer["prefix"] for layer in inventory["layers"] if layer["block"] is not None]
    zero: dict = {"calls": {}, "tokens": {}}
    start = before or zero
    calls = {p: int(after["calls"].get(p, 0)) - int(start["calls"].get(p, 0)) for p in layers}
    tokens = {p: int(after["tokens"].get(p, 0)) - int(start["tokens"].get(p, 0)) for p in layers}
    idle = sorted(p for p in layers if calls[p] <= 0 or tokens[p] <= 0)
    if idle:
        raise RuntimeError(f"{len(idle)} layers transformed no token during the tasks (e.g. {idle[:3]})")
    counts = set(tokens.values())
    if len(counts) != 1:
        raise RuntimeError(f"the layers transformed different token counts during the tasks: {sorted(counts)[:5]}")
    return {
        "engine_pid": after.get("pid"),
        "layers": len(layers),
        "tokens_per_layer": counts.pop(),
        "calls_per_layer": {"min": min(calls.values()), "max": max(calls.values())},
        "transforms_per_gemm": 1,
        "snapshot_written_at": after.get("written_at"),
    }
