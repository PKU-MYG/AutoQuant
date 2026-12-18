"""AutoQuant's online Hadamard on ``down_proj`` inside vLLM, for the vLLM accuracy backend (opt-in).

A QuaRot checkpoint written with ``rotation.online_compensation: true`` stores
every MLP down projection with a Hadamard folded into its input side. The eval
loader (:func:`eval.model_loader.load_eval_model`) therefore wraps each of them
in ``OnlineHadamardLinear``, which transforms the activation entering the
linear: for ``z = SiLU(gate) * up`` the model computes ``W' (H z)`` with the
stored ``W' = Q(W H^T)``. vLLM loads only the stored weights; on its own it
would compute ``W' z``, another function. With ``--qa-vllm-online-hadamard``
the vLLM backend applies the same transform:

* :func:`online_transform` is the loader's own function
  (``auto_quant...rotation.hadamard.online_hadamard``): the same file is
  executed, so normalization (``1 / sqrt(n)``), orientation (``x -> H x`` with
  the non-symmetric factor of widths such as 12288 = 12 x 1024), float32
  arithmetic and the cast back to the activation dtype are those of the HF
  evaluation by construction. The file is loaded on its own, because the vLLM
  workers run in an environment that need not import the ``auto_quant``
  package.
* :func:`plan_online_hadamard` resolves what to transform with the loader's
  own code: it builds the checkpoint's model on the meta device, restores the
  wrappers with :func:`eval.model_loader._restore_rotation_wrappers` and reads
  back every wrapped linear (:class:`OnlineHadamardPlan`).
* :mod:`eval.vllm_online_hadamard_plugin` (imports vLLM) registers the vLLM
  quantization method :data:`METHOD_NAME`. It keeps every weight dense and
  transforms the input of exactly the planned linears, once, inside the
  linear's own method: after SwiGLU and before the down GEMM, for prefill and
  decode tokens alike (each token is a row and is transformed on its own).
* Each worker checks that the engine's transformed layers are exactly the
  planned linears, with the planned width and the same transform
  (:func:`check_coverage`), before the tasks start, and that every one of them
  transformed the same positive number of tokens during the tasks
  (:func:`check_runtime`). Either failure fails the accuracy phase, so a
  checkpoint is never scored without its transform, or with it applied to
  something else.

Engine requirements (:func:`online_hadamard_refusals`): ``enforce_eager`` (no
torch.compile or CUDA graphs: the transform and its counters run as written),
a tensor-parallel size of 1 (a row-parallel ``down_proj`` holds a slice of the
features on each rank, and the transform mixes all of them), replicas as
separate worker processes, and no other ``quantization`` / ``hf_overrides``
engine argument. SpinQuant rotations and activation quantization stay refused
(:func:`eval.qa_vllm.check_vllm_qa_support`).

The weights stay dense fake-quant values: this is not packed low-bit
inference, and the report says so.

Standard library and torch only at import time; :func:`plan_online_hadamard`
imports transformers and ``auto_quant`` and runs in the eval process.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

#: vLLM quantization method registered by :mod:`eval.vllm_online_hadamard_plugin`.
METHOD_NAME = "autoquant_online_hadamard"
#: ``hf_overrides`` key whose JSON string vLLM passes to the method's ``from_config_dict_json``.
OVERRIDE_KEY = "quantization_config_dict_json"
PLAN_SCHEMA = "autoquant-vllm-online-hadamard-v1"
#: Seconds without a transform call after which the engine writes its counters.
QUIET_S = 0.5
#: What the eval loader reports for the wrapper (:func:`eval.speed.needs_online_wrappers`).
WRAPPER_LABEL = "online Hadamard (down_proj)"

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


def online_transform(x: torch.Tensor) -> torch.Tensor:
    """What ``OnlineHadamardLinear`` feeds its linear: ``H x`` per token in float32, cast back to ``x.dtype``."""
    return hadamard_module().online_hadamard(x)


def transform_sketch(width: int, *, rows: int = 2, directions: int = 8, seed: int = 20261218) -> list[float]:
    """A few numbers that pin the transform of ``width`` features: seeded inputs, seeded projections.

    Computed on CPU in float32. A transposed, unnormalized, missing or doubled
    transform changes them by order one; arithmetic differences between two
    torch builds change them by rounding only (:func:`sketch_matches`).
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(rows, width, generator=generator, dtype=torch.float32)
    probe = torch.randn(width, directions, generator=generator, dtype=torch.float64)
    return [float(v) for v in (online_transform(x).double() @ probe).flatten()]


def sketch_matches(expected: Sequence[float], found: Sequence[float], rtol: float = 1e-4) -> bool:
    if len(expected) != len(found) or not expected:
        return False
    scale = max(abs(float(v)) for v in expected)
    return all(abs(float(a) - float(b)) <= rtol * scale for a, b in zip(expected, found))


def describe_transform(width: int) -> dict:
    """The transform of ``width`` features, as the loader's code builds it."""
    module = hadamard_module()
    factor_matrix, factor = module.get_hadK(width)
    return {
        "width": int(width),
        "function": "auto_quant.algorithms.transforms.rotation.hadamard.online_hadamard",
        "matrix": "H = (factor x Sylvester) / sqrt(width); x -> H x per token",
        "factor": int(factor),
        "power_of_two": int(width // factor),
        "factor_symmetric": True if factor_matrix is None else bool(torch.equal(factor_matrix, factor_matrix.T)),
        "arithmetic": "float32, result cast to the activation dtype",
        "sketch": transform_sketch(width),
    }


# -- The plan: which linears -------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineHadamardPlan:
    """What the eval loader wraps for a checkpoint, read back from the restored wrappers."""

    #: Names (``model.layers.0.mlp.down_proj``, ...) of the linears whose input is transformed.
    linears: tuple[str, ...]
    #: Input features of each of them (one transform size per plan).
    width: int
    #: :func:`describe_transform` of ``width`` in the eval process.
    transform: dict = field(default_factory=dict)
    #: The resolved checkpoint settings the plan came from.
    source: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"schema": PLAN_SCHEMA, "linears": list(self.linears), "width": int(self.width),
                "transform": dict(self.transform), "source": dict(self.source)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "OnlineHadamardPlan":
        if data.get("schema") != PLAN_SCHEMA:
            raise ValueError(f"unknown online-Hadamard plan schema {data.get('schema')!r}")
        return cls(linears=tuple(data["linears"]), width=int(data["width"]),
                   transform=dict(data.get("transform") or {}), source=dict(data.get("source") or {}))

    def summary(self) -> dict:
        transform = {k: v for k, v in self.transform.items() if k != "sketch"}
        return {"transformed_linears": len(self.linears), "width": int(self.width), "transform": transform,
                "source": dict(self.source)}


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
    """The online Hadamard the eval loader restores for ``model_path`` (``None``: none).

    ``ckpt_cfg`` is the resolved restore configuration
    (:func:`eval.speed.effective_checkpoint_config`). The wrappers are restored
    by the loader's own function on a meta-device copy of the model, so the
    wrapped linears are those of the HF evaluation. Raises ``ValueError`` when
    the loader would wrap nothing, or linears of different widths.
    """
    if not (ckpt_cfg.rotate and ckpt_cfg.online_compensation) or ckpt_cfg.rotation_mode == "spinquant":
        return None
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    from eval.model_loader import _restore_rotation_wrappers

    model = _meta_model(model_path)
    _restore_rotation_wrappers(model, ckpt_cfg)
    wrapped = {
        name: int(module.module.in_features)
        for name, module in model.named_modules()
        if isinstance(module, OnlineHadamardLinear)
    }
    if not wrapped:
        raise ValueError(f"{model_path}: online_compensation is set but the eval loader wraps no linear")
    widths = sorted(set(wrapped.values()))
    if len(widths) != 1:
        raise ValueError(f"{model_path}: the wrapped linears have {len(widths)} different widths {widths}")
    source = {
        "rotate": bool(ckpt_cfg.rotate),
        "rotation_mode": str(ckpt_cfg.rotation_mode),
        "online_compensation": bool(ckpt_cfg.online_compensation),
        "resolved_by": "eval.model_loader._restore_rotation_wrappers on a meta-device copy of the model",
    }
    return OnlineHadamardPlan(linears=tuple(sorted(wrapped)), width=widths[0],
                              transform=describe_transform(widths[0]), source=source)


def online_hadamard_refusals(cfg) -> list[str]:
    """Why the vLLM engine settings of ``cfg`` (a :class:`eval.qa.QAConfig`) cannot apply the plan.

    The settings are the effective ones: ``--qa-vllm-arg`` engine arguments
    override the dedicated flags in :func:`eval.qa_vllm.adapter_kwargs`, so they
    are read here too.
    """
    problems = []
    engine = dict(cfg.engine_args)
    if not bool(engine.get("enforce_eager", cfg.enforce_eager)):
        problems.append("it needs --qa-enforce-eager (without torch.compile and CUDA graphs the transform "
                        "and its counters run exactly as written)")
    try:
        _, tp, dp = cfg.topology()
    except (ValueError, RuntimeError):  # GPUs still to be resolved against the visible ones
        tp, dp = cfg.tp_size, cfg.dp_size
    tp = engine.get("tensor_parallel_size", tp)
    if tp is None or int(tp) != 1:
        problems.append(f"it needs --qa-tp-size 1 (got {tp}): a row-parallel down_proj holds a slice of each "
                        "token's features on every rank, and the transform mixes all of them")
    if int(engine.get("pipeline_parallel_size", 1) or 1) != 1:
        problems.append("it needs one pipeline stage per engine (pipeline_parallel_size 1)")
    if cfg.dp_mode == "harness" and (dp or 1) > 1:
        problems.append("it needs --qa-dp-mode replicas (the harness mode builds its engines in Ray actors)")
    clash = sorted({"quantization", "hf_overrides", "compilation_config"} & set(engine))
    if clash:
        problems.append(f"the engine arguments {clash} would replace the transform method or its eager execution")
    return problems


def engine_payload(plan: OnlineHadamardPlan, record_prefix: str | Path | None) -> str:
    """The JSON string the plugin's ``from_config_dict_json`` receives (through ``hf_overrides``)."""
    return json.dumps({"plan": plan.to_json(), "record_prefix": None if record_prefix is None else str(record_prefix)})


def engine_kwargs(adapter_kwargs: Mapping[str, Any], plan: OnlineHadamardPlan, record_prefix: str | Path) -> dict:
    """``adapter_kwargs`` plus the transform method and its payload."""
    kwargs = dict(adapter_kwargs)
    overrides = dict(kwargs.get("hf_overrides") or {})
    overrides[OVERRIDE_KEY] = engine_payload(plan, record_prefix)
    kwargs["quantization"] = METHOD_NAME
    kwargs["hf_overrides"] = overrides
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
                   tp_size: int, input_size: int) -> bool:
    """Whether the vLLM linear at ``prefix`` gets the transform; raises when it cannot be applied as planned."""
    names = logical_names(prefix, packed)
    planned = [name for name in names if name in plan.linears]
    if not planned:
        return False
    if len(planned) != len(names):
        raise ValueError(f"{prefix} fuses {names}, of which only {planned} take the online Hadamard; "
                         "one fused input cannot be both transformed and not")
    if int(tp_size) != 1:
        raise ValueError(f"{prefix}: the online Hadamard needs tensor parallel size 1, got {tp_size} "
                         "(each rank would hold a slice of the features the transform mixes)")
    if int(input_size) != int(plan.width):
        raise ValueError(f"{prefix}: the layer has {input_size} input features, the plan transforms {plan.width}")
    return True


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
    """The engine's transformed layers must be exactly the planned linears; returns the evidence.

    ``inventory`` is what the plugin wrote while vLLM built the model: every
    linear layer, transformed or not, with the checkpoint linears it stands
    for, and the transform the engine process computes.
    """
    if not inventory or not inventory.get("layers"):
        raise RuntimeError("the vLLM engine recorded no layer inventory: the online-Hadamard method was not used")
    found = (inventory.get("transform") or {}).get("sketch") or []
    if not sketch_matches(plan.transform.get("sketch") or [], found):
        raise RuntimeError(
            "the engine process computes another transform than the eval loader (its sketch of the "
            f"{plan.width}-feature Hadamard differs): the two environments do not run the same code"
        )
    planned = set(plan.linears)
    covered: dict[str, str] = {}
    plain: dict[str, str] = {}
    for layer in inventory["layers"]:
        target = covered if layer["transformed"] else plain
        for name in layer["logical"]:
            if name in covered or name in plain:
                raise RuntimeError(f"{name} belongs to two vLLM layers")
            target[name] = layer["prefix"]
    missing = sorted(planned - set(covered))
    extra = sorted(set(covered) - planned)
    if missing or extra:
        raise RuntimeError(
            "the vLLM layers with the online Hadamard do not match the linears the eval loader wraps: "
            f"{len(missing)} missing (e.g. {missing[:3]}), {len(extra)} unexpected (e.g. {extra[:3]})"
        )
    layers = [layer for layer in inventory["layers"] if layer["transformed"]]
    wrong = sorted(layer["prefix"] for layer in layers
                   if int(layer.get("tp_size", 1)) != 1 or int(layer.get("input_size", 0)) != int(plan.width))
    if wrong:
        raise RuntimeError(f"{len(wrong)} transformed layers are sharded or have another width (e.g. {wrong[:3]})")
    return {
        "engine_pid": inventory.get("pid"),
        "vllm_layers_transformed": len(layers),
        "vllm_layers_plain": len(inventory["layers"]) - len(layers),
        "planned_linears": len(planned),
        "width": int(plan.width),
        "layer_kinds": sorted({layer["kind"] for layer in layers}),
        "tensor_parallel_sizes": sorted({int(layer.get("tp_size", 1)) for layer in layers}),
        "transform_matches_the_loader": True,
        "coverage": "exact",
    }


def check_runtime(inventory: Mapping[str, Any], before: Mapping[str, Any] | None,
                  after: Mapping[str, Any] | None) -> dict:
    """Every transformed layer transformed the same positive number of tokens between the snapshots."""
    if not after:
        raise RuntimeError("the vLLM engine wrote no online-Hadamard counters: the transform did not run")
    layers = [layer["prefix"] for layer in inventory["layers"] if layer["transformed"]]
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


def wait_runtime(record_prefix: str | Path, *, after: float, timeout_s: float = 60.0) -> dict | None:
    """The engine's counter snapshot written after wall time ``after`` (the engine writes one once quiet)."""
    path = runtime_path(record_prefix)
    deadline = time.monotonic() + timeout_s
    while True:
        data = read_json(path)
        if data is not None and float(data.get("written_at", 0.0)) >= after:
            return data
        if time.monotonic() > deadline:
            return data
        time.sleep(0.1)
