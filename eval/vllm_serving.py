"""The online transforms and quantizers of a checkpoint in the vLLM engines of the evaluation, and the proof that they ran.

vLLM loads the stored weights of a checkpoint. What the eval loader restores around them (the online transforms of QuaRot
and of local rotations with their scales, shifts and constants, the fake quantizers of activations and of the K cache) is applied by the quantization method of
:mod:`auto_quant.serving.vllm_plugin`. An installed AutoQuant makes it available to every vLLM process and the checkpoint
names it, so vLLM needs no arguments. The evaluation passes the plan nevertheless: it evaluates under resolved settings
(``--no-rotate``, a ``--quant-model`` of an earlier release without a mark), and the environment of its workers
may have the repository on its path only.

* :func:`plan_vllm` resolves what the engine has to apply, or says why vLLM cannot evaluate the checkpoint;
* :func:`engine_kwargs` adds it to the arguments of ``vllm.LLM``;
* :class:`EngineEvidence` asks every rank of the engine what it applied and to how many rows. Results without the
  transforms or quantizers are never reported.

Imports neither vLLM nor transformers by itself.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.serving.plan import Plan, serving_plan
from auto_quant.serving.rows import Rows

PLUGIN = "auto_quant.serving.vllm_plugin"
#: Arguments of the engine that belong to the plan, or that change the model it was made for.
RESERVED = ("quantization", "worker_extension_cls", "speculative_config", "enable_lora")


def plan_vllm(model_path: str | Path, ckpt_cfg, *, option: str = "--qa-backend") -> Plan | None:
    """What a vLLM engine has to apply to ``model_path`` under the resolved settings ``ckpt_cfg``; ``None``: load it as it is.

    The plan is empty for a checkpoint that names transforms or quantizers which ``ckpt_cfg`` leaves out (``--no-rotate``):
    the engine has to be told, since it would apply them by itself. Raises ``ValueError`` for what vLLM cannot apply.
    """
    from auto_quant.algorithms.transforms.rotation.record import serving_method

    if not Path(str(model_path)).is_dir():  # a model of the hub is not one of ours
        return None
    try:
        plan = serving_plan(model_path, ckpt_cfg)
    except AutoQuantConfigurationError as error:
        raise ValueError(f"{option} vllm cannot evaluate {model_path}: {error} Use {option} hf (the default).") from error
    return plan if plan or serving_method(model_path) else None


def check_ranks(plan: Plan | None, ranks: int) -> None:
    """Refuse, before an engine starts, a tensor-parallel size over which the transforms cannot be split."""
    if plan is None or ranks == 1:
        return
    for name, spec in plan.linears.items():
        if name.endswith((".o_proj", ".out_proj", ".down_proj")):
            try:
                Rows(spec, ranks)
            except ValueError as error:
                raise ValueError(f"tensor parallelism over {ranks} GPUs is not possible: {name}: {error}") from error


def engine_conflicts(kwargs: Mapping) -> None:
    """Refuse engine arguments that the plan sets itself, or with which it would not hold."""
    taken = [name for name in RESERVED if kwargs.get(name)]
    overrides = kwargs.get("hf_overrides") or {}
    if not isinstance(overrides, Mapping) or "quantization_config" in overrides:
        taken.append("hf_overrides")
    if taken:
        raise ValueError(
            f"the engine arguments {', '.join(taken)} cannot be combined with the online transforms and quantizers of this checkpoint"
        )


def engine_kwargs(plan: Plan | None, kwargs: Mapping) -> dict:
    """The arguments of ``vllm.LLM`` with the plan, and with the method registered in this process.

    The processes of the engine receive the configuration object, whose import registers the method there.
    """
    kwargs = dict(kwargs)
    if plan is None:
        return kwargs
    engine_conflicts(kwargs)
    plugin = importlib.import_module(PLUGIN)
    plugin.register()
    section = {"quant_method": plugin.AutoQuantConfig.method, "plan": plan.to_json()}
    return {
        **kwargs,
        "hf_overrides": {**(kwargs.get("hf_overrides") or {}), "quantization_config": section},
        "worker_extension_cls": f"{PLUGIN}.WorkerExtension",
    }


class EngineEvidence:
    """What the ranks of one engine applied, before and after its work."""

    def __init__(self, llm, plan: Plan) -> None:
        self.llm, self.plan = llm, plan
        self.before = self._reports()

    def _reports(self) -> list[dict]:
        reports = self.llm.collective_rpc("auto_quant_report")
        wrong = [rank for rank, r in enumerate(reports) if r["plan"] != self.plan.digest or not r.get("verified")]
        if wrong or not reports:
            raise RuntimeError(f"ranks {wrong} of the vLLM engine do not run the plan {self.plan.digest} of the checkpoint")
        if self.plan and not any(r["sites"] for r in reports):
            raise RuntimeError("the vLLM engine applies none of the transforms and quantizers of the checkpoint")
        return reports

    def finish(self) -> dict:
        """The record for the report. Raises unless every operation of every rank processed the rows of the workload."""
        ranks = [_applied(before, after, rank) for rank, (before, after) in enumerate(zip(self.before, self._reports(), strict=True))]
        return {"plan": self.plan.digest, "ranks": ranks}


def _applied(before: Mapping, after: Mapping, rank: int) -> dict:
    counts: dict[bool, set[int]] = {}
    start = {(s["name"], s["role"]): s["rows"] for s in before["sites"]}
    for site in after["sites"]:
        rows = site["rows"] - start[site["name"], site["role"]]
        if rows <= 0:
            raise RuntimeError(f"{site['name']} ({site['role']}) processed no rows on rank {rank}: the results are of another model")
        # A token has one row everywhere, but a row for each of its experts between their GEMMs.
        counts.setdefault(site["role"] == "expert_product", set()).add(rows)
    for expert, rows in counts.items():
        if len(rows) != 1:
            raise RuntimeError(f"the {'experts' if expert else 'layers'} of rank {rank} processed different numbers of rows: {sorted(rows)[:5]}")
    return {
        "operations": len(after["sites"]),
        "fused_kernels": sum(bool(s["kernel"]) for s in after["sites"]),
        "rows_per_operation": next(iter(counts.get(False, ())), None),
        "expert_rows_per_operation": next(iter(counts.get(True, ())), None),
    }


def wrapper_counts(plan: Plan | None) -> dict[str, int]:
    """How many wrappers of the eval loader the plan stands for: arguments of ``describe_runtime_format``."""
    counts: Mapping[str, int] = {} if plan is None else plan.source.get("wrappers", {})
    return {name: int(counts.get(name, 0)) for name in ("online_hadamard", "act_quant", "key_cache")}


def short_overrides(model_args: Mapping[str, object], plan: Plan) -> dict:
    """The engine arguments for a report, with the plan replaced by its digest."""
    overrides = model_args.get("hf_overrides")
    if not isinstance(overrides, Mapping) or "quantization_config" not in overrides:
        return dict(model_args)
    return {**model_args, "hf_overrides": {**overrides, "quantization_config": f"<plan {plan.digest}>"}}


__all__: Sequence[str] = ("EngineEvidence", "check_ranks", "engine_conflicts", "engine_kwargs", "plan_vllm", "short_overrides", "wrapper_counts")
