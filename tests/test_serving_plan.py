"""What engines other than transformers are told about a checkpoint (:mod:`auto_quant.serving.plan`), and what the evaluation
does with it (:mod:`eval.vllm_serving`), without an engine.

* The plan does to the input of every linear what the wrappers of the eval loader do, bit for bit: rotations, activation
  quantizers and both, dense models and mixtures of experts; nothing else is in it.
* It survives JSON, and its digest depends on what it does only.
* A checkpoint that only needs quantizers names a method in ``config.json`` too, so that vLLM cannot load it without them.
* What cannot be planned is refused: other rotations, sizes that ranks cannot share, contradicting engine arguments.
* An engine that applied less than the plan, or that did not run it, does not get away with it.
"""

from __future__ import annotations

import dataclasses
import json
import re
import types
from pathlib import Path

import pytest
import torch

from auto_quant.algorithms.quantization.act import unwrap_weight_module
from auto_quant.algorithms.transforms.rotation.online_hadamard import SharedRows
from auto_quant.algorithms.transforms.rotation.record import (
    ONLINE_HADAMARD_METHOD,
    QUANTIZERS_METHOD,
    checkpoint_settings,
    serving_method,
    write_settings,
)
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.serving.plan import Plan, layer_name, serving_plan
from auto_quant.serving.rows import Quantizer, Rows, Spec
from eval import vllm_serving
from eval.model_loader import load_eval_model
from eval.speed import effective_checkpoint_config
from _tiny_lm import ROTATED_YAML, write_tiny_checkpoint, write_tiny_rotated_checkpoint

O_PROJ, DOWN_PROJ = Spec(48, 48, 4), Spec(96, 96)
ROTATED = {f"layers.{i}.{name}": spec for i in range(2) for name, spec in (("self_attn.o_proj", O_PROJ), ("mlp.down_proj", DOWN_PROJ))}
LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def _with_quantizers(path, **quantizers):
    """The checkpoint in ``path`` as an export with these quantizers records it."""
    settings = json.loads((path / "quant_config.json").read_text()) if (path / "quant_config.json").is_file() else {}
    write_settings(path, {**settings, **quantizers})
    return path


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("plans")
    earlier = write_tiny_checkpoint(root / "earlier", seed=2)
    (earlier / "config.yaml").write_text(ROTATED_YAML, encoding="utf-8")
    return {
        "plain": write_tiny_checkpoint(root / "plain", seed=1),
        "rotated": write_tiny_rotated_checkpoint(root / "rotated", seed=2)[0],
        "earlier": earlier,
        "a4": _with_quantizers(write_tiny_checkpoint(root / "a4", seed=3), a_bits=4),
        "rotated_a8": _with_quantizers(write_tiny_rotated_checkpoint(root / "rotated_a8", seed=4)[0], a_bits=8, a_clip_ratio=0.9),
        "rotated_a4_groups": _with_quantizers(write_tiny_rotated_checkpoint(root / "groups", seed=5)[0], a_bits=4, a_groupsize=16),
        "k4": _with_quantizers(write_tiny_checkpoint(root / "k4", seed=6), k_bits=4),
    }


def _rows(plan, name):
    spec = plan.linears[name]
    return Rows(spec, scale=plan.vector(spec.scale), shift=plan.vector(spec.shift))


def _check_against_the_loader(path, model=None):
    """Run the loader's model, and compare what reaches the weights with what the plan makes of the wrapped inputs."""
    plan = serving_plan(path)
    if model is None:
        model, _ = load_eval_model(path, dtype=torch.bfloat16)
    outer, inner, linears = {}, {}, set()
    for full, module in model.named_modules():
        name, weights = layer_name(full), unwrap_weight_module(module)
        if name is None or not isinstance(weights, torch.nn.Linear) or any(name.startswith(f"{seen}.") for seen in linears):
            continue
        linears.add(name)
        module.register_forward_pre_hook(lambda _m, args, name=name: outer.__setitem__(name, args[0].clone()))
        weights.register_forward_pre_hook(lambda _m, args, name=name: inner.__setitem__(name, args[0].clone()))
    model(torch.arange(3, 40).view(1, -1))
    planned = set()
    for name, x in outer.items():
        entry = re.sub(r"\.experts\.\d+\.", ".experts.*.", name)
        planned.add(entry)
        expected = _rows(plan, entry)(x) if entry in plan.linears else x
        assert torch.equal(inner[name], expected), name
    assert set(plan.linears) <= planned
    return plan


@pytest.mark.parametrize("name", ["rotated", "earlier", "a4", "rotated_a8", "rotated_a4_groups"])
def test_the_plan_is_what_the_loader_does(checkpoints, name):
    plan = _check_against_the_loader(checkpoints[name])
    assert plan and not plan.keys
    if name == "rotated":
        assert plan.linears == ROTATED
        assert plan.source["wrappers"] == {"online_hadamard": 4, "act_quant": 0, "key_cache": 0}
    if name == "earlier":  # an earlier release: R4 only, and no mark in config.json
        assert plan.linears == {f"layers.{i}.mlp.down_proj": Spec(64, 64) for i in range(2)}
    if name == "a4":
        assert set(plan.linears) == {f"layers.{i}.{linear}" for i in range(2) for linear in LINEARS}
        assert {spec.quantizer.bits for spec in plan.linears.values()} == {4} and not any(s.size for s in plan.linears.values())
    if name == "rotated_a8":
        quantizer = plan.linears["layers.1.mlp.down_proj"].quantizer
        assert plan.linears["layers.1.mlp.down_proj"] == Spec(96, 96, 1, quantizer)
        assert (quantizer.bits, quantizer.clip_ratio) == (8, 0.9)
        assert plan.source["wrappers"] == {"online_hadamard": 4, "act_quant": 14, "key_cache": 0}
    if name == "rotated_a4_groups":
        assert {spec.quantizer.groupsize for spec in plan.linears.values()} == {16}


def test_keys(checkpoints):
    plan = serving_plan(checkpoints["k4"])
    assert not plan.linears and set(plan.keys) == {"layers.0.self_attn", "layers.1.self_attn"}
    keys = plan.keys["layers.0.self_attn"]
    assert (keys.features, keys.head, keys.quantizer.bits) == (16, 8, 4)
    assert keys.keys(2).quantizer == keys.quantizer and keys.queries(4).features == 32
    assert keys.queries(4).size == keys.keys(2).size == (8 if keys.hadamard else 0)


def test_a_mixture_of_experts(tmp_path, monkeypatch):
    """Routed experts share an entry; the shared expert, its gate and the linear attention have their own."""
    from test_quarot import QUAROT, _disk, _original

    # let every expert treat its own input, where the hooks see it, instead of all of them in one batch
    monkeypatch.setattr(SharedRows, "__init__", lambda self, modules: self.__dict__.update(operation=None, products={}))

    _original("qwen3_5_moe_text", dtype=torch.bfloat16).save_pretrained(tmp_path / "source")
    path = _disk(tmp_path / "source", tmp_path / "moe", QUAROT, a_bits=8)
    plan = _check_against_the_loader(path)
    kinds = {name.split(".", 2)[2] for name in plan.linears}
    assert {"mlp.experts.*.gate_proj", "mlp.experts.*.up_proj", "mlp.experts.*.down_proj", "mlp.shared_expert.down_proj",
            "mlp.shared_expert_gate"} <= kinds
    turned = {name.split(".", 2)[2] for name, spec in plan.linears.items() if spec.size}
    assert {"mlp.experts.*.down_proj", "mlp.shared_expert.down_proj"} <= turned
    assert plan.source["wrappers"]["online_hadamard"] > sum(bool(spec.size) for spec in plan.linears.values())


@pytest.fixture(scope="module")
def qwen4(tmp_path_factory):
    """A tiny Qwen4 with a local rotation, W4 and A4."""
    pytest.importorskip("transformers.models.qwen4_moe", reason="needs transformers >= 5.26")
    from _qwen4_models import build_checkpoint
    from test_local_rotation import _config, _run

    root = tmp_path_factory.mktemp("qwen4")
    return Path(_run(build_checkpoint(root / "source"), root / "w4a4", _config(a_bits=4)))


def test_a_local_rotation(qwen4, monkeypatch):
    """The scales, shifts and constants of Qwen4; the token index, the router, the gates and the n-gram layer have none."""
    monkeypatch.setattr(SharedRows, "__init__", lambda self, modules: self.__dict__.update(operation=None, products={}))
    model, _ = load_eval_model(qwen4, dtype=torch.bfloat16)
    plan = _check_against_the_loader(qwen4, model)
    kinds = {name.split(".", 2)[2]: spec for name, spec in plan.linears.items()}
    branch = {"mlp.experts.*.gate_proj", "mlp.experts.*.up_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
              *(f"self_attn.{name}_proj" for name in "qkvo"),
              *(f"linear_attn.{name}" for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"))}
    assert set(kinds) == branch | {"mlp.experts.*.down_proj", "mlp.shared_expert.down_proj"}
    assert all(kinds[name].scale and kinds[name].shift for name in branch)
    assert (kinds["mlp.shared_expert.down_proj"].scale, bool(kinds["mlp.shared_expert.down_proj"].shift)) == (None, True)
    assert kinds["mlp.experts.*.down_proj"] == Spec(32, 32, 1, kinds["mlp.experts.*.down_proj"].quantizer)
    # one constant for every linear with a shift, of every expert
    assert set(plan.offsets) == {name for name, spec in plan.linears.items() if spec.shift}
    assert plan.offsets["layers.0.mlp.experts.*.up_proj"] == 6
    modules = {layer_name(full): module for full, module in model.named_modules() if layer_name(full)}
    for name in plan.offsets:
        for expert, constant in enumerate(plan.offsets_of(name)):
            assert torch.equal(constant, unwrap_weight_module(modules[name.replace("*", str(expert))]).bias)


def test_the_file_of_a_local_rotation(qwen4, tmp_path):
    import shutil

    from auto_quant.algorithms.transforms.rotation.local import STATE_FILE

    path = shutil.copytree(qwen4, tmp_path / "moved")
    plan = serving_plan(path)
    copy = Plan.from_json(json.loads(json.dumps(plan.to_json())))
    assert copy == plan and copy.digest == plan.digest == serving_plan(qwen4).digest  # not where the file is
    assert plan.summary()["offsets"] == sum(plan.offsets.values()) and len(json.dumps(plan.summary())) < 4000
    vllm_serving.check_ranks(plan, 2)
    with pytest.raises(ValueError, match="needs the file"):
        Plan(plan.linears, {})
    data = (path / STATE_FILE).read_bytes()
    (path / STATE_FILE).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    copy = dataclasses.replace(copy, state=dataclasses.replace(copy.state, file=str(path / "." / ".." / "moved" / STATE_FILE)))
    with pytest.raises(RuntimeError, match="changed after the serving plan was made"):
        copy.vector(next(iter(copy.linears.values())).scale)
    (path / STATE_FILE).unlink()
    with pytest.raises((AutoQuantConfigurationError, FileNotFoundError), match="missing"):
        serving_plan(path)


def test_json_and_the_digest(checkpoints):
    for name in ("rotated", "rotated_a8", "k4"):
        plan = serving_plan(checkpoints[name])
        copy = Plan.from_json(json.loads(json.dumps(plan.to_json())))
        assert copy == plan and copy.digest == plan.digest
        assert Plan(dict(reversed(plan.linears.items())), plan.keys, {}).digest == plan.digest
    digests = {serving_plan(checkpoints[name]).digest for name in checkpoints}
    assert len(digests) == len(checkpoints)
    with pytest.raises(ValueError, match="schema"):
        Plan.from_json({"schema": "other"})


def test_names_of_layers():
    assert layer_name("model.language_model.layers.3.mlp.down_proj") == "layers.3.mlp.down_proj"
    assert layer_name("language_model.model.layers.3.self_attn") == "layers.3.self_attn"
    for other in ("lm_head", "model.visual.blocks.0.mlp", "model.visual.layers.0.mlp", "mtp.layers.0.mlp.down_proj"):
        assert layer_name(other) is None


# -- marks ---------------------------------------------------------------------------------------------------------------


def test_quantizers_alone_are_marked_as_well(checkpoints, tmp_path):
    assert serving_method(checkpoints["plain"]) is None and serving_method(checkpoints["earlier"]) is None
    assert serving_method(checkpoints["a4"]) == serving_method(checkpoints["k4"]) == QUANTIZERS_METHOD
    assert serving_method(checkpoints["rotated_a8"]) == serving_method(checkpoints["rotated"]) == ONLINE_HADAMARD_METHOD
    path = write_tiny_checkpoint(tmp_path / "again", seed=1)
    before = (path / "config.json").read_text()
    write_settings(path, {"a_bits": 4})
    assert checkpoint_settings(path)["a_bits"] == 4 and serving_method(path) == QUANTIZERS_METHOD
    write_settings(path, {})  # the next export into the same directory is of another checkpoint
    assert json.loads((path / "config.json").read_text()) == json.loads(before)


# -- what the evaluation asks of vLLM --------------------------------------------------------------------------------------


def _plan(path, rotate=None):
    return vllm_serving.plan_vllm(path, effective_checkpoint_config(str(path), None, rotate))


def test_plans_of_the_evaluation(checkpoints):
    assert _plan(checkpoints["plain"]) is None and vllm_serving.plan_vllm("someone/model", None) is None
    assert _plan(checkpoints["rotated"]).linears == ROTATED
    # the engine reads the mark by itself, so it has to be told that this evaluation does without the transforms
    opted_out = _plan(checkpoints["rotated"], rotate=False)
    assert opted_out is not None and not opted_out
    assert _plan(checkpoints["earlier"], rotate=False) is None


def test_other_rotations_are_refused(tmp_path):
    path = write_tiny_checkpoint(tmp_path / "spin", seed=5)
    (path / "spinquant_config.json").write_text(json.dumps({"online_r4": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="SpinQuant.*--qa-backend hf"):
        _plan(path)
    with pytest.raises(AutoQuantConfigurationError, match="no local checkpoint"):
        serving_plan(tmp_path / "nothing")


def test_ranks_that_cannot_share_a_transform(checkpoints):
    plan = _plan(checkpoints["rotated"])
    for ranks in (1, 2, 4):
        vllm_serving.check_ranks(plan, ranks)
    vllm_serving.check_ranks(None, 7)
    with pytest.raises(ValueError, match="over 5 GPUs is not possible: layers.0"):
        vllm_serving.check_ranks(plan, 5)


def test_engine_arguments(checkpoints, monkeypatch):
    plugin = types.SimpleNamespace(register=lambda: None, AutoQuantConfig=types.SimpleNamespace(method=ONLINE_HADAMARD_METHOD))
    monkeypatch.setattr(vllm_serving.importlib, "import_module", lambda name: plugin)
    plan = _plan(checkpoints["rotated"])
    assert vllm_serving.engine_kwargs(None, {"a": 1}) == {"a": 1}
    kwargs = vllm_serving.engine_kwargs(plan, {"a": 1, "hf_overrides": {"x": 2}})
    section = kwargs["hf_overrides"]["quantization_config"]
    assert kwargs["a"] == 1 and kwargs["hf_overrides"]["x"] == 2 and section["quant_method"] == ONLINE_HADAMARD_METHOD
    assert Plan.from_json(section["plan"]) == plan
    assert vllm_serving.short_overrides(kwargs, plan)["hf_overrides"] == {"x": 2, "quantization_config": f"<plan {plan.digest}>"}
    for taken in ({"quantization": "fp8"}, {"speculative_config": {"model": "m"}}, {"enable_lora": True},
                  {"hf_overrides": {"quantization_config": {}}}):
        with pytest.raises(ValueError, match="cannot be combined"):
            vllm_serving.engine_kwargs(plan, taken)


class _Engine:
    def __init__(self, plan, ranks=2):
        self.reports = [
            {"plan": plan.digest, "verified": True, "sites": [
                {"name": name, "role": role, "kernel": True, "rows": 5}
                for name, role in (("layers.0.mlp.down_proj", "row_parallel"), ("layers.0.mlp.experts", "expert_product"))
            ]} for _ in range(ranks)
        ]

    def collective_rpc(self, method):
        assert method == "auto_quant_report"
        return json.loads(json.dumps(self.reports))

    def run(self, rows, experts):
        for report in self.reports:
            report["sites"][0]["rows"] += rows
            report["sites"][1]["rows"] += experts


def test_the_evidence_of_an_engine():
    plan = Plan({"layers.0.mlp.down_proj": Spec(8, 8, 1, Quantizer(4))}, {})
    engine = _Engine(plan)
    evidence = vllm_serving.EngineEvidence(engine, plan)
    with pytest.raises(RuntimeError, match="processed no rows on rank 0"):
        evidence.finish()
    engine.run(10, 80)
    record = evidence.finish()
    assert record["plan"] == plan.digest and len(record["ranks"]) == 2
    assert record["ranks"][1] == {"operations": 2, "fused_kernels": 2, "rows_per_operation": 10, "expert_rows_per_operation": 80}
    engine.reports[1]["sites"].append({"name": "layers.1.mlp.down_proj", "role": "row_parallel", "kernel": True, "rows": 3})
    evidence.before[1]["sites"].append({"name": "layers.1.mlp.down_proj", "role": "row_parallel", "kernel": True, "rows": 0})
    with pytest.raises(RuntimeError, match="the layers of rank 1 processed different numbers"):
        evidence.finish()


@pytest.mark.parametrize("change", [{"plan": "other"}, {"plan": None, "sites": []}, {"verified": False}])
def test_an_engine_with_another_plan(change):
    plan = Plan({"layers.0.mlp.down_proj": Spec(8, 8)}, {})
    engine = _Engine(plan)
    engine.reports[1].update(change)
    with pytest.raises(RuntimeError, match=r"ranks \[1\]"):
        vllm_serving.EngineEvidence(engine, plan)
    engine = _Engine(plan)
    for report in engine.reports:
        report["sites"] = []
    with pytest.raises(RuntimeError, match="applies none"):
        vllm_serving.EngineEvidence(engine, plan)
