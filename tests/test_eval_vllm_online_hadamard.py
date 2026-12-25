"""QuaRot's online Hadamard transforms in the vLLM accuracy backend, without vLLM or a GPU.

* :func:`eval.vllm_online_hadamard.online_transform` returns the bits the eval
  loader's ``OnlineHadamardLinear`` feeds its linear, in front of a ``down_proj`` and
  across the heads: power-of-two sizes and sizes with another factor (12288 = 12 x 1024
  of Qwen3-8B, 14336 = 28 x 512 of Llama-3-8B, 12 heads), every activation dtype,
  prefill and decode shapes. Each token is transformed on its own. Loaded without the
  ``auto_quant`` package, as in a vLLM worker, the module computes the same bits.
* Orientation and normalization: the transform cancels the offline half in the weight.
  The transposed transform does so only where the factor is symmetric (it is not for 12);
  a missing and a doubled transform and one with another block never do.
* A tiny model with the default rotation, exported: the plan lists exactly the linears
  the loader wraps, each with its transform; the stored weights with the
  transform applied once before each planned GEMM (what the vLLM method does)
  give the loader's logits bit for bit, which are those of the unrotated model;
  without the transforms, with one kind of them, or with them twice, they are another model's.
* Engine requirements, the layer decision, coverage and runtime checks.
* ``eval.qa_vllm``: a checkpoint that needs the transforms gets them, or is refused
  before any worker starts: by engine settings that do not allow them, or for what vLLM
  cannot apply (SpinQuant, quantized activations and K cache, routed experts). The
  plan reaches the worker spec. The worker fails unless the engine transformed
  exactly the planned linears.

Real vLLM layers are exercised in ``test_eval_vllm_online_hadamard_vllm.py``
(CPU, needs vLLM) and the engine in ``test_eval_qa_vllm_gpu.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import stat
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

import eval.qa_vllm as qa_vllm
import eval.vllm_online_hadamard as oh
from eval.qa import QAConfig
from eval.vllm_online_hadamard import (
    METHOD_NAME,
    OVERRIDE_KEY,
    OnlineHadamardPlan,
    check_coverage,
    check_runtime,
    describe_transform,
    engine_kwargs,
    layer_decision,
    logical_names,
    online_hadamard_refusals,
    online_transform,
    plan_online_hadamard,
    sketch_matches,
    transform_sketch,
)
from _tiny_lm import ROTATED_YAML, write_tiny_checkpoint, write_tiny_rotated_checkpoint

REPO = Path(__file__).resolve().parents[1]
#: (features, block): ``down_proj`` inputs, and outputs of 32, 12 and 40 heads.
TRANSFORMS = ((64, 1), (96, 1), (12288, 1), (14336, 1), (4096, 128), (48, 4), (2560, 64))
PACKED = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _inputs(dtype, shape, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g) * torch.logspace(-2, 1, shape[-1])
    flat = x.view(-1, shape[-1])
    flat[0, 7] = 300.0  # an outlier feature
    if flat.shape[0] > 1:
        flat[1] = 0  # an empty token
    return x.to(dtype)


def _loader_input(x: torch.Tensor, block: int = 1) -> torch.Tensor:
    """What the eval loader's wrapper feeds its linear."""
    from auto_quant.algorithms.transforms.rotation.online_hadamard import HadamardInput, OnlineHadamardLinear

    seen = []
    linear = torch.nn.Linear(x.shape[-1], 1, bias=False).to(x.dtype)
    linear.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    transform = HadamardInput(heads=None if block == 1 else x.shape[-1] // block)
    with torch.no_grad():
        OnlineHadamardLinear(linear, transform)(x)
    return seen[0]


# -- the transform ------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("features, block", TRANSFORMS)
def test_transform_is_bit_identical_to_the_loader_wrapper(dtype, features, block):
    for shape, seed in (((5, features), 0), ((2, 3, features), 1), ((1, features), 2)):  # prefill, batched, decode
        x = _inputs(dtype, shape, seed)
        out, ref = online_transform(x, block), _loader_input(x, block)
        assert out.dtype == ref.dtype == dtype and out.shape == ref.shape == x.shape
        assert torch.equal(_bits(out), _bits(ref)), (shape, (out != ref).sum().item())
        assert not torch.equal(out, x)


@pytest.mark.parametrize("features, block", TRANSFORMS)
def test_each_token_is_transformed_on_its_own(features, block):
    x = _inputs(torch.bfloat16, (6, features), 3)
    whole = online_transform(x, block)
    for i in range(x.shape[0]):
        assert torch.equal(_bits(online_transform(x[i:i + 1], block)), _bits(whole[i:i + 1]))
    assert torch.count_nonzero(whole[1]) == 0


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.float().numpy().tobytes()).hexdigest()


def test_a_worker_without_the_package_computes_the_same_bits():
    """The vLLM workers need not import ``auto_quant``: the module loads the transform's file alone."""
    from auto_quant.algorithms.transforms.rotation.hadamard import online_hadamard

    code = """
import hashlib, json, sys

class _NoAutoQuant:
    def find_spec(self, name, path=None, target=None):
        if name == "auto_quant" or name.startswith("auto_quant."):
            raise ImportError("auto_quant is not importable in this interpreter")

sys.meta_path.insert(0, _NoAutoQuant())
import torch
import eval.vllm_online_hadamard as oh

out = []
for features, block in ((64, 1), (96, 1), (12288, 1), (48, 4)):
    x = torch.randn(3, features, generator=torch.Generator().manual_seed(features)).to(torch.bfloat16)
    y = oh.online_transform(x, block)
    out.append({"features": features, "block": block, "sketch": oh.transform_sketch(features, block),
                "digest": hashlib.sha256(y.float().numpy().tobytes()).hexdigest()})
assert not any(name == "auto_quant" or name.startswith("auto_quant.") for name in sys.modules)
print(json.dumps(out))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    alone = json.loads(done.stdout.strip().splitlines()[-1])
    assert len(alone) == 4
    for found in alone:
        features, block = found["features"], found["block"]
        x = torch.randn(3, features, generator=torch.Generator().manual_seed(features)).to(torch.bfloat16)
        assert found["digest"] == _digest(online_hadamard(x, block=block)), (features, block)
        assert found["sketch"] == transform_sketch(features, block)


@pytest.mark.parametrize("features, block", TRANSFORMS)
def test_orientation_and_normalization(features, block):
    """The online half cancels the offline one; the transposed transform only for a symmetric factor."""
    from auto_quant.algorithms.transforms.rotation.hadamard import (
        apply_exact_had_to_linear,
        matmul_hadU,
        rotate_head_inputs,
    )

    info, order = describe_transform(features, block), features // block
    assert info["factor"] * info["power_of_two"] == order
    torch.manual_seed(features)
    linear = torch.nn.Linear(features, 8, bias=False)
    x = torch.randn(4, features)
    with torch.no_grad():
        target = linear(x)
        if block == 1:  # the offline half, as the rotation applies it
            apply_exact_had_to_linear(linear, had_dim=-1, output=False)
        else:
            rotate_head_inputs(linear, order)

        def error(z):
            return float((linear(z) - target).norm() / target.norm())

        assert error(online_transform(x, block)) < 1e-5
        assert error(x) > 0.5  # the transform is missing
        assert error(online_transform(online_transform(x, block), block)) > 0.5  # applied twice
        assert error(online_transform(x, block) * math.sqrt(order)) > 0.5  # not normalized
        if block > 1:
            assert error(online_transform(x)) > 0.5  # over all features instead of across the heads
        transposed = error(matmul_hadU(x, transpose=True, block=block))
    if info["factor_symmetric"]:
        assert transposed < 1e-5
    else:
        assert transposed > 0.5


def test_the_factors_of_the_models():
    assert describe_transform(64)["factor"] == 1 and describe_transform(64)["factor_symmetric"] is True
    for features, block in ((96, 1), (12288, 1), (48, 4)):  # 12288 = 12 x 1024: the down_proj input of Qwen3-8B
        info = describe_transform(features, block)
        assert info["factor"] == 12 and info["factor_symmetric"] is False
    assert describe_transform(12288)["power_of_two"] == 1024
    assert describe_transform(14336)["factor"] == 28
    heads = describe_transform(4096, 128)  # the 32 heads of Qwen3-8B and Llama-3-8B
    assert (heads["features"], heads["block"], heads["factor"], heads["power_of_two"]) == (4096, 128, 1, 32)
    with pytest.raises(ValueError, match="Hadamard"):
        describe_transform(7 * 11)
    with pytest.raises(ValueError, match="Hadamard"):
        describe_transform(14 * 64, 64)


@pytest.mark.parametrize("features, block", [(96, 1), (48, 4)])
def test_the_sketch_pins_the_transform(monkeypatch, features, block):
    good = transform_sketch(features, block)
    assert len(good) == 16 and sketch_matches(good, transform_sketch(features, block))
    assert sketch_matches(good, [v * (1 + 1e-6) for v in good])  # another build's rounding
    assert not sketch_matches(good, good[:-1]) and not sketch_matches([], [])
    hadamard = oh.hadamard_module()
    others = {
        "missing": lambda x, block: x,
        "doubled": lambda x, block: hadamard.transform_rows(hadamard.transform_rows(x, block=block), block=block),
        "transposed": lambda x, block: hadamard.matmul_hadU(x.float(), transpose=True, block=block).to(x.dtype),
        "unnormalized": lambda x, block: hadamard.transform_rows(x, block=block) * math.sqrt(features / block),
        "another block": lambda x, block: hadamard.transform_rows(x, block=8 if block == 1 else 1),
    }
    for name, function in others.items():
        monkeypatch.setattr(oh, "online_transform", function)
        assert not sketch_matches(good, transform_sketch(features, block)), name


@pytest.mark.parametrize("features, block", [(96, 1), (48, 4)])
def test_the_sketch_does_not_depend_on_the_default_device(features, block):
    """An engine builds its model, and records the transforms it computes, with the GPU as the default device."""
    expected = describe_transform(features, block)
    with torch.device("meta"):
        assert describe_transform(features, block) == expected


# -- a model rotated by the real transform --------------------------------------------------------


def _resolved(path, ckpt=None, rotate=None):
    from eval.speed import effective_checkpoint_config

    return effective_checkpoint_config(str(path), ckpt, rotate)


def _with_config(path: Path, text: str, name: str = "config.yaml") -> Path:
    (path / name).write_text(text, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def rotated(tmp_path_factory):
    """``(checkpoint, original model)``: the default rotation, exported (stored weights only); an MLP width of
    96 = 12 x 8 and 12 heads, both with a non-symmetric factor."""
    return write_tiny_rotated_checkpoint(tmp_path_factory.mktemp("oh-rotated") / "quant", seed=5)


DOWN, HEADS = (96, 1), (48, 4)
LINEARS = {f"model.layers.{i}.{name}": kind
           for name, kind in (("self_attn.o_proj", HEADS), ("mlp.down_proj", DOWN)) for i in range(2)}


def _transforms(plan) -> dict:
    return {name: (t["features"], t["block"]) for name, t in plan.linears.items()}


def test_the_plan_is_what_the_loader_wraps(rotated):
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    from eval.model_loader import load_eval_model

    path, _ = rotated
    plan = plan_online_hadamard(path, _resolved(path))
    model, _ = load_eval_model(path, dtype=torch.float32)
    wrapped = {name: module.transform.heads for name, module in model.named_modules()
               if isinstance(module, OnlineHadamardLinear)}
    assert _transforms(plan) == LINEARS
    assert wrapped == {name: 12 if kind == HEADS else None for name, kind in LINEARS.items()}
    assert [(t["factor"], t["factor_symmetric"]) for t in plan.transforms] == [(12, False), (12, False)]
    assert plan.source["online_compensation"] is True and plan.source["cross_head_hadamard"] is True
    assert plan.source["rotation_mode"] == "quarot"
    assert OnlineHadamardPlan.from_json(json.loads(json.dumps(plan.to_json()))) == plan
    summary = plan.summary()
    assert summary["transformed_linears"] == 4
    assert [(t["features"], t["block"], t["linears"]) for t in summary["transforms"]] == [(*HEADS, 2), (*DOWN, 2)]
    assert not any("sketch" in t for t in summary["transforms"])
    with pytest.raises(ValueError, match="schema"):
        OnlineHadamardPlan.from_json({**plan.to_json(), "schema": "other"})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stored_weights_with_the_transforms_reproduce_the_loader(rotated, dtype):
    """What the vLLM method computes (stored weights, the transform once before each planned GEMM)
    against the eval loader's wrappers; missing and doubled transforms as negative controls."""
    from transformers import AutoModelForCausalLM

    from eval.model_loader import load_eval_model

    path, original = rotated
    plan = plan_online_hadamard(path, _resolved(path))
    ids = torch.randint(3, 64, (3, 17), generator=torch.Generator().manual_seed(0))

    def logits(model, times=lambda name: 1):
        gemm_inputs, handles = {}, []
        for name, module in model.named_modules():
            if name in plan.linears:
                block = plan.linears[name]["block"]
                for _ in range(times(name)):
                    handles.append(module.register_forward_pre_hook(
                        lambda m, args, block=block: (online_transform(args[0], block),)))
                handles.append(module.register_forward_pre_hook(
                    lambda m, args, name=name: gemm_inputs.__setitem__(name, args[0].detach().clone())))
        with torch.no_grad():
            out = model(input_ids=ids).logits
        for handle in handles:
            handle.remove()
        return out, gemm_inputs

    loader_model, _ = load_eval_model(path, dtype=dtype)
    seen = {}
    for name, module in loader_model.named_modules():
        if name in plan.linears:  # the wrapper; its inner linear receives the GEMM input
            module.module.register_forward_pre_hook(
                lambda m, args, name=name: seen.__setitem__(name, args[0].detach().clone()))
    with torch.no_grad():
        reference = loader_model(input_ids=ids).logits
    stored = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).eval()  # what vLLM loads
    once, gemm_inputs = logits(stored)
    assert torch.equal(_bits(once), _bits(reference))
    assert gemm_inputs.keys() == seen.keys() == plan.linears.keys()
    for name in plan.linears:
        assert torch.equal(_bits(gemm_inputs[name]), _bits(seen[name])), name

    with torch.no_grad():
        target = original(input_ids=ids).logits.double()

    def error(out):
        return float((out.double() - target).norm() / target.norm())

    preserved = error(reference)
    wrong = {
        "missing": logits(stored, lambda name: 0),
        "missing at down_proj": logits(stored, lambda name: int("o_proj" in name)),
        "missing across the heads": logits(stored, lambda name: int("down_proj" in name)),
        "twice": logits(stored, lambda name: 2),
    }
    errors = {name: error(out) for name, (out, _) in wrong.items()}
    print(f"{dtype}: relative logit error vs the unrotated model: transformed once {preserved:.3e}, {errors}")
    assert preserved < (1e-4 if dtype == torch.float32 else 5e-2)
    assert min(errors.values()) > max(0.1, 10 * preserved)


def test_no_plan_without_the_wrappers(tmp_path):
    plain = write_tiny_checkpoint(tmp_path / "plain", seed=1)
    assert plan_online_hadamard(plain, _resolved(plain)) is None
    offline = _with_config(write_tiny_checkpoint(tmp_path / "offline", seed=2),
                           ROTATED_YAML.replace("online_compensation: true", "online_compensation: false"))
    assert plan_online_hadamard(offline, _resolved(offline)) is None
    online = _with_config(write_tiny_checkpoint(tmp_path / "online", seed=3), ROTATED_YAML)
    assert plan_online_hadamard(online, _resolved(online, rotate=False)) is None  # evaluated unrotated
    # a checkpoint of an earlier release: R4 alone, and no mark in config.json
    plan = plan_online_hadamard(online, _resolved(online))
    assert _transforms(plan) == {f"model.layers.{i}.mlp.down_proj": (64, 1) for i in range(2)}
    assert plan.transforms[0]["factor"] == 1
    heads = _with_config(write_tiny_checkpoint(tmp_path / "heads", seed=3), ROTATED_YAML.replace(
        "online_compensation: true", "online_compensation: false\n    cross_head_hadamard: true"))
    assert _transforms(plan_online_hadamard(heads, _resolved(heads))) == {
        f"model.layers.{i}.self_attn.o_proj": (32, 8) for i in range(2)}
    spin = _with_config(write_tiny_checkpoint(tmp_path / "spin", seed=4), json.dumps({"online_r4": True}),
                        "spinquant_config.json")
    assert plan_online_hadamard(spin, _resolved(spin)) is None


def test_routed_experts_are_refused(tmp_path):
    """vLLM's fused expert kernels have no place for a transform in front of the experts' ``down_proj``."""
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=4, num_experts_per_tok=2)
    path = tmp_path / "moe"
    config.save_pretrained(path)
    _with_config(path, ROTATED_YAML)
    with pytest.raises(ValueError, match="cannot evaluate .*experts.*--qa-backend hf"):
        plan_online_hadamard(path, _resolved(path))


# -- engine requirements and checks ---------------------------------------------------------------


def test_engine_requirements():
    assert online_hadamard_refusals(QAConfig(backend="vllm", num_gpus=1, enforce_eager=True)) == []
    assert online_hadamard_refusals(QAConfig(backend="vllm", enforce_eager=True, tp_size=1)) == []
    assert "enforce-eager" in online_hadamard_refusals(QAConfig(backend="vllm", num_gpus=1))[0]
    # GPUs still to be resolved: an engine over all visible GPUs may be tensor-parallel
    assert "tp-size 1" in online_hadamard_refusals(QAConfig(backend="vllm", enforce_eager=True))[0]
    assert "tp-size 1" in online_hadamard_refusals(QAConfig(backend="vllm", num_gpus=2, enforce_eager=True))[0]
    assert online_hadamard_refusals(QAConfig(backend="vllm", num_gpus=2, tp_size=1, enforce_eager=True)) == []
    harness = QAConfig(backend="vllm", num_gpus=2, dp_size=2, dp_mode="harness", enforce_eager=True)
    assert "replicas" in online_hadamard_refusals(harness)[0]
    clash = QAConfig(backend="vllm", num_gpus=1, enforce_eager=True, engine_args={"quantization": "fp8"})
    assert "replace the transform method" in online_hadamard_refusals(clash)[0]
    # --qa-vllm-arg engine arguments override the flags, so they count
    assert online_hadamard_refusals(QAConfig(backend="vllm", num_gpus=1, engine_args={"enforce_eager": True})) == []
    lazy = QAConfig(backend="vllm", num_gpus=1, enforce_eager=True, engine_args={"enforce_eager": False})
    assert "enforce-eager" in online_hadamard_refusals(lazy)[0]
    split = QAConfig(backend="vllm", num_gpus=1, enforce_eager=True, engine_args={"tensor_parallel_size": 2})
    assert "tp-size 1" in online_hadamard_refusals(split)[0]
    staged = QAConfig(backend="vllm", num_gpus=1, enforce_eager=True, engine_args={"pipeline_parallel_size": 2})
    assert "pipeline" in online_hadamard_refusals(staged)[0]


O_PROJ, DOWN_PROJ = "model.layers.0.self_attn.o_proj", "model.layers.0.mlp.down_proj"


def _plan(linears=None) -> OnlineHadamardPlan:
    return OnlineHadamardPlan.of(linears or {O_PROJ: HEADS, DOWN_PROJ: DOWN})


def test_engine_kwargs_carry_the_plan():
    from auto_quant.algorithms.transforms.rotation.record import ONLINE_HADAMARD_METHOD

    plan = _plan()
    kwargs = engine_kwargs({"pretrained": "m", "hf_overrides": {"x": 1}}, plan, "/w/replica0.hadamard")
    assert kwargs["quantization"] == METHOD_NAME and kwargs["hf_overrides"]["x"] == 1 and kwargs["pretrained"] == "m"
    section = json.loads(json.dumps(kwargs["hf_overrides"]["quantization_config"]))
    # vLLM wants the method of the checkpoint's config.json and of the argument to be one: the mark's
    assert section["quant_method"] == METHOD_NAME == ONLINE_HADAMARD_METHOD
    assert OnlineHadamardPlan.from_json(section["plan"]) == plan
    assert section["record_prefix"] == "/w/replica0.hadamard"


def test_the_layer_decision():
    plan = _plan()
    assert logical_names("model.layers.0.mlp.gate_up_proj", PACKED) == [
        "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"]
    assert logical_names(DOWN_PROJ, PACKED) == [DOWN_PROJ]
    assert layer_decision(plan, DOWN_PROJ, PACKED, tp_size=1, input_size=96) == 1
    assert layer_decision(plan, O_PROJ, PACKED, tp_size=1, input_size=48) == 4
    for prefix in ("model.layers.0.mlp.gate_up_proj", "model.layers.0.self_attn.qkv_proj",
                   "model.layers.1.self_attn.o_proj", "model.layers.1.mlp.down_proj", "lm_head"):
        assert layer_decision(plan, prefix, PACKED, tp_size=4, input_size=48) is None
    for prefix in (O_PROJ, DOWN_PROJ):
        with pytest.raises(ValueError, match="tensor parallel size 1, got 2"):
            layer_decision(plan, prefix, PACKED, tp_size=2, input_size=96)
    with pytest.raises(ValueError, match="48 input features, the plan transforms 96"):  # a shard of the features
        layer_decision(plan, DOWN_PROJ, PACKED, tp_size=1, input_size=48)
    gate, up = "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"
    with pytest.raises(ValueError, match="cannot be both transformed and not"):
        layer_decision(_plan({gate: DOWN}), "model.layers.0.mlp.gate_up_proj", PACKED, tp_size=1, input_size=96)
    with pytest.raises(ValueError, match="transforms differ"):
        layer_decision(_plan({gate: DOWN, up: (96, 8)}), "model.layers.0.mlp.gate_up_proj", PACKED,
                       tp_size=1, input_size=96)


def _layer(prefix, kind=None, logical=None, *, layer="RowParallelLinear", tp_size=1):
    """What the plugin records of a layer; ``kind``: its (features, block), ``None`` for a plain one."""
    features, block = kind or (96, None)
    return {"prefix": prefix, "kind": layer, "logical": logical or [prefix], "block": block, "tp_size": tp_size,
            "input_size": features}


def _inventory(layers, kinds=(HEADS, DOWN)):
    return {"pid": 1, "method": METHOD_NAME, "transforms": [describe_transform(*kind) for kind in kinds],
            "layers": layers}


def test_coverage_must_be_exact():
    plan = _plan()
    layers = [_layer(O_PROJ, HEADS), _layer(DOWN_PROJ, DOWN),
              _layer("l0.gate_up_proj", None, ["l0.gate_proj", "l0.up_proj"], layer="MergedColumnParallelLinear"),
              _layer("lm_head")]
    evidence = check_coverage(plan, _inventory(layers))
    assert evidence["coverage"] == "exact" and evidence["vllm_layers_transformed"] == 2
    assert evidence["vllm_layers_plain"] == 2 and evidence["planned_linears"] == 2
    assert evidence["layer_kinds"] == ["RowParallelLinear"] and evidence["tensor_parallel_sizes"] == [1]
    with pytest.raises(RuntimeError, match="1 missing"):
        check_coverage(plan, _inventory([layers[0], _layer(DOWN_PROJ)]))
    with pytest.raises(RuntimeError, match="1 unexpected"):
        check_coverage(plan, _inventory(layers[:2] + [_layer("lm_head", DOWN)]))
    with pytest.raises(RuntimeError, match="two vLLM layers"):
        check_coverage(plan, _inventory(layers + [_layer("x", DOWN, [DOWN_PROJ])]))
    with pytest.raises(RuntimeError, match="no layer inventory"):
        check_coverage(plan, None)
    for wrong in (_layer(DOWN_PROJ, DOWN, tp_size=2), _layer(DOWN_PROJ, (48, 1)), _layer(DOWN_PROJ, (96, 8))):
        with pytest.raises(RuntimeError, match="sharded or have another transform"):
            check_coverage(plan, _inventory([layers[0], wrong]))
    # the engine process must compute the loader's transforms, all of them
    other = _inventory(layers)
    other["transforms"][1]["sketch"] = [2 * v for v in other["transforms"][1]["sketch"]]
    with pytest.raises(RuntimeError, match="computes another transform.*96 features in blocks of 1 "):
        check_coverage(plan, other)
    with pytest.raises(RuntimeError, match="computes another transform.*48 features in blocks of 4 "):
        check_coverage(plan, _inventory(layers, kinds=(DOWN,)))


def test_runtime_counters_must_show_every_layer_transforming():
    inventory = {"layers": [_layer("a", HEADS), _layer("b", DOWN), _layer("c")]}
    before = {"calls": {"a": 2, "b": 2}, "tokens": {"a": 10, "b": 10}}
    after = {"pid": 5, "written_at": 1.0, "calls": {"a": 7, "b": 7}, "tokens": {"a": 110, "b": 110}}
    evidence = check_runtime(inventory, before, after)
    assert evidence["tokens_per_layer"] == 100 and evidence["layers"] == 2 and evidence["transforms_per_gemm"] == 1
    assert check_runtime(inventory, None, after)["tokens_per_layer"] == 110
    with pytest.raises(RuntimeError, match="no online-Hadamard counters"):
        check_runtime(inventory, before, None)
    with pytest.raises(RuntimeError, match="transformed no token"):
        check_runtime(inventory, before, {**after, "calls": {"a": 7, "b": 2}, "tokens": {"a": 110, "b": 10}})
    with pytest.raises(RuntimeError, match="different token counts"):
        check_runtime(inventory, before, {**after, "tokens": {"a": 110, "b": 100}})


# -- eval.qa_vllm ---------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _probe_passes(monkeypatch):
    monkeypatch.setattr(qa_vllm, "probe_python", lambda python, env, *a, **k: None)
    monkeypatch.setattr(qa_vllm, "_RESOLVED", {})


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("oh-qa")
    return {
        "plain": write_tiny_checkpoint(root / "plain", seed=1),
        "online": write_tiny_rotated_checkpoint(root / "online", seed=2)[0],
        "earlier": _with_config(write_tiny_checkpoint(root / "earlier", seed=2), ROTATED_YAML),
        "online_a4": _with_config(write_tiny_checkpoint(root / "online_a4", seed=3),
                                  ROTATED_YAML.replace("bits: 16", "bits: 3\n  a_bits: 4")),
        "online_k4": _with_config(write_tiny_checkpoint(root / "online_k4", seed=3),
                                  ROTATED_YAML.replace("bits: 16", "bits: 3\n  k_bits: 4")),
        "a4": _with_config(write_tiny_checkpoint(root / "a4", seed=4), "quant:\n  bits: 3\n  a_bits: 4\n"),
        "spin": _with_config(write_tiny_checkpoint(root / "spin", seed=5), json.dumps({"online_r4": True}),
                             "spinquant_config.json"),
    }


@pytest.mark.parametrize("name, planned", [("online", LINEARS),
                                           ("earlier", {f"model.layers.{i}.mlp.down_proj": (64, 1) for i in range(2)})])
def test_a_checkpoint_that_needs_the_transforms_gets_them(name, planned, checkpoints):
    cfg, path = QAConfig(backend="vllm", num_gpus=1, enforce_eager=True), checkpoints[name]
    qa_vllm.check_vllm_qa_support(path, _resolved(path))
    assert _transforms(qa_vllm.plan_vllm_online_hadamard(path, _resolved(path), cfg)) == planned
    assert qa_vllm.plan_vllm_online_hadamard(path, _resolved(path, rotate=False), cfg) is None


def test_other_wrappers_are_refused(checkpoints):
    for name, needs in (("a4", "activation quantization"), ("online_a4", "it needs activation quantization"),
                        ("online_k4", "it needs K cache quantization"), ("spin", "SpinQuant")):
        with pytest.raises(ValueError, match=f"cannot evaluate .*{needs}"):
            qa_vllm.check_vllm_qa_support(checkpoints[name], _resolved(checkpoints[name]))


def test_nothing_changes_for_a_checkpoint_without_the_transforms(checkpoints):
    path = checkpoints["plain"]
    qa_vllm.check_vllm_qa_support(path, _resolved(path))
    # neither eager execution nor one GPU per engine is asked for
    assert qa_vllm.plan_vllm_online_hadamard(path, _resolved(path), QAConfig(backend="vllm", num_gpus=2)) is None


def test_engine_requirements_are_checked_when_planning(checkpoints):
    path = checkpoints["online"]
    resolved = _resolved(path)
    with pytest.raises(ValueError, match="cannot apply the online Hadamard .*enforce-eager.*--qa-backend hf"):
        qa_vllm.plan_vllm_online_hadamard(path, resolved, QAConfig(backend="vllm", num_gpus=1))
    with pytest.raises(ValueError, match="tp-size 1"):
        qa_vllm.plan_vllm_online_hadamard(path, resolved, QAConfig(backend="vllm", num_gpus=2, enforce_eager=True))


def test_run_vllm_qa_refuses_before_any_worker_starts(checkpoints, tmp_path, monkeypatch):
    def _no_launch(*args, **kwargs):
        raise AssertionError("a worker was started")

    monkeypatch.setattr(qa_vllm.subprocess, "Popen", _no_launch)
    with pytest.raises(ValueError, match="enforce-eager"):
        qa_vllm.run_vllm_qa(checkpoints["online"], QAConfig(backend="vllm", device_type="cpu"), tasks=["piqa"],
                            work_dir=tmp_path / "a")
    with pytest.raises(ValueError, match="activation quantization"):
        qa_vllm.run_vllm_qa(checkpoints["online_a4"], QAConfig(backend="vllm", device_type="cpu", enforce_eager=True),
                            tasks=["piqa"], work_dir=tmp_path / "b")


def _capturing_worker(tmp_path: Path) -> str:
    """A worker interpreter that saves its spec and fails (``python -m eval.qa_vllm_worker <spec>``)."""
    path = tmp_path / "capture.sh"
    path.write_text(f'#!/bin/sh\ncp "$3" "{tmp_path}/spec.json"\nexit 3\n', encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.mark.parametrize("name, planned", [("online", True), ("plain", False)])
def test_the_plan_reaches_the_worker_spec_only_for_a_checkpoint_that_needs_it(name, planned, checkpoints, tmp_path):
    cfg = QAConfig(backend="vllm", device_type="cpu", python=_capturing_worker(tmp_path), enforce_eager=True,
                   timeout_s=60)
    with pytest.raises(qa_vllm.QABackendError, match="exited with 3"):
        qa_vllm.run_vllm_qa(checkpoints[name], cfg, tasks=["piqa"], work_dir=tmp_path / "w")
    spec = json.loads((tmp_path / "spec.json").read_text(encoding="utf-8"))
    # the method and its payload are added by the worker, next to the engine it builds
    assert "quantization" not in spec["adapter"] and "hf_overrides" not in spec["adapter"]
    assert spec["adapter"]["enforce_eager"] is True and spec["adapter"]["tensor_parallel_size"] == 1
    if planned:
        assert _transforms(OnlineHadamardPlan.from_json(spec["online_hadamard"]["plan"])) == LINEARS
    else:
        assert "online_hadamard" not in spec


def test_the_runner_checks_the_engine_requirements_before_any_phase(checkpoints, monkeypatch):
    import eval.runner as runner

    monkeypatch.setattr(qa_vllm, "resolve_worker_python", lambda cfg: ("python", "test"))
    targets = [(str(checkpoints["online"]), None, None)]
    with pytest.raises(ValueError, match="enforce-eager"):
        runner._check_vllm_targets(targets, QAConfig(backend="vllm", device_type="cpu"))
    runner._check_vllm_targets(targets, QAConfig(backend="vllm", device_type="cpu", enforce_eager=True))


# -- the worker's checks --------------------------------------------------------------------------


def _engine(tmp_path, monkeypatch, plan):
    """The worker-side object, with the vLLM plugin replaced by an empty module (no vLLM here)."""
    from eval.qa_vllm_worker import OnlineHadamardEngine

    monkeypatch.setitem(sys.modules, "eval.vllm_online_hadamard_plugin", types.ModuleType("plugin"))
    monkeypatch.setattr(OnlineHadamardEngine, "SETTLE_S", 0.0)
    return OnlineHadamardEngine({"plan": plan.to_json()}, tmp_path / "replica0.hadamard")


def test_the_worker_accepts_an_engine_that_transformed_the_planned_linears(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch, _plan())
    stale = oh.inventory_path(engine.record_prefix)
    stale.write_text("{}", encoding="utf-8")
    kwargs = engine.engine_kwargs({"pretrained": "m"})
    assert kwargs["quantization"] == METHOD_NAME and not stale.exists()  # an earlier run's files are not evidence
    layers = [_layer(O_PROJ, HEADS), _layer(DOWN_PROJ, DOWN), _layer("lm_head")]
    oh.write_json_atomic(oh.inventory_path(engine.record_prefix), _inventory(layers))
    record = engine.check_engine()
    assert record["coverage"]["coverage"] == "exact" and record["plan"]["transformed_linears"] == 2
    counters = {"pid": 9, "written_at": 2.0, "calls": {O_PROJ: 3, DOWN_PROJ: 3}, "tokens": {O_PROJ: 40, DOWN_PROJ: 40}}
    oh.write_json_atomic(oh.runtime_path(engine.record_prefix), counters)
    assert engine.check_tasks()["runtime"]["tokens_per_layer"] == 40


def test_the_worker_rejects_an_engine_without_the_transforms(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch, _plan())
    engine.engine_kwargs({})
    with pytest.raises(RuntimeError, match="no layer inventory"):  # the method was never asked for a layer
        engine.check_engine()
    oh.write_json_atomic(oh.inventory_path(engine.record_prefix), _inventory([_layer(O_PROJ), _layer(DOWN_PROJ)]))
    with pytest.raises(RuntimeError, match="2 missing"):
        engine.check_engine()
    oh.write_json_atomic(oh.inventory_path(engine.record_prefix),
                         _inventory([_layer(O_PROJ, HEADS), _layer(DOWN_PROJ, DOWN)]))
    engine.check_engine()
    with pytest.raises(RuntimeError, match="no online-Hadamard counters"):  # built, but never ran
        engine.check_tasks()


def test_the_engine_description_keeps_a_digest_of_the_plan():
    from eval.qa_vllm_worker import _short_overrides

    payload = oh.engine_payload(_plan(), "/w/replica0.hadamard")
    engine = {"quantization": METHOD_NAME, "model_args": {"hf_overrides": {OVERRIDE_KEY: payload, "x": 1}}}
    short = _short_overrides(engine)["model_args"]["hf_overrides"]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    assert short["x"] == 1 and short[OVERRIDE_KEY] == f"<plan, sha256 {digest}>"
    assert _short_overrides({"model_args": {}}) == {"model_args": {}}
