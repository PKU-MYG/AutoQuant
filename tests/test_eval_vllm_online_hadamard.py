"""The online Hadamard of the vLLM accuracy backend, without vLLM or a GPU.

* :func:`eval.vllm_online_hadamard.online_transform` returns the bits the eval
  loader's ``OnlineHadamardLinear`` feeds its linear: power-of-two widths and
  widths with another factor (96 = 12 x 8, 12288 = 12 x 1024 of Qwen3-8B,
  14336 = 28 x 512 of Llama-3-8B), every activation dtype, prefill and decode
  shapes. Each token is transformed on its own. Loaded without the
  ``auto_quant`` package, as in a vLLM worker, the module computes the same bits.
* Orientation and normalization: the transform cancels the offline half
  (``apply_exact_had_to_linear``). The transposed transform does so only where
  the factor is symmetric (it is not for 96 and 12288); a missing and a doubled
  transform never do.
* A tiny model rotated by the real transform with ``online_compensation``: the
  plan lists exactly the linears the loader wraps; the stored weights with the
  transform applied once before each planned GEMM (what the vLLM method does)
  give the loader's logits bit for bit, which are those of the unrotated model;
  without the transform, or with it twice, they are another model's.
* Engine requirements, the layer decision, coverage and runtime checks.
* ``eval.qa_vllm``: the transform is opt-in; without the flag the checkpoint is
  refused as before; with it SpinQuant and activation quantization are still
  refused, the engine requirements are checked before any worker starts and the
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
WIDTHS = (64, 96, 12288, 14336)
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


def _loader_input(x: torch.Tensor) -> torch.Tensor:
    """What the eval loader's wrapper feeds its linear."""
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear

    seen = []
    linear = torch.nn.Linear(x.shape[-1], 1, bias=False).to(x.dtype)
    linear.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    with torch.no_grad():
        OnlineHadamardLinear(linear)(x)
    return seen[0]


# -- the transform ------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("width", WIDTHS)
def test_transform_is_bit_identical_to_the_loader_wrapper(dtype, width):
    for shape, seed in (((5, width), 0), ((2, 3, width), 1), ((1, width), 2)):  # prefill, batched, decode
        x = _inputs(dtype, shape, seed)
        out, ref = online_transform(x), _loader_input(x)
        assert out.dtype == ref.dtype == dtype and out.shape == ref.shape == x.shape
        assert torch.equal(_bits(out), _bits(ref)), (shape, (out != ref).sum().item())
        assert not torch.equal(out, x)


@pytest.mark.parametrize("width", WIDTHS)
def test_each_token_is_transformed_on_its_own(width):
    x = _inputs(torch.bfloat16, (6, width), 3)
    whole = online_transform(x)
    for i in range(x.shape[0]):
        assert torch.equal(_bits(online_transform(x[i:i + 1])), _bits(whole[i:i + 1]))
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

out = {}
for width in (64, 96, 12288):
    x = torch.randn(3, width, generator=torch.Generator().manual_seed(width)).to(torch.bfloat16)
    y = oh.online_transform(x)
    out[str(width)] = {"digest": hashlib.sha256(y.float().numpy().tobytes()).hexdigest(),
                       "sketch": oh.transform_sketch(width)}
assert not any(name == "auto_quant" or name.startswith("auto_quant.") for name in sys.modules)
print(json.dumps(out))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    alone = json.loads(done.stdout.strip().splitlines()[-1])
    for width in (64, 96, 12288):
        x = torch.randn(3, width, generator=torch.Generator().manual_seed(width)).to(torch.bfloat16)
        assert alone[str(width)]["digest"] == _digest(online_hadamard(x)), width
        assert alone[str(width)]["sketch"] == transform_sketch(width)


@pytest.mark.parametrize("width", WIDTHS)
def test_orientation_and_normalization(width):
    """The online half cancels the offline one; the transposed transform only for a symmetric factor."""
    from auto_quant.algorithms.transforms.rotation.hadamard import apply_exact_had_to_linear, matmul_hadU

    info = describe_transform(width)
    assert info["factor"] * info["power_of_two"] == width
    torch.manual_seed(width)
    linear = torch.nn.Linear(width, 8, bias=False)
    x = torch.randn(4, width)
    with torch.no_grad():
        target = linear(x)
        apply_exact_had_to_linear(linear, had_dim=-1, output=False)  # the offline half, as the rotation applies it

        def error(z):
            return float((linear(z) - target).norm() / target.norm())

        assert error(online_transform(x)) < 1e-5
        assert error(x) > 0.5  # the transform is missing
        assert error(online_transform(online_transform(x))) > 0.5  # applied twice
        assert error(online_transform(x) * math.sqrt(width)) > 0.5  # not normalized
        transposed = error(matmul_hadU(x, transpose=True))
    if info["factor_symmetric"]:
        assert transposed < 1e-5
    else:
        assert transposed > 0.5


def test_the_factor_of_the_model_widths():
    assert describe_transform(64)["factor"] == 1 and describe_transform(64)["factor_symmetric"] is True
    for width in (96, 12288):  # 12288 = 12 x 1024: the down_proj input of Qwen3-8B
        info = describe_transform(width)
        assert info["factor"] == 12 and info["factor_symmetric"] is False
    assert describe_transform(12288)["power_of_two"] == 1024
    assert describe_transform(14336)["factor"] == 28
    with pytest.raises(ValueError, match="Hadamard"):
        describe_transform(7 * 11)


def test_the_sketch_pins_the_transform(monkeypatch):
    width = 96
    good = transform_sketch(width)
    assert len(good) == 16 and sketch_matches(good, transform_sketch(width))
    assert sketch_matches(good, [v * (1 + 1e-6) for v in good])  # another build's rounding
    assert not sketch_matches(good, good[:-1]) and not sketch_matches([], [])
    hadamard = oh.hadamard_module()
    others = {
        "missing": lambda x: x,
        "doubled": lambda x: hadamard.online_hadamard(hadamard.online_hadamard(x)),
        "transposed": lambda x: hadamard.matmul_hadU(x.float(), transpose=True).to(x.dtype),
        "unnormalized": lambda x: hadamard.online_hadamard(x) * math.sqrt(width),
    }
    for name, function in others.items():
        monkeypatch.setattr(oh, "online_transform", function)
        assert not sketch_matches(good, transform_sketch(width)), name


# -- a model rotated by the real transform --------------------------------------------------------


def _resolved(path, ckpt=None, rotate=None):
    from eval.speed import effective_checkpoint_config

    return effective_checkpoint_config(str(path), ckpt, rotate)


def _with_config(path: Path, text: str, name: str = "config.yaml") -> Path:
    (path / name).write_text(text, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def rotated(tmp_path_factory):
    """``(checkpoint, original model)``: MLP width 96 = 12 x 8 (a non-symmetric factor), rotated with
    the paired down_proj Hadamard and saved as the exporter does (stored weights only)."""
    return write_tiny_rotated_checkpoint(tmp_path_factory.mktemp("oh-rotated") / "quant", seed=5)


def test_the_plan_is_what_the_loader_wraps(rotated):
    from auto_quant.algorithms.transforms.rotation.online_hadamard import OnlineHadamardLinear
    from eval.model_loader import load_eval_model

    path, _ = rotated
    plan = plan_online_hadamard(path, _resolved(path))
    model, _ = load_eval_model(path, dtype=torch.float32)
    wrapped = sorted(name for name, module in model.named_modules() if isinstance(module, OnlineHadamardLinear))
    assert list(plan.linears) == wrapped == [f"model.layers.{i}.mlp.down_proj" for i in range(2)]
    assert plan.width == 96 and plan.transform["factor"] == 12 and plan.transform["factor_symmetric"] is False
    assert plan.source["online_compensation"] is True and plan.source["rotation_mode"] == "quarot"
    assert OnlineHadamardPlan.from_json(json.loads(json.dumps(plan.to_json()))) == plan
    summary = plan.summary()
    assert summary["transformed_linears"] == 2 and summary["width"] == 96 and "sketch" not in summary["transform"]
    with pytest.raises(ValueError, match="schema"):
        OnlineHadamardPlan.from_json({**plan.to_json(), "schema": "other"})


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stored_weights_with_the_transform_reproduce_the_loader(rotated, dtype):
    """What the vLLM method computes (stored weights, the transform once before each planned GEMM)
    against the eval loader's wrappers; a missing and a doubled transform as negative controls."""
    from transformers import AutoModelForCausalLM

    from eval.model_loader import load_eval_model

    path, original = rotated
    plan = plan_online_hadamard(path, _resolved(path))
    ids = torch.randint(3, 64, (3, 17), generator=torch.Generator().manual_seed(0))

    def logits(model, transforms=0):
        gemm_inputs, handles = {}, []
        for name, module in model.named_modules():
            if name in plan.linears:
                for _ in range(transforms):
                    handles.append(module.register_forward_pre_hook(lambda m, args: (online_transform(args[0]),)))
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
    once, gemm_inputs = logits(stored, transforms=1)
    assert torch.equal(_bits(once), _bits(reference))
    assert sorted(gemm_inputs) == sorted(seen) == list(plan.linears)
    for name in plan.linears:
        assert torch.equal(_bits(gemm_inputs[name]), _bits(seen[name])), name

    with torch.no_grad():
        target = original(input_ids=ids).logits.double()

    def error(out):
        return float((out.double() - target).norm() / target.norm())

    preserved, missing, doubled = error(reference), error(logits(stored)[0]), error(logits(stored, transforms=2)[0])
    print(f"{dtype}: relative logit error vs the unrotated model: transform once {preserved:.3e}, "
          f"missing {missing:.3e}, twice {doubled:.3e}")
    assert preserved < (1e-4 if dtype == torch.float32 else 5e-2)
    assert missing > 0.3 and doubled > 0.3 and min(missing, doubled) > 10 * preserved


def test_no_plan_without_the_wrapper(tmp_path):
    plain = write_tiny_checkpoint(tmp_path / "plain", seed=1)
    assert plan_online_hadamard(plain, _resolved(plain)) is None
    offline = _with_config(write_tiny_checkpoint(tmp_path / "offline", seed=2),
                           ROTATED_YAML.replace("online_compensation: true", "online_compensation: false"))
    assert plan_online_hadamard(offline, _resolved(offline)) is None
    online = _with_config(write_tiny_checkpoint(tmp_path / "online", seed=3), ROTATED_YAML)
    assert plan_online_hadamard(online, _resolved(online, rotate=False)) is None  # evaluated unrotated
    plan = plan_online_hadamard(online, _resolved(online))
    assert plan.width == 64 and len(plan.linears) == 2 and plan.transform["factor"] == 1
    spin = _with_config(write_tiny_checkpoint(tmp_path / "spin", seed=4), json.dumps({"online_r4": True}),
                        "spinquant_config.json")
    assert plan_online_hadamard(spin, _resolved(spin)) is None


# -- engine requirements and checks ---------------------------------------------------------------


def test_engine_requirements():
    ok = QAConfig(backend="vllm", num_gpus=1, enforce_eager=True, online_hadamard=True)
    assert online_hadamard_refusals(ok) == []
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


def _plan(names=("l.mlp.down_proj",), width=96) -> OnlineHadamardPlan:
    return OnlineHadamardPlan(linears=tuple(names), width=width, transform=describe_transform(width))


def test_engine_kwargs_carry_the_plan():
    plan = _plan()
    kwargs = engine_kwargs({"pretrained": "m", "hf_overrides": {"x": 1}}, plan, "/w/replica0.hadamard")
    assert kwargs["quantization"] == METHOD_NAME and kwargs["hf_overrides"]["x"] == 1 and kwargs["pretrained"] == "m"
    payload = json.loads(kwargs["hf_overrides"][OVERRIDE_KEY])
    assert OnlineHadamardPlan.from_json(payload["plan"]) == plan
    assert payload["record_prefix"] == "/w/replica0.hadamard"


def test_the_layer_decision():
    plan = _plan(("model.layers.0.mlp.down_proj",))
    assert logical_names("model.layers.0.mlp.gate_up_proj", PACKED) == [
        "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"]
    assert logical_names("model.layers.0.mlp.down_proj", PACKED) == ["model.layers.0.mlp.down_proj"]
    assert layer_decision(plan, "model.layers.0.mlp.down_proj", PACKED, tp_size=1, input_size=96) is True
    for prefix in ("model.layers.0.mlp.gate_up_proj", "model.layers.0.self_attn.qkv_proj",
                   "model.layers.0.self_attn.o_proj", "model.layers.1.mlp.down_proj", "lm_head"):
        assert layer_decision(plan, prefix, PACKED, tp_size=4, input_size=48) is False
    with pytest.raises(ValueError, match="tensor parallel size 1, got 2"):
        layer_decision(plan, "model.layers.0.mlp.down_proj", PACKED, tp_size=2, input_size=96)
    with pytest.raises(ValueError, match="48 input features, the plan transforms 96"):  # a shard of the features
        layer_decision(plan, "model.layers.0.mlp.down_proj", PACKED, tp_size=1, input_size=48)
    fused = _plan(("model.layers.0.mlp.gate_proj",))
    with pytest.raises(ValueError, match="cannot be both transformed and not"):
        layer_decision(fused, "model.layers.0.mlp.gate_up_proj", PACKED, tp_size=1, input_size=96)


def _layer(prefix, logical, transformed, kind="RowParallelLinear", tp_size=1, input_size=96):
    return {"prefix": prefix, "kind": kind, "logical": logical, "transformed": transformed, "tp_size": tp_size,
            "input_size": input_size}


def _inventory(layers, width=96):
    return {"pid": 1, "method": METHOD_NAME, "transform": describe_transform(width), "layers": layers}


def test_coverage_must_be_exact():
    plan = _plan(("l0.down_proj", "l1.down_proj"))
    layers = [_layer("l0.down_proj", ["l0.down_proj"], True), _layer("l1.down_proj", ["l1.down_proj"], True),
              _layer("l0.gate_up_proj", ["l0.gate_proj", "l0.up_proj"], False, "MergedColumnParallelLinear"),
              _layer("lm_head", ["lm_head"], False)]
    evidence = check_coverage(plan, _inventory(layers))
    assert evidence["coverage"] == "exact" and evidence["vllm_layers_transformed"] == 2
    assert evidence["vllm_layers_plain"] == 2 and evidence["planned_linears"] == 2 and evidence["width"] == 96
    assert evidence["layer_kinds"] == ["RowParallelLinear"] and evidence["tensor_parallel_sizes"] == [1]
    with pytest.raises(RuntimeError, match="1 missing"):
        check_coverage(plan, _inventory([layers[0], _layer("l1.down_proj", ["l1.down_proj"], False)]))
    with pytest.raises(RuntimeError, match="1 unexpected"):
        check_coverage(plan, _inventory(layers[:2] + [_layer("lm_head", ["lm_head"], True)]))
    with pytest.raises(RuntimeError, match="two vLLM layers"):
        check_coverage(plan, _inventory(layers + [_layer("x", ["l0.down_proj"], True)]))
    with pytest.raises(RuntimeError, match="no layer inventory"):
        check_coverage(plan, None)
    with pytest.raises(RuntimeError, match="sharded or have another width"):
        check_coverage(plan, _inventory([layers[0], _layer("l1.down_proj", ["l1.down_proj"], True, tp_size=2)]))
    with pytest.raises(RuntimeError, match="sharded or have another width"):
        check_coverage(plan, _inventory([layers[0], _layer("l1.down_proj", ["l1.down_proj"], True, input_size=48)]))
    # the engine process must compute the loader's transform
    other = _inventory(layers)
    other["transform"] = {**other["transform"], "sketch": [2 * v for v in other["transform"]["sketch"]]}
    with pytest.raises(RuntimeError, match="computes another transform"):
        check_coverage(plan, other)
    with pytest.raises(RuntimeError, match="computes another transform"):
        check_coverage(plan, {**_inventory(layers), "transform": {}})


def test_runtime_counters_must_show_every_layer_transforming():
    inventory = {"layers": [_layer("a", ["a"], True), _layer("b", ["b"], True), _layer("c", ["c"], False)]}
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
        "online": _with_config(write_tiny_checkpoint(root / "online", seed=2), ROTATED_YAML),
        "online_a4": _with_config(write_tiny_checkpoint(root / "online_a4", seed=3),
                                  ROTATED_YAML.replace("bits: 16", "bits: 3\n  a_bits: 4")),
        "a4": _with_config(write_tiny_checkpoint(root / "a4", seed=4), "quant:\n  bits: 3\n  a_bits: 4\n"),
        "spin": _with_config(write_tiny_checkpoint(root / "spin", seed=5), json.dumps({"online_r4": True}),
                             "spinquant_config.json"),
    }


OPT_IN = dict(backend="vllm", num_gpus=1, enforce_eager=True, online_hadamard=True)


def test_the_flag_reaches_the_configuration():
    from eval.__main__ import _parse_args, build_qa_config

    base = ["--quant-model", "q", "--output-dir", "o", "--qa-backend", "vllm"]
    assert build_qa_config(_parse_args(base)).online_hadamard is False
    cfg = build_qa_config(_parse_args([*base, "--qa-vllm-online-hadamard", "--qa-enforce-eager", "--qa-tp-size", "1"]))
    assert cfg.online_hadamard is True and cfg.enforce_eager is True and cfg.tp_size == 1
    assert QAConfig.from_json(json.loads(json.dumps(cfg.to_json()))) == cfg
    with pytest.raises(ValueError, match="online_hadamard.*apply to the vllm backend"):
        QAConfig(backend="hf", online_hadamard=True)


def test_without_the_flag_the_checkpoint_is_refused_and_the_flag_is_named(checkpoints):
    path = checkpoints["online"]
    with pytest.raises(ValueError, match="cannot evaluate .*online Hadamard.*--qa-vllm-online-hadamard"):
        qa_vllm.check_vllm_qa_support(path, _resolved(path))
    with pytest.raises(ValueError, match="cannot evaluate .*online Hadamard"):
        qa_vllm.check_vllm_qa_support(path, _resolved(path), QAConfig(backend="vllm", num_gpus=1))
    assert qa_vllm.plan_vllm_online_hadamard(path, _resolved(path), QAConfig(backend="vllm", num_gpus=1)) is None


def test_opting_in_admits_the_online_hadamard_only(checkpoints):
    cfg = QAConfig(**OPT_IN)
    path = checkpoints["online"]
    qa_vllm.check_vllm_qa_support(path, _resolved(path), cfg)
    plan = qa_vllm.plan_vllm_online_hadamard(path, _resolved(path), cfg)
    assert plan.width == 64 and list(plan.linears) == [f"model.layers.{i}.mlp.down_proj" for i in range(2)]
    for name, needs in (("a4", "activation quantization"), ("online_a4", "does not apply activation quantization"),
                        ("spin", "SpinQuant")):
        with pytest.raises(ValueError, match=f"cannot evaluate .*{needs}"):
            qa_vllm.check_vllm_qa_support(checkpoints[name], _resolved(checkpoints[name]), cfg)
    # nothing to transform: the flag changes nothing
    plain = checkpoints["plain"]
    qa_vllm.check_vllm_qa_support(plain, _resolved(plain), cfg)
    assert qa_vllm.plan_vllm_online_hadamard(plain, _resolved(plain), cfg) is None
    assert qa_vllm.plan_vllm_online_hadamard(path, _resolved(path, rotate=False), cfg) is None


def test_engine_requirements_are_checked_when_planning(checkpoints):
    path = checkpoints["online"]
    resolved = _resolved(path)
    with pytest.raises(ValueError, match="cannot apply the online Hadamard .*enforce-eager"):
        qa_vllm.plan_vllm_online_hadamard(path, resolved, QAConfig(backend="vllm", num_gpus=1, online_hadamard=True))
    with pytest.raises(ValueError, match="tp-size 1"):
        qa_vllm.plan_vllm_online_hadamard(
            path, resolved, QAConfig(backend="vllm", num_gpus=2, enforce_eager=True, online_hadamard=True))


def test_run_vllm_qa_refuses_before_any_worker_starts(checkpoints, tmp_path, monkeypatch):
    def _no_launch(*args, **kwargs):
        raise AssertionError("a worker was started")

    monkeypatch.setattr(qa_vllm.subprocess, "Popen", _no_launch)
    path = checkpoints["online"]
    with pytest.raises(ValueError, match="--qa-vllm-online-hadamard"):
        qa_vllm.run_vllm_qa(path, QAConfig(backend="vllm", device_type="cpu"), tasks=["piqa"],
                            work_dir=tmp_path / "a")
    with pytest.raises(ValueError, match="enforce-eager"):
        qa_vllm.run_vllm_qa(path, QAConfig(backend="vllm", device_type="cpu", online_hadamard=True),
                            tasks=["piqa"], work_dir=tmp_path / "b")
    with pytest.raises(ValueError, match="activation quantization"):
        qa_vllm.run_vllm_qa(checkpoints["online_a4"],
                            QAConfig(backend="vllm", device_type="cpu", enforce_eager=True, online_hadamard=True),
                            tasks=["piqa"], work_dir=tmp_path / "c")


def _capturing_worker(tmp_path: Path) -> str:
    """A worker interpreter that saves its spec and fails (``python -m eval.qa_vllm_worker <spec>``)."""
    path = tmp_path / "capture.sh"
    path.write_text(f'#!/bin/sh\ncp "$3" "{tmp_path}/spec.json"\nexit 3\n', encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.mark.parametrize("name, planned", [("online", True), ("plain", False)])
def test_the_plan_reaches_the_worker_spec_only_for_a_checkpoint_that_needs_it(name, planned, checkpoints, tmp_path):
    cfg = QAConfig(backend="vllm", device_type="cpu", python=_capturing_worker(tmp_path), enforce_eager=True,
                   online_hadamard=True, timeout_s=60)
    with pytest.raises(qa_vllm.QABackendError, match="exited with 3"):
        qa_vllm.run_vllm_qa(checkpoints[name], cfg, tasks=["piqa"], work_dir=tmp_path / "w")
    spec = json.loads((tmp_path / "spec.json").read_text(encoding="utf-8"))
    # the method and its payload are added by the worker, next to the engine it builds
    assert "quantization" not in spec["adapter"] and "hf_overrides" not in spec["adapter"]
    assert spec["adapter"]["enforce_eager"] is True and spec["adapter"]["tensor_parallel_size"] == 1
    if planned:
        plan = OnlineHadamardPlan.from_json(spec["online_hadamard"]["plan"])
        assert plan.width == 64 and len(plan.linears) == 2
    else:
        assert "online_hadamard" not in spec


def test_the_runner_checks_the_engine_requirements_before_any_phase(checkpoints, monkeypatch):
    import eval.runner as runner

    monkeypatch.setattr(qa_vllm, "resolve_worker_python", lambda cfg: ("python", "test"))
    targets = [(str(checkpoints["online"]), None, None)]
    with pytest.raises(ValueError, match="--qa-vllm-online-hadamard"):
        runner._check_vllm_targets(targets, QAConfig(backend="vllm", device_type="cpu"))
    with pytest.raises(ValueError, match="enforce-eager"):
        runner._check_vllm_targets(targets, QAConfig(backend="vllm", device_type="cpu", online_hadamard=True))
    runner._check_vllm_targets(
        targets, QAConfig(backend="vllm", device_type="cpu", enforce_eager=True, online_hadamard=True))


# -- the worker's checks --------------------------------------------------------------------------


def _engine(tmp_path, monkeypatch, plan):
    """The worker-side object, with the vLLM plugin replaced by an empty module (no vLLM here)."""
    from eval.qa_vllm_worker import OnlineHadamardEngine

    monkeypatch.setitem(sys.modules, "eval.vllm_online_hadamard_plugin", types.ModuleType("plugin"))
    monkeypatch.setattr(OnlineHadamardEngine, "SETTLE_S", 0.0)
    return OnlineHadamardEngine({"plan": plan.to_json()}, tmp_path / "replica0.hadamard")


def test_the_worker_accepts_an_engine_that_transformed_the_planned_linears(tmp_path, monkeypatch):
    plan = _plan(("l0.down_proj", "l1.down_proj"))
    engine = _engine(tmp_path, monkeypatch, plan)
    stale = oh.inventory_path(engine.record_prefix)
    stale.write_text("{}", encoding="utf-8")
    kwargs = engine.engine_kwargs({"pretrained": "m"})
    assert kwargs["quantization"] == METHOD_NAME and not stale.exists()  # an earlier run's files are not evidence
    layers = [_layer("l0.down_proj", ["l0.down_proj"], True), _layer("l1.down_proj", ["l1.down_proj"], True),
              _layer("lm_head", ["lm_head"], False)]
    oh.write_json_atomic(oh.inventory_path(engine.record_prefix), _inventory(layers))
    record = engine.check_engine()
    assert record["coverage"]["coverage"] == "exact" and record["plan"]["transformed_linears"] == 2
    counters = {"pid": 9, "written_at": 2.0, "calls": {"l0.down_proj": 3, "l1.down_proj": 3},
                "tokens": {"l0.down_proj": 40, "l1.down_proj": 40}}
    oh.write_json_atomic(oh.runtime_path(engine.record_prefix), counters)
    assert engine.check_tasks()["runtime"]["tokens_per_layer"] == 40


def test_the_worker_rejects_an_engine_without_the_transform(tmp_path, monkeypatch):
    plan = _plan(("l0.down_proj", "l1.down_proj"))
    engine = _engine(tmp_path, monkeypatch, plan)
    engine.engine_kwargs({})
    with pytest.raises(RuntimeError, match="no layer inventory"):  # the method was never asked for a layer
        engine.check_engine()
    plain = [_layer("l0.down_proj", ["l0.down_proj"], False), _layer("l1.down_proj", ["l1.down_proj"], False)]
    oh.write_json_atomic(oh.inventory_path(engine.record_prefix), _inventory(plain))
    with pytest.raises(RuntimeError, match="2 missing"):
        engine.check_engine()
    layers = [_layer("l0.down_proj", ["l0.down_proj"], True), _layer("l1.down_proj", ["l1.down_proj"], True)]
    oh.write_json_atomic(oh.inventory_path(engine.record_prefix), _inventory(layers))
    engine.check_engine()
    with pytest.raises(RuntimeError, match="no online-Hadamard counters"):  # built, but never ran
        engine.check_tasks()


def test_the_engine_description_keeps_a_digest_of_the_plan():
    from eval.qa_vllm_worker import _short_overrides

    payload = oh.engine_payload(_plan(), "/w/replica0.hadamard")
    engine = {"quantization": METHOD_NAME, "model_args": {"hf_overrides": {OVERRIDE_KEY: payload, "x": 1}}}
    short = _short_overrides(engine)["model_args"]["hf_overrides"]
    assert short["x"] == 1 and short[OVERRIDE_KEY] == f"<plan, sha256 {hashlib.sha256(payload.encode()).hexdigest()}>"
    assert _short_overrides({"model_args": {}}) == {"model_args": {}}
