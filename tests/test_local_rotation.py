"""Rotations around the quantized linears: exact, computed once per activation, stored with the checkpoint.

The first part runs on small modules, the second on a tiny random model of the official Qwen4 classes
(transformers >= 5.26).
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from auto_quant.algorithms.quantization.act import (
    ActQuantWrapper, configure_block_actquant, wrap_actquant_for_inference, wrap_block_actquant,
)
from auto_quant.algorithms.transforms.rotation import LocalRotation, RotationConfig, local
from auto_quant.algorithms.transforms.rotation.hadamard import matmul_hadU, online_hadamard
from auto_quant.algorithms.transforms.rotation.local import DEFAULT_SITES, MAX_SCALE, SITES, STATE_FILE, balance, parse_sites
from auto_quant.algorithms.transforms.rotation.online_hadamard import HadamardInput, OnlineHadamardLinear, SharedRows, matrix_product
from auto_quant.calibration import driver
from auto_quant.config import QuantConfig, ReQuantHParams
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.modeling.analyzer import ModelAnalyzer, is_control_linear
from auto_quant.utils.last_input import LastInput

CPU = torch.device("cpu")

# -- one value per activation ------------------------------------------------------


def test_last_input_is_found_by_identity_while_it_lives_unchanged():
    memo, x = LastInput(), torch.ones(3)
    value = memo.put(x, x + 1, "a")
    assert memo.get(x, "a") is value and memo.get(x, "b") is None and memo.get(x.clone(), "a") is None
    x.add_(1)
    assert memo.get(x, "a") is None
    memo.put(x, value, "a")
    assert copy.deepcopy(memo).get(x, "a") is None
    del x
    assert memo._value is None


def test_linears_that_read_one_activation_transform_and_quantize_it_once(monkeypatch):
    calls = {"transform": 0, "quantize": 0}
    shared, block = HadamardInput(torch.rand(16) + 0.5), nn.Module()
    for name in ("q_proj", "k_proj", "v_proj"):
        setattr(block, name, OnlineHadamardLinear(nn.Linear(16, 8, bias=False), shared))
    alone = copy.deepcopy(block)
    for name in ("q_proj", "k_proj", "v_proj"):
        getattr(alone, name).transform = HadamardInput(shared.scale)
    for each in (block, alone):
        wrap_block_actquant(each)
        configure_block_actquant(each, a_bits=4)
    for linear in alone.children():
        linear.module.memo = LastInput()
    x = torch.randn(5, 16)
    expected = [linear(x) for linear in alone.children()]
    transform = HadamardInput.transform
    monkeypatch.setattr(HadamardInput, "transform", lambda self, *a: calls.update(transform=calls["transform"] + 1) or transform(self, *a))
    quantizer = block.q_proj.module.quantizer
    quantize = type(quantizer).quantize_rows
    monkeypatch.setattr(type(quantizer), "quantize_rows", lambda self, x: calls.update(quantize=calls["quantize"] + 1) or quantize(self, x))
    assert all(torch.equal(linear(x), want) for linear, want in zip(block.children(), expected))
    assert calls == {"transform": 1, "quantize": 1}
    block.k_proj.module.quantizer.bits = 16  # other settings, another value
    assert not torch.equal(block.k_proj(x), expected[1]) and torch.equal(block.v_proj(x), expected[2])


def test_shared_rows_need_equal_operations():
    one, two = HadamardInput(), HadamardInput()
    linears = [nn.Linear(4, 4) for _ in range(3)]
    assert SharedRows(linears).operation is None and SharedRows([]).operation is None
    assert SharedRows([OnlineHadamardLinear(m, one) for m in linears]).operation is not None
    assert SharedRows([OnlineHadamardLinear(m, t) for m, t in zip(linears, (one, two, one))]).operation is None
    assert SharedRows([OnlineHadamardLinear(linears[0], one), linears[1]]).operation is None
    other, rows = nn.Sequential(linears[0]), torch.randn(2, 4)  # a wrapper of somebody else is simply called
    assert SharedRows([other]).operation is None and SharedRows([other, OnlineHadamardLinear(linears[1], one)]).operation is None
    assert torch.equal(SharedRows([other]).apply(other, rows), linears[0](rows))


def test_a_matrix_product_replaces_only_calls_that_do_nothing_else():
    linear, x = nn.Linear(8, 4), torch.randn(3, 8)
    wrapped = OnlineHadamardLinear(ActQuantWrapper(linear))
    wrapped.module.quantizer.configure(4)
    assert all(torch.equal(matrix_product(module)(x), linear(x)) for module in (linear, wrapped))
    for part in (wrapped, wrapped.module, linear):
        handle = part.register_forward_pre_hook(lambda *_: None)
        assert matrix_product(wrapped) is None
        handle.remove()
        part.forward = part.forward  # replaced on the instance, as libraries that move weights do
        assert matrix_product(wrapped) is None
        del part.forward
    assert matrix_product(wrapped) is not None
    handle = nn.modules.module.register_module_forward_hook(lambda *_: None)
    assert matrix_product(wrapped) is None
    handle.remove()
    wrapped.module.out_quantizer.configure(8)
    assert matrix_product(wrapped) is None and matrix_product(nn.Sequential(linear)) is None


# -- the transform -------------------------------------------------------------------


@pytest.mark.parametrize("size", [32, 48, 512])
@pytest.mark.parametrize("dtype,tolerance", [(torch.float64, 1e-14), (torch.float32, 2e-6)])
def test_the_stored_weight_cancels_the_online_transform(size, dtype, tolerance):
    x, linear = torch.randn(7, size, dtype=dtype), nn.Linear(size, 5, bias=False).to(dtype)
    d = balance(torch.rand(size) + 0.01, torch.rand(size) + 0.01)
    want = linear(x)
    LocalRotation._rewrite([(linear, d, None)])
    got = OnlineHadamardLinear(linear, HadamardInput(d))(x)
    assert (got - want).norm() <= tolerance * want.norm()


def test_the_unscaled_transform_is_the_one_of_before():
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    assert torch.equal(online_hadamard(x), matmul_hadU(x.float()).to(x.dtype))
    assert torch.equal(online_hadamard(x, torch.ones(64)), online_hadamard(x))


def test_balanced_diagonal_minimizes_the_noise_power():
    """tr(S E[xx'] S') ||W S^-1||^2 over S = H diag(d): both factors only see the diagonals."""
    torch.manual_seed(0)
    weight, energy = torch.rand(64).exp().pow(4), torch.randn(64).exp()
    cost = lambda d: float((d.double().pow(2) * energy).sum() * (weight / d.double().pow(2)).sum())  # noqa: E731
    d = balance(weight, energy)
    best = float((weight.double() * energy.double()).sqrt().sum() ** 2)
    assert cost(d) == pytest.approx(best, rel=1e-6) and cost(torch.ones(64)) > 1.05 * best
    assert all(cost(d * (0.2 * torch.randn(64)).exp()) > best for _ in range(20))


def test_the_constant_part_of_an_activation_costs_no_precision():
    """At 2 bits: a token equal to the mean is reproduced, and the others gain what the mean took of their range."""
    torch.manual_seed(0)
    mean, linear = 3 * torch.randn(64), nn.Linear(64, 16, bias=False).double()
    x = (mean + torch.randn(200, 64)).double()
    weight, errors = linear.weight.data.clone(), {}
    for shift in (None, x.mean(0).float()):
        module = OnlineHadamardLinear(copy.deepcopy(linear), HadamardInput(None, shift))
        LocalRotation._rewrite([(module.module, None, None)])
        if shift is not None:
            module.module.bias = nn.Parameter(weight @ shift.double())
        block = nn.ModuleDict({"proj": module})
        assert (module(x) - x @ weight.T).norm() <= 1e-13 * (x @ weight.T).norm()
        wrap_block_actquant(block)
        configure_block_actquant(block, a_bits=2)
        errors[shift is None] = float((block["proj"](x) - x @ weight.T).detach().norm())
        if shift is not None:
            constant = shift.double().expand(3, -1)
            assert (block["proj"](constant) - constant @ weight.T).norm() <= 1e-13 * (constant @ weight.T).norm()
    assert errors[False] < 0.5 * errors[True]


def test_silent_features_keep_a_bounded_scale():
    energy = torch.ones(64)
    energy[5] = 0
    d = balance(torch.ones(64), energy)
    assert torch.isfinite(d).all() and d.max() <= MAX_SCALE * (1 + 1e-6) and d.argmax() == 5
    assert torch.equal(balance(torch.zeros(8), torch.zeros(8)), torch.ones(8))


def test_sites_are_checked():
    assert parse_sites("auto") == DEFAULT_SITES and parse_sites("down_input, branch_input") == ("branch_input", "down_input")
    with pytest.raises(AutoQuantConfigurationError, match="unknown"):
        parse_sites("residual")


# -- the official classes ----------------------------------------------------------------

IDS = torch.randint(2, 240, (5, 40), generator=torch.Generator().manual_seed(1))
IDS[:, 17] = 1  # an end-of-text token restarts the n-grams


def _official():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeForCausalLM"):
        pytest.skip("this transformers release has no Qwen4")
    return transformers


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> Path:
    _official()
    from _qwen4_models import build_checkpoint

    return build_checkpoint(tmp_path_factory.mktemp("qwen4") / "source")


def _load(path, dtype=torch.float64):
    from auto_quant.modeling.moe_unfuse import prepare_fused_moe_after_load

    model = _official().AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    prepare_fused_moe_after_load(model, False)
    return model.to(dtype)


def _fit(rotation, model, ids=IDS, **choice):
    """Fit every block on the inputs it reads in one forward of the model."""
    layers, calls = rotation.analyzer.get_layers(), {}
    handles = [
        layer.register_forward_pre_hook(lambda _m, args, kwargs, i=i: calls.__setitem__(i, (args, kwargs)), with_kwargs=True)
        for i, layer in enumerate(layers)
    ]
    model(ids)
    for handle in handles:
        handle.remove()
    for i, layer in enumerate(layers):
        rotation.fit(layer, i, lambda: layer(*calls[i][0], **calls[i][1]), **choice)


def _traced(model, ids=IDS):
    """Logits, block outputs, router choices and the inputs of the control projections."""
    out, handles, seen = {"blocks": [], "routes": [], "control": []}, [], ModelAnalyzer(model).get_layers()
    for layer in seen:
        handles.append(layer.register_forward_hook(lambda _m, _a, y: out["blocks"].append(y[0] if isinstance(y, tuple) else y)))
        handles.append(layer.mlp.gate.register_forward_hook(lambda _m, _a, y: out["routes"].append(y[2])))
        for name, module in layer.named_modules():
            if isinstance(module, nn.Linear) and is_control_linear(name):
                handles.append(module.register_forward_pre_hook(lambda _m, args: out["control"].append(args[0])))
    out["logits"] = model(ids).logits
    for handle in handles:
        handle.remove()
    return out


SITE_SETS = [("branch_input",), ("attention_output",), ("down_input",), DEFAULT_SITES, ("branch_input", "branch_output"), SITES]


FITS = {"signs": None, "balanced": dict(center=False), "centered": dict(equalize=False), "both": {}}


@pytest.mark.parametrize("fit", FITS)
@pytest.mark.parametrize("sites", SITE_SETS, ids="+".join)
@torch.no_grad()
def test_a_rotated_model_computes_what_the_original_does(source, sites, fit):
    model = _load(source)
    want, before = _traced(model), copy.deepcopy(model.state_dict())
    rotation = LocalRotation.random(ModelAnalyzer(model), sites)
    if FITS[fit] is not None:
        _fit(rotation, model, **FITS[fit])
        assert any(rotation.means.values()) == any(rotation.offsets.values()) == FITS[fit].get("center", True)
    rotation.apply_model()
    got = _traced(model)
    for a, b in zip(got["blocks"], want["blocks"]):
        assert 0 < (a - b).norm() <= 1e-13 * b.norm()  # not the same arithmetic, the same function
    assert all(torch.equal(a.sort(-1)[0], b.sort(-1)[0]) for a, b in zip(got["routes"], want["routes"]))
    # Norms and gates run in float32: what they feed is the same to the last bit or one rounding away.
    assert all((a - b).norm() <= 1e-6 * b.norm() for a, b in zip(got["control"], want["control"]))
    assert (got["logits"] - want["logits"]).norm() <= 1e-6 * want["logits"].norm()
    assert {k.replace(".module.", ".") for k in model.state_dict()} == set(before)  # offsets are no part of the weights
    changed = {k.replace(".module.", ".") for k, v in model.state_dict().items() if not torch.equal(v, before[k.replace(".module.", ".")])}
    assert changed and not any(is_control_linear(k.removesuffix(".weight").partition(".layers.")[2].partition(".")[2]) for k in changed)


@torch.no_grad()
def test_linears_with_a_bias_and_a_plain_residual_stream():
    """``scheme=local`` on another architecture: Qwen2 has biases in q / k / v, which absorb the offsets."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64,
    )).double().eval()
    want, names = model(IDS).logits, set(model.state_dict())
    for sites in (DEFAULT_SITES, SITES):
        each = copy.deepcopy(model)
        rotation = LocalRotation.random(ModelAnalyzer(each), sites)
        _fit(rotation, each)
        rotation.apply_model()
        got = each(IDS).logits
        assert (got - want).norm() <= 1e-6 * want.norm()  # its norms run in float32
        assert not torch.equal(each.model.layers[0].self_attn.q_proj.weight, model.model.layers[0].self_attn.q_proj.weight)
        assert not torch.equal(each.model.layers[0].self_attn.q_proj.bias, model.model.layers[0].self_attn.q_proj.bias)
        assert {k.replace(".module.", ".") for k in each.state_dict()} == names
        reloaded = copy.deepcopy(model)
        reloaded.load_state_dict({k.replace(".module.", "."): v for k, v in each.state_dict().items()})
        again = LocalRotation(ModelAnalyzer(reloaded), sites)
        again.scales, again.means, again.offsets = rotation.scales, rotation.means, rotation.offsets
        again.wrap_model()
        assert torch.equal(reloaded(IDS).logits, got)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_transforming_weights_of_one_shape_together_changes_no_bit(source, dtype, monkeypatch):
    model = _load(source, dtype)
    rotation = LocalRotation.random(ModelAnalyzer(model), SITES)
    _fit(rotation, model)
    alone, together = copy.deepcopy(model), copy.deepcopy(model)
    monkeypatch.setattr(local, "_ROTATED_TOGETHER", 1)
    for index, layer in enumerate(ModelAnalyzer(alone).get_layers()):
        rotation.rotate_weights(layer, index)
    monkeypatch.undo()
    for index, layer in enumerate(ModelAnalyzer(together).get_layers()):
        rotation.rotate_weights(layer, index)
    changed = 0
    for (name, one), other, original in zip(alone.named_parameters(), together.parameters(), model.parameters()):
        assert torch.equal(one, other), name
        changed += not torch.equal(one, original)
    assert changed > 100


def test_the_signs_of_an_input_do_not_depend_on_the_other_sites(source):
    analyzer = ModelAnalyzer(_load(source))
    every, some = LocalRotation.random(analyzer), LocalRotation.random(analyzer, ("attention_output",))
    for index in range(len(analyzer.get_layers())):
        assert some.scales[index].keys() == {"attention_output"}
        assert torch.equal(every.scales[index]["attention_output"], some.scales[index]["attention_output"])
    signs = [vector for group in every.scales.values() for vector in group.values() if vector.numel() == 32]
    assert len({tuple(vector.tolist()) for vector in signs}) == len(signs)
    assert not torch.equal(LocalRotation.random(analyzer, seed=1).scales[0]["mlp_input"], every.scales[0]["mlp_input"])


@torch.no_grad()
def test_decoding_with_a_cache_equals_the_prefill(source):
    model = _load(source)
    rotation = LocalRotation.random(ModelAnalyzer(model))
    _fit(rotation, model)
    want = _load(source)
    rotation.apply_model()
    logits = []
    for each in (model, want):
        cache, steps = None, []
        for part in (IDS[:1, :25], *IDS[:1, 25:33].split(1, dim=1)):
            out = each(part, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            steps.append(out.logits)
        logits.append(torch.cat(steps, 1))
    assert (logits[0] - logits[1]).norm() <= 1e-5 * logits[1].norm()


@pytest.mark.parametrize("a_bits", [16, 4])
@torch.no_grad()
def test_transforming_all_experts_together_changes_no_bit(source, a_bits, monkeypatch):
    model = _load(source, torch.bfloat16)
    rotation = LocalRotation.random(ModelAnalyzer(model))
    _fit(rotation, model)
    rotation.apply_model()
    wrap_actquant_for_inference(model, QuantConfig(a_bits=a_bits))
    together = model(IDS).logits
    calls = []
    model.model.layers[0].mlp.experts[0].down_proj.register_forward_hook(lambda _module, args, _output: calls.append(args[0].shape))
    assert torch.equal(model(IDS).logits, together) and len(calls) == 1  # a linear that is listened to is called, with the same result
    monkeypatch.setattr(SharedRows, "__init__", lambda self, modules: self.__dict__.update(operation=None, products={}))
    assert torch.equal(model(IDS).logits, together)


@torch.no_grad()
def test_activation_quantizers_spare_the_control_projections(source):
    model = _load(source, torch.bfloat16)
    LocalRotation.random(ModelAnalyzer(model)).apply_model()
    count = wrap_actquant_for_inference(model, QuantConfig(a_bits=4))
    quantized = 5 * 7 * 3 + 4 * 5 + 4
    wrapped = [name for name, module in model.named_modules() if isinstance(module, ActQuantWrapper)]
    assert count == len(wrapped) == quantized
    assert not any(is_control_linear(part) for name in wrapped for part in [name.partition(".layers.")[2].partition(".")[2].removesuffix(".module")])
    assert all(m.quantizer.bits == 4 and not m.quantizer.sym for m in model.modules() if isinstance(m, ActQuantWrapper))
    plain = nn.Module()
    plain.mlp = nn.Module()
    plain.mlp.gate, plain.mlp.up_proj = nn.Linear(4, 4), nn.Linear(4, 4)
    assert wrap_block_actquant(plain) == 2  # other architectures: unchanged


# -- runs ------------------------------------------------------------------------------------


def _config(**fields):
    requant = fields.pop("requant", None)
    fields.setdefault("rotation", RotationConfig(local_windows=3))
    if requant is not None:
        fields.update(use_requant=True, requant=ReQuantHParams(**{"num_sweeps": 2, "num_candidates": 2, **requant}))
    return QuantConfig(**{"bits": 4, "sym": True, "group_size": 16, **fields})


def _streamed(source, save_dir, resume=False):
    from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext, build_meta_model, hydrate_non_block_modules_
    from auto_quant.modeling.fused_moe.replace_modules import apply_replacements

    model = apply_replacements(build_meta_model(source))
    context = DiskLayerwiseContext(source, model, save_dir=save_dir, resume=resume)
    hydrate_non_block_modules_(model, context.loader, dtype=torch.bfloat16)
    return model, context


def _run(source, out, config, *, run=driver.run_rtn, resume=False):
    from auto_quant.modeling.disk_layerwise import assemble_hf_checkpoint

    model, context = _streamed(source, out / "layers", resume)
    try:
        run(model, config, list(IDS.split(2)), device="cpu", seqlen=IDS.shape[1], disk_ctx=context)
    finally:
        context.close()
    assemble_hf_checkpoint(source, out / "layers", out)
    from auto_quant.config import ExperimentConfig

    ExperimentConfig(quant=config).save(str(out / "config.yaml"))
    return out


@torch.no_grad()
def _logits(path):
    from eval.model_loader import load_eval_model

    model, _ = load_eval_model(path)
    return torch.cat([model(IDS[i : i + 1]).logits.float() for i in range(len(IDS))])


def _divergence(logits, reference):
    p, q = reference.log_softmax(-1), logits.log_softmax(-1)
    return float((p.exp() * (p - q)).sum(-1).mean())


METHODS = {
    "rtn": (driver.run_rtn, {}),
    "rtn+cd": (driver.run_rtn, dict(requant=dict(mismatch="none"))),
    "rtn+requant": (driver.run_rtn, dict(requant=dict(mismatch="paired"))),
    "gptq": (driver.run_gptq_family, dict(algorithm="gptq")),
    "gptq+requant": (driver.run_gptq_family, dict(algorithm="gptq", requant=dict(mismatch="paired"))),
    "gptaq+requant": (driver.run_gptq_family, dict(algorithm="gptaq", requant=dict(mismatch="paired"))),
}


@pytest.mark.parametrize("a_bits", [16, 4])
@pytest.mark.parametrize("method", METHODS)
def test_every_method_quantizes_a_rotated_model_that_reloads(source, tmp_path, method, a_bits):
    run, fields = METHODS[method]
    out = _run(source, tmp_path, _config(a_bits=a_bits, bits=8, **fields), run=run)
    rotation = LocalRotation.load(ModelAnalyzer(_load(source)), out)
    assert rotation.origin["equalized"] and rotation.origin["centered"] and rotation.origin["windows"] == 3
    assert rotation.sites == DEFAULT_SITES
    reference, logits = _logits(source), _logits(out)
    # Without its transforms the checkpoint is a different model.
    bare = _official().AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        wrong = _divergence(bare(IDS).logits.float(), reference)
    assert _divergence(logits, reference) < 0.05 * wrong


def test_all_methods_use_the_same_rotation(source, tmp_path):
    digests = set()
    for method in ("rtn", "rtn+cd", "rtn+requant", "gptq"):
        run, fields = METHODS[method]
        for a_bits in (16, 4):
            _run(source, tmp_path / f"{method}{a_bits}", _config(a_bits=a_bits, **fields), run=run)
            digests.add(LocalRotation.load(ModelAnalyzer(_load(source)), tmp_path / f"{method}{a_bits}").digest())
    assert len(digests) == 1


def test_a_stored_state_is_reused(source, tmp_path, monkeypatch):
    _run(source, tmp_path / "one", _config())
    monkeypatch.setattr(driver, "_fit_local_rotation", None)
    config = _config(rotation=RotationConfig(local_state_path=str(tmp_path / "one" / STATE_FILE)))
    _run(source, tmp_path / "two", config)
    assert torch.equal(_logits(tmp_path / "one"), _logits(tmp_path / "two"))
    config = _config(rotation=RotationConfig(local_state_path=str(tmp_path / "one" / STATE_FILE), local_sites="down_input"))
    with pytest.raises(AutoQuantConfigurationError, match="local_sites"):
        _run(source, tmp_path / "three", config)


def test_a_damaged_or_missing_state_is_reported(source, tmp_path):
    from safetensors.torch import load_file, save_file

    out = _run(source, tmp_path, _config())
    from safetensors import safe_open

    with safe_open(str(out / STATE_FILE), framework="pt") as f:
        metadata = f.metadata()
    tensors = load_file(out / STATE_FILE)
    tensors["0000.mean.mlp_input"][0] += 1.5
    save_file(tensors, out / STATE_FILE, metadata=metadata)
    with pytest.raises(RuntimeError, match="damaged"):
        _logits(out)
    (out / STATE_FILE).unlink()
    with pytest.raises(FileNotFoundError, match=STATE_FILE):
        _logits(out)


@pytest.mark.parametrize("method", ["rtn", "rtn+requant", "gptq+requant"])
def test_an_interrupted_rotated_run_resumes_bit_for_bit(source, tmp_path, monkeypatch, method):
    run, fields = METHODS[method]
    _run(source, tmp_path / "whole", _config(a_bits=4, **fields), run=run)
    persist = driver._persist_block

    def interrupted(session, block):
        persist(session, block)
        if block.index == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(driver, "_persist_block", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run(source, tmp_path / "parts", _config(a_bits=4, **fields), run=run)
    monkeypatch.setattr(driver, "_persist_block", persist)
    monkeypatch.setattr(driver, "_fit_local_rotation", None)  # it continues with the transforms it started with
    _run(source, tmp_path / "parts", _config(a_bits=4, **fields), run=run, resume=True)
    assert torch.equal(_logits(tmp_path / "whole"), _logits(tmp_path / "parts"))


@pytest.mark.parametrize(
    "other", [RotationConfig(enabled=False), RotationConfig(local_windows=3, seed=1), RotationConfig(local_windows=3, local_sites="down_input"),
              RotationConfig(local_windows=3, local_center=False)],
    ids=["unrotated", "seed", "sites", "center"],
)
def test_another_rotation_does_not_continue_a_run(source, tmp_path, monkeypatch, other):
    persist = driver._persist_block

    def interrupted(session, block):
        persist(session, block)
        raise KeyboardInterrupt

    monkeypatch.setattr(driver, "_persist_block", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run(source, tmp_path, _config())
    monkeypatch.setattr(driver, "_persist_block", persist)
    with pytest.raises(RuntimeError):
        _run(source, tmp_path, _config(rotation=other), resume=True)


# -- defaults ------------------------------------------------------------------------------------


@pytest.mark.parametrize("where", ["memory", "disk"])
def test_every_kind_of_block_is_checked_before_a_run(source, where, monkeypatch, caplog):
    """The one with the n-gram table, too: its rows keep the format of the checkpoint."""
    from auto_quant.algorithms.transforms.rotation import exactness

    logger, context = logging.getLogger("auto_quant"), None
    if where == "memory":
        from auto_quant.modeling.ngram_embedding import pin_ngram_tables_

        model = _load(source, torch.bfloat16)
        pin_ngram_tables_(model)
    else:
        model, context = _streamed(source, None)
    changes, change = {}, exactness._Probe.change

    def spy(self, index, *args):
        changes[index] = change(self, index, *args)
        return changes[index]

    monkeypatch.setattr(exactness._Probe, "change", spy)
    find = lambda: exactness.find_problem(model, ModelAnalyzer(model), RotationConfig(), "local", CPU, context)  # noqa: E731
    before = {name: tensor.clone() for name, tensor in model.state_dict().items() if not tensor.is_meta}
    logger.addHandler(caplog.handler)
    try:
        assert find() is None and sorted(changes) == [0, 1, 3] and max(changes.values()) < 1e-5
        assert "could not be checked" not in caplog.text
        monkeypatch.setattr(LocalRotation, "rotate_weights", lambda *args: None)
        assert "block 0 changes what it adds" in find()
    finally:
        logger.removeHandler(caplog.handler)
    after = model.state_dict()
    assert all(torch.equal(after[name], tensor) for name, tensor in before.items())


def test_the_rotation_is_on_by_default_and_fits_the_architecture(source):
    model = _load(source)
    assert QuantConfig().rotation.enabled and QuantConfig().clip_scale_search
    assert driver._rotation_scheme(ModelAnalyzer(model), QuantConfig()) == "local"
    assert driver._rotation_scheme(ModelAnalyzer(model), QuantConfig(rotation=RotationConfig(enabled=False))) is None
    for rotation in (RotationConfig(scheme="global"), RotationConfig(mode="spinquant"), RotationConfig(mode="online_hadamard")):
        with pytest.raises(AutoQuantConfigurationError, match="hyper-connections"):
            driver._rotation_scheme(ModelAnalyzer(model), QuantConfig(rotation=rotation))


@pytest.mark.parametrize("settings", [
    dict(mode="spinquant", scheme="local"), dict(mode="online_hadamard", scheme="local"),
    dict(mode="online_hadamard", scheme="global"), dict(input_scale_path="scales.safetensors"),
    dict(mode="spinquant", input_scale_path="scales.safetensors"),
])
def test_settings_of_another_mode_are_refused_not_ignored(source, settings):
    with pytest.raises(AutoQuantConfigurationError, match="rotation.mode="):
        driver._rotation_scheme(ModelAnalyzer(_load(source)), QuantConfig(rotation=RotationConfig(**settings)))


class Odd(nn.Module):
    """Two blocks without the layout the rotation of the residual stream needs."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(nn.ModuleDict({"mlp": nn.Linear(4, 4)}) for _ in range(2))


def test_a_model_without_a_rotation_is_never_left_unrotated_silently(caplog):
    config = QuantConfig()
    logger = logging.getLogger("auto_quant")
    logger.addHandler(caplog.handler)
    try:
        assert driver._rotation_scheme(ModelAnalyzer(Odd()), config) is None
    finally:
        logger.removeHandler(caplog.handler)
    assert "WITHOUT the rotation" in caplog.text and not config.rotation.enabled
    for rotation in (RotationConfig(required=True), RotationConfig(mode="online_hadamard"), RotationConfig(mode="spinquant")):
        with pytest.raises(NotImplementedError, match="--no-rotate"):
            driver._rotation_scheme(ModelAnalyzer(Odd()), QuantConfig(rotation=rotation))


def test_balanced_transforms_need_calibration_windows(source, tmp_path):
    from auto_quant.modeling.disk_layerwise import build_meta_model
    from auto_quant.modeling.fused_moe.replace_modules import apply_replacements

    model = apply_replacements(build_meta_model(source))
    for choice in ({}, dict(local_center=False), dict(local_equalize=False)):
        with pytest.raises(AutoQuantConfigurationError, match="local_equalize"):
            driver._setup_local_rotation(model, _config(rotation=RotationConfig(**choice)), None, 40, CPU, None)


def test_rotated_outputs_and_residual_targets_do_not_mix(source, tmp_path):
    config = _config(rotation=RotationConfig(local_sites="branch_input,branch_output"), requant=dict(mismatch="paired"))
    with pytest.raises(AutoQuantConfigurationError, match="branch_output"):
        _run(source, tmp_path, config)
