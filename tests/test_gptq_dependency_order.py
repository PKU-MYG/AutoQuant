"""GPTQ-family calibration must read each projection's input from finalized predecessors.

A projection's student statistics are valid when every projection that feeds
it has been quantized, refined and written back before they are collected.
Nothing upstream changes afterwards, so the input the statistics were
collected on equals the projection's input in the *final* quantized model.
That is the reference used here: whole-model forwards of the finished model
(student ``U``) and of an untouched copy (teacher ``X``) with plain forward
hooks, and the closed forms in float64 (``_dependency_models.closed_form``).
The statistics the drivers solved with are recorded right after the merge,
before damping.

Every case runs plain (no ReQuant), with ReQuant ``mismatch="none"`` (Phase 2
on shared inputs, H-only) and with ``mismatch="paired"`` (Phase 2 against the
paired reference output; the statistic is passed as collected and the solve
applies the fixed compensation ``REQUANT_COMPENSATION`` itself).
"""
from __future__ import annotations

import contextlib
from unittest.mock import patch

import pytest
import torch

import auto_quant.calibration.driver as driver
from auto_quant import GPTAQConfig, GPTQConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.config import ReQuantHParams
from auto_quant.modeling.analyzer import ModelAnalyzer

from _dependency_models import (
    build_model,
    calibration_batches,
    clone,
    closed_form,
    execution_order,
    linear_inputs,
    relative_error,
)

STEPS = 6
#: Collected-vs-reference error of a correct schedule (float32 accumulation) and
#: the smallest error a stale schedule shows on these fixtures (see the negative
#: controls); two orders of magnitude apart.
EXACT, STALE = 2e-4, 2e-2


def _requant(mismatch):
    return ReQuantHParams(
        num_sweeps=4, num_candidates=2, strategy="parallel_greedy",
        threshold="exact", mismatch=mismatch, min_gain_eps=0.2, lambda_anchor=0.0,
    )


def _config(algorithm, mismatch=None, **overrides):
    """``mismatch``: ``None`` (no ReQuant), ``"none"`` (H-only Phase 2) or ``"paired"``."""
    assert mismatch in (None, "none", "paired"), mismatch
    cls = GPTAQConfig if algorithm == "gptaq" else GPTQConfig
    fields = dict(
        bits=4, sym=True, group_size=-1, act_order=False, clip_scale_search=False,
        damp_percent=0.01, rotation=RotationConfig(enabled=False),
    )
    if algorithm == "gptaq":
        fields["alpha"] = 0.25
    if mismatch is not None:
        fields.update(use_requant=True, requant=_requant(mismatch))
    fields.update(overrides)
    return cls(**fields)


@contextlib.contextmanager
def recorded_statistics():
    """``{(layer, name): {"H", "dXXT", "n"}}`` as merged, before any solve of the step."""
    record: dict = {}
    layer = {"index": None}
    real_open, real_group, real_stage = driver._open_block, driver._merge_group_hessians, driver._merge_stage_hessians

    def open_block(session, index, **kwargs):
        layer["index"] = index
        return real_open(session, index, **kwargs)

    def keep(names, wrappers):
        for name in names:
            wrapper = wrappers[name]
            dxxt = getattr(wrapper, "dXXT", None)
            record[(layer["index"], name)] = {
                "H": wrapper.H.detach().clone(),
                "dXXT": None if dxxt is None else dxxt.detach().clone(),
                "n": int(wrapper.nsamples),
            }

    def merge_group(dpc, names, wrappers, shared, collect_dxxt, dev):
        real_group(dpc, names, wrappers, shared, collect_dxxt, dev)
        keep(names, wrappers)

    def merge_stage(dpc, group_states, dev):
        real_stage(dpc, group_states, dev)
        for names, wrappers, _shared, _collect in group_states:
            keep(names, wrappers)

    with patch.object(driver, "_open_block", open_block), \
            patch.object(driver, "_merge_group_hessians", merge_group), \
            patch.object(driver, "_merge_stage_hessians", merge_stage):
        yield record


def _errors(record, model, original, batches):
    """Per projection: error of the solved-with ``H`` / ``dXXT`` against the final model's."""
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    errors = {}
    for key, stats in record.items():
        U, X = student[key], teacher[key]
        assert stats["n"] == U.shape[0], (key, stats["n"], U.shape[0])
        if U.shape[0] == 0:
            assert not bool(stats["H"].any()), key
            continue
        paired = stats["dXXT"] is not None
        H, C, _ = closed_form(U, X if paired else None)
        errors[key] = {"H": relative_error(stats["H"], H)}
        if paired:
            # Relative to the size of the factors, not of the (possibly tiny) product.
            scale = (2.0 / U.shape[0]) * (X - U).norm() * U.norm()
            errors[key]["dXXT"] = float((stats["dXXT"].double() - C).norm() / scale.clamp_min(1e-30))
    return errors


CASES = [("gptq", None), ("gptq", "none"), ("gptq", "paired"),
         ("gptaq", None), ("gptaq", "none"), ("gptaq", "paired")]
#: Plain, and Phase 2 against the paired reference output.
PAIRED_CASES = [("gptq", None), ("gptq", "paired"), ("gptaq", "paired")]


@pytest.mark.parametrize("algorithm,mismatch", CASES)
def test_statistics_are_collected_on_finalized_predecessors(algorithm, mismatch):
    original = build_model()
    batches = calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_statistics() as record:
        driver.run_gptq_family(model, _config(algorithm, mismatch), batches, device="cpu", seqlen=STEPS)

    errors = _errors(record, model, original, batches)
    # Every quantized projection was recorded, including the ones a stale order gets wrong.
    for layer in range(len(model.model.layers)):
        for name in execution_order(original, batches[0])[layer]:
            if not name.endswith("shared_expert_gate"):
                assert (layer, name) in errors, (layer, name)
    worst = max(errors.items(), key=lambda item: max(item[1].values()))
    assert max(worst[1].values()) < EXACT, f"stale statistics: {worst}"
    paired = [key for key, error in errors.items() if "dXXT" in error]
    # The paired statistic exists for GPTAQ's Phase 1 and for a paired Phase 2 only.
    assert bool(paired) == (algorithm == "gptaq" or mismatch == "paired"), paired
    assert not any(".experts." in name for _layer, name in paired)


def _registration_order(self, block):
    """The grouping before the fix: members grouped as today, groups in registration order."""
    linears = self.find_block_linears(block)
    groups, order = {}, []
    for name in linears:
        parent, _, leaf = name.rpartition(".")
        kind = "attn_in" if leaf in {"q_proj", "k_proj", "v_proj"} else "mlp_in" if leaf in {"gate_proj", "up_proj"} else name
        key = (parent, kind)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(name)
    return [groups[key] for key in order]


@pytest.mark.parametrize("algorithm,mismatch", PAIRED_CASES)
def test_registration_order_is_measurably_stale(algorithm, mismatch, monkeypatch):
    """Negative control: solving in registration order collects stale inputs for every output projection."""
    monkeypatch.setenv("AUTOQUANT_FORWARD_ORDER_CHECK", "0")
    original = build_model()
    batches = calibration_batches(steps=STEPS)
    model = clone(original)
    with patch.object(ModelAnalyzer, "get_sequential_groups", _registration_order), \
            recorded_statistics() as record:
        driver.run_gptq_family(model, _config(algorithm, mismatch), batches, device="cpu", seqlen=STEPS)

    errors = _errors(record, model, original, batches)
    stale = {key for key, error in errors.items() if error["H"] > STALE}
    for name in ("linear_attn.out_proj", "mlp.shared_expert.down_proj", "mlp.experts.0.down_proj"):
        assert (0, name) in stale, (name, errors[(0, name)])
    assert (1, "self_attn.o_proj") in stale, errors[(1, "self_attn.o_proj")]
    # Projections that read the block input directly are unaffected by the order.
    assert errors[(0, "linear_attn.in_proj_qkv")]["H"] < EXACT


VARIANTS = {
    # name: (model kwargs, batch kwargs, config overrides)
    "act-order": ({}, {}, {"act_order": True}),
    "dense-mlp": ({"mlp": "dense"}, {}, {}),
    "forward-registered": ({"reverse": False}, {}, {}),
    "skipped-reader": ({}, {}, {"ignore_layers": ("in_proj_b", "shared_expert.up_proj")}),
    "g128-w4": ({"d": 128, "h": 256, "n_exp": 3, "blocked": (2,)}, {"windows": 9, "steps": 16},
                {"group_size": 128, "act_order": True}),
    "g128-w3": ({"d": 128, "h": 256, "n_exp": 3, "blocked": (2,)}, {"windows": 9, "steps": 16},
                {"group_size": 128, "act_order": True, "bits": 3}),
}


@pytest.mark.parametrize("algorithm,mismatch", PAIRED_CASES)
@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_order_holds_across_architectures_and_grids(variant, algorithm, mismatch):
    """Activation ordering, dense MLPs, skipped projections, symmetric G128 at W4 / W3 on wide projections."""
    model_kwargs, batch_kwargs, overrides = VARIANTS[variant]
    batch_kwargs = {"steps": STEPS, **batch_kwargs}
    original = build_model(**model_kwargs)
    batches = calibration_batches(**batch_kwargs)
    model = clone(original)
    with recorded_statistics() as record:
        quantizers = driver.run_gptq_family(
            model, _config(algorithm, mismatch, **overrides), batches, device="cpu", seqlen=batch_kwargs["steps"]
        )
    errors = _errors(record, model, original, batches)
    worst = max(errors.items(), key=lambda item: max(item[1].values()))
    assert max(worst[1].values()) < EXACT, f"stale statistics: {worst}"
    assert all(torch.isfinite(param).all() for param in model.parameters())
    skipped = overrides.get("ignore_layers", ())
    for layer, block in enumerate(model.model.layers):
        source = original.model.layers[layer]
        for name, linear in block.named_modules():
            if not isinstance(linear, torch.nn.Linear):
                continue
            untouched = torch.equal(linear.weight, source.get_submodule(name).weight)
            key = f"model.layers.{layer}.{name}"
            if name.endswith("shared_expert_gate") or any(part in name for part in skipped):
                # Full precision, and still an input of the projections downstream of it.
                assert untouched and key not in quantizers, name
            elif (layer, name) in errors:
                assert not untouched and key in quantizers, name


def _calibration_stream_inputs(model, batches, a_bits):
    """Innermost-linear inputs of ``model`` with the driver's activation wrappers re-installed."""
    probe = clone(model)
    for layer in probe.model.layers:
        driver.wrap_block_actquant(layer)
        driver.configure_block_actquant(layer, a_bits=a_bits, a_asym=True, a_clip_ratio=0.9, a_groupsize=-1)
    return {
        (layer, name.removesuffix(".module")): value
        for (layer, name), value in linear_inputs(probe, batches).items()
    }


@pytest.mark.parametrize("algorithm,mismatch", PAIRED_CASES)
def test_wrapped_projections_are_collected_at_the_innermost_linear(algorithm, mismatch):
    """W4A8: statistics hooks sit behind the activation wrappers; the order is the same.

    With ReQuant (or GPTAQ) the calibration stream is activation-quantized;
    plain GPTQ calibrates on unquantized activations through identity
    wrappers. Either way the statistics are those of the stream the run used.
    """
    from auto_quant.config import resolve_requant_policy

    original, batches = build_model(), calibration_batches(steps=STEPS)
    model = clone(original)
    config = _config(algorithm, mismatch, a_bits=8)
    with recorded_statistics() as record:
        driver.run_gptq_family(model, config, batches, device="cpu", seqlen=STEPS)
    streams = {True: _calibration_stream_inputs(model, batches, 8), False: linear_inputs(model, batches)}
    quantized = bool(resolve_requant_policy(config).calib_act_quant)
    assert quantized == (algorithm == "gptaq" or mismatch is not None)

    def worst(inputs):
        return max(
            relative_error(stats["H"], closed_form(inputs[key])[0])
            for key, stats in record.items()
            if inputs[key].shape[0] and ".experts." not in key[1]
        )

    for key, stats in record.items():
        assert stats["n"] == streams[quantized][key].shape[0], key
    assert worst(streams[quantized]) < EXACT
    assert worst(streams[not quantized]) > 100 * EXACT  # the two streams differ: the check is not vacuous


# -- the real architecture ------------------------------------------------------------------


def _tiny_qwen35_moe():
    """A randomly initialised Qwen3.5-MoE of the installed ``transformers`` (unfused experts)."""
    configuration = pytest.importorskip("transformers.models.qwen3_5_moe.configuration_qwen3_5_moe")
    modeling = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    from auto_quant.modeling.moe_unfuse import unfuse_loaded_experts

    torch.manual_seed(0)
    config = configuration.Qwen3_5MoeTextConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=64, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, num_experts_per_tok=2, num_experts=4,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 0, 0]},
    )
    model = modeling.Qwen3_5MoeForCausalLM(config).eval()
    for param in model.parameters():
        if param.dim() >= 2:
            torch.nn.init.normal_(param, std=1.0 / param.shape[-1] ** 0.5)
    assert unfuse_loaded_experts(model)
    ids = torch.randint(0, 64, (5, 12), generator=torch.Generator().manual_seed(1))
    return model, [ids[i : i + 2] for i in range(0, 5, 2)]


def test_qwen35_registers_the_linear_attention_output_projection_first():
    """The fact the whole change rests on, on the installed ``transformers`` classes."""
    model, batches = _tiny_qwen35_moe()
    analyzer = ModelAnalyzer(model)
    block = analyzer.get_layers()[0]
    registered = [names[0] for names in analyzer.get_registration_groups(block)]
    executed = execution_order(model, batches[0])[0]
    readers = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"]
    assert registered[0] == "linear_attn.out_proj" and registered[1:5] == readers
    assert executed[:5] == readers + ["linear_attn.out_proj"]
    ordered = [names[0] for names in analyzer.get_sequential_groups(block)]
    assert ordered[:5] == readers + ["linear_attn.out_proj"] and ordered[5:] == registered[5:]
    # The full-attention block is registered in forward order: nothing moves.
    full = analyzer.get_layers()[1]
    assert analyzer.get_sequential_groups(full) == analyzer.get_registration_groups(full)
    assert driver._calibration_order_identity(analyzer, _config("gptq")) == "dependency"


@pytest.mark.parametrize(
    "algorithm,mismatch", [("gptq", None), ("gptq", "none"), ("gptq", "paired"), ("gptaq", None), ("gptaq", "paired")]
)
def test_qwen35_statistics_are_collected_on_finalized_predecessors(algorithm, mismatch):
    original, batches = _tiny_qwen35_moe()
    model = clone(original)
    with recorded_statistics() as record:
        driver.run_gptq_family(model, _config(algorithm, mismatch), batches, device="cpu", seqlen=12)
    errors = _errors(record, model, original, batches)
    assert (0, "linear_attn.out_proj") in errors and (1, "self_attn.o_proj") in errors
    worst = max(errors.items(), key=lambda item: max(item[1].values()))
    assert max(worst[1].values()) < EXACT, f"stale statistics: {worst}"


def test_qwen35_registration_order_is_measurably_stale(monkeypatch):
    """Negative control on the real architecture: only ``linear_attn.out_proj`` was affected."""
    monkeypatch.setenv("AUTOQUANT_FORWARD_ORDER_CHECK", "0")
    original, batches = _tiny_qwen35_moe()
    model = clone(original)
    with patch.object(ModelAnalyzer, "get_sequential_groups", ModelAnalyzer.get_registration_groups), \
            recorded_statistics() as record:
        driver.run_gptq_family(model, _config("gptq"), batches, device="cpu", seqlen=12)
    errors = _errors(record, model, original, batches)
    assert errors[(0, "linear_attn.out_proj")]["H"] > STALE, errors[(0, "linear_attn.out_proj")]
    others = {key: error["H"] for key, error in errors.items() if key != (0, "linear_attn.out_proj")}
    assert max(others.values()) < EXACT, max(others.items(), key=lambda item: item[1])
