"""Dependency order of a block's projections (``auto_quant.modeling.dependency``).

Structure only; the numerical consequences are in
``test_gptq_dependency_order.py`` and ``test_rtn_calibration_schedule.py``.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import auto_quant.calibration.driver as driver
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.dependency import (
    CalibrationOrderError,
    ForwardOrderWitness,
    dependency_stages,
    feeds,
    may_feed,
    order_groups_by_dependency,
    projection_site,
)

import test_gptq_dependency_order as gptq_tests
import test_rtn_calibration_schedule as rtn_tests
from _dependency_models import build_model, calibration_batches, clone, execution_order

QWEN35_REGISTRATION = [
    ["linear_attn.out_proj"],
    ["linear_attn.in_proj_qkv"], ["linear_attn.in_proj_z"], ["linear_attn.in_proj_b"], ["linear_attn.in_proj_a"],
    ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"], ["mlp.shared_expert.down_proj"],
    ["mlp.experts.0.gate_proj", "mlp.experts.0.up_proj"], ["mlp.experts.0.down_proj"],
    ["mlp.experts.1.gate_proj", "mlp.experts.1.up_proj"], ["mlp.experts.1.down_proj"],
]


def test_projection_sites():
    site = projection_site("linear_attn.out_proj")
    assert (site.branch, site.role, site.moe) == ("linear_attn", "out", None)
    assert projection_site("linear_attn.in_proj_qkv").role == "in"
    assert projection_site("self_attn.q_proj").role == "in" and projection_site("self_attn.o_proj").role == "out"
    site = projection_site("mlp.experts.17.down_proj")
    assert (site.branch, site.role, site.moe) == ("mlp.experts.17", "out", "mlp")
    assert projection_site("mlp.shared_expert.gate_proj").moe == "mlp"
    assert projection_site("mlp.down_proj").moe is None
    # An activation-quantization wrapper keeps the projection's place.
    wrapped = projection_site("mlp.experts.17.down_proj.module")
    assert (wrapped.branch, wrapped.role, wrapped.moe) == ("mlp.experts.17", "out", "mlp")
    assert projection_site("mlp.fc_b").role == ""  # not declared


def test_declared_and_possible_feeding():
    assert feeds("linear_attn.in_proj_z", "linear_attn.out_proj")
    assert not feeds("linear_attn.out_proj", "linear_attn.in_proj_z")
    assert feeds("mlp.experts.3.up_proj", "mlp.experts.3.down_proj")
    assert not feeds("mlp.experts.3.up_proj", "mlp.experts.4.down_proj")
    assert not feeds("self_attn.q_proj", "mlp.down_proj")  # another branch: order kept, not declared
    # Ruled out: readers of one input, and parallel experts of one MoE (routed or shared).
    assert not may_feed("self_attn.q_proj", "self_attn.k_proj")
    assert not may_feed("mlp.experts.3.down_proj", "mlp.experts.4.gate_proj")
    assert not may_feed("mlp.shared_expert.down_proj", "mlp.experts.4.gate_proj")
    # Everything else may, undeclared names included.
    assert may_feed("self_attn.o_proj", "mlp.gate_proj") and may_feed("mlp.fc_b", "mlp.fc_a")
    assert may_feed("a.mlp.experts.0.down_proj", "b.mlp.experts.1.gate_proj")  # experts of different MoEs


def test_order_moves_only_what_a_dependency_requires():
    ordered = order_groups_by_dependency(QWEN35_REGISTRATION)
    assert ordered == QWEN35_REGISTRATION[1:5] + [QWEN35_REGISTRATION[0]] + QWEN35_REGISTRATION[5:]
    # A list already in dependency order comes back unchanged (Llama, dense Qwen).
    llama = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], ["self_attn.o_proj"],
             ["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]
    assert order_groups_by_dependency(llama) == llama
    assert order_groups_by_dependency(ordered) == ordered
    # Groups without a declared dependency keep their relative order around the moved one.
    mixed = [["x.fc_b"], ["m.down_proj"], ["y.fc_a"], ["m.gate_proj", "m.up_proj"], ["z.other"]]
    assert order_groups_by_dependency(mixed) == [
        ["x.fc_b"], ["y.fc_a"], ["m.gate_proj", "m.up_proj"], ["m.down_proj"], ["z.other"]
    ]
    # A skipped predecessor leaves nothing to wait for.
    assert order_groups_by_dependency([["a.out_proj"], ["b.q_proj"]]) == [["a.out_proj"], ["b.q_proj"]]


def test_stages_separate_everything_that_may_feed():
    stages = dependency_stages(order_groups_by_dependency(QWEN35_REGISTRATION))
    assert [[names[0] for names in stage] for stage in stages] == [
        ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"],
        ["linear_attn.out_proj"],
        ["mlp.shared_expert.gate_proj", "mlp.experts.0.gate_proj", "mlp.experts.1.gate_proj"],
        ["mlp.shared_expert.down_proj", "mlp.experts.0.down_proj", "mlp.experts.1.down_proj"],
    ]
    for index, stage in enumerate(stages):
        names = [name for group in stage for name in group]
        assert not any(may_feed(a, b) for a in names for b in names)
        later = [name for other in stages[index + 1:] for group in other for name in group]
        assert not any(feeds(a, b) for a in later for b in names)
    # Undeclared projections are never collected together.
    assert dependency_stages([["m.fc_a"], ["m.fc_b"]]) == [[["m.fc_a"]], [["m.fc_b"]]]


def test_shared_input_groups_are_decided_by_the_activation_not_the_shape():
    """Group members read one activation; equal shapes elsewhere do not make a group."""
    model, batches = build_model(), calibration_batches()
    analyzer = ModelAnalyzer(model)
    seen = {}
    handles = []
    for index, block in enumerate(analyzer.get_layers()):
        for name, linear in analyzer.find_block_linears(block).items():
            handles.append(linear.register_forward_pre_hook(
                lambda _m, args, key=(index, name): seen.setdefault(key, args[0].detach().clone())
            ))
    with torch.no_grad():
        model(batches[0])
    for handle in handles:
        handle.remove()
    for index, block in enumerate(analyzer.get_layers()):
        groups = analyzer.get_sequential_groups(block)
        assert sorted(name for names in groups for name in names) == sorted(analyzer.find_block_linears(block))
        for names in groups:
            called = [name for name in names if (index, name) in seen]
            assert called in ([], list(names)), (index, names)  # the blocked expert is never called
            for name in called[1:]:
                assert torch.equal(seen[(index, name)], seen[(index, called[0])]), (index, names)
        grouped = {name: tuple(names) for names in groups for name in names}
        # Same shape, different activations: experts 0 and 1, and the routed vs the shared expert.
        assert grouped["mlp.experts.0.gate_proj"] != grouped["mlp.experts.1.gate_proj"]
        assert grouped["mlp.experts.0.down_proj"] != grouped["mlp.shared_expert.down_proj"]
        assert grouped["mlp.experts.0.gate_proj"] == ("mlp.experts.0.gate_proj", "mlp.experts.0.up_proj")


@pytest.mark.parametrize("reverse", [True, False])
def test_analyzer_order_follows_the_forward_whatever_the_registration(reverse):
    model, batches = build_model(reverse=reverse), calibration_batches()
    analyzer = ModelAnalyzer(model)
    executed = execution_order(model, batches[0])
    for index, block in enumerate(analyzer.get_layers()):
        position = {name: rank for rank, name in enumerate(executed[index])}
        groups = analyzer.get_sequential_groups(block)
        for earlier_index, earlier in enumerate(groups):
            for later in groups[earlier_index + 1:]:
                for a in earlier:
                    for b in later:
                        if feeds(b, a):
                            pytest.fail(f"{b} feeds {a} but is solved after it")
                        if a in position and b in position and may_feed(b, a):
                            assert position[a] < position[b], (a, b)
        registration = analyzer.get_registration_groups(block)
        assert (groups == registration) == (not reverse)
        assert sorted(map(tuple, groups)) == sorted(map(tuple, registration))


class _Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.second = nn.Linear(4, 4, bias=False)
        self.first = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.second(torch.tanh(self.first(x)))


def test_witness_reports_a_pending_projection_that_ran_first():
    chain = _Chain()
    with ForwardOrderWitness({"second": chain.second}, {"first": chain.first}) as witness:
        chain(torch.randn(2, 4))
    assert witness.violations() == [("first", "second")]
    with pytest.raises(CalibrationOrderError, match="first runs before second.*AUTOQUANT_FORWARD_ORDER_CHECK=0"):
        witness.check("layer 3: ")
    assert not chain.first._forward_pre_hooks and not chain.second._forward_pre_hooks
    # The correct schedule, and a pending projection the structure rules out, pass.
    with ForwardOrderWitness({"first": chain.first}, {"second": chain.second}) as witness:
        chain(torch.randn(2, 4))
    witness.check()
    with ForwardOrderWitness({"m.experts.1.gate_proj": chain.second}, {"m.experts.0.down_proj": chain.first}) as witness:
        chain(torch.randn(2, 4))
    witness.check()
    # A projection the forward never called is not judged.
    with ForwardOrderWitness({"second": chain.second}, {"first": chain.first}) as witness:
        chain.second(torch.randn(2, 4))
    witness.check()


#: Both drivers, with and without a paired Phase 2 (RTN + ReQuant always collects by stage).
UNDECLARED_RUNS = {
    "gptq-plain": (driver.run_gptq_family, lambda: gptq_tests._config("gptq")),
    "gptq": (driver.run_gptq_family, lambda: gptq_tests._config("gptq", "paired")),
    "gptaq": (driver.run_gptq_family, lambda: gptq_tests._config("gptaq", "paired")),
    "rtn": (driver.run_rtn, lambda: rtn_tests._config()),
    "rtn-h-only": (driver.run_rtn, lambda: rtn_tests._config(mismatch="none")),
}


@pytest.mark.parametrize("runner", sorted(UNDECLARED_RUNS))
def test_undeclared_projections_registered_against_the_forward_are_refused(runner, monkeypatch):
    """Names the declaration does not know cannot be reordered: the run stops instead of going stale."""
    batches = calibration_batches(steps=6)
    run_driver, make_config = UNDECLARED_RUNS[runner]

    def run(model):
        return run_driver(model, make_config(), batches, device="cpu", seqlen=6)

    refused = build_model(mlp="unnamed", reverse=True)
    with pytest.raises(CalibrationOrderError, match=r"layer 0: .*mlp\.fc_a runs before mlp\.fc_b"):
        run(refused)
    # The refusal leaves no hook behind.
    for module in refused.modules():
        assert not module._forward_pre_hooks and not module._forward_hooks
    # Registered in forward order the same projections are calibrated normally.
    forward = build_model(mlp="unnamed", reverse=False)
    before = clone(forward)
    run(forward)
    assert not torch.equal(forward.model.layers[0].mlp.fc_b.weight, before.model.layers[0].mlp.fc_b.weight)
    # The check can be switched off (the run then proceeds on stale inputs, as it used to).
    monkeypatch.setenv("AUTOQUANT_FORWARD_ORDER_CHECK", "0")
    run(build_model(mlp="unnamed", reverse=True))


def test_registration_order_is_refused_when_the_check_is_on():
    """The schedule the GPTQ family used before: caught on the first statistics forward."""
    model, batches = build_model(), calibration_batches(steps=6)
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(ModelAnalyzer, "get_sequential_groups", ModelAnalyzer.get_registration_groups)
        with pytest.raises(CalibrationOrderError, match=r"linear_attn\.in_proj_\w+ runs before linear_attn\.out_proj"):
            driver.run_gptq_family(model, gptq_tests._config("gptq"), batches, device="cpu", seqlen=6)
    for module in model.modules():
        assert not module._forward_pre_hooks and not module._forward_hooks
