"""Residual-stream diagnostics (``auto_quant.calibration.residual_diagnostics``).

The diagnostics are offline measurements. They are checked here against
quantities computed without them (whole-model forwards with plain hooks),
and used to state what each RTN statistics schedule guarantees:

* ``single_pass`` descends every projection's objective on the inputs of the
  RTN block (*frozen*); on the inputs the refined block produces (*updated*)
  the objective of a downstream projection can get worse (a *reversal*);
* ``dependency_aware`` collects every projection's statistics on its updated
  inputs, so on the calibration set there is no reversal;
* neither says anything about the block's *output* error: a more accurate
  increment can give a less accurate output.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import auto_quant.calibration.driver as driver
from auto_quant.calibration.residual_diagnostics import (
    ResidualDecomposition,
    diagnose_block,
    input_staleness,
    observe_blocks,
)
from auto_quant.modeling.analyzer import ModelAnalyzer

import test_gptq_dependency_order as gptq_tests
import test_rtn_calibration_schedule as rtn_tests
from _dependency_models import (
    block_outputs,
    build_model,
    calibration_batches,
    clone,
    linear_inputs,
    paired_loss,
)

STEPS = 6


class _ScalarBlock(nn.Module):
    """``x + q x``: a residual block with one projection."""

    def __init__(self, q):
        super().__init__()
        self.proj = nn.Linear(1, 1, bias=False)
        self.proj.weight.data.fill_(q)

    def forward(self, x):
        return x + self.proj(x)


def test_increment_error_can_fall_while_output_error_rises():
    """Deterministic counterexample, and the identity that explains it.

    Teacher ``x + x`` at ``t = 1``; the student arrives at ``s = 1.5``
    (``e = 0.5``). Moving the student's weight from 0.5 to 0.75, towards the
    teacher's 1.0, shrinks the increment error from -0.25 to 0.125 but turns
    it to the side of the incoming error: the output error grows from 0.25
    to 0.625.
    """
    block = _ScalarBlock(0.75)
    weights = {
        "teacher": {"proj": torch.tensor([[1.0]])},
        "initial": {"proj": torch.tensor([[0.5]])},
        "refined": {"proj": torch.tensor([[0.75]])},
    }
    student, teacher = torch.tensor([[[1.5]]]), torch.tensor([[[1.0]]])
    diagnosis = diagnose_block(block, weights, [(student, teacher)], beta=1.0)
    residual = diagnosis.residual
    assert residual.input_error == pytest.approx(0.25)
    assert residual.increment_before == pytest.approx(0.0625) and residual.increment_after == pytest.approx(0.015625)
    assert residual.output_before == pytest.approx(0.0625) and residual.output_after == pytest.approx(0.390625)
    assert residual.delta_increment < 0 < residual.delta_output
    assert residual.cross_term == pytest.approx(2 * 0.5 * (0.125 - (-0.25)))
    assert residual.delta_output == pytest.approx(residual.delta_increment + residual.cross_term, abs=1e-15)
    assert residual.as_dict()["increment_more_accurate"] and residual.as_dict()["output_less_accurate"]
    # The block still holds the weight it came with.
    assert block.proj.weight.item() == 0.75

    # The projection's own objective agrees with the increment, not with the output:
    # L_1(q) = 2 (w t - q s)^2 on the (unchanged) input.
    losses = diagnosis.projections["proj"]
    assert losses.frozen_before == pytest.approx(2 * (1.0 - 0.5 * 1.5) ** 2)
    assert losses.frozen_after == pytest.approx(2 * (1.0 - 0.75 * 1.5) ** 2)
    assert losses.improved_frozen and losses.improved_updated and not losses.reversed


def test_residual_identity_holds_for_arbitrary_tensors():
    generator = torch.Generator().manual_seed(0)
    s, t, before, after, reference = (torch.randn(3, 7, 5, generator=generator) for _ in range(5))
    residual = ResidualDecomposition()
    residual.add(s, t, before, after, reference)
    residual.add(s * 2, t, before, after * 0.5, reference)
    assert residual.tokens == 42
    scale = abs(residual.delta_output) + abs(residual.delta_increment) + abs(residual.cross_term)
    assert abs(residual.identity_gap) < 1e-12 * scale


def _observed_rtn(schedule, beta, *, windows):
    original, batches = build_model(), calibration_batches(steps=STEPS)
    model = clone(original)
    with rtn_tests.recorded_run(model) as record, observe_blocks(windows=windows) as observed:
        driver.run_rtn(model, rtn_tests._config(schedule, beta), batches, device="cpu", seqlen=STEPS)
    return original, model, batches, record, observed


@pytest.mark.parametrize("schedule", rtn_tests.SCHEDULES)
def test_observed_blocks_match_direct_evaluation(schedule):
    """Block errors and projection losses against whole-model forwards of the finished model."""
    beta = 1.0
    original, model, batches, record, observed = _observed_rtn(schedule, beta, windows=5)
    # Observing changes nothing: same weights as an unobserved run.
    plain = clone(original)
    driver.run_rtn(plain, rtn_tests._config(schedule, beta), batches, device="cpu", seqlen=STEPS)
    expected = dict(plain.named_parameters())
    assert all(torch.equal(param, expected[name]) for name, param in model.named_parameters())

    student_out, teacher_out = block_outputs(model, batches), block_outputs(original, batches)
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    assert [entry["layer"] for entry in observed] == [0, 1]
    previous = 0.0
    for entry in observed:
        layer, residual = entry["layer"], entry["residual"]
        assert entry["refined"] and entry["windows"] == 5 and residual["tokens"] == 5 * STEPS
        output_error = float((student_out[layer].double() - teacher_out[layer].double()).pow(2).sum())
        assert residual["output_after"] == pytest.approx(output_error, rel=1e-9)
        assert residual["input_error"] == pytest.approx(previous, rel=1e-9, abs=1e-30)
        previous = output_error
        scale = abs(residual["delta_output"]) + abs(residual["delta_increment"]) + abs(residual["cross_term"])
        assert abs(residual["identity_gap"]) <= 1e-9 * scale
        for losses in entry["losses"]:
            key = (layer, losses["name"])
            if key not in record.jobs:
                assert losses["tokens_frozen"] == 0  # the expert no token reaches
                continue
            W = original.model.layers[layer].get_submodule(losses["name"]).weight.detach()
            Q = model.model.layers[layer].get_submodule(losses["name"]).weight.detach()
            X = teacher[key] if losses["paired"] else None
            direct = float(paired_loss(W, Q, student[key], X, beta if losses["paired"] else 0.0).sum())
            assert losses["updated_after"] == pytest.approx(direct, rel=1e-9)
            start = float(paired_loss(W, record.jobs[key]["start"], student[key], X, losses["beta"]).sum())
            assert losses["updated_before"] == pytest.approx(start, rel=1e-9)
            assert losses["paired"] == (".experts." not in losses["name"])


def test_single_pass_descends_on_frozen_inputs_and_can_reverse_on_updated_ones():
    """What the default schedule guarantees, and what it does not."""
    _original, _model, _batches, record, observed = _observed_rtn("single_pass", 1.0, windows=5)
    solved = [
        losses for entry in observed for losses in entry["losses"] if (entry["layer"], losses["name"]) in record.jobs
    ]
    assert len(solved) == len(record.jobs)
    # Descent of each objective on the inputs its statistics came from.
    assert all(losses["frozen_after"] <= losses["frozen_before"] * (1 + 1e-9) for losses in solved)
    # ... but some get worse once their predecessors are refined. Never the attention
    # readers: they read the block input, which no refinement of this block changes.
    reversed_names = [losses["name"] for losses in solved if losses["reversed"]]
    assert reversed_names, "this fixture is expected to show reversals"
    first_stage = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "q_proj", "k_proj", "v_proj")
    assert not any(name.rsplit(".", 1)[-1] in first_stage for name in reversed_names)
    for losses in solved:
        if losses["name"].rsplit(".", 1)[-1] in first_stage:
            assert losses["updated_before"] == losses["frozen_before"]
            assert losses["updated_after"] == losses["frozen_after"]
    assert sum(entry["reversals"] for entry in observed) == len(reversed_names)
    assert max(entry["max_reversal"] for entry in observed) > 0.0


@pytest.mark.parametrize("beta", [0.0, 0.25, 1.0])
def test_dependency_aware_has_no_reversal_on_the_calibration_set(beta):
    """Every objective is descended on the inputs the refined block gives the projection."""
    _original, _model, _batches, record, observed = _observed_rtn("dependency_aware", beta, windows=5)
    solved = [
        losses for entry in observed for losses in entry["losses"] if (entry["layer"], losses["name"]) in record.jobs
    ]
    assert len(solved) == len(record.jobs)
    assert all(losses["updated_after"] <= losses["updated_before"] * (1 + 1e-9) for losses in solved)
    assert sum(entry["reversals"] for entry in observed) == 0


@pytest.mark.parametrize("schedule", rtn_tests.SCHEDULES)
def test_output_error_is_not_what_either_schedule_descends(schedule):
    """Whatever the schedule, the change of the output error is the increment change plus the cross term."""
    _original, _model, _batches, _record, observed = _observed_rtn(schedule, 1.0, windows=5)
    for entry in observed:
        residual = entry["residual"]
        assert residual["delta_output"] == pytest.approx(
            residual["delta_increment"] + residual["cross_term"], rel=1e-9, abs=1e-12
        )
    # Block 0 receives identical states in both streams: no incoming error, no cross term.
    assert observed[0]["residual"]["input_error"] == 0.0 and observed[0]["residual"]["cross_term"] == 0.0
    assert observed[1]["residual"]["input_error"] > 0.0 and observed[1]["residual"]["cross_term"] != 0.0


@pytest.mark.parametrize("algorithm,beta", [("gptq", None), ("gptq", 0.25), ("gptaq", None)])
def test_gptq_family_blocks_report_single_state_errors(algorithm, beta):
    """Without an intermediate state only the errors of the finished block are reported."""
    original, batches = build_model(), calibration_batches(steps=STEPS)
    model = clone(original)
    with observe_blocks(windows=3) as observed:
        driver.run_gptq_family(model, gptq_tests._config(algorithm, beta), batches, device="cpu", seqlen=STEPS)
    student_out, teacher_out = block_outputs(model, batches), block_outputs(original, batches)
    assert [entry["layer"] for entry in observed] == [0, 1]
    for entry in observed:
        layer, residual = entry["layer"], entry["residual"]
        assert not entry["refined"] and entry["losses"] == [] and entry["windows"] == 3
        output_error = float((student_out[layer][:3].double() - teacher_out[layer][:3].double()).pow(2).sum())
        # Three windows are replayed as batches of 2 + 1, the whole-model forwards as 2 + 2 + 1.
        assert residual["output_after"] == pytest.approx(output_error, rel=1e-6)
        assert residual["output_before"] == residual["output_after"] and residual["delta_increment"] == 0.0


def test_input_staleness_closed_form():
    generator = torch.Generator().manual_seed(0)
    W, Q = torch.randn(3, 4, generator=generator), torch.randn(3, 4, generator=generator)
    U, V = torch.randn(7, 4, generator=generator), torch.randn(5, 4, generator=generator)
    row = input_staleness(W, Q, U, V)
    D = W.double() - Q.double()
    H_collected, H_final = U.double().T @ U.double(), V.double().T @ V.double()
    assert row["loss_collected"] == pytest.approx(float(torch.trace(D @ H_collected @ D.T)), rel=1e-12)
    assert row["loss_final"] == pytest.approx(float(torch.trace(D @ H_final @ D.T)), rel=1e-12)
    assert row["statistics_gap"] == pytest.approx(float((H_collected - H_final).norm() / H_final.norm()), rel=1e-12)
    assert row["loss_gap"] == pytest.approx(abs(row["loss_final"] - row["loss_collected"]) / row["loss_final"])
    assert (row["tokens_collected"], row["tokens_final"]) == (7, 5)
    same = input_staleness(W, Q, U, U)
    assert same["statistics_gap"] == 0.0 and same["loss_gap"] == 0.0


@pytest.mark.parametrize("algorithm,beta", [("gptq", None), ("gptq", 0.25), ("gptaq", 0.25)])
def test_gptq_family_statistics_inputs_are_those_of_the_finished_block(algorithm, beta, monkeypatch):
    """In dependency order no projection is calibrated on stale inputs; in registration order
    every output projection of the toy model (registered before what it reads) is."""
    original, batches = build_model(), calibration_batches(steps=STEPS)
    config = gptq_tests._config(algorithm, beta)

    def observe():
        model = clone(original)
        with observe_blocks(windows=5) as observed:
            driver.run_gptq_family(model, config, batches, device="cpu", seqlen=STEPS)
        rows = {
            f"{entry['layer']}.{row['name']}": row for entry in observed for row in entry["collected_inputs"]
        }
        return rows, sum(entry["stale_inputs"] for entry in observed)

    rows, stale = observe()
    assert len(rows) >= 30 and stale == 0
    assert max(row["statistics_gap"] for row in rows.values()) < 1e-10
    assert max(row["loss_gap"] for row in rows.values() if row["loss_gap"] is not None) < 1e-10

    monkeypatch.setenv("AUTOQUANT_FORWARD_ORDER_CHECK", "0")
    monkeypatch.setattr(ModelAnalyzer, "get_sequential_groups", gptq_tests._registration_order)
    rows, stale = observe()
    stale_names = {name for name, row in rows.items() if row["statistics_gap"] > 1e-6}
    assert stale == len(stale_names) > 0
    # Stale: the projections that read what another projection of their branch wrote, and the
    # MLP readers of the second block's attention, never an attention reader.
    assert all(name.rsplit(".", 1)[-1] in ("out_proj", "o_proj", "down_proj", "fc_b") for name in stale_names)
    assert {"0.linear_attn.out_proj", "1.self_attn.o_proj"} <= stale_names
    assert min(rows[name]["statistics_gap"] for name in ("0.linear_attn.out_proj", "1.self_attn.o_proj")) > 1e-2


def test_observer_restores_the_driver():
    names = ("_quantize_rtn_block", "_quantize_gptq_block", "requant_layer", "_collect_statistics")
    before = [getattr(driver, name) for name in names]
    with pytest.raises(RuntimeError, match="boom"), observe_blocks():
        assert [getattr(driver, name) for name in names] != before
        raise RuntimeError("boom")
    assert [getattr(driver, name) for name in names] == before
