"""RTN + ReQuant statistics schedules (``requant.rtn_calibration_schedule``).

``single_pass`` (the default) collects every projection's statistics on the
block as RTN left it. ``dependency_aware`` refines one dependency stage at a
time and replays the block before each stage, so a projection is refined on
the inputs its refined predecessors produce.

The references never use the calibration driver
(``_dependency_models.reference_rtn_requant``): whole-model forwards with
plain hooks, statistics accumulated per linear in execution order. The
production runs must match them bit for bit, and the statistics they solved
with must equal the closed forms in float64.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import auto_quant.calibration.driver as driver
import auto_quant.kernels.requant as requant_kernel
from auto_quant import RTNConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.config import ReQuantHParams

from _dependency_models import (
    block_linears,
    block_outputs,
    build_model,
    calibration_batches,
    clone,
    closed_form,
    linear_inputs,
    paired_loss,
    reference_rtn_requant,
    relative_error,
)

STEPS = 6
EXACT = 2e-4
SCHEDULES = ("single_pass", "dependency_aware")


def _config(schedule="single_pass", beta=0.25, *, bits=4, group_size=-1, use_requant=True, **requant):
    hparams = dict(
        num_sweeps=4, num_candidates=2, beta=beta, strategy="parallel_greedy", threshold="exact",
        mismatch="paired", min_gain_eps=0.2, lambda_anchor=0.0, rtn_calibration_schedule=schedule,
    )
    hparams.update(requant)
    return RTNConfig(
        bits=bits, sym=True, group_size=group_size, use_requant=use_requant, clip_scale_search=False,
        requant=ReQuantHParams(**hparams), rotation=RotationConfig(enabled=False),
    )


def _named_linears(model):
    return {
        linear: (layer, name)
        for layer, block in enumerate(model.model.layers)
        for name, linear in block_linears(block).items()
    }


@contextlib.contextmanager
def recorded_run(model):
    """Record what a run solves with and what it does to the activation banks.

    ``jobs[(layer, name)]``: the raw statistics and the start weight of every
    ReQuant job. ``stages``: one entry per ``requant_layer`` call (the groups
    it collects, whether either bank moved). ``blocks``: both banks after each
    block. ``teacher_batches``: streamed reference forwards.
    """
    record = SimpleNamespace(jobs={}, stages=[], blocks=[], teacher_batches=0)
    names = _named_linears(model)
    state = {}
    real_execute, real_layer = requant_kernel._execute_requant_jobs, driver.requant_layer
    real_block, real_reference = driver._quantize_rtn_block, driver._StreamedReference.__call__

    def copy(bank):
        return None if bank is None else bank.detach().clone()

    def same(bank, snapshot):
        return (bank is None and snapshot is None) or torch.equal(bank, snapshot)

    def execute(jobs, **kwargs):
        for job in jobs:
            record.jobs[names[job.mod]] = {
                "H": job.H_orig.detach().double().cpu().clone(),
                "dXXT": None if job.dXXT is None else job.dXXT.detach().double().cpu().clone(),
                "energy": None if job.row_energy is None else job.row_energy.detach().double().cpu().clone(),
                "start": job.mod.weight.detach().clone(),
            }
        return real_execute(jobs, **kwargs)

    def layer_call(layer, full, groups, index, *args, **kwargs):
        session = state["session"]
        before = copy(session.fp_inps)
        entry = {
            "layer": index,
            "groups": [list(names) for names in groups],
            "wrapped": sorted({type(module).__name__ for module in full.values()}),
            "student_in": same(session.inps, state["inps"]),
            "teacher_in": same(before, state["fp_inps"]),
        }
        result = real_layer(layer, full, groups, index, *args, **kwargs)
        entry["student_out"] = same(session.inps, state["inps"])
        entry["teacher_moved"] = not same(session.fp_inps, before)
        record.stages.append(entry)
        return result

    def block_call(session, policy, block):
        state.update(session=session, inps=copy(session.inps), fp_inps=copy(session.fp_inps))
        times = real_block(session, policy, block)
        record.blocks.append({
            "layer": block.index, "reference": policy.reference,
            "inps": copy(session.inps), "fp_inps": copy(session.fp_inps),
            "inps_before": state["inps"], "fp_before": state["fp_inps"],
        })
        return times

    def reference_call(self, indices):
        record.teacher_batches += 1
        return real_reference(self, indices)

    with patch.object(requant_kernel, "_execute_requant_jobs", execute), \
            patch.object(driver, "requant_layer", layer_call), \
            patch.object(driver, "_quantize_rtn_block", block_call), \
            patch.object(driver._StreamedReference, "__call__", reference_call):
        yield record


def _quantized(model):
    """``{(layer, name): linear}`` of the linears a run quantizes (the router gate stays FP)."""
    return {key: linear for linear, key in _named_linears(model).items() if "shared_expert_gate" not in key[1]}


def _assert_same_model(model, reference, quantizers, reference_quantizers):
    expected = dict(reference.named_parameters())
    for name, param in model.named_parameters():
        assert torch.equal(param, expected[name]), name
    assert set(quantizers) == set(reference_quantizers)
    for key, quantizer in quantizers.items():
        other = reference_quantizers[key]
        assert torch.equal(quantizer.scale.cpu(), other.scale.cpu()), key
        assert torch.equal(quantizer.zero.cpu(), other.zero.cpu()), key
        assert int(quantizer.maxq) == int(other.maxq), key


def _assert_on_grid(model, quantizers, bits):
    """Every stored weight is an integer code of its own grid, rounded to the stored dtype."""
    for (layer, name), linear in _quantized(model).items():
        quantizer = quantizers[f"model.layers.{layer}.{name}"]
        stored = linear.weight.data
        scale, _zero = quantizer.expanded_params(stored.shape[-1])
        scale = scale.float().expand_as(stored)
        codes = torch.round(stored.float() / scale)
        assert codes.min() >= -(2 ** (bits - 1)) and codes.max() <= 2 ** (bits - 1) - 1, (layer, name)
        assert torch.equal((codes * scale).to(stored.dtype), stored), (layer, name)
        group_index = quantizer.group_index(stored.shape[-1])
        if group_index is not None:
            width = int(quantizer.weight_groupsize)
            assert torch.equal(group_index.cpu(), torch.arange(stored.shape[-1]) // width), (layer, name)


CASES = {
    # name: (model kwargs, batch kwargs, config kwargs)
    "w4": ({}, {}, {}),
    "dense-w4": ({"mlp": "dense"}, {}, {}),
    "g128-w4": ({"d": 128, "h": 256, "n_exp": 3, "blocked": (2,)}, {"windows": 9, "steps": 16}, {"group_size": 128}),
    "g128-w3": ({"d": 128, "h": 256, "n_exp": 3, "blocked": (2,)}, {"windows": 9, "steps": 16},
                {"group_size": 128, "bits": 3}),
    "bf16-w4": ({"dtype": torch.bfloat16}, {}, {}),
    "fp16-w4": ({"dtype": torch.float16}, {}, {}),
}


def _case(case):
    model_kwargs, batch_kwargs, config_kwargs = CASES[case]
    batch_kwargs = {"steps": STEPS, **batch_kwargs}
    return build_model(**model_kwargs), calibration_batches(**batch_kwargs), batch_kwargs["steps"], config_kwargs


@pytest.mark.parametrize("beta", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_schedule_matches_the_independent_reference(schedule, beta, reference_mode, monkeypatch):
    """Weights, codes and grids of both schedules, bit for bit, for either reference mode."""
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    original, batches, steps, _ = _case("w4")
    model = clone(original)
    quantizers = driver.run_rtn(model, _config(schedule, beta), batches, device="cpu", seqlen=steps)
    reference, reference_quantizers, records = reference_rtn_requant(original, batches, schedule=schedule, beta=beta)
    _assert_same_model(model, reference, quantizers, reference_quantizers)
    _assert_on_grid(model, quantizers, 4)
    moved = sum(
        int((records[key]["start"] != linear.weight).sum()) for key, linear in _quantized(model).items()
    )
    assert moved > 1000  # the comparison is not between two untouched RTN models


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("case", [name for name in CASES if name != "w4"])
def test_schedule_matches_the_reference_across_grids_and_dtypes(case, schedule):
    """Dense MLPs, symmetric G128 at W4 and W3 on wide projections, BF16 / FP16 storage."""
    original, batches, steps, config_kwargs = _case(case)
    model = clone(original)
    quantizers = driver.run_rtn(model, _config(schedule, 0.25, **config_kwargs), batches, device="cpu", seqlen=steps)
    reference, reference_quantizers, records = reference_rtn_requant(
        original, batches, schedule=schedule, beta=0.25,
        bits=config_kwargs.get("bits", 4), group_size=config_kwargs.get("group_size", -1),
    )
    _assert_same_model(model, reference, quantizers, reference_quantizers)
    _assert_on_grid(model, quantizers, config_kwargs.get("bits", 4))
    assert any(bool((records[key]["start"] != linear.weight).any()) for key, linear in _quantized(model).items())
    assert all(torch.isfinite(param).all() for param in model.parameters())


def _statistics_errors(record, model, original, student, teacher, beta):
    """Recorded statistics against the closed forms on ``student`` / ``teacher`` inputs."""
    errors = {}
    for key, stats in record.jobs.items():
        layer, name = key
        U, X = student[key], teacher[key]
        W = original.model.layers[layer].get_submodule(name).weight.detach().double()
        paired = stats["dXXT"] is not None
        H, C, energy = closed_form(U, X if paired else None, W)
        error = {"H": relative_error(stats["H"], H)}
        losses = {}
        final = model.model.layers[layer].get_submodule(name).weight.detach()
        for label, Q in (("start", stats["start"]), ("final", final)):
            D = W - Q.detach().double()
            loss = torch.einsum("ij,jk,ik->", D, stats["H"], D)
            if paired:
                loss = loss + 2.0 * beta * torch.einsum("ij,jk,ik->", W, stats["dXXT"], D)
                if stats["energy"] is not None:
                    loss = loss + beta**2 * stats["energy"].sum()
            direct = paired_loss(W, Q, U, X if paired else None, beta if paired else 0.0).sum()
            losses[label] = float(loss)
            error[f"loss_{label}"] = float(abs(loss - direct) / direct.clamp_min(1e-30))
        if paired:
            scale = (2.0 / U.shape[0]) * (X - U).norm() * U.norm()
            error["dXXT"] = float((stats["dXXT"] - C).norm() / scale.clamp_min(1e-30))
            if stats["energy"] is not None:
                error["energy"] = relative_error(stats["energy"], energy)
        error["descent"] = losses["final"] - losses["start"]
        errors[key] = error
    return errors


def _worst(errors, fields):
    return max(
        ((key, field, error[field]) for key, error in errors.items() for field in fields if field in error),
        key=lambda item: item[2],
    )


@pytest.mark.parametrize("beta", [0.25, 1.0])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_dependency_aware_statistics_are_those_of_the_refined_block(beta, reference_mode, monkeypatch):
    """``H``, ``dXXT``, the row energy and ``L_beta`` on the inputs of finalized predecessors.

    Once a stage is refined nothing that feeds it changes, so its inputs are
    those of the finished model. The teacher inputs are those of the original
    model. ``L_beta(Q) = (2/n) |W [U + beta (X - U)] - Q U|^2`` evaluated from
    the recorded statistics (``dXXT`` in its stored orientation, the constant
    with its exact ``beta^2``) must equal the direct evaluation.
    """
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    original, batches = build_model(), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record:
        driver.run_rtn(model, _config("dependency_aware", beta), batches, device="cpu", seqlen=STEPS)
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    errors = _statistics_errors(record, model, original, student, teacher, beta)

    observed = {key for key in _quantized(model) if student[key].shape[0]}
    assert set(errors) == observed
    assert _worst(errors, ("H", "dXXT", "energy"))[2] < EXACT, _worst(errors, ("H", "dXXT", "energy"))
    assert _worst(errors, ("loss_start", "loss_final"))[2] < 1e-3, _worst(errors, ("loss_start", "loss_final"))
    # Routed experts are H-only; everything else is paired and carries the exact constant.
    for (layer, name), stats in record.jobs.items():
        assert (stats["dXXT"] is None) == (".experts." in name), (layer, name)
        assert (stats["energy"] is None) == (".experts." in name), (layer, name)
    # Phase 2 descends the objective it was given, at the statistics it was given.
    assert all(error["descent"] <= 1e-9 for error in errors.values())


def test_single_pass_statistics_are_those_of_the_rtn_block():
    """The default schedule: every projection is refined on the inputs of the RTN block.

    Negative control of the dependency-aware schedule: the same statistics are
    measurably off the inputs the projections receive once their predecessors
    are refined, for every projection that reads another one's output.
    """
    original, batches = build_model(), calibration_batches(steps=STEPS)
    assert str(ReQuantHParams().rtn_calibration_schedule) == "single_pass"
    model = clone(original)
    with recorded_run(model) as record:
        driver.run_rtn(model, _config(beta=1.0), batches, device="cpu", seqlen=STEPS)
    teacher = linear_inputs(original, batches)
    final = _statistics_errors(record, model, original, linear_inputs(model, batches), teacher, 1.0)

    # The block as RTN left it, layer by layer: earlier layers final, this one at its start weights.
    as_collected = {}
    for layer in range(len(model.model.layers)):
        probe = clone(model)
        for (index, name), stats in record.jobs.items():
            if index >= layer:
                probe.model.layers[index].get_submodule(name).weight.data = stats["start"].clone()
        inputs = linear_inputs(probe, batches)
        as_collected.update({key: value for key, value in inputs.items() if key[0] == layer})
    collected = _statistics_errors(record, model, original, as_collected, teacher, 1.0)
    assert _worst(collected, ("H", "dXXT", "energy"))[2] < EXACT, _worst(collected, ("H", "dXXT", "energy"))

    downstream = [
        key for key in record.jobs
        if key[1].rsplit(".", 1)[-1] in ("out_proj", "o_proj", "down_proj")
    ]
    assert len(downstream) >= 8
    stale = {key: final[key]["H"] for key in downstream}
    assert min(stale.values()) > 20 * EXACT, stale
    # Projections that read the block input directly see the same input either way.
    assert final[(0, "linear_attn.in_proj_qkv")]["H"] < EXACT


@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_banks_advance_exactly_once_per_block(schedule, reference_mode, monkeypatch):
    """Stage replays start from the incoming states; both banks end at the block's outputs."""
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    original, batches = build_model(), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record:
        driver.run_rtn(model, _config(schedule, 1.0), batches, device="cpu", seqlen=STEPS)
    n_layers, n_batches = len(model.model.layers), len(batches)
    student_out, teacher_out = block_outputs(model, batches), block_outputs(original, batches)

    for block in record.blocks:
        layer = block["layer"]
        assert block["reference"] == reference_mode
        # The student bank holds the refined block's outputs, the teacher bank the
        # original block's: each applied once to its incoming states.
        assert torch.equal(block["inps"], student_out[layer]), layer
        assert torch.equal(block["fp_inps"], teacher_out[layer]), layer
        assert not torch.equal(block["inps"], block["inps_before"])
        assert not torch.equal(block["fp_inps"], block["fp_before"])

    stages_per_block = 4 if schedule == "dependency_aware" else 1
    assert len(record.stages) == stages_per_block * n_layers
    for layer in range(n_layers):
        stages = [stage for stage in record.stages if stage["layer"] == layer]
        # No statistics replay writes to the student bank.
        assert all(stage["student_in"] and stage["student_out"] for stage in stages)
        moved = [stage["teacher_moved"] for stage in stages]
        if reference_mode == "cache":
            # Captured before RTN (which advanced the teacher bank once); the stages only read.
            assert not any(moved)
        else:
            # Every streamed replay starts from the incoming teacher states and only
            # the last one writes its outputs back.
            assert all(stage["teacher_in"] for stage in stages)
            assert moved == [False] * (len(stages) - 1) + [True]
    if schedule == "dependency_aware":
        first = [stage["groups"] for stage in record.stages if stage["layer"] == 0]
        assert first[0] == [["linear_attn.in_proj_qkv"], ["linear_attn.in_proj_z"],
                            ["linear_attn.in_proj_b"], ["linear_attn.in_proj_a"]]
        assert first[1] == [["linear_attn.out_proj"]]
        assert sorted(names[0] for names in first[2]) == sorted(
            [f"mlp.experts.{k}.gate_proj" for k in range(4)] + ["mlp.shared_expert.gate_proj"]
        )
        assert sorted(names[0] for names in first[3]) == sorted(
            [f"mlp.experts.{k}.down_proj" for k in range(4)] + ["mlp.shared_expert.down_proj"]
        )
    expected = stages_per_block * n_layers * n_batches if reference_mode == "stream" else 0
    assert record.teacher_batches == expected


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


def test_wrapped_projections_are_calibrated_at_the_innermost_linear():
    """W4A8: the statistics hooks sit behind the activation wrappers the driver installs.

    The student input of a projection is then the fake-quantized activation
    its finalized predecessors produce; the teacher runs with activation
    quantization off.
    """
    original, batches = build_model(), calibration_batches(steps=STEPS)
    model = clone(original)
    config = _config("dependency_aware", 1.0)
    config.a_bits = 8
    with recorded_run(model) as record:
        driver.run_rtn(model, config, batches, device="cpu", seqlen=STEPS)
    assert {kind for stage in record.stages for kind in stage["wrapped"]} == {"ActQuantWrapper"}
    assert len(record.stages) == 4 * len(model.model.layers)
    teacher = linear_inputs(original, batches)
    errors = _statistics_errors(
        record, model, original, _calibration_stream_inputs(model, batches, 8), teacher, 1.0
    )
    assert _worst(errors, ("H", "dXXT", "energy"))[2] < EXACT, _worst(errors, ("H", "dXXT", "energy"))
    # Without the wrappers the inputs are different ones: the check above is not vacuous.
    plain = _statistics_errors(record, model, original, linear_inputs(model, batches), teacher, 1.0)
    assert _worst(plain, ("H",))[2] > 100 * EXACT


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("requant", [{"beta": 0.0}, {"beta": 0.25, "mismatch": "none"}], ids=["beta0", "h-only"])
def test_no_reference_stream_without_a_paired_objective(schedule, requant):
    """``beta = 0`` and ``mismatch = none`` run no teacher forward and keep no teacher bank."""
    original, batches = build_model(), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record, patch.object(
        driver, "_capture_fp_block_inputs", side_effect=AssertionError("reference capture")
    ):
        driver.run_rtn(model, _config(schedule, **requant), batches, device="cpu", seqlen=STEPS)
    assert record.teacher_batches == 0
    assert all(block["fp_inps"] is None and block["fp_before"] is None for block in record.blocks)
    assert all(stats["dXXT"] is None and stats["energy"] is None for stats in record.jobs.values())
    reference, _, _ = reference_rtn_requant(original, batches, schedule=schedule, **requant)
    expected = dict(reference.named_parameters())
    assert all(torch.equal(param, expected[name]) for name, param in model.named_parameters())


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_unobserved_expert_keeps_its_rtn_weights(schedule):
    """No token reaches expert 3 on any rank: it is not solved and keeps its RTN weights and grid."""
    original, batches = build_model(), calibration_batches(steps=STEPS)
    assert linear_inputs(original, batches)[(0, "mlp.experts.3.down_proj")].shape[0] == 0
    model, rtn_only = clone(original), clone(original)
    with recorded_run(model) as record:
        quantizers = driver.run_rtn(model, _config(schedule, 1.0), batches, device="cpu", seqlen=STEPS)
    rtn_quantizers = driver.run_rtn(rtn_only, _config(use_requant=False), batches, device="cpu", seqlen=STEPS)
    for layer in range(len(model.model.layers)):
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            name = f"mlp.experts.3.{leaf}"
            assert (layer, name) not in record.jobs
            assert torch.equal(
                model.model.layers[layer].get_submodule(name).weight,
                rtn_only.model.layers[layer].get_submodule(name).weight,
            )
            key = f"model.layers.{layer}.{name}"
            assert torch.equal(quantizers[key].scale, rtn_quantizers[key].scale)
    # Observed experts did move.
    assert not torch.equal(
        model.model.layers[0].mlp.experts[0].down_proj.weight, rtn_only.model.layers[0].mlp.experts[0].down_proj.weight
    )


@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_missing_paired_statistics_raise_in_every_stage(reference_mode, monkeypatch):
    """A paired projection without reference inputs is refused, not refined H-only."""
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    real = driver._reference_groups

    def without_shared_down(block, config):
        return [names for names in real(block, config) if names[0] != "mlp.shared_expert.down_proj"]

    model, batches = build_model(), calibration_batches(steps=STEPS)
    with patch.object(driver, "_reference_groups", without_shared_down), pytest.raises(
        RuntimeError, match=r"mlp\.shared_expert\.down_proj: mismatch=paired needs .* Refusing to fall back"
    ):
        driver.run_rtn(model, _config("dependency_aware", 1.0), batches, device="cpu", seqlen=STEPS)


def test_hooks_and_wrappers_are_removed_when_a_stage_fails():
    """A failure inside a later stage leaves no hook and no swapped-in weight behind."""
    original, batches = build_model(), calibration_batches(steps=STEPS)
    model = clone(original)
    real = driver.requant_layer
    calls = []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            # After the stage's reference replay has swapped weights at least once.
            kwargs["before_batch"]([0, 1])
            raise RuntimeError("stage failure")
        return real(*args, **kwargs)

    with patch.object(driver, "requant_layer", failing), pytest.raises(RuntimeError, match="stage failure"):
        driver.run_rtn(model, _config("dependency_aware", 1.0), batches, device="cpu", seqlen=STEPS)
    for module in model.modules():
        assert not module._forward_pre_hooks and not module._forward_hooks, type(module).__name__
    # The interrupted block holds quantized weights again (not the reference's originals).
    block, source = model.model.layers[0], original.model.layers[0]
    assert not torch.equal(block.linear_attn.out_proj.weight, source.linear_attn.out_proj.weight)
    assert not torch.equal(block.mlp.shared_expert.gate_proj.weight, source.mlp.shared_expert.gate_proj.weight)


# -- configuration and run summary ----------------------------------------------------------


def test_schedule_is_named_the_same_in_python_yaml_cli_and_the_run_summary(tmp_path):
    import test_requant_mismatch_policy as t
    from auto_quant.config import ExperimentConfig, RTNCalibrationSchedule, resolve_requant_policy

    cli = t._load_cli()
    assert ReQuantHParams().rtn_calibration_schedule == RTNCalibrationSchedule.single_pass == "single_pass"
    assert cli._experiment_from_args(t._cli_args(cli)).quant.requant.rtn_calibration_schedule == "single_pass"
    default = resolve_requant_policy(_config()).summary()
    assert default["rtn_calibration_schedule"] == default["calibration_order"] == "single_pass"

    args = t._cli_args(
        cli, "--algorithm", "rtn", "--requant", "--requant-rtn-calibration-schedule", "dependency_aware"
    )
    experiment = cli._experiment_from_args(args)
    assert str(experiment.quant.requant.rtn_calibration_schedule) == "dependency_aware"
    path = tmp_path / "config.yaml"
    experiment.save(str(path))
    assert "rtn_calibration_schedule: dependency_aware" in path.read_text()
    assert str(ExperimentConfig.load(str(path)).quant.requant.rtn_calibration_schedule) == "dependency_aware"
    loaded = cli._build_standalone_quant_config(t._cli_args(cli, "--config", str(path)))
    summary = resolve_requant_policy(loaded).summary()  # what ``run_summary.json`` records
    assert summary["rtn_calibration_schedule"] == summary["requested_rtn_calibration_schedule"] == "dependency_aware"
    assert summary["calibration_order"] == "dependency_aware"
    assert "rtn_calibration_schedule=dependency_aware" in resolve_requant_policy(loaded).describe()
    # An explicit CLI value wins over the preset.
    back = cli._build_standalone_quant_config(
        t._cli_args(cli, "--config", str(path), "--requant-rtn-calibration-schedule", "single_pass"))
    assert str(back.requant.rtn_calibration_schedule) == "single_pass"
    with pytest.raises(SystemExit):
        t._cli_args(cli, "--requant-rtn-calibration-schedule", "staged")


def test_schedule_is_refused_where_it_would_be_ignored():
    import test_requant_mismatch_policy as t
    from auto_quant.config import resolve_requant_policy
    from auto_quant.exceptions import AutoQuantConfigurationError

    for algorithm in ("gptq", "gptaq"):
        with pytest.raises(AutoQuantConfigurationError, match="applies to RTN \\+ ReQuant only"):
            resolve_requant_policy(t._toy_config(algorithm, rtn_calibration_schedule="dependency_aware")).check_supported(
                t._toy_config(algorithm, rtn_calibration_schedule="dependency_aware"))
        summary = resolve_requant_policy(t._toy_config(algorithm)).summary()
        assert summary["calibration_order"] == "dependency" and summary["rtn_calibration_schedule"] is None
    with pytest.raises(AutoQuantConfigurationError, match="rtn_calibration_schedule must be"):
        resolve_requant_policy(t._toy_config("rtn", rtn_calibration_schedule="staged"))
    # Requested without refinement: reported as what runs.
    for idle in (
        t._toy_config("rtn", use_requant=False, rtn_calibration_schedule="dependency_aware"),
        t._toy_config("rtn", num_sweeps=0, rtn_calibration_schedule="dependency_aware"),
    ):
        policy = resolve_requant_policy(idle)
        assert not policy.dependency_aware_rtn
        assert policy.summary()["rtn_calibration_schedule"] == "single_pass"
        assert policy.summary()["requested_rtn_calibration_schedule"] == "dependency_aware"
    # The driver refuses it too, before any block is touched.
    model, batches = build_model(), calibration_batches(steps=STEPS)
    before = clone(model)
    import test_gptq_dependency_order as gptq_tests

    config = gptq_tests._config("gptq", 0.25)
    config.requant.rtn_calibration_schedule = "dependency_aware"
    with pytest.raises(AutoQuantConfigurationError, match="applies to RTN \\+ ReQuant only"):
        driver.run_gptq_family(model, config, batches, device="cpu", seqlen=STEPS)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), before.parameters()))
