"""RTN + ReQuant: staged statistics collection and its residual targets.

RTN fixes the grid and the starting codes of a block; ReQuant then collects,
solves and commits one dependency stage at a time, so every projection is
refined on the inputs its *committed* predecessors produce. With
``mismatch=paired`` a projection inside a branch is refined against its paired
reference output, a projection that writes the residual stream against the
reference residual sum minus what the quantized stream already carries.

The references never use the calibration driver
(``_dependency_models.reference_rtn_requant``): whole-model forwards with
plain hooks, statistics accumulated per linear in execution order. The
production runs must match them bit for bit, and the statistics they solved
with must equal the closed forms in float64 on the inputs independent
pre-hooks observe in a replay of the committed model. The block-wide
collection of earlier releases is rebuilt here as a negative control only.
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
from _residual_models import build_native_model, expected_sites, residual_states

STEPS = 6
EXACT = 2e-4
#: Toy decoders: ``scaled`` rescales the attention output before the residual
#: addition (its attention writers must fall back to the paired target), the
#: ``native`` ones add both branches directly, like Llama / Qwen3 / Qwen3.5.
MODELS = {
    "scaled-moe": lambda **kw: build_model(**kw),
    "scaled-dense": lambda **kw: build_model(mlp="dense", **kw),
    "native-dense": lambda **kw: build_native_model(mlp="dense", **kw),
    "native-moe": lambda **kw: build_native_model(mlp="moe", **kw),
}


def _config(*, bits=4, group_size=-1, use_requant=True, **requant):
    hparams = dict(
        num_sweeps=4, num_candidates=2, strategy="parallel_greedy", threshold="exact",
        mismatch="paired", min_gain_eps=0.2, lambda_anchor=0.0,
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
    block. ``teacher_batches``: streamed reference forwards. ``forwards``: every
    block forward of a bank, ``(layer, "student" | "teacher", bank rows,
    writes back)`` in execution order; ``"mlp"``: the student's MLP alone, on
    the inputs an earlier forward gave it.
    """
    record = SimpleNamespace(jobs={}, stages=[], blocks=[], teacher_batches=0, forwards=[])
    names = _named_linears(model)
    state = {}
    real_execute, real_layer = requant_kernel._execute_requant_jobs, driver.requant_layer
    real_block, real_reference = driver._quantize_rtn_block, driver._StreamedReference.__call__
    real_forward, real_replay = driver._forward_bank_batch, driver.MLPReplay.__call__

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
                "cross": None if job.cross is None else job.cross.detach().double().cpu().clone(),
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

    def replay_call(self, rows, *args):
        record.forwards.append((state["layer"], "mlp", list(rows), False))
        return real_replay(self, rows, *args)

    def block_call(session, policy, block):
        state.update(session=session, layer=block.index, inps=copy(session.inps), fp_inps=copy(session.fp_inps))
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

    def forward(layer, activations, indices, ctx, layer_idx, dev, *, update=False):
        session = state.get("session")
        bank = "teacher" if session is not None and activations is session.fp_inps else "student"
        record.forwards.append((layer_idx, bank, list(indices), bool(update)))
        return real_forward(layer, activations, indices, ctx, layer_idx, dev, update=update)

    with patch.object(requant_kernel, "_execute_requant_jobs", execute), \
            patch.object(driver, "_forward_bank_batch", forward), \
            patch.object(driver, "requant_layer", layer_call), \
            patch.object(driver, "_quantize_rtn_block", block_call), \
            patch.object(driver.MLPReplay, "__call__", replay_call), \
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
    # name: (model, model kwargs, batch kwargs, config kwargs)
    "dense-w4": ("scaled-dense", {}, {}, {}),
    "native-moe-w4": ("native-moe", {}, {}, {}),
    "g128-w4": ("native-moe", {"d": 128, "h": 256, "n_exp": 3, "blocked": (2,)}, {"windows": 9, "steps": 16},
                {"group_size": 128}),
    "g128-w3": ("native-moe", {"d": 128, "h": 256, "n_exp": 3, "blocked": (2,)}, {"windows": 9, "steps": 16},
                {"group_size": 128, "bits": 3}),
    "bf16-w4": ("native-moe", {"dtype": torch.bfloat16}, {}, {}),
    "bf16-dense": ("native-dense", {"dtype": torch.bfloat16}, {}, {}),
    "fp16-w4": ("scaled-moe", {"dtype": torch.float16}, {}, {}),
    "llama-like": ("native-dense", {"layer_types": ("full_attention", "full_attention"), "reverse": False}, {}, {}),
}


def _case(case):
    kind, model_kwargs, batch_kwargs, config_kwargs = CASES[case]
    batch_kwargs = {"steps": STEPS, **batch_kwargs}
    return MODELS[kind](**model_kwargs), calibration_batches(**batch_kwargs), batch_kwargs["steps"], config_kwargs


@pytest.mark.parametrize("kind", sorted(MODELS))
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_run_matches_the_independent_reference(kind, reference_mode, monkeypatch):
    """Weights, codes and grids, bit for bit, for either reference mode and every block shape."""
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    original, batches = MODELS[kind](), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record:
        quantizers = driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)
    sites = expected_sites(original)
    reference, reference_quantizers, records = reference_rtn_requant(original, batches, sites=sites)
    _assert_same_model(model, reference, quantizers, reference_quantizers)
    _assert_on_grid(model, quantizers, 4)
    moved = sum(
        int((records[key]["start"] != linear.weight).sum()) for key, linear in _quantized(model).items()
    )
    assert moved > 1000  # the comparison is not between two untouched RTN models
    # The driver found exactly the residual writers the block definitions state.
    found = {key for key, stats in record.jobs.items() if stats["cross"] is not None}
    assert found == {(layer, name) for layer, names in sites.items() for name in names}


@pytest.mark.parametrize("case", sorted(CASES))
def test_run_matches_the_reference_across_grids_and_dtypes(case):
    """Dense MLPs, symmetric G128 at W4 and W3 on wide projections, BF16 / FP16 storage."""
    original, batches, steps, config_kwargs = _case(case)
    model = clone(original)
    quantizers = driver.run_rtn(model, _config(**config_kwargs), batches, device="cpu", seqlen=steps)
    reference, reference_quantizers, records = reference_rtn_requant(
        original, batches, sites=expected_sites(original),
        bits=config_kwargs.get("bits", 4), group_size=config_kwargs.get("group_size", -1),
    )
    _assert_same_model(model, reference, quantizers, reference_quantizers)
    _assert_on_grid(model, quantizers, config_kwargs.get("bits", 4))
    assert any(bool((records[key]["start"] != linear.weight).any()) for key, linear in _quantized(model).items())
    assert all(torch.isfinite(param).all() for param in model.parameters())


def _site_problem(kind, key, student_inputs, states, teacher_states):
    """``(D, T)`` of the residual writer ``key`` in float64, from independent whole-model hooks."""
    layer, _name = key
    D = student_inputs[key]
    student, teacher = states[layer], teacher_states[layer]
    if kind == "attention":
        return D, teacher["r"] - student["h"]
    T = teacher["y"] - student["r"]
    if kind == "shared_expert":
        return D * student["g"], T - student["Z"]
    return D, T


def _statistics_errors(record, model, original, student, teacher, sites=None, states=None, teacher_states=None):
    """Recorded statistics against the closed forms on ``student`` / ``teacher`` inputs.

    Per job: the Gram ``H``, the cross statistic (``dXXT`` of a paired linear,
    ``cross`` of a residual writer), the row energy and the row loss at the
    start and final weights, evaluated from the recorded statistics and
    directly from the tensors.
    """
    errors = {}
    for key, stats in record.jobs.items():
        layer, name = key
        U, X = student[key], teacher[key]
        W = original.model.layers[layer].get_submodule(name).weight.detach().double()
        final = model.model.layers[layer].get_submodule(name).weight.detach()
        losses, error = {}, {}
        if stats["cross"] is not None:
            D, T = _site_problem(sites[layer][name], key, student, states, teacher_states)
            n = D.shape[0]
            R = T - D @ W.T
            error["H"] = relative_error(stats["H"], (2.0 / n) * D.T @ D)
            scale = (2.0 / n) * R.norm() * D.norm()
            error["cross"] = float((stats["cross"] - (2.0 / n) * R.T @ D).norm() / scale.clamp_min(1e-30))
            error["energy"] = relative_error(stats["energy"], (2.0 / n) * R.pow(2).sum(0))
            for label, Q in (("start", stats["start"]), ("final", final)):
                E = W - Q.detach().double()
                loss = (
                    torch.einsum("ij,jk,ik->", E, stats["H"], E)
                    + 2.0 * (E * stats["cross"]).sum() + stats["energy"].sum()
                )
                direct = (2.0 / n) * (T - D @ Q.detach().double().T).pow(2).sum()
                losses[label] = float(loss)
                error[f"loss_{label}"] = float(abs(loss - direct) / direct.clamp_min(1e-30))
        else:
            paired = stats["dXXT"] is not None
            H, C, energy = closed_form(U, X if paired else None, W)
            error["H"] = relative_error(stats["H"], H)
            for label, Q in (("start", stats["start"]), ("final", final)):
                E = W - Q.detach().double()
                loss = torch.einsum("ij,jk,ik->", E, stats["H"], E)
                if paired:
                    loss = loss + 2.0 * torch.einsum("ij,jk,ik->", W, stats["dXXT"], E)
                    if stats["energy"] is not None:
                        loss = loss + stats["energy"].sum()
                direct = paired_loss(W, Q, U, X if paired else None).sum()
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


STATS = ("H", "dXXT", "cross", "energy")


def _committed_errors(record, model, original, batches):
    """Statistics errors against a clean replay of the committed model (independent pre-hooks)."""
    return _statistics_errors(
        record, model, original, linear_inputs(model, batches), linear_inputs(original, batches),
        expected_sites(original), residual_states(model, batches), residual_states(original, batches),
    )


@pytest.mark.parametrize("kind", ["scaled-moe", "native-dense", "native-moe"])
@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_collected_statistics_are_those_of_the_committed_block(kind, reference_mode, monkeypatch):
    """Every linear is refined on what its forward pre-hook observes in the committed model.

    Two blocks, so the first block's refinement changes what the second
    receives. Once a stage is committed nothing that feeds it changes, so the
    inputs a projection was collected on must be those an independent
    pre-hook sees in a replay of the finished model; the teacher inputs and
    residual sums are those of the original model, paired token by token.
    Checked per linear: the Gram, the cross statistic (``dXXT`` inside a
    branch, ``cross`` of a residual writer with ``T = r - h_hat``,
    ``y - r_hat`` or ``y - r_hat - Z_hat`` and the gated features of the
    shared expert), the row energy, and the row loss ``(2/n) |T - Q D|^2``
    rebuilt from them at the start and the final weights.
    """
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    original, batches = MODELS[kind](), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record:
        driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)
    errors = _committed_errors(record, model, original, batches)

    student = linear_inputs(model, batches)
    observed = {key for key in _quantized(model) if student[key].shape[0]}
    assert set(errors) == observed
    assert _worst(errors, STATS)[2] < EXACT, _worst(errors, STATS)
    assert _worst(errors, ("loss_start", "loss_final"))[2] < 1e-3, _worst(errors, ("loss_start", "loss_final"))
    sites = {(layer, name) for layer, names in expected_sites(original).items() for name in names}
    for key, stats in record.jobs.items():
        routed = ".experts." in key[1]
        # Routed experts are H-only, residual writers carry ``cross``, the rest ``dXXT``.
        assert (stats["cross"] is not None) == (key in sites), key
        assert (stats["dXXT"] is not None) == (not routed and key not in sites), key
        assert (stats["energy"] is None) == routed, key
    # Phase 2 descends the objective it was given, at the statistics it was given.
    assert all(error["descent"] <= 1e-9 for error in errors.values())
    # The upstream refinement did change what downstream projections read.
    rtn_only = clone(original)
    driver.run_rtn(rtn_only, _config(use_requant=False), batches, device="cpu", seqlen=STEPS)
    assert relative_error(linear_inputs(rtn_only, batches)[(1, "mlp.gate_proj" if "dense" in kind else "mlp.shared_expert.gate_proj")],
                          student[(1, "mlp.gate_proj" if "dense" in kind else "mlp.shared_expert.gate_proj")]) > 100 * EXACT


@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
def test_statistics_forwards_pair_the_same_bank_rows_in_order(reference_mode, monkeypatch):
    """Token indices: every stage replays every bank row once, teacher and student on the same rows."""
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    original, batches = MODELS["native-moe"](), calibration_batches(windows=5, steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record:
        driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)
    rows = [[0, 1], [2, 3], [4]]
    for layer in range(len(model.model.layers)):
        forwards = [entry[1:] for entry in record.forwards if entry[0] == layer]
        student = [entry for entry in forwards if entry[0] != "teacher"]
        teacher = [entry for entry in forwards if entry[0] == "teacher"]
        # probe + five stages + the one advancing replay, each over the rows in bank order
        assert [entry[1] for entry in student] == [rows[0]] + rows * 6
        # nothing in front of the MLP changes between the routed experts' two stages: the second replays its inputs
        assert [entry[0] for entry in student] == ["student"] * 10 + ["mlp"] * 3 + ["student"] * 6
        assert [entry[2] for entry in student] == [False] * 16 + [True] * 3
        if reference_mode == "cache":
            assert teacher == [("teacher", r, True) for r in rows]
            continue
        # The routed-expert output stage (the fourth) is H-only: no reference forward for it.
        expected = [("student", rows[0], False)]
        for stage in range(5):
            for r in rows:
                if stage != 3:
                    # the reference forward of a batch right before its statistics forward;
                    # only the last reference replay writes the teacher bank
                    expected.append(("teacher", r, stage == 4))
                expected.append(("mlp" if stage == 3 else "student", r, False))
        expected += [("student", r, True) for r in rows]
        assert forwards == expected
        assert len(teacher) == 12


def _block_wide(real_stages):
    """The collection of earlier releases: one stage holding every group of the block."""
    def stages(block, config, last=()):
        return [[group for stage in real_stages(block, config) for group in stage]]
    return stages


@pytest.mark.parametrize("kind", ["scaled-moe", "native-dense"])
def test_block_wide_collection_is_stale(kind, monkeypatch):
    """Negative control: the historical block-wide capture, rebuilt for this test only.

    One collection pass over the block as RTN left it supplies every solve.
    The recorded statistics then are those of the RTN block (checked against
    a clean replay of it) and measurably not those of the committed model for
    every projection that reads another one's output: exactly the mismatch
    the staged collection removes
    (:func:`test_collected_statistics_are_those_of_the_committed_block`).
    """
    monkeypatch.setenv("AUTOQUANT_FORWARD_ORDER_CHECK", "0")
    original, batches = MODELS[kind](), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record, patch.object(driver, "_rtn_stages", _block_wide(driver._rtn_stages)), \
            patch.object(driver.ResidualTargets, "probe", lambda self, forward, label="": self.sites.clear()):
        driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)
    assert {len(stage["groups"]) > 1 for stage in record.stages} == {True}
    assert len(record.stages) == len(model.model.layers)
    teacher = linear_inputs(original, batches)
    final = _statistics_errors(record, model, original, linear_inputs(model, batches), teacher)

    # The block as RTN left it, layer by layer: earlier layers final, this one at its start weights.
    as_collected = {}
    for layer in range(len(model.model.layers)):
        probe = clone(model)
        for (index, name), stats in record.jobs.items():
            if index >= layer:
                probe.model.layers[index].get_submodule(name).weight.data = stats["start"].clone()
        inputs = linear_inputs(probe, batches)
        as_collected.update({key: value for key, value in inputs.items() if key[0] == layer})
    collected = _statistics_errors(record, model, original, as_collected, teacher)
    assert _worst(collected, STATS)[2] < EXACT, _worst(collected, STATS)

    downstream = [
        key for key in record.jobs
        if key[1].rsplit(".", 1)[-1] in ("out_proj", "o_proj", "down_proj")
    ]
    assert len(downstream) >= 4
    stale = {key: final[key]["H"] for key in downstream}
    assert min(stale.values()) > 20 * EXACT, stale
    # Projections that read the block input directly see the same input either way.
    assert final[(0, "linear_attn.in_proj_qkv")]["H"] < EXACT
    # The same independent reference, told to collect block-wide, reproduces it bit for bit.
    reference, _, _ = reference_rtn_requant(original, batches, schedule="block_wide")
    expected = dict(reference.named_parameters())
    assert all(torch.equal(param, expected[name]) for name, param in model.named_parameters())


@pytest.mark.parametrize("reference_mode", ["stream", "cache"])
@pytest.mark.parametrize("kind", ["scaled-moe", "native-moe", "native-dense"])
def test_banks_advance_exactly_once_per_block(kind, reference_mode, monkeypatch):
    """Stage replays start from the incoming states; both banks end at the block's outputs."""
    monkeypatch.setenv("AUTOQUANT_RTN_REFERENCE", reference_mode)
    original, batches = MODELS[kind](), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record:
        driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)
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

    # The gated shared expert waits for the routed experts in a fifth stage.
    stages_per_block = 5 if kind == "native-moe" else 4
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
    first = [stage["groups"] for stage in record.stages if stage["layer"] == 0]
    assert first[0] == [["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"]]
    assert first[1] == [["linear_attn.out_proj"]]
    if kind == "native-dense":
        assert first[2:] == [[["mlp.gate_proj", "mlp.up_proj"]], [["mlp.down_proj"]]]
    else:
        assert sorted(names[0] for names in first[2]) == sorted(
            [f"mlp.experts.{k}.gate_proj" for k in range(4)] + ["mlp.shared_expert.gate_proj"]
        )
        routed_down = [f"mlp.experts.{k}.down_proj" for k in range(4)]
        if kind == "native-moe":
            assert sorted(names[0] for names in first[3]) == routed_down
            assert first[4] == [["mlp.shared_expert.down_proj"]]
        else:
            assert sorted(names[0] for names in first[3]) == sorted(routed_down + ["mlp.shared_expert.down_proj"])
    # One streamed reference replay per stage that pairs anything: all but the
    # routed-expert output stage of the gated MoE, which is H-only throughout.
    replays = 4
    expected = replays * n_layers * n_batches if reference_mode == "stream" else 0
    assert record.teacher_batches == expected


def test_residual_writers_are_verified_before_they_are_used(caplog):
    """A projection is a residual writer only if one forward confirms the addition.

    ``scaled`` blocks rescale the attention output before adding it: the
    probe measures it, says so, and the projection keeps the direct paired
    target. ``native`` blocks pass for every candidate.
    """
    batches = calibration_batches(steps=STEPS)
    with caplog.at_level("WARNING", logger="auto_quant"):
        scaled = clone(MODELS["scaled-dense"]())
        with recorded_run(scaled) as record:
            driver.run_rtn(scaled, _config(), batches, device="cpu", seqlen=STEPS)
    dropped = [r.getMessage() for r in caplog.records if "not a direct addition" in r.getMessage()]
    assert len(dropped) == 2 and "linear_attn.out_proj" in dropped[0] and "self_attn.o_proj" in dropped[1]
    assert record.jobs[(0, "linear_attn.out_proj")]["cross"] is None
    assert record.jobs[(0, "linear_attn.out_proj")]["dXXT"] is not None
    assert record.jobs[(0, "mlp.down_proj")]["cross"] is not None
    caplog.clear()
    with caplog.at_level("WARNING", logger="auto_quant"):
        native = clone(MODELS["native-moe"]())
        with recorded_run(native) as record:
            driver.run_rtn(native, _config(), batches, device="cpu", seqlen=STEPS)
    assert not [r for r in caplog.records if "not a direct addition" in r.getMessage()]
    assert {name for (layer, name), stats in record.jobs.items() if layer == 0 and stats["cross"] is not None} == {
        "linear_attn.out_proj", "mlp.shared_expert.down_proj"
    }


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
    config = _config()
    config.a_bits = 8
    with recorded_run(model) as record:
        driver.run_rtn(model, config, batches, device="cpu", seqlen=STEPS)
    assert {kind for stage in record.stages for kind in stage["wrapped"]} == {"ActQuantWrapper"}
    assert len(record.stages) == 4 * len(model.model.layers)
    teacher = linear_inputs(original, batches)
    errors = _statistics_errors(
        record, model, original, _calibration_stream_inputs(model, batches, 8), teacher
    )
    assert _worst(errors, STATS)[2] < EXACT, _worst(errors, STATS)
    # Without the wrappers the inputs are different ones: the check above is not vacuous.
    plain = _statistics_errors(record, model, original, linear_inputs(model, batches), teacher)
    assert _worst(plain, ("H",))[2] > 100 * EXACT


@pytest.mark.parametrize("kind", ["scaled-moe", "native-moe"])
def test_no_reference_stream_without_a_paired_objective(kind):
    """``mismatch = none`` runs no teacher forward, keeps no teacher bank and uses no residual target."""
    original, batches = MODELS[kind](), calibration_batches(steps=STEPS)
    model = clone(original)
    with recorded_run(model) as record, patch.object(
        driver, "_capture_fp_block_inputs", side_effect=AssertionError("reference capture")
    ), patch.object(driver, "ResidualTargets", side_effect=AssertionError("residual targets")):
        driver.run_rtn(model, _config(mismatch="none"), batches, device="cpu", seqlen=STEPS)
    assert record.teacher_batches == 0
    assert all(block["fp_inps"] is None and block["fp_before"] is None for block in record.blocks)
    assert all(
        stats["dXXT"] is None and stats["cross"] is None and stats["energy"] is None
        for stats in record.jobs.values()
    )
    reference, _, _ = reference_rtn_requant(original, batches, mismatch="none")
    expected = dict(reference.named_parameters())
    assert all(torch.equal(param, expected[name]) for name, param in model.named_parameters())


def test_unobserved_expert_keeps_its_rtn_weights():
    """No token reaches expert 3 on any rank: it is not solved and keeps its RTN weights and grid."""
    original, batches = build_native_model(mlp="moe"), calibration_batches(steps=STEPS)
    assert linear_inputs(original, batches)[(0, "mlp.experts.3.down_proj")].shape[0] == 0
    model, rtn_only = clone(original), clone(original)
    with recorded_run(model) as record:
        quantizers = driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)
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
        driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)


@pytest.mark.parametrize("kind", ["scaled-moe", "native-moe"])
def test_hooks_and_wrappers_are_removed_when_a_stage_fails(kind):
    """A failure inside a later stage leaves no hook, no wrapper and no swapped-in weight behind."""
    original, batches = MODELS[kind](), calibration_batches(steps=STEPS)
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
        driver.run_rtn(model, _config(), batches, device="cpu", seqlen=STEPS)
    for module in model.modules():
        assert not module._forward_pre_hooks and not module._forward_hooks, type(module).__name__
        # The routed-sum recorder of the residual targets is an instance attribute over the method.
        assert "experts_forward" not in vars(module), type(module).__name__
    # The interrupted block holds quantized weights again (not the reference's originals).
    block, source = model.model.layers[0], original.model.layers[0]
    assert not torch.equal(block.linear_attn.out_proj.weight, source.linear_attn.out_proj.weight)
    assert not torch.equal(block.mlp.shared_expert.gate_proj.weight, source.mlp.shared_expert.gate_proj.weight)


# -- configuration and run summary ----------------------------------------------------------


def test_removed_options_are_refused_in_python_yaml_and_cli(tmp_path, capsys):
    """``requant.beta`` and ``requant.rtn_calibration_schedule`` no longer exist anywhere."""
    import dataclasses

    import yaml

    import test_requant_mismatch_policy as t
    from auto_quant.config import ExperimentConfig, QuantConfig, resolve_requant_policy
    from auto_quant.exceptions import AutoQuantConfigurationError

    fields = {field.name for field in dataclasses.fields(ReQuantHParams)}
    assert "beta" not in fields and "rtn_calibration_schedule" not in fields
    for option, value, hint in (
        ("beta", 0.25, "0.5 of the mismatch by default"),
        ("rtn_calibration_schedule", "dependency_aware", "always collects"),
    ):
        with pytest.raises(TypeError):
            ReQuantHParams(**{option: value})
        with pytest.raises(AutoQuantConfigurationError, match=f"requant.{option} was removed.*{hint}"):
            QuantConfig.new(algorithm="rtn", use_requant=True, requant={option: value})
        # A namespace config (or an attribute smuggled onto the dataclass) is refused too.
        config = _config()
        setattr(config.requant, option, value)
        with pytest.raises(AutoQuantConfigurationError, match=f"requant.{option} was removed"):
            resolve_requant_policy(config)
        path = tmp_path / f"{option}.yaml"
        experiment = t._load_cli()._experiment_from_args(t._cli_args(t._load_cli(), "--algorithm", "rtn", "--requant"))
        experiment.save(str(path))
        saved = yaml.safe_load(path.read_text())
        assert option not in saved["quant"]["requant"]  # resolved configs never carry it
        saved["quant"]["requant"][option] = value
        path.write_text(yaml.safe_dump(saved))
        with pytest.raises(AutoQuantConfigurationError, match=f"requant.{option} was removed"):
            ExperimentConfig.load(str(path))
    cli = t._load_cli()
    for argv in (("--requant-beta", "1"), ("--requant-beta=0",),
                 ("--requant-rtn-calibration-schedule", "dependency_aware")):
        with pytest.raises(SystemExit):
            t._cli_args(cli, "--algorithm", "rtn", "--requant", *argv)
        assert "was removed" in capsys.readouterr().err
    summary = resolve_requant_policy(_config()).summary()
    assert not {"beta", "beta_eff", "rtn_calibration_schedule"} & set(summary)
    assert summary["calibration_order"] == "dependency" and summary["targets"]["residual_writer"]
    assert resolve_requant_policy(_config(use_requant=False)).summary()["calibration_order"] is None
