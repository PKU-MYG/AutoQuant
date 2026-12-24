"""Calibration order with data-parallel statistics and expert-parallel solve (two ranks).

Each rank collects the statistics of its own calibration shard; they are
merged before anything is decided or solved, the owner of a projection solves
it, and the result is synchronized before the next dependency stage collects.
A rank that calibrated on an unsynchronized predecessor would contribute
stale statistics, and a rank that solved on its own shard only would use
other ones than the merged, so the statistics every rank solved with are
checked against the closed forms on the finished model over the *whole*
calibration set, exactly as in the single-process tests. For RTN + ReQuant
that includes the residual-sum targets of the projections that write the
residual stream (``*-native-moe``: the attention outputs and the gated
shared expert, whose target subtracts the committed routed sum).

The fixture routes each token to one of eight experts over tiny shards, so
some experts receive tokens on one rank only (locally empty on the other)
and one receives none anywhere.

Gloo on CPU always; NCCL when two CUDA devices are available.
"""
from __future__ import annotations

import contextlib
import functools
import os
import tempfile
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp

import auto_quant.calibration.driver as driver

import test_gptq_dependency_order as gptq_tests
import test_rtn_calibration_schedule as rtn_tests
from _dependency_models import (
    build_model,
    calibration_batches,
    clone,
    closed_form,
    linear_inputs,
    reference_rtn_requant,
    relative_error,
)
from _hardware import requires_cuda_devices
from _residual_models import build_native_model, expected_sites

STEPS = 4
EXPERTS = 8
EXACT = gptq_tests.EXACT
assert EXACT == rtn_tests.EXACT
#: name: (driver, model, configuration). RTN + ReQuant always collects by dependency stage.
RUNNERS = {
    "rtn": ("rtn", "scaled", lambda: rtn_tests._config()),
    "rtn-h-only": ("rtn", "scaled", lambda: rtn_tests._config(mismatch="none")),
    "rtn-native-moe": ("rtn", "native-moe", lambda: rtn_tests._config()),
    "gptq": ("gptq", "scaled", lambda: gptq_tests._config("gptq")),
    "gptq-requant": ("gptq", "scaled", lambda: gptq_tests._config("gptq", "paired")),
    "gptaq-requant": ("gptq", "scaled", lambda: gptq_tests._config("gptaq", "paired")),
    "gptq-native-moe": ("gptq", "native-moe", lambda: gptq_tests._config("gptq", "paired")),
    "gptaq-native-moe": ("gptq", "native-moe", lambda: gptq_tests._config("gptaq", "paired")),
}
#: The block-wide collection of earlier releases, rebuilt by patching the
#: driver inside each rank (``_run``): a negative control only.
BLOCK_WIDE = "rtn-block-wide"
CONTROLS = {BLOCK_WIDE: ("rtn", "scaled", lambda: rtn_tests._config())}
STATS = rtn_tests.STATS


def _model(runner):
    kwargs = dict(n_exp=EXPERTS, top_k=1, blocked=(EXPERTS - 1,), seed=3)
    if {**RUNNERS, **CONTROLS}[runner][1] == "native-moe":
        # Blocks that add their branches directly: residual-sum targets apply.
        return build_native_model(mlp="moe", **kwargs)
    return build_model(**kwargs)


def _batches():
    return calibration_batches(windows=4, steps=STEPS, batch=1, seed=5)


def _run(model, runner, *, device="cpu", expert_parallel="false"):
    """Run ``runner``; returns what this rank solved with, the quantizers and its shard.

    RTN: the ``recorded_run`` record (``jobs``: raw statistics and start weight
    of every ReQuant job this rank executed). GPTQ family: the merged ``H`` /
    ``dXXT`` of every projection that received a token.
    """
    kind, _model_kind, make_config = {**RUNNERS, **CONTROLS}[runner]
    shard = {}

    def spying(name):
        # Wraps whatever is installed now (the recorders below patch the same functions).
        inner = getattr(driver, name)

        def run(session, policy, block):
            shard["windows"] = list(session.local_js)
            return inner(session, policy, block)

        return patch.object(driver, name, run)

    if kind == "rtn":
        with contextlib.ExitStack() as stack:
            if runner == BLOCK_WIDE:
                stack.enter_context(patch.dict(os.environ, {"AUTOQUANT_FORWARD_ORDER_CHECK": "0"}))
                stack.enter_context(patch.object(driver, "_rtn_stages", rtn_tests._block_wide(driver._rtn_stages)))
                stack.enter_context(patch.object(
                    driver.ResidualTargets, "probe", lambda self, forward, label="": self.sites.clear()
                ))
            record = stack.enter_context(rtn_tests.recorded_run(model))
            stack.enter_context(spying("_quantize_rtn_block"))
            quantizers = driver.run_rtn(
                model, make_config(), _batches(), device=device, seqlen=STEPS,
                expert_parallel_solve=expert_parallel,
            )
        return record, quantizers, shard["windows"]
    with gptq_tests.recorded_statistics() as record, spying("_quantize_gptq_block"):
        quantizers = driver.run_gptq_family(
            model, make_config(), _batches(), device=device, seqlen=STEPS,
            expert_parallel_solve=expert_parallel,
        )
    # Wrappers exist for every projection; one whose merged token count is zero is not solved.
    stats = {
        key: {"H": value["H"].cpu(), "dXXT": None if value["dXXT"] is None else value["dXXT"].cpu()}
        for key, value in record.items()
        if value["n"] > 0
    }
    return stats, quantizers, shard["windows"]


def _gptq_errors(stats, model, original):
    """Per projection: error of the recorded ``H`` / ``dXXT`` against the finished model's inputs."""
    batches = _batches()
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    errors = {}
    for key, value in stats.items():
        U, X = student[key], teacher[key]
        if U.shape[0] == 0:
            continue
        H, C, _ = closed_form(U, X if value["dXXT"] is not None else None)
        errors[key] = {"H": relative_error(value["H"], H)}
        if value["dXXT"] is not None:
            scale = (2.0 / U.shape[0]) * (X - U).norm() * U.norm()
            errors[key]["dXXT"] = float((value["dXXT"].double() - C).norm() / scale.clamp_min(1e-30))
    return errors


def _expert_tokens(model):
    """``[layer][window][expert]`` tokens routed in the finished model."""
    counts = []
    for layer in range(len(model.model.layers)):
        per_window = []
        for batch in _batches():
            inputs = linear_inputs(model, [batch])
            per_window.append([inputs[(layer, f"mlp.experts.{e}.gate_proj")].shape[0] for e in range(EXPERTS)])
        counts.append(per_window)
    return counts


def _worker(rank, world_size, init_file, out_dir, runner, backend):
    import torch.distributed as dist

    torch.set_num_threads(4)
    device = "cpu"
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(backend=backend, init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        original = _model(runner)
        model = clone(original)
        recorded, quantizers, windows = _run(model, runner, device=device, expert_parallel="true")
        model.cpu()
        batches = _batches()
        if runner == BLOCK_WIDE:
            # Against the finished model; no residual target exists in this control.
            errors = rtn_tests._statistics_errors(
                recorded, model, original, linear_inputs(model, batches), linear_inputs(original, batches)
            )
            sites = [key for key, stats in recorded.jobs.items() if stats["cross"] is not None]
        elif RUNNERS[runner][0] == "rtn":
            # Gram, ``dXXT`` / residual ``cross``, row energy and the row loss rebuilt from them,
            # against a clean replay of the committed model over the whole calibration set.
            errors = rtn_tests._committed_errors(recorded, model, original, batches)
            sites = [key for key, stats in recorded.jobs.items() if stats["cross"] is not None]
        else:
            errors, sites = _gptq_errors(recorded, model, original), []
        solved = sorted(recorded.jobs) if hasattr(recorded, "jobs") else sorted(recorded)
        torch.save(
            {
                "state": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
                "scales": {key: quantizer.scale.cpu() for key, quantizer in quantizers.items()},
                "solved": solved,
                "errors": errors,
                "sites": sorted(sites),
                "windows": windows,
                "tokens": _expert_tokens(model),
            },
            os.path.join(out_dir, f"rank{rank}.pt"),
        )
    finally:
        dist.destroy_process_group()


@functools.lru_cache(maxsize=None)
def _two_ranks(runner, backend):
    """One two-rank run per ``(runner, backend)``; the tests below read the same result."""
    with tempfile.TemporaryDirectory() as out_dir:
        init_file = os.path.join(out_dir, "init")
        mp.spawn(_worker, args=(2, init_file, out_dir, runner, backend), nprocs=2, join=True)
        return [torch.load(os.path.join(out_dir, f"rank{rank}.pt"), weights_only=False) for rank in range(2)]


def _worst(rank, fields=STATS):
    return max(
        ((error[field], key, field) for key, error in rank["errors"].items() for field in fields if field in error),
        default=(0.0, None, None),
    )


def _assert_ranks_agree(ranks):
    """Every rank ends with the same weights and grids."""
    assert ranks[0]["state"].keys() == ranks[1]["state"].keys()
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, ranks[1]["state"][name]), name
    assert ranks[0]["scales"].keys() == ranks[1]["scales"].keys()
    for key, scale in ranks[0]["scales"].items():
        assert torch.equal(scale, ranks[1]["scales"][key]), key


def _finished(runner, ranks):
    model = _model(runner)
    model.load_state_dict(ranks[0]["state"])
    return model


def _check(runner, backend):
    ranks = _two_ranks(runner, backend)
    _assert_ranks_agree(ranks)
    # The merged statistics each rank solved with are those of finalized predecessors.
    assert max(_worst(rank) for rank in ranks)[0] < EXACT, [_worst(rank) for rank in ranks]
    # The two shards are disjoint and cover the calibration set.
    assert sorted(ranks[0]["windows"] + ranks[1]["windows"]) == [0, 1, 2, 3]
    assert ranks[0]["windows"] and ranks[1]["windows"]
    tokens = ranks[0]["tokens"]
    assert tokens == ranks[1]["tokens"]
    locally_empty = globally_empty = 0
    solved = set(map(tuple, ranks[0]["solved"])) | set(map(tuple, ranks[1]["solved"]))
    # Between them the ranks solved every quantized projection a calibration token reached ...
    student = linear_inputs(_finished(runner, ranks), _batches())
    assert solved == {
        key for key, inputs in student.items() if inputs.shape[0] and "shared_expert_gate" not in key[1]
    }
    # ... and each rank checked statistics of its own (the bound above is not on an empty set).
    assert all(rank["errors"] for rank in ranks)
    for layer, per_window in enumerate(tokens):
        for expert in range(EXPERTS):
            local = [sum(per_window[w][expert] for w in rank["windows"]) for rank in ranks]
            observed = (layer, f"mlp.experts.{expert}.down_proj") in solved
            if sum(local) == 0:
                globally_empty += 1
                # Decided on the merged count: nobody solved it.
                assert not observed, (layer, expert)
            else:
                # Observed somewhere: solved, also when one rank saw no token for it.
                assert observed, (layer, expert, local)
                locally_empty += min(local) == 0
    assert globally_empty >= 2  # the blocked expert, in both layers
    assert locally_empty >= 1, "the fixture is expected to leave an observed expert empty on one rank"
    if RUNNERS[runner][0] == "rtn":
        # The complete row loss rebuilt from the merged statistics is the loss on the tensors
        # (at the final weights outside the routed experts only: an expert that a single token
        # reaches is solved to a loss near zero, where the relative error measures rounding),
        # and no solve raised the objective it was given.
        start = max(_worst(rank, ("loss_start",)) for rank in ranks)
        assert start[0] < 1e-3, start
        final = max(
            (error["loss_final"], key) for rank in ranks for key, error in rank["errors"].items()
            if ".experts." not in key[1]
        )
        assert final[0] < 1e-3, final
        assert all(error["descent"] <= 1e-9 for rank in ranks for error in rank["errors"].values())
        # Residual-sum targets: exactly at the writers the block definitions state (paired runs),
        # their merged ``cross`` / energy included in the bound above.
        paired = RUNNERS[runner][2]().requant.mismatch == "paired"
        sites = {
            (layer, name) for layer, names in expected_sites(_model(runner)).items() for name in names
        } if paired else set()
        assert set(map(tuple, ranks[0]["sites"])) | set(map(tuple, ranks[1]["sites"])) == sites
        if RUNNERS[runner][1] == "native-moe":
            assert {name for _layer, name in sites} == {
                "linear_attn.out_proj", "self_attn.o_proj", "mlp.shared_expert.down_proj"
            }
            checked = {
                key: error for rank in ranks for key, error in rank["errors"].items() if "cross" in error
            }
            assert set(checked) == sites and all("energy" in error for error in checked.values())
    return ranks


@pytest.mark.parametrize("runner", sorted(RUNNERS))
def test_two_rank_statistics_follow_the_dependency_order(runner):
    _check(runner, "gloo")


@requires_cuda_devices(2)
@pytest.mark.parametrize("runner", sorted(RUNNERS))
def test_two_rank_statistics_follow_the_dependency_order_nccl(runner):
    _check(runner, "nccl")


def test_two_rank_block_wide_collection_is_the_negative_control():
    """Same harness, the historical block-wide capture rebuilt for this test only.

    One collection pass over the block as RTN left it supplies every solve.
    The merged statistics of every projection that reads another one's output
    are then measurably not those of the finished model: the check the
    ordered runs pass is not vacuous on two ranks.
    """
    ranks = _two_ranks(BLOCK_WIDE, "gloo")
    _assert_ranks_agree(ranks)
    assert not ranks[0]["sites"] and not ranks[1]["sites"]
    errors = {tuple(key): error["H"] for rank in ranks for key, error in rank["errors"].items()}
    downstream = {
        key: error for key, error in errors.items()
        if key[1].rsplit(".", 1)[-1] in ("out_proj", "o_proj", "down_proj")
    }
    assert len(downstream) >= 4
    assert min(downstream.values()) > 20 * EXACT, downstream
    assert min(_worst(rank)[0] for rank in ranks) > 20 * EXACT
    # Projections that read the block input directly see the same input either way.
    assert errors[(0, "linear_attn.in_proj_qkv")] < EXACT
    # It is the capture of earlier releases: the independent reference, told to collect
    # block-wide, gives the same weights bit for bit.
    reference, _, _ = reference_rtn_requant(_model(BLOCK_WIDE), _batches(), schedule="block_wide")
    for name, tensor in reference.state_dict().items():
        assert torch.equal(ranks[0]["state"][name], tensor), name
    # And the ordered run of the same model and configuration ends elsewhere.
    ordered = _two_ranks("rtn", "gloo")
    assert any(not torch.equal(tensor, ordered[0]["state"][name]) for name, tensor in ranks[0]["state"].items())


@pytest.mark.parametrize("runner", sorted(RUNNERS))
def test_two_ranks_reproduce_the_single_process_run(runner):
    """Shard-wise accumulation and expert-parallel solve change no stored weight and no grid."""
    reference = _model(runner)
    _recorded, quantizers, windows = _run(reference, runner)
    assert windows == [0, 1, 2, 3]
    ranks = _two_ranks(runner, "gloo")
    for name, tensor in reference.state_dict().items():
        assert torch.equal(ranks[0]["state"][name], tensor), name
    assert set(quantizers) == set(ranks[0]["scales"])
    for key, quantizer in quantizers.items():
        assert torch.equal(quantizer.scale.cpu(), ranks[0]["scales"][key]), key
    # Not a comparison between two untouched models.
    untouched = _model(runner).state_dict()
    assert sum(int((tensor != untouched[name]).sum()) for name, tensor in reference.state_dict().items()) > 1000
