"""Calibration order with data-parallel statistics and expert-parallel solve (two ranks).

Each rank collects the statistics of its own calibration shard; they are
merged before anything is decided or solved, the owner of a projection solves
it, and the result is synchronized before the next dependency stage collects.
A rank that calibrated on an unsynchronized predecessor would contribute
stale statistics, so the *merged* statistics every rank solved with are
checked against the closed forms on the finished model over the whole
calibration set, exactly as in the single-process tests.

The fixture routes each token to one of eight experts over tiny shards, so
some experts receive tokens on one rank only (locally empty on the other)
and one receives none anywhere.

Gloo on CPU always; NCCL when two CUDA devices are available.
"""
from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp

import auto_quant.calibration.driver as driver

import test_gptq_dependency_order as gptq_tests
import test_rtn_calibration_schedule as rtn_tests
from _dependency_models import build_model, calibration_batches, clone, closed_form, linear_inputs, relative_error
from _hardware import requires_cuda_devices

STEPS = 4
EXPERTS = 8
RUNNERS = {
    "rtn-dependency-aware": ("rtn", lambda: rtn_tests._config("dependency_aware", 1.0)),
    "rtn-single-pass": ("rtn", lambda: rtn_tests._config("single_pass", 1.0)),
    "gptq": ("gptq", lambda: gptq_tests._config("gptq")),
    "gptq-requant": ("gptq", lambda: gptq_tests._config("gptq", 0.25)),
    "gptaq-requant": ("gptq", lambda: gptq_tests._config("gptaq", 1.0)),
}


def _model():
    return build_model(n_exp=EXPERTS, top_k=1, blocked=(EXPERTS - 1,), seed=3)


def _batches():
    return calibration_batches(windows=4, steps=STEPS, batch=1, seed=5)


def _run(model, runner, *, device="cpu", expert_parallel="false"):
    """Run ``runner``; returns the merged statistics of this rank's jobs and its shard."""
    kind, make_config = RUNNERS[runner]
    shard = {}

    def spying(name):
        # Wraps whatever is installed now (the recorders below patch the same functions).
        inner = getattr(driver, name)

        def run(session, policy, block):
            shard["windows"] = list(session.local_js)
            return inner(session, policy, block)

        return patch.object(driver, name, run)

    if kind == "rtn":
        with rtn_tests.recorded_run(model) as record, spying("_quantize_rtn_block"):
            quantizers = driver.run_rtn(
                model, make_config(), _batches(), device=device, seqlen=STEPS,
                expert_parallel_solve=expert_parallel,
            )
        stats = {key: {"H": value["H"], "dXXT": value["dXXT"]} for key, value in record.jobs.items()}
    else:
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


def _statistics_errors(stats, model, original):
    """Worst relative error of the recorded ``H`` / ``dXXT`` against the finished model's inputs."""
    batches = _batches()
    student, teacher = linear_inputs(model, batches), linear_inputs(original, batches)
    worst = 0.0
    for key, value in stats.items():
        U, X = student[key], teacher[key]
        if U.shape[0] == 0:
            continue
        H, C, _ = closed_form(U, X if value["dXXT"] is not None else None)
        worst = max(worst, relative_error(value["H"], H))
        if value["dXXT"] is not None:
            scale = (2.0 / U.shape[0]) * (X - U).norm() * U.norm()
            worst = max(worst, float((value["dXXT"].double() - C).norm() / scale.clamp_min(1e-30)))
    return worst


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
        original = _model()
        model = clone(original)
        stats, quantizers, windows = _run(model, runner, device=device, expert_parallel="true")
        model.cpu()
        torch.save(
            {
                "state": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
                "scales": {key: quantizer.scale.cpu() for key, quantizer in quantizers.items()},
                "solved": sorted(stats),
                "worst": _statistics_errors(stats, model, original),
                "windows": windows,
                "tokens": _expert_tokens(model),
            },
            os.path.join(out_dir, f"rank{rank}.pt"),
        )
    finally:
        dist.destroy_process_group()


def _two_ranks(runner, backend):
    with tempfile.TemporaryDirectory() as out_dir:
        init_file = os.path.join(out_dir, "init")
        mp.spawn(_worker, args=(2, init_file, out_dir, runner, backend), nprocs=2, join=True)
        return [torch.load(os.path.join(out_dir, f"rank{rank}.pt"), weights_only=False) for rank in range(2)]


def _check(runner, backend):
    ranks = _two_ranks(runner, backend)
    # Every rank ends with the same weights and grids.
    assert ranks[0]["state"].keys() == ranks[1]["state"].keys()
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, ranks[1]["state"][name]), name
    assert ranks[0]["scales"].keys() == ranks[1]["scales"].keys()
    for key, scale in ranks[0]["scales"].items():
        assert torch.equal(scale, ranks[1]["scales"][key]), key
    # The merged statistics each rank solved with are those of finalized predecessors ...
    assert max(rank["worst"] for rank in ranks) < gptq_tests.EXACT, [rank["worst"] for rank in ranks]
    # ... or, for the single-pass RTN schedule, measurably not (the negative control).
    # The two shards are disjoint and cover the calibration set.
    assert sorted(ranks[0]["windows"] + ranks[1]["windows"]) == [0, 1, 2, 3]
    assert ranks[0]["windows"] and ranks[1]["windows"]
    tokens = ranks[0]["tokens"]
    assert tokens == ranks[1]["tokens"]
    locally_empty = globally_empty = 0
    solved = set(map(tuple, ranks[0]["solved"])) | set(map(tuple, ranks[1]["solved"]))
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
    return ranks


@pytest.mark.parametrize("runner", [name for name in RUNNERS if name != "rtn-single-pass"])
def test_two_rank_statistics_follow_the_dependency_order(runner):
    _check(runner, "gloo")


@requires_cuda_devices(2)
@pytest.mark.parametrize("runner", [name for name in RUNNERS if name != "rtn-single-pass"])
def test_two_rank_statistics_follow_the_dependency_order_nccl(runner):
    _check(runner, "nccl")


def test_two_rank_single_pass_rtn_is_the_negative_control():
    """Same harness, default schedule: the merged statistics are those of the RTN block."""
    ranks = _two_ranks("rtn-single-pass", "gloo")
    assert min(rank["worst"] for rank in ranks) > 20 * gptq_tests.EXACT
    for name, tensor in ranks[0]["state"].items():
        assert torch.equal(tensor, ranks[1]["state"][name]), name


@pytest.mark.parametrize("runner", sorted(RUNNERS))
def test_two_ranks_reproduce_the_single_process_run(runner):
    """Shard-wise accumulation and expert-parallel solve change no stored weight."""
    reference = _model()
    _run(reference, runner)
    ranks = _two_ranks(runner, "gloo")
    for name, tensor in reference.state_dict().items():
        assert torch.equal(ranks[0]["state"][name], tensor), name
