"""ReQuant job residency follows the active chunk, not the whole job list.

* Jobs are grouped from their descriptors while parked (or not yet built);
  only the chunk being solved reaches the compute device, straight into the
  stacked solve buffers, and every job's own tensors are released before
  its chunk is solved.
* ``requant_layer`` jobs build their inputs lazily, chunk by chunk.
* Shared ``H`` / ``dXXT`` of a sequential group are stored and stacked once.
* The original weights of routed experts are on the compute device only for the
  one replay of the reference that runs them, and chunk by chunk for the solves;
  the tensors they were loaded as are released once the block is rounded.
* ``AUTOQUANT_REQUANT_CHUNK_BYTES`` caps the estimated peak bytes of a chunk
  (stacked inputs, distinct Hessians and solve workspaces) without changing
  results; the estimate is checked against a measured CPU allocation peak.

Allocation peaks are measured on CPU with a dispatch-mode tracker; CUDA
allocator peaks are only covered by the CUDA-marked test.

Runs on CPU; no download.
"""

from __future__ import annotations

import copy

import pytest
import torch

from auto_quant.calibration import driver
from auto_quant.kernels import requant
from test_requant_batch_parallel import _make_jobs
from _hardware import requires_cuda
from _memory import LiveTensorBytes

_ATTRS = ("W_orig", "Q_w", "W_int", "scale", "zero", "H_orig", "dXXT")


def _holds_tensors(job):
    return any(torch.is_tensor(getattr(job, attr)) for attr in _ATTRS)


def _live_tensors(jobs):
    return sum(torch.is_tensor(getattr(job, attr)) for job in jobs for attr in _ATTRS)


def _spy_solves(monkeypatch, jobs):
    """Record, at every solve, which jobs still hold their own tensors."""
    events = []
    real_batched = requant.requant_from_config_batched
    real_single = requant.requant_from_config

    def _batched(W_orig, *args, **kwargs):
        events.append((W_orig.shape[0], [_holds_tensors(job) for job in jobs]))
        return real_batched(W_orig, *args, **kwargs)

    def _single(W_orig, *args, **kwargs):
        events.append((1, [_holds_tensors(job) for job in jobs]))
        return real_single(W_orig, *args, **kwargs)

    monkeypatch.setattr(requant, "requant_from_config_batched", _batched)
    monkeypatch.setattr(requant, "requant_from_config", _single)
    return events


def test_only_the_active_chunk_is_materialized(monkeypatch):
    jobs = _make_jobs(n=5, rows=8, cols=16)
    events = _spy_solves(monkeypatch, jobs)
    requant._execute_requant_jobs(jobs, workers=2, device=torch.device("cpu"))

    assert [size for size, _ in events] == [2, 2, 1]
    # Chunk k is stacked and released; later jobs are untouched; earlier jobs are released.
    assert events[0][1] == [False, False, True, True, True]
    assert events[1][1] == [False, False, False, False, True]
    assert events[2][1] == [False, False, False, False, True]  # the single job solves in place
    assert _live_tensors(jobs) == 0


def _lazy(jobs):
    """Turn parked jobs into lazily built ones (like ``requant_layer``'s)."""
    builds = []
    for job in jobs:
        parked = {attr: getattr(job, attr) for attr in requant._JOB_ELEMENT_ATTRS}
        job.shape, job.dtype = tuple(job.Q_w.shape), job.Q_w.dtype
        for attr in requant._JOB_ELEMENT_ATTRS:
            setattr(job, attr, None)

        def _build(target, device, parked=parked):
            builds.append(target.name)
            for attr, tensor in parked.items():
                setattr(target, attr, tensor.clone().to(device))

        job.build = _build
    return builds


def test_lazy_jobs_are_built_chunk_by_chunk(monkeypatch):
    jobs = _make_jobs(n=5, rows=8, cols=16)
    reference = _make_jobs(n=5, rows=8, cols=16)
    requant._execute_requant_jobs(reference, workers=2, device=torch.device("cpu"))
    builds = _lazy(jobs)
    built_at_solve = []
    real_batched = requant.requant_from_config_batched

    def _batched(*args, **kwargs):
        built_at_solve.append(len(builds))
        return real_batched(*args, **kwargs)

    monkeypatch.setattr(requant, "requant_from_config_batched", _batched)
    requant._execute_requant_jobs(jobs, workers=2, device=torch.device("cpu"))

    assert built_at_solve == [2, 4]  # (the fifth job solves alone)
    assert len(builds) == 5 and _live_tensors(jobs) == 0
    for job, ref in zip(jobs, reference):
        assert torch.equal(job.mod.weight.data, ref.mod.weight.data), job.name


def test_requant_layer_defers_job_inputs_until_the_solve(monkeypatch):
    from auto_quant import RTNConfig
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.calibration.driver import run_rtn
    from auto_quant.config import ReQuantHParams
    from test_hybrid_requant import _build

    seen = []
    real_execute = requant._execute_requant_jobs

    def _execute(jobs, **kwargs):
        seen.extend((job.build is not None, job.W_orig is None, job.Q_w is None) for job in jobs)
        return real_execute(jobs, **kwargs)

    monkeypatch.setattr(requant, "_execute_requant_jobs", _execute)
    config = RTNConfig(
        bits=4,
        sym=True,
        group_size=4,
        use_requant=True,
        requant=ReQuantHParams(num_sweeps=1, num_candidates=1),
        rotation=RotationConfig(enabled=False),
    )
    batches = [torch.randint(0, 32, (2, 4), generator=torch.Generator().manual_seed(1))]
    run_rtn(_build(n_layers=1, seed=5), config, batches, device="cpu", seqlen=4, solve_intra_parallel=4)
    assert seen and all(seen_job == (True, True, True) for seen_job in seen)


def test_requant_layer_peak_stays_within_its_chunk_estimate(monkeypatch):
    """Collected statistics are not kept twice (no damped copy, no collection references)."""
    from types import SimpleNamespace

    import torch.nn as nn

    from auto_quant.kernels.quant_primitives import WeightQuantizer

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.linears = nn.ModuleList(nn.Linear(256, 32, bias=False) for _ in range(4))

        def forward(self, x, **_kwargs):
            for lin in self.linears:
                lin(x)
            return x

    block = _Block()
    full = {f"linears.{i}": lin for i, lin in enumerate(block.linears)}
    quantizers, fp_weights = {}, {}
    for name, lin in full.items():
        quantizer = WeightQuantizer()
        quantizer.configure(4, perchannel=True, sym=True)
        quantizer.find_params(lin.weight.data)
        fp_weights[f"model.layers.0.{name}"] = lin.weight.data.clone()
        quantizers[f"model.layers.0.{name}"] = quantizer
    estimates = []
    real_execute = requant._execute_requant_jobs

    def _execute(jobs, **kwargs):
        estimates.append(requant._chunk_peak_bytes(jobs))
        return real_execute(jobs, **kwargs)

    monkeypatch.setattr(requant, "_execute_requant_jobs", _execute)
    args = SimpleNamespace(requant_sweeps=1, requant_candidates=2, solve_intra_parallel=0)
    with LiveTensorBytes() as mem:
        requant.requant_layer(
            block, full, [[name] for name in full], 0, quantizers, fp_weights,
            torch.randn(4, 8, 256), None, None, None, args, torch.device("cpu"),
            forward_batch_size=4, context_batch_size=4,
        )
    hessians = 4 * 256 * 256 * 4  # one [256, 256] fp32 H per group
    assert estimates and mem.peak <= estimates[0], (mem.peak, estimates[0])
    # Collected H + its stacked copy only; keeping a damped copy and an
    # undamped clone besides the stack (the previous code) needs > 3x.
    assert mem.peak < 3 * hessians, mem.peak


def _shared_pairs(jobs):
    """Let consecutive job pairs share one ``H`` / ``dXXT`` like a sequential group."""
    for first, second in zip(jobs[::2], jobs[1::2]):
        second.H_orig = first.H_orig.clone()
        if first.dXXT is not None:
            second.dXXT = first.dXXT.clone()
    return jobs


def test_group_statistics_are_shared_and_stacked_once(monkeypatch):
    jobs = _shared_pairs(_make_jobs(n=4, rows=8, cols=16, with_dxxt=True))
    reference = copy.deepcopy(jobs)
    for first, second in zip(jobs[::2], jobs[1::2]):
        requant._share_group_statistics([first, second])
        assert second.H_orig is first.H_orig and second.dXXT is first.dXXT
    stacked = []
    real_batched = requant.requant_from_config_batched

    def _batched(W_orig, Q, W_int, Scale, W_zero, H_orig, dXXT, *args, **kwargs):
        stacked.append((W_orig.shape[0], H_orig.shape[0], dXXT.shape[0]))
        return real_batched(W_orig, Q, W_int, Scale, W_zero, H_orig, dXXT, *args, **kwargs)

    monkeypatch.setattr(requant, "requant_from_config_batched", _batched)
    requant._execute_requant_jobs(jobs, workers=4, device=torch.device("cpu"))
    requant._execute_requant_jobs(reference, workers=1, device=torch.device("cpu"))

    assert stacked == [(4, 2, 2)]
    for job, ref in zip(jobs, reference):
        assert torch.equal(job.mod.weight.data, ref.mod.weight.data), job.name


def test_unequal_statistics_are_not_merged():
    jobs = _make_jobs(n=2, rows=8, cols=16)
    requant._share_group_statistics(jobs)
    assert jobs[0].H_orig is not jobs[1].H_orig


def test_measured_chunk_peak_is_within_the_estimate():
    jobs = _shared_pairs(_make_jobs(n=6, rows=16, cols=32, with_dxxt=True))
    for first, second in zip(jobs[::2], jobs[1::2]):
        requant._share_group_statistics([first, second])
    estimate = requant._chunk_peak_bytes(jobs)
    with LiveTensorBytes() as mem:
        requant._run_requant_jobs_batched(jobs, device=torch.device("cpu"))

    element = 16 * 32 * 4
    stacked_inputs = 5 * 6 * element
    distinct_hessians = 2 * 3 * 32 * 32 * 4  # H and dXXT, three distinct pairs
    assert stacked_inputs + distinct_hessians <= mem.peak <= estimate, (mem.peak, estimate)
    # Without sharing, the six stacked H and dXXT copies alone would add this much.
    assert estimate < stacked_inputs + 2 * 6 * 32 * 32 * 4 + 4 * 6 * element


def test_serial_and_batched_paths_release_job_workspaces():
    serial = _make_jobs(n=5, rows=8, cols=16)
    batched = _make_jobs(n=5, rows=8, cols=16)
    assert _live_tensors(serial) == 30
    requant._execute_requant_jobs(serial, workers=1, device=torch.device("cpu"))
    requant._execute_requant_jobs(batched, workers=4, device=torch.device("cpu"))

    assert _live_tensors(serial) == 0
    assert _live_tensors(batched) == 0
    for s_job, b_job in zip(serial, batched):
        assert torch.equal(s_job.mod.weight.data, b_job.mod.weight.data), s_job.name


def test_byte_budget_bounds_chunks_without_changing_results(monkeypatch):
    sizes = []
    real_batched = requant._run_requant_jobs_batched

    def _record(jobs, **kwargs):
        sizes.append(len(jobs))
        return real_batched(jobs, **kwargs)

    reference = _make_jobs(n=6, rows=8, cols=16, with_dxxt=True)
    budgeted = _make_jobs(n=6, rows=8, cols=16, with_dxxt=True)
    two_jobs = requant._chunk_peak_bytes(budgeted[:2])
    requant._execute_requant_jobs(reference, workers=6, device=torch.device("cpu"))
    monkeypatch.setattr(requant, "_run_requant_jobs_batched", _record)
    monkeypatch.setenv("AUTOQUANT_REQUANT_CHUNK_BYTES", str(two_jobs))
    results = requant._execute_requant_jobs(budgeted, workers=6, device=torch.device("cpu"))

    assert sizes == [2, 2, 2]
    assert [name for name, _ in results] == [job.name for job in budgeted]
    for ref_job, job in zip(reference, budgeted):
        assert torch.equal(ref_job.mod.weight.data, job.mod.weight.data), job.name


@pytest.mark.parametrize("mismatch", ["paired", "none"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=requires_cuda)])
def test_original_routed_experts_are_placed_for_the_last_replay_only(device, mismatch, monkeypatch):
    """No other replay runs them, and running them in every replay gives the same weights."""
    from _dependency_models import calibration_batches
    from _residual_models import build_native_model
    from test_rtn_calibration_schedule import _config

    replays = []
    init, refine = driver._StreamedReference.__init__, driver._refine_rtn_block_by_stage

    def recorded_init(self, session, block, fp_weights, groups, **kwargs):
        init(self, session, block, fp_weights, groups, **kwargs)
        placed = {weight.device.type for key, weight in fp_weights.items() if ".experts." in key}
        replays[-1].append((self.runs_routed, placed))

    def recorded_refine(*args, **kwargs):
        replays.append([])
        return refine(*args, **kwargs)

    monkeypatch.setattr(driver._StreamedReference, "__init__", recorded_init)
    monkeypatch.setattr(driver, "_refine_rtn_block_by_stage", recorded_refine)

    def run():
        replays.clear()
        model = build_native_model(mlp="moe").to(device)
        driver.run_rtn(model, _config(mismatch=mismatch), calibration_batches(), device=device, seqlen=6)
        return model.state_dict()

    weights = run()
    kind = torch.device(device).type
    assert len(replays) == 2
    for block in replays:
        if mismatch == "paired":
            assert len(block) > 1 and block[-1] == (True, {kind})
            assert all(entry == (False, {"cpu"}) for entry in block[:-1])
        else:
            assert block == []
    monkeypatch.setattr(driver, "_behind_routed", lambda states: True)
    everywhere = run()
    assert all(runs for block in replays for runs, _ in block)
    assert all(torch.equal(weights[key], everywhere[key]) for key in weights)


def test_rounding_a_block_releases_its_original_weights(monkeypatch):
    """Those of the experts are views of the tensor their layer was loaded as: one reference keeps all of it."""
    from torch.multiprocessing.reductions import StorageWeakRef

    from _dependency_models import calibration_batches
    from _residual_models import build_native_model
    from test_rtn_calibration_schedule import _config

    model = build_native_model(mlp="moe")
    original = {name: StorageWeakRef(weight.data.untyped_storage()) for name, weight in model.named_parameters()}
    kept, refine = [], driver._refine_rtn_block_by_stage

    def checked(session, policy, block, *args, **kwargs):
        assert len(block.qkeys) > 3
        kept.append([key for key in block.qkeys if not original[f"{key}.weight"].expired()])
        return refine(session, policy, block, *args, **kwargs)

    monkeypatch.setattr(driver, "_refine_rtn_block_by_stage", checked)
    driver.run_rtn(model, _config(mismatch="none"), calibration_batches(), device="cpu", seqlen=6)
    assert kept == [[], []]


@requires_cuda
def test_cuda_chunk_peak_is_within_the_estimate():
    """CUDA allocator peak of one chunk vs the estimate (unverified without CUDA)."""
    device = torch.device("cuda:0")
    jobs = _make_jobs(n=8, rows=256, cols=512, with_dxxt=True)
    estimate = requant._chunk_peak_bytes(jobs)
    torch.cuda.synchronize(device)
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    requant._run_requant_jobs_batched(jobs, device=device)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - base
    # Per-column temporaries and allocator rounding come on top of the estimate.
    assert peak <= 1.1 * estimate, (peak, estimate)
