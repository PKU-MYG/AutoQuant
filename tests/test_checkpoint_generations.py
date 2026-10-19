"""Committed checkpoint generations of disk-layerwise runs.

A resume boundary counts only after every rank published its activation
file and rank 0 recorded the generation in ``checkpoint_manifest.json``.
Resume walks the committed generations from the newest, uses the newest one
that validates on every rank, and prunes files only after that agreement.

Single-process cases use the real ``DiskLayerwiseContext`` on a safetensors
toy checkpoint; distributed cases run two gloo ranks on CPU. Every resumed
run must reproduce the uninterrupted run bit for bit. No download.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
from safetensors.torch import save_file

from auto_quant.calibration import driver
from auto_quant.calibration.quantizer_store import QuantizerStore
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.modeling import disk_layerwise
from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext, save_quantized_layer
from auto_quant.modeling.resume_checkpoints import MANIFEST_NAME, ActivationCheckpoint, Problem
from test_disk_layerwise_resume import N_LAYERS, _batches, _config, _streamed
from test_hybrid_requant import _build
from _hardware import requires_cuda_devices


def _write_source(root: Path):
    reference = _build(n_layers=N_LAYERS, seed=23)
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in reference.state_dict().items()},
        str(src / "model.safetensors"),
    )
    return reference, src


@pytest.fixture
def source(tmp_path):
    return _write_source(tmp_path)


def _run(reference, src, out, *, resume=False, crash_at=None, batches=None, **kwargs):
    """One disk-layerwise GPTQ+ReQuant run; ``crash_at`` raises before hydrating that block."""
    model = _streamed(reference)
    ctx = DiskLayerwiseContext(
        src, model, save_dir=out / "layers", dtype=torch.float32, resume=resume, **kwargs
    )
    if crash_at is not None:
        real_load = ctx.load_block

        def _load(layers, i, dev):
            if i == crash_at:
                raise RuntimeError("simulated crash")
            return real_load(layers, i, dev)

        ctx.load_block = _load
    quantizers = driver.run_gptq_family(
        model, _config(), batches or _batches(), device="cpu", seqlen=4, disk_ctx=ctx
    )
    return ctx, quantizers


def _crash(reference, src, out, crash_at, **kwargs):
    with pytest.raises(RuntimeError, match="simulated crash"):
        _run(reference, src, out, crash_at=crash_at, **kwargs)


def _layer_states(out):
    return {
        i: torch.load(out / "layers" / f"layer_{i:04d}.pt", weights_only=False)["state_dict"]
        for i in range(N_LAYERS)
    }


def _assert_same_layers(out, expected_out):
    actual, expected = _layer_states(out), _layer_states(expected_out)
    for i in range(N_LAYERS):
        assert actual[i].keys() == expected[i].keys()
        for key, tensor in actual[i].items():
            assert torch.equal(tensor, expected[i][key]), (i, key)


def _manifest(out):
    return json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))


def _boundaries(out):
    return [g["boundary"] for g in _manifest(out)["generations"]]


def _act_files(out, rank=0):
    act_dir = out / "activations"
    return sorted(p.name for p in act_dir.iterdir() if p.name.endswith(f"_rank{rank}.bin"))


def _flip_byte(path: Path, offset: int = 16) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 0xFF
    path.write_bytes(bytes(data))


@pytest.fixture
def expected(source, tmp_path):
    reference, src = source
    out = tmp_path / "expected"
    _run(reference, src, out)
    return out


def test_uninterrupted_run_commits_a_final_generation(source, expected):
    manifest = _manifest(expected)
    assert manifest["generations"][-1] == {
        "boundary": N_LAYERS - 1,
        "attempt": manifest["generations"][-1]["attempt"],
        "activations": None,
        "final": True,
    }
    # The final boundary writes no activations (no block consumes them).
    assert _act_files(expected) == [f"layer_{N_LAYERS - 2:04d}_acts_rank0.bin"]
    assert sorted(manifest["layers"]) == [str(i) for i in range(N_LAYERS)]


def test_boundary_is_committed_only_after_its_files(source, tmp_path, expected):
    """A crash between publishing a shard and the manifest commit leaves it unused."""
    reference, src = source
    out = tmp_path / "out"
    real_write = disk_layerwise.write_manifest

    def _crash_on_commit(path, manifest, *, durable):
        if manifest.generations and manifest.generations[-1].boundary == 2:
            raise RuntimeError("simulated crash")
        return real_write(path, manifest, durable=durable)

    with patch.object(disk_layerwise, "write_manifest", _crash_on_commit):
        _crash(reference, src, out, crash_at=None)
    assert (out / "activations" / "layer_0002_acts_rank0.bin").is_file()
    assert _boundaries(out) == [0, 1]

    pruned = []
    real_prune = DiskLayerwiseContext._prune_activation_files

    def _record(self, generations):
        pruned.append([g.boundary for g in generations])
        return real_prune(self, generations)

    with patch.object(DiskLayerwiseContext, "_prune_activation_files", _record):
        resumed, _ = _run(reference, src, out, resume=True)
    assert resumed.start_layer == 2
    assert pruned[0] == [0, 1]  # first prune happens after agreeing on boundary 1
    _assert_same_layers(out, expected)


def test_corrupt_newest_generation_falls_back(source, tmp_path, expected, caplog):
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=3)
    assert _boundaries(out) == [1, 2]
    _flip_byte(out / "activations" / "layer_0002_acts_rank0.bin")

    with caplog.at_level(logging.WARNING, logger="auto_quant"):
        resumed, _ = _run(reference, src, out, resume=True)
    assert resumed.start_layer == 2
    assert "fails its checksum" in caplog.text
    _assert_same_layers(out, expected)


@pytest.mark.parametrize("same_size", [False, True], ids=["resized", "same-size"])
def test_layer_rewritten_by_another_attempt_invalidates_its_generations(
    source, tmp_path, expected, same_size, caplog
):
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=3)
    path = out / "layers" / "layer_0002.pt"
    blob = torch.load(path, weights_only=False)
    blob["attempt"] = "f" * len(blob["attempt"])  # written by another attempt
    torch.save(blob, path)
    if same_size:
        # Only the attempt token tells this file apart from the committed one.
        manifest = _manifest(out)
        manifest["layers"]["2"]["bytes"] = path.stat().st_size
        (out / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="auto_quant"):
        resumed, _ = _run(reference, src, out, resume=True)
    assert resumed.start_layer == 2  # generation 2 needs layer 2; generation 1 does not
    reason = "rewritten by another attempt" if same_size else "changed size since its commit"
    assert reason in caplog.text
    _assert_same_layers(out, expected)


def test_incompatible_run_is_rejected_before_anything_is_pruned(source, tmp_path):
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2)
    before = sorted(p.relative_to(out) for p in out.rglob("*"))
    manifest = (out / MANIFEST_NAME).read_bytes()

    with pytest.raises(RuntimeError, match="different run .*calibration_tokens"):
        _run(reference, src, out, resume=True, batches=_batches(seed=30))
    assert sorted(p.relative_to(out) for p in out.rglob("*")) == before
    assert (out / MANIFEST_NAME).read_bytes() == manifest


def test_no_valid_generation_restarts_from_block_zero(source, tmp_path, expected, caplog):
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2)
    for path in (out / "activations").iterdir():
        path.unlink()
    with caplog.at_level(logging.WARNING, logger="auto_quant"):
        resumed, _ = _run(reference, src, out, resume=True)
    assert resumed.start_layer == 0
    assert "no complete committed boundary" in caplog.text
    _assert_same_layers(out, expected)


def test_completed_run_resumes_without_restoring_activations(source, expected):
    reference, src = source
    restores = []
    with patch.object(driver, "_restore_inps", lambda *a, **k: restores.append(a)):
        resumed, quantizers = _run(reference, src, expected, resume=True)
    assert resumed.start_layer == N_LAYERS and restores == []
    # Committed blocks are not re-solved; their quantizers come from the layer files.
    in_memory = copy.deepcopy(reference)
    full = driver.run_gptq_family(in_memory, _config(), _batches(), device="cpu", seqlen=4)
    assert set(quantizers) == set(full)


def test_committed_layers_serve_quantizers_from_disk(source, tmp_path):
    reference, src = source
    live_at_block_start = []
    real_open = driver._open_block

    def _open(session, i):
        live_at_block_start.append(session.quantizers.live_count())
        return real_open(session, i)

    with patch.object(driver, "_open_block", _open):
        _, quantizers = _run(reference, src, tmp_path / "out")
    assert live_at_block_start == [0] * N_LAYERS  # earlier blocks live on disk
    assert isinstance(quantizers, QuantizerStore) and quantizers.live_count() == 0

    in_memory = copy.deepcopy(reference)
    full = driver.run_gptq_family(in_memory, _config(), _batches(), device="cpu", seqlen=4)
    assert set(quantizers) == set(full)
    columns = {
        name.replace("model.language_model.", "model.").removesuffix(".weight"): p.shape[1]
        for name, p in in_memory.named_parameters()
        if p.dim() == 2
    }
    for key, quantizer in full.items():
        stored = quantizers[key]
        for got, want in zip(
            stored.expanded_params(columns[key]), quantizer.expanded_params(columns[key])
        ):
            assert torch.equal(got, want), key


def _to_legacy(out):
    """Rewrite a run's checkpoints in the pre-manifest layout."""
    act_dir = out / "activations"
    for path in sorted(act_dir.glob("*_acts_rank0.bin")):
        ckpt = ActivationCheckpoint.open(path)
        payload = {k: v for k, v in ckpt.header.items() if k not in ("kind", "attempt")}
        payload["inps"], payload["fp_inps"] = ckpt.read("inps"), ckpt.read("fp_inps")
        torch.save(payload, act_dir / path.name.replace("_acts_rank0.bin", "_inps_rank0.pt"))
        path.unlink()
    (out / MANIFEST_NAME).unlink()


def test_legacy_directory_resumes_by_filename(source, tmp_path, expected, caplog):
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2)
    _to_legacy(out)

    with caplog.at_level(logging.WARNING, logger="auto_quant"):
        resumed, _ = _run(reference, src, out, resume=True)
    assert resumed.start_layer == 2
    assert "no checkpoint manifest" in caplog.text
    _assert_same_layers(out, expected)
    assert _manifest(out)["generations"][-1]["final"] is True


def test_legacy_per_element_quantizers_load_from_layer_files(tmp_path):
    """Layer files from before compact group metadata still serve their quantizers."""
    weight = torch.randn(8, 16, generator=torch.Generator().manual_seed(3))
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=False, weight_groupsize=4)
    quantizer.find_params(weight)
    legacy = copy.deepcopy(quantizer)
    legacy.scale, legacy.zero = quantizer.expanded_params(16)
    del legacy._buffers["g_idx"]

    layer = torch.nn.Module()
    layer.proj = torch.nn.Linear(16, 8, bias=False)
    path = save_quantized_layer(tmp_path, 0, layer, {"model.layers.0.proj": legacy})
    store = QuantizerStore()
    store.adopt_layer_file(path)
    loaded = store["model.layers.0.proj"]
    assert tuple(loaded.scale.shape) == (8, 16)
    for got, want in zip(loaded.expanded_params(16), quantizer.expanded_params(16)):
        assert torch.equal(got, want)
    assert torch.equal(loaded.fake_quantize(weight)[0], quantizer.fake_quantize(weight)[0])


# -- Two gloo ranks ------------------------------------------------------------


def _scenario_interrupted_save(rank, root, reference, src):
    import torch.distributed as dist

    _run(reference, src, root / "ref")
    out = root / "out"
    real_write = DiskLayerwiseContext._write_activations

    def _rank1_fails(self, i, *args, **kwargs):
        if i == 2 and self.rank == 1:
            raise OSError("simulated rank-1 crash while saving")
        return real_write(self, i, *args, **kwargs)

    # Both ranks fail together (no hang): rank 1 with its own error, rank 0
    # because the gathered status shows rank 1 never published its shard.
    with patch.object(DiskLayerwiseContext, "_write_activations", _rank1_fails):
        with pytest.raises((OSError, RuntimeError), match="rank-1 crash|rank\\(s\\) \\[1\\]"):
            _run(reference, src, out)
    dist.barrier()
    assert _boundaries(out) == [0, 1]
    if rank == 0:
        assert (out / "activations" / "layer_0002_acts_rank0.bin").is_file()  # uncommitted
    else:
        assert not (out / "activations" / "layer_0002_acts_rank1.bin").exists()
    dist.barrier()

    resumed, _ = _run(reference, src, out, resume=True)
    assert resumed.start_layer == 2
    dist.barrier()
    if rank == 0:
        _assert_same_layers(out, root / "ref")
    # The boundary-2 shard on disk now belongs to the resumed attempt.
    shard = resumed.load_activation_checkpoint(2)
    assert shard.get("attempt") == resumed.attempt and shard.get("indices") == [2 * rank, 2 * rank + 1]


def _scenario_inconsistent_generations(rank, root, reference, src):
    import torch.distributed as dist

    _run(reference, src, root / "ref")
    out = root / "out"
    _crash(reference, src, out, crash_at=3)
    dist.barrier()
    assert _boundaries(out) == [1, 2]
    if rank == 1:
        _flip_byte(out / "activations" / "layer_0002_acts_rank1.bin")
    dist.barrier()

    resumed, _ = _run(reference, src, out, resume=True)
    assert resumed.start_layer == 2  # rank 0 alone could have used generation 2
    dist.barrier()
    if rank == 0:
        _assert_same_layers(out, root / "ref")


def _scenario_fatal_on_one_rank(rank, root, reference, src):
    import torch.distributed as dist

    out = root / "out"
    _crash(reference, src, out, crash_at=2)
    dist.barrier()
    before = sorted(p.relative_to(out) for p in out.rglob("*"))
    real_problems = driver._activation_checkpoint_problems

    def _forged(*args, **kwargs):
        problems = real_problems(*args, **kwargs)
        if rank == 1:
            problems.append(Problem("forged incompatible shard", fatal=True))
        return problems

    with patch.object(driver, "_activation_checkpoint_problems", _forged):
        with pytest.raises(RuntimeError, match="forged incompatible shard|another rank rejected it"):
            _run(reference, src, out, resume=True)
    dist.barrier()
    assert sorted(p.relative_to(out) for p in out.rglob("*")) == before


_SCENARIOS = {
    "interrupted_save": _scenario_interrupted_save,
    "inconsistent_generations": _scenario_inconsistent_generations,
    "fatal_on_one_rank": _scenario_fatal_on_one_rank,
}


def _dp_worker(rank, world, init_file, root, scenario, backend="gloo"):
    import torch.distributed as dist

    if backend == "nccl":
        torch.cuda.set_device(rank)
    # A protocol defect would leave one rank waiting in a collective: fail instead.
    dist.init_process_group(
        backend,
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=90),
    )
    try:
        root = Path(root)
        reference = _build(n_layers=N_LAYERS, seed=23)
        _SCENARIOS[scenario](rank, root, reference, root / "src")
    finally:
        dist.destroy_process_group()


def _spawn(tmp_path, scenario, backend):
    _write_source(tmp_path)
    fd, init_file = tempfile.mkstemp(dir=tmp_path, prefix="init")
    os.close(fd)
    os.unlink(init_file)
    mp.spawn(_dp_worker, args=(2, init_file, str(tmp_path), scenario, backend), nprocs=2, join=True)


@pytest.mark.parametrize("scenario", sorted(_SCENARIOS))
def test_two_rank_generations(tmp_path, scenario):
    _spawn(tmp_path, scenario, "gloo")


@requires_cuda_devices(2)
@pytest.mark.parametrize("scenario", sorted(_SCENARIOS))
def test_two_rank_generations_nccl(tmp_path, scenario):
    """Same protocol with NCCL object collectives (unverified without 2 GPUs)."""
    _spawn(tmp_path, scenario, "nccl")
