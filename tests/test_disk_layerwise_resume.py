"""Disk-layerwise streaming: residency, resume validation and retention.

Uses the toy hybrid model saved as a real safetensors checkpoint, so the
actual :class:`DiskLayerwiseContext` hydrates blocks from disk.

* Context discovery for the hybrid stack never hydrates extra blocks (F5).
* Activation checkpoints hold rank-local banks with global sample ids (F8).
* Resume validates the whole checkpoint (tensors, shapes, boundary, run
  identity) before changing either activation bank, and a valid resume
  reproduces an uninterrupted run (F7).
* Activation retention keeps the newest committed generations across
  restarts and policy changes without touching other ranks' or unrelated
  files (F10).

Committed generations across ranks and bounded staging are covered by
``test_checkpoint_generations.py``.

Runs on CPU; no download.
"""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from auto_quant import GPTQConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver
from auto_quant.config import ReQuantHParams
from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext
from test_hybrid_requant import _build

N_LAYERS = 4


def _config():
    return GPTQConfig(
        bits=4,
        sym=True,
        group_size=4,
        act_order=True,
        clip_scale_search=False,
        use_requant=True,
        requant=ReQuantHParams(num_sweeps=1, num_candidates=2),
        rotation=RotationConfig(enabled=False),
    )


def _batches(seed=29):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 32, (4, 4), generator=generator)
    return [ids[i : i + 2] for i in range(0, 4, 2)]


@pytest.fixture
def source(tmp_path):
    reference = _build(n_layers=N_LAYERS, seed=23)
    src = tmp_path / "src"
    src.mkdir()
    save_file(
        {k: v.contiguous() for k, v in reference.state_dict().items()},
        str(src / "model.safetensors"),
    )
    return reference, src


def _streamed(reference):
    model = copy.deepcopy(reference)
    for block in model.model.language_model.layers:
        block.to_empty(device="meta")
    return model


def _context(src, model, out, **kwargs):
    return DiskLayerwiseContext(
        src, model, save_dir=out / "layers", dtype=torch.float32, **kwargs
    )


def _materialized(model):
    return sum(
        not any(p.is_meta for p in block.parameters())
        for block in model.model.language_model.layers
    )


def _saved_layers(out):
    return {
        i: torch.load(out / "layers" / f"layer_{i:04d}.pt", weights_only=False)["state_dict"]
        for i in range(N_LAYERS)
    }


def _assert_matches_in_memory(reference, out):
    expected = copy.deepcopy(reference)
    driver.run_gptq_family(expected, _config(), _batches(), device="cpu", seqlen=4)
    state = expected.state_dict()
    for i, layer_state in _saved_layers(out).items():
        for key, tensor in layer_state.items():
            assert torch.equal(tensor, state[f"model.language_model.layers.{i}.{key}"]), (i, key)


def test_streamed_run_hydrates_one_block_at_a_time(source, tmp_path):
    reference, src = source
    model = _streamed(reference)
    ctx = _context(src, model, tmp_path / "out")
    peaks = []
    real_build = driver._build_block_context
    real_load = ctx.load_block

    def _build_context(*args, **kwargs):
        result = real_build(*args, **kwargs)
        peaks.append(("context", _materialized(model)))
        return result

    def _load(layers, i, dev):
        block = real_load(layers, i, dev)
        peaks.append((i, _materialized(model)))
        return block

    ctx.load_block = _load
    with patch.object(driver, "_build_block_context", _build_context):
        driver.run_gptq_family(model, _config(), _batches(), device="cpu", seqlen=4, disk_ctx=ctx)

    assert ("context", 1) in peaks  # only block 0, hydrated for the capture
    assert max(count for _, count in peaks) == 1, peaks
    assert _materialized(model) == 0
    _assert_matches_in_memory(reference, tmp_path / "out")


def _interrupted_run(reference, src, out):
    """Run until block 2 is about to be hydrated, then crash."""
    model = _streamed(reference)
    ctx = _context(src, model, out)
    real_load = ctx.load_block

    def _load(layers, i, dev):
        if i == 2:
            raise RuntimeError("simulated crash")
        return real_load(layers, i, dev)

    ctx.load_block = _load
    with pytest.raises(RuntimeError, match="simulated crash"):
        driver.run_gptq_family(model, _config(), _batches(), device="cpu", seqlen=4, disk_ctx=ctx)
    return ctx


def test_resume_after_crash_reproduces_uninterrupted_run(source, tmp_path):
    reference, src = source
    out = tmp_path / "out"
    crashed = _interrupted_run(reference, src, out)
    saved = crashed.load_activation_checkpoint(1)
    assert saved.get("indices") == [0, 1, 2, 3]
    assert saved.get("run_identity")["calibration_tokens"]
    assert [g.boundary for g in crashed.manifest.generations] == [0, 1]

    model = _streamed(reference)
    resumed = _context(src, model, out, resume=True)
    driver.run_gptq_family(model, _config(), _batches(), device="cpu", seqlen=4, disk_ctx=resumed)
    assert resumed.start_layer == 2
    _assert_matches_in_memory(reference, out)


def test_resume_with_different_calibration_tokens_is_rejected(source, tmp_path):
    reference, src = source
    out = tmp_path / "out"
    _interrupted_run(reference, src, out)

    model = _streamed(reference)
    resumed = _context(src, model, out, resume=True)
    with pytest.raises(RuntimeError, match="different run .*calibration_tokens"):
        driver.run_gptq_family(
            model, _config(), _batches(seed=30), device="cpu", seqlen=4, disk_ctx=resumed
        )


class _CheckpointStub:
    rank = 0

    def __init__(self, blob):
        self.blob = blob

    def load_activation_checkpoint(self, i):
        return dict(self.blob)

    def load_activations(self, i):
        return self.blob.get("inps"), self.blob.get("fp_inps"), self.blob.get("indices")

    def activation_path(self, i):
        return Path(f"layer_{i:04d}_inps_rank0.pt")


def _banks():
    return torch.zeros(2, 3, 4), torch.zeros(2, 3, 4)


def _blob(**overrides):
    blob = {
        "layer_index": 2,
        "rank": 0,
        "indices": [0, 1],
        "inps": torch.ones(2, 3, 4),
        "fp_inps": torch.full((2, 3, 4), 2.0),
    }
    blob.update(overrides)
    return blob


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"inps": None}, "required quantized activations are missing"),
        ({"fp_inps": None}, "required FP activations are missing"),
        ({"inps": torch.ones(2, 3, 5)}, "shaped \\(2, 3, 5\\)"),
        ({"layer_index": 1}, "saved after layer 1, expected 2"),
        ({"indices": [1, 2]}, "windows \\[1..2\\]"),
        ({"rank": 3}, "belongs to rank 3"),
    ],
    ids=["no-quant", "no-fp", "shape", "boundary", "ids", "rank"],
)
def test_incompatible_checkpoint_fails_before_any_bank_changes(overrides, message):
    inps, fp_inps = _banks()
    with pytest.raises(RuntimeError, match=message):
        driver._restore_inps(_CheckpointStub(_blob(**overrides)), 3, inps, fp_inps, [0, 1])
    assert torch.equal(inps, torch.zeros(2, 3, 4))
    assert torch.equal(fp_inps, torch.zeros(2, 3, 4))


def test_run_identity_mismatch_and_legacy_checkpoints(caplog):
    identity = {"version": 1, "calibration_tokens": "a", "config": "c"}
    inps, fp_inps = _banks()
    stub = _CheckpointStub(_blob(run_identity={**identity, "config": "other"}))
    with pytest.raises(RuntimeError, match="changed: \\['config'\\]"):
        driver._restore_inps(stub, 3, inps, fp_inps, [0, 1], identity)
    assert torch.equal(inps, torch.zeros(2, 3, 4))

    with caplog.at_level("WARNING", logger="auto_quant"):
        driver._restore_inps(_CheckpointStub(_blob()), 3, inps, fp_inps, [0, 1], identity)
    assert "predates run identities" in caplog.text
    assert torch.equal(inps, torch.ones(2, 3, 4))
    assert torch.equal(fp_inps, torch.full((2, 3, 4), 2.0))


def test_fp_activations_are_optional_when_the_run_keeps_no_fp_bank():
    inps = torch.zeros(2, 3, 4)
    driver._restore_inps(_CheckpointStub(_blob(fp_inps=None)), 3, inps, None, [0, 1])
    assert torch.equal(inps, torch.ones(2, 3, 4))


def test_activation_checkpoints_store_rank_local_banks(source, tmp_path):
    reference, src = source
    ctx = _context(src, _streamed(reference), tmp_path / "out")
    bank = torch.randn(2, 3, 4)
    ctx.save_activations(0, bank, bank * 2, [4, 5])
    saved = ctx.load_activation_checkpoint(0)
    assert saved.get("indices") == [4, 5]
    assert torch.equal(saved.read("inps"), bank)
    assert torch.equal(saved.read("fp_inps"), bank * 2)


def _touch_activations(ctx, layers, rank=0):
    """Legacy-named activation files (``torch.save`` payloads)."""
    ctx.act_dir.mkdir(parents=True, exist_ok=True)
    for i in layers:
        torch.save({"layer_index": i}, ctx.act_dir / f"layer_{i:04d}_inps_rank{rank}.pt")


def _layers_on_disk(ctx, rank=0):
    """Boundaries with an activation file of ``rank`` (streamed or legacy name)."""
    suffixes = (f"_acts_rank{rank}.bin", f"_inps_rank{rank}.pt")
    return sorted(
        int(p.name[6:10])
        for p in ctx.act_dir.iterdir()
        if p.name.startswith("layer_") and p.name.endswith(suffixes)
    )


def test_reduced_retention_converges_to_the_bound(source, tmp_path):
    reference, src = source
    out = tmp_path / "out"
    bank = torch.zeros(1, 2, 2)
    generous = _context(src, _streamed(reference), out, act_keep=50)
    for i in range(10):
        generous.save_activations(i, bank, None, [0])
    assert _layers_on_disk(generous) == list(range(10))

    # Same run identity: the later context adopts the committed generations.
    strict = _context(src, _streamed(reference), out, act_keep=2)
    _touch_activations(strict, [0, 1], rank=1)
    (strict.act_dir / "notes.txt").write_text("keep me", encoding="utf-8")
    (strict.act_dir / ".layer_0003_acts_rank0.bin.abc.tmp").write_bytes(b"partial")
    strict.save_activations(10, bank, None, [0])

    assert _layers_on_disk(strict) == [9, 10]
    assert [g.boundary for g in strict.manifest.generations] == [9, 10]
    assert _layers_on_disk(strict, rank=1) == [0, 1]
    assert (strict.act_dir / "notes.txt").exists()
    assert not list(strict.act_dir.glob("*.tmp"))


def test_files_outside_committed_generations_are_pruned(source, tmp_path):
    """Retention follows committed generations, not whatever filenames exist."""
    reference, src = source
    ctx = _context(src, _streamed(reference), tmp_path / "out", act_keep=2)
    _touch_activations(ctx, range(8))  # never committed by this run
    ctx.save_activations(3, torch.zeros(1, 2, 2), None, [0])
    assert _layers_on_disk(ctx) == [3]
    ctx.save_activations(4, torch.zeros(1, 2, 2), None, [0])
    ctx.save_activations(5, torch.zeros(1, 2, 2), None, [0])
    assert _layers_on_disk(ctx) == [4, 5]


def test_resume_prunes_around_the_agreed_boundary(source, tmp_path):
    reference, src = source
    out = tmp_path / "out"
    ctx = _context(src, _streamed(reference), out, resume=True, act_keep=2)
    (out / "layers").mkdir(parents=True)
    for i in range(3):
        torch.save({}, out / "layers" / f"layer_{i:04d}.pt")
    _touch_activations(ctx, [0, 1, 2, 5])
    assert ctx.plan_resume(N_LAYERS, needs_activations=True) == 3
    assert _layers_on_disk(ctx) == [1, 2]


def test_checkpoint_cadence_skips_off_cadence_boundaries(source, tmp_path):
    reference, src = source
    ctx = _context(src, _streamed(reference), tmp_path / "out", act_keep=4, act_every=2)
    for i in range(6):
        ctx.save_activations(i, torch.zeros(1, 2, 2), None, [0])
    assert _layers_on_disk(ctx) == [1, 3, 5]
    assert [g.boundary for g in ctx.manifest.generations] == [1, 3, 5]


@pytest.mark.parametrize("keep", [0, -1, "x"])
def test_invalid_retention_is_rejected(source, tmp_path, keep):
    reference, src = source
    with pytest.raises(ValueError, match="act_keep"):
        _context(src, _streamed(reference), tmp_path / "out", act_keep=keep)


def test_data_parallel_keeps_a_common_resume_boundary(source, tmp_path, monkeypatch):
    reference, src = source
    monkeypatch.setattr("auto_quant.utils.distributed.get_world_size", lambda *a, **k: 2)
    ctx = _context(src, _streamed(reference), tmp_path / "out", act_keep=1)
    assert ctx.act_keep == 2
