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
import dataclasses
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


def _plain():
    """The same run without ReQuant: the kind that still resumes directories without a run identity."""
    return dataclasses.replace(_config(), use_requant=False)


def _run(reference, src, out, *, resume=False, crash_at=None, batches=None, config=None, **kwargs):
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
        model, config or _config(), batches or _batches(), device="cpu", seqlen=4, disk_ctx=ctx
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


@pytest.mark.parametrize("bits", [None, 2], ids=["same-run", "other-bits"])
def test_a_plain_run_that_recorded_an_empty_strategy_is_continued(source, tmp_path, expected_plain, bits):
    """Releases before 27 December 2026 kept ``requant.strategy: null``, which a run without refinement never reads."""
    reference, src = source
    out = tmp_path / "out"
    fingerprints, changed = driver._fingerprints, []

    def former(config, **rotation):
        old = copy.copy(config)
        old.requant = copy.copy(config.requant)
        old.requant.strategy = None  # behind the constructor, which fills it in now
        changed.append(fingerprints(old, **rotation) != fingerprints(config, **rotation))
        return fingerprints(old, **rotation)

    with patch.object(driver, "_fingerprints", former):
        _crash(reference, src, out, crash_at=2, config=_plain())
    assert any(changed)

    if bits is not None:
        with pytest.raises(RuntimeError, match="different run"):
            _run(reference, src, out, resume=True, config=dataclasses.replace(_plain(), bits=bits))
        return
    resumed, _ = _run(reference, src, out, resume=True, config=_plain())
    assert resumed.start_layer == 2
    _assert_same_layers(out, expected_plain)


def _replace_source(reference, src, *, keep_mtime=False):
    """Overwrite the source checkpoint in place with blocks 0 and 2 changed."""
    path = src / "model.safetensors"
    old = path.stat()
    updated = copy.deepcopy(reference)
    with torch.no_grad():
        for i in (0, 2):
            for param in updated.model.language_model.layers[i].parameters():
                param.add_(0.25)
    save_file({k: v.contiguous() for k, v in updated.state_dict().items()}, str(path))
    assert path.stat().st_size == old.st_size
    if keep_mtime:
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    return updated


def _files(out):
    return {p.relative_to(out): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("keep_mtime", [False, True], ids=["rewritten", "mtime-preserved"])
def test_replaced_source_weights_are_refused_before_anything_changes(source, tmp_path, keep_mtime):
    """New weights at the same path used to keep the run identity, so resume
    combined old solved blocks with the new source (N1)."""
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2)
    before = _files(out)
    updated = _replace_source(reference, src, keep_mtime=keep_mtime)

    with pytest.raises(RuntimeError, match=r"different run \(changed: \['source'\]\)"):
        _run(updated, src, out, resume=True)
    assert _files(out) == before  # nothing adopted or pruned


def test_identical_source_bytes_resume_from_another_path(source, tmp_path, expected):
    """Copies (node-local disks) and rewrites with the same bytes keep the identity;
    the source is fingerprinted once per run, not per block."""
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2)
    copied = tmp_path / "copy"
    copied.mkdir()
    (copied / "model.safetensors").write_bytes((src / "model.safetensors").read_bytes())

    digests = []
    real_digest = disk_layerwise._sampled_file_digest

    def _count(path):
        digests.append(path)
        return real_digest(path)

    with patch.object(disk_layerwise, "_sampled_file_digest", _count):
        resumed, _ = _run(reference, copied, out, resume=True)
    assert resumed.start_layer == 2
    assert len(digests) == 1  # one shard, read once
    _assert_same_layers(out, expected)


_V2_IDENTITY_FIELDS = ("source", "model_semantics", "dtype")


def _as_v1(identity):
    return {**{k: v for k, v in identity.items() if k not in _V2_IDENTITY_FIELDS}, "version": 1}


@pytest.mark.parametrize("version", [1, 6], ids=["v1", "v6"])
def test_previous_release_identities_are_refused_before_anything_changes(source, tmp_path, version):
    """Identities written while ``requant.beta`` existed (version < 7) are not resumed.

    Their configuration fingerprint covers the removed option, so nothing of
    them can be matched to this release: the resume is refused with what
    happened and what to do, and the directory is left as it was.
    """
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2)
    manifest = _manifest(out)
    identity = manifest["run_identity"]
    manifest["run_identity"] = _as_v1(identity) if version == 1 else {**identity, "version": version}
    (out / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    before = _files(out)

    with pytest.raises(RuntimeError, match="cannot be resumed") as error:
        _run(reference, src, out, resume=True)
    message = str(error.value)
    assert f"run identity v{version}" in message and "requant.beta" in message
    assert "Start from an empty checkpoint directory" in message
    assert _files(out) == before  # nothing adopted or pruned


def test_identity_comparison_across_versions():
    from auto_quant.modeling.resume_checkpoints import identity_changes, unverified_identity_fields

    v2 = {"version": 2, "config": "c", "source": {"shards": [["a", 1, "d"]]}, "dtype": "torch.float32"}
    v1 = {"version": 1, "config": "c"}
    assert identity_changes(v1, v2) == []
    assert unverified_identity_fields(v1, v2) == ["dtype", "source"]
    assert identity_changes({**v1, "config": "x"}, v2) == ["config"]
    assert identity_changes(v2, {**v2, "source": {"shards": [["a", 1, "e"]]}}) == ["source"]
    assert unverified_identity_fields(v2, v2) == [] and identity_changes(v2, v2) == []
    # A newer saved identity than this release understands is compared in full.
    assert identity_changes({**v2, "version": 3, "extra": 1}, v2) == ["extra", "version"]


def test_run_identity_records_source_semantics_and_dtype(source, tmp_path):
    reference, src = source
    ctx, _ = _run(reference, src, tmp_path / "out")
    identity = _manifest(tmp_path / "out")["run_identity"]
    assert identity["version"] == driver._RUN_IDENTITY_VERSION == 8
    # v6: this model registers its projections in forward order, so the
    # dependency order changes nothing and the run stays what it was.
    assert identity["calibration_order"] is None
    assert identity["phase2_stored_weights"] is None  # v5: float32 weights are stored exactly
    assert identity["requant_objective"]["mismatch"] == "paired"  # v3: the effective Phase-2 objective
    # v7: no compensation coefficient option; a paired run names what it scores against instead.
    assert not {"beta", "beta_eff"} & set(identity["requant_objective"])
    assert identity["requant_objective"]["targets"]
    # v8: the fixed compensation of the paired objective is recorded with it.
    assert identity["requant_objective"]["compensation"] == 0.5
    assert identity["source"] == ctx.source_identity()
    assert identity["source"]["shards"][0][:2] == ["model.safetensors", (src / "model.safetensors").stat().st_size]
    assert identity["dtype"] == "torch.float32"
    assert set(identity["model_semantics"]) == {"class", "config"}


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

    def _open(session, i, **kwargs):
        live_at_block_start.append(session.quantizers.live_count())
        return real_open(session, i, **kwargs)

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


def _to_legacy(out, rank=0, drop_manifest=True):
    """Rewrite a run's checkpoints (this rank's activations) in the pre-manifest layout."""
    act_dir = out / "activations"
    for path in sorted(act_dir.glob(f"*_acts_rank{rank}.bin")):
        ckpt = ActivationCheckpoint.open(path)
        payload = {k: v for k, v in ckpt.header.items() if k not in ("kind", "attempt")}
        payload["inps"], payload["fp_inps"] = ckpt.read("inps"), ckpt.read("fp_inps")
        torch.save(payload, act_dir / path.name.replace(f"_acts_rank{rank}.bin", f"_inps_rank{rank}.pt"))
        path.unlink()
    if drop_manifest:
        (out / MANIFEST_NAME).unlink()


def _recording_resume_starts():
    """Patch ``plan_resume`` to record the start block of every resume."""
    starts = []
    real_plan = DiskLayerwiseContext.plan_resume

    def _plan(self, *args, **kwargs):
        starts.append(real_plan(self, *args, **kwargs))
        return starts[-1]

    return starts, patch.object(DiskLayerwiseContext, "plan_resume", _plan)


@pytest.fixture
def expected_plain(source, tmp_path):
    reference, src = source
    out = tmp_path / "expected_plain"
    _run(reference, src, out, config=_plain())
    return out


def test_legacy_directory_of_a_requant_run_is_refused(source, tmp_path):
    """Nothing in a directory without a run identity tells which Phase-2 objective wrote it."""
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2)
    _to_legacy(out)
    before = sorted((p.relative_to(out), p.stat().st_size) for p in out.rglob("*") if p.is_file())
    with pytest.raises(RuntimeError, match="record no run identity") as error:
        _run(reference, src, out, resume=True)
    assert "requant.beta was removed" in str(error.value)
    assert "Start from an empty checkpoint directory" in str(error.value)
    assert sorted((p.relative_to(out), p.stat().st_size) for p in out.rglob("*") if p.is_file()) == before


def test_legacy_directory_resumes_by_filename(source, tmp_path, expected_plain, caplog):
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2, config=_plain())
    _to_legacy(out)

    with caplog.at_level(logging.WARNING, logger="auto_quant"):
        resumed, _ = _run(reference, src, out, resume=True, config=_plain())
    assert resumed.start_layer == 2
    assert "no checkpoint manifest" in caplog.text
    _assert_same_layers(out, expected_plain)
    assert _manifest(out)["generations"][-1]["final"] is True


def test_repeated_interruptions_after_legacy_adoption_keep_the_boundary(source, tmp_path, expected_plain):
    """Adopted legacy generations used to expect an attempt token their files lack:
    a second resume before the next commit fell back to block 0 (N4)."""
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2, config=_plain())
    _to_legacy(out)

    starts, recording = _recording_resume_starts()
    with recording:
        _crash(reference, src, out, crash_at=2, resume=True, config=_plain())  # adopts, then stops before a commit
        adopted = _manifest(out)["generations"]
        assert [(g["boundary"], g["attempt"]) for g in adopted] == [(0, "legacy"), (1, "legacy")]
        _crash(reference, src, out, crash_at=2, resume=True, config=_plain())
        assert _manifest(out)["generations"] == adopted  # idempotent
        _run(reference, src, out, resume=True, config=_plain())
    assert starts == [2, 2, 2]
    _assert_same_layers(out, expected_plain)


def test_legacy_generation_rejects_files_with_an_attempt_token(source, tmp_path, caplog):
    """The legacy marker accepts token-less files only; new files keep the attempt check."""
    reference, src = source
    out = tmp_path / "out"
    _crash(reference, src, out, crash_at=2, config=_plain())
    _to_legacy(out)
    _crash(reference, src, out, crash_at=2, resume=True, config=_plain())
    path = out / "activations" / "layer_0001_inps_rank0.pt"
    payload = torch.load(path, weights_only=False)
    payload["attempt"] = "f" * 32
    torch.save(payload, path)
    manifest = _manifest(out)
    manifest["generations"][-1]["activations"][0]["bytes"] = path.stat().st_size
    (out / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="auto_quant"):
        resumed, _ = _run(reference, src, out, resume=True, config=_plain())
    assert resumed.start_layer == 1  # falls back to the legacy boundary 0
    assert "layer_0001_inps_rank0.pt was written by another attempt" in caplog.text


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


def _scenario_repeated_legacy_resume(rank, root, reference, src):
    import torch.distributed as dist

    _run(reference, src, root / "ref", config=_plain())
    out = root / "out"
    _crash(reference, src, out, crash_at=2, config=_plain())
    dist.barrier()
    _to_legacy(out, rank=rank, drop_manifest=rank == 0)
    dist.barrier()

    starts, recording = _recording_resume_starts()
    with recording:
        for _ in range(2):  # adopt, interrupt before a commit, twice
            _crash(reference, src, out, crash_at=2, resume=True, config=_plain())
            dist.barrier()
        _run(reference, src, out, resume=True, config=_plain())
    assert starts == [2, 2, 2]
    dist.barrier()
    if rank == 0:
        _assert_same_layers(out, root / "ref")


_SCENARIOS = {
    "interrupted_save": _scenario_interrupted_save,
    "repeated_legacy_resume": _scenario_repeated_legacy_resume,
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


# -- HF export from committed generations (N3) --------------------------------


def _export(src, run, tmp_path):
    out = tmp_path / "export"
    disk_layerwise.assemble_hf_checkpoint(src, run / "layers", out)
    return out


def test_completed_run_exports_and_reloads_unchanged(source, expected, tmp_path):
    from safetensors.torch import load_file

    reference, src = source
    exported = load_file(str(_export(src, expected, tmp_path) / "model.safetensors"))
    original = load_file(str(src / "model.safetensors"))
    assert set(exported) == set(original)
    quantized = {}
    for i, state in _layer_states(expected).items():
        quantized.update({f"model.language_model.layers.{i}.{k}": v for k, v in state.items()})
    for key, tensor in exported.items():
        assert torch.equal(tensor, quantized.get(key, original[key])), key
    assert any(not torch.equal(exported[k], original[k]) for k in quantized)  # blocks are quantized
    reloaded = copy.deepcopy(reference)
    reloaded.load_state_dict(exported)  # loads into the source architecture as-is


def _copy_run(expected, tmp_path):
    import shutil

    run = tmp_path / "run"
    shutil.copytree(expected, run)
    return run


def _corrupt(case, reference, src, expected, tmp_path):
    """A run directory in one of the states a normal export must refuse."""
    if case in ("incomplete", "uncommitted-files"):
        run = tmp_path / "run"
        _crash(reference, src, run, crash_at=2)
        if case == "uncommitted-files":  # complete-looking layer set, never committed
            for i in (2, 3):
                name = f"layer_{i:04d}.pt"
                (run / "layers" / name).write_bytes((expected / "layers" / name).read_bytes())
        return run, "records no completed run"
    run = _copy_run(expected, tmp_path)
    if case == "missing":
        (run / "layers" / "layer_0001.pt").unlink()
        return run, "layer_0001.pt is missing"
    if case == "stale":
        path = run / "layers" / "layer_0002.pt"
        blob = torch.load(path, weights_only=False)
        blob["attempt"] = "f" * len(blob["attempt"])  # written by another attempt
        torch.save(blob, path)
        manifest = _manifest(run)  # only the attempt token tells it apart
        manifest["layers"]["2"]["bytes"] = path.stat().st_size
        (run / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        return run, "layer_0002.pt was rewritten after its commit"
    if case == "short":
        (src / "config.json").write_text(json.dumps({"num_hidden_layers": N_LAYERS + 1}), encoding="utf-8")
        return run, f"covers {N_LAYERS} layer\\(s\\), the source has {N_LAYERS + 1}"
    raise AssertionError(case)


@pytest.mark.parametrize("case", ["incomplete", "uncommitted-files", "missing", "stale", "short"])
def test_export_refuses_runs_without_a_complete_committed_generation(source, expected, tmp_path, case):
    """Assembly used to export uncommitted layer files and fill missing blocks
    with FP source weights (N3)."""
    reference, src = source
    run, message = _corrupt(case, reference, src, expected, tmp_path)
    with pytest.raises(RuntimeError, match=message):
        _export(src, run, tmp_path)
    assert not (tmp_path / "export").exists()  # nothing published


def test_pre_manifest_directories_export_only_complete_layer_sets(source, expected, tmp_path, caplog):
    from safetensors.torch import load_file

    _, src = source
    run = _copy_run(expected, tmp_path)
    (run / MANIFEST_NAME).unlink()
    with caplog.at_level(logging.WARNING, logger="auto_quant"):
        out = _export(src, run, tmp_path)
    assert "without commit verification" in caplog.text
    reference_export = load_file(str(_export(src, expected, tmp_path / "ref") / "model.safetensors"))
    assert load_file(str(out / "model.safetensors")).keys() == reference_export.keys()

    (run / "layers" / "layer_0002.pt").unlink()
    with pytest.raises(RuntimeError, match=r"layer checkpoint\(s\) \[2\] are missing"):
        _export(src, run, tmp_path / "again")
    assert not (tmp_path / "again" / "export").exists()
