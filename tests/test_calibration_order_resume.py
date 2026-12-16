"""Run identity and resume across the calibration-order change.

* A GPTQ-family run on a model whose dependency order differs from its module
  registration order records ``calibration_order = "dependency"``; a checkpoint
  written before the order was recorded is refused with a migration message.
* Runs the change does not affect (models registered in forward order, RTN
  with the default ``single_pass`` schedule) keep ``calibration_order = None``,
  keep their configuration fingerprint, and resume older checkpoints.
* RTN ``dependency_aware`` has its own identity and does not continue a
  ``single_pass`` checkpoint (nor the reverse).
"""
from __future__ import annotations

import copy
import json
import logging

import pytest
import torch
from safetensors.torch import save_file

from auto_quant.calibration import driver
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext
from auto_quant.modeling.resume_checkpoints import MANIFEST_NAME, identity_changes

import test_gptq_dependency_order as gptq_tests
import test_requant_mismatch_policy as policy_tests
import test_rtn_calibration_schedule as rtn_tests
from _dependency_models import build_model, calibration_batches

STEPS = 6
LAYERS = ("linear_attention", "full_attention", "linear_attention")


def _source(root, **model_kwargs):
    reference = build_model(LAYERS, **model_kwargs)
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in reference.state_dict().items()}, str(src / "model.safetensors"))
    return reference, src


def _run(reference, src, out, config, *, resume=False, crash_at=None):
    """One disk-layerwise run; ``crash_at`` raises before hydrating that block."""
    model = copy.deepcopy(reference)
    for block in model.model.layers:
        block.to_empty(device="meta")
    ctx = DiskLayerwiseContext(src, model, save_dir=out / "layers", dtype=torch.float32, resume=resume)
    if crash_at is not None:
        real_load = ctx.load_block

        def load(layers, index, dev):
            if index == crash_at:
                raise RuntimeError("simulated crash")
            return real_load(layers, index, dev)

        ctx.load_block = load
    runner = driver.run_rtn if str(config.algorithm) == "rtn" else driver.run_gptq_family
    runner(model, config, calibration_batches(steps=STEPS), device="cpu", seqlen=STEPS, disk_ctx=ctx)
    return ctx


def _crash(reference, src, out, config, crash_at=2):
    with pytest.raises(RuntimeError, match="simulated crash"):
        _run(reference, src, out, config, crash_at=crash_at)


def _manifest(out):
    return json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))


def _rewrite_identity(out, change):
    manifest = _manifest(out)
    manifest["run_identity"] = change(manifest["run_identity"])
    (out / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")


def _before_the_order_was_recorded(identity):
    return dict({k: v for k, v in identity.items() if k != "calibration_order"}, version=5)


def _layers(out):
    return [
        torch.load(out / "layers" / f"layer_{index:04d}.pt", weights_only=False)["state_dict"]
        for index in range(len(LAYERS))
    ]


def _assert_same_layers(out, expected):
    for index, (got, want) in enumerate(zip(_layers(out), _layers(expected))):
        assert got.keys() == want.keys()
        for key, tensor in got.items():
            assert torch.equal(tensor, want[key]), (index, key)


def test_calibration_order_of_a_run():
    reversed_model, forward_model = build_model(), build_model(reverse=False)
    order = driver._calibration_order_identity
    for algorithm in ("gptq", "gptaq"):
        for beta in (None, 0.25):
            config = gptq_tests._config(algorithm, beta)
            assert order(ModelAnalyzer(reversed_model), config) == "dependency"
            assert order(ModelAnalyzer(forward_model), config) is None
    assert order(ModelAnalyzer(reversed_model), rtn_tests._config("single_pass")) is None
    assert order(ModelAnalyzer(reversed_model), rtn_tests._config(use_requant=False)) is None
    assert order(ModelAnalyzer(reversed_model), rtn_tests._config("dependency_aware")) == "rtn_dependency_aware"
    assert order(ModelAnalyzer(forward_model), rtn_tests._config("dependency_aware")) == "rtn_dependency_aware"
    # Requested but without effect (no refinement): the run is the plain RTN it always was.
    idle = rtn_tests._config("dependency_aware", use_requant=False)
    assert order(ModelAnalyzer(reversed_model), idle) is None
    # Only skipped projections out of order: nothing the run solves moves.
    dense = build_model(("full_attention",), mlp="dense")
    skipping = gptq_tests._config("gptq", ignore_layers=("o_proj", "down_proj"))
    assert order(ModelAnalyzer(dense), skipping) is None
    assert order(ModelAnalyzer(dense), gptq_tests._config("gptq")) == "dependency"


def test_stale_order_problem_names_the_migration():
    current = {"version": 6, "config": "c", "calibration_order": "dependency"}
    before = {"version": 5, "config": "c"}
    assert identity_changes(before, current) == []  # the generic comparison does not see it
    problem = driver._stale_order_resume_problem(before, current)
    assert "module registration order" in problem and "empty checkpoint directory" in problem
    assert driver._stale_order_resume_problem(current, current) is None
    assert driver._stale_order_resume_problem(before, dict(current, calibration_order=None)) is None
    assert driver._stale_order_resume_problem(None, current) is None
    staged = dict(current, calibration_order="rtn_dependency_aware")
    problem = driver._stale_order_resume_problem(before, staged)
    assert "single-pass" in problem and "rtn_calibration_schedule" in problem
    # Two recorded orders that differ are an ordinary identity change, with a hint.
    assert identity_changes(dict(current, calibration_order=None), current) == ["calibration_order"]
    hint = driver._identity_hint(dict(current, calibration_order=None), current, ["calibration_order"])
    assert "calibration order differs" in hint and "[dependency]" in hint


@pytest.mark.parametrize("algorithm", ("rtn", "gptq", "gptaq"))
def test_default_schedule_leaves_fingerprints_and_identities_as_they_were(algorithm):
    """Runs that do not use the new schedule resume checkpoints written before the field existed."""
    default = policy_tests._toy_config(algorithm)
    payload = driver._fingerprint_payload(default)
    assert "rtn_calibration_schedule" not in payload["requant"]
    assert "rtn_calibration_schedule" not in driver._requant_objective_identity(default)
    explicit = policy_tests._toy_config(algorithm, rtn_calibration_schedule="single_pass")
    assert driver._config_fingerprint(explicit) == driver._config_fingerprint(default)
    if algorithm != "rtn":
        return
    staged = policy_tests._toy_config("rtn", rtn_calibration_schedule="dependency_aware")
    assert driver._fingerprint_payload(staged)["requant"]["rtn_calibration_schedule"] == "dependency_aware"
    assert driver._config_fingerprint(staged) != driver._config_fingerprint(default)
    assert driver._effective_config_fingerprint(staged) != driver._effective_config_fingerprint(default)
    objective = driver._requant_objective_identity(staged)
    assert objective["rtn_calibration_schedule"] == "dependency_aware"
    assert "rtn_calibration_schedule=dependency_aware" in driver._describe_objective(objective)
    # Without refinement the request changes nothing, and neither does the identity.
    idle = policy_tests._toy_config("rtn", use_requant=False, rtn_calibration_schedule="dependency_aware")
    plain = policy_tests._toy_config("rtn", use_requant=False)
    assert driver._config_fingerprint(idle) == driver._config_fingerprint(plain)


@pytest.mark.parametrize("algorithm,beta", [("gptq", None), ("gptq", 0.25), ("gptaq", 0.25)])
def test_dependency_ordered_run_resumes_bit_for_bit(tmp_path, algorithm, beta):
    reference, src = _source(tmp_path)
    config = gptq_tests._config(algorithm, beta)
    _run(reference, src, tmp_path / "expected", config)
    out = tmp_path / "out"
    _crash(reference, src, out, config)
    identity = _manifest(out)["run_identity"]
    assert identity["version"] == driver._RUN_IDENTITY_VERSION == 6
    assert identity["calibration_order"] == "dependency"
    resumed = _run(reference, src, out, config, resume=True)
    assert resumed.start_layer == 2
    _assert_same_layers(out, tmp_path / "expected")


@pytest.mark.parametrize("algorithm,beta", [("gptq", None), ("gptq", 0.25), ("gptaq", None)])
def test_checkpoint_from_before_the_order_fix_is_refused(tmp_path, algorithm, beta):
    """Plain GPTQ included: its committed layers were calibrated in registration order."""
    reference, src = _source(tmp_path)
    config = gptq_tests._config(algorithm, beta)
    out = tmp_path / "out"
    _crash(reference, src, out, config)
    _rewrite_identity(out, _before_the_order_was_recorded)
    files = sorted(p.name for p in (out / "layers").iterdir())
    with pytest.raises(RuntimeError, match=r"cannot be resumed: .*module registration order.*empty checkpoint directory"):
        _run(reference, src, out, config, resume=True)
    assert sorted(p.name for p in (out / "layers").iterdir()) == files  # nothing was pruned or rewritten


def test_checkpoint_without_any_identity_is_refused_for_a_reordered_model(tmp_path):
    reference, src = _source(tmp_path)
    config = gptq_tests._config("gptq")
    out = tmp_path / "out"
    _crash(reference, src, out, config)
    _rewrite_identity(out, lambda _identity: None)
    with pytest.raises(RuntimeError, match="record no run identity: .*forward dependency order"):
        _run(reference, src, out, config, resume=True)


@pytest.mark.parametrize("algorithm,beta", [("gptq", None), ("gptq", 0.25)])
def test_forward_registered_model_resumes_older_checkpoints(tmp_path, caplog, algorithm, beta):
    """Llama-like registration: the order did not change, so earlier checkpoints stay valid."""
    reference, src = _source(tmp_path, reverse=False)
    config = gptq_tests._config(algorithm, beta)
    _run(reference, src, tmp_path / "expected", config)
    out = tmp_path / "out"
    _crash(reference, src, out, config)
    assert _manifest(out)["run_identity"]["calibration_order"] is None
    _rewrite_identity(out, _before_the_order_was_recorded)
    with caplog.at_level(logging.WARNING, logger="auto_quant"):
        resumed = _run(reference, src, out, config, resume=True)
    assert resumed.start_layer == 2 and "written by an older release" in caplog.text
    _assert_same_layers(out, tmp_path / "expected")


def test_single_pass_rtn_resumes_older_checkpoints(tmp_path):
    reference, src = _source(tmp_path)
    config = rtn_tests._config("single_pass", 1.0)
    _run(reference, src, tmp_path / "expected", config)
    out = tmp_path / "out"
    _crash(reference, src, out, config)
    assert _manifest(out)["run_identity"]["calibration_order"] is None
    _rewrite_identity(out, _before_the_order_was_recorded)
    assert _run(reference, src, out, config, resume=True).start_layer == 2
    _assert_same_layers(out, tmp_path / "expected")


def test_dependency_aware_rtn_resumes_only_its_own_checkpoints(tmp_path):
    reference, src = _source(tmp_path)
    staged, single = rtn_tests._config("dependency_aware", 1.0), rtn_tests._config("single_pass", 1.0)
    _run(reference, src, tmp_path / "expected", staged)
    out = tmp_path / "out"
    _crash(reference, src, out, staged)
    identity = _manifest(out)["run_identity"]
    assert identity["calibration_order"] == "rtn_dependency_aware"
    assert identity["requant_objective"]["rtn_calibration_schedule"] == "dependency_aware"
    # The other schedule does not continue it ...
    with pytest.raises(RuntimeError, match=r"changed: \[.*'calibration_order'.*\].*calibration order differs"):
        _run(reference, src, out, single, resume=True)
    # ... the same one does, bit for bit.
    assert _run(reference, src, out, staged, resume=True).start_layer == 2
    _assert_same_layers(out, tmp_path / "expected")

    # A single-pass checkpoint, current or from before the field existed, is not continued staged.
    for label, change in (("current", lambda identity: identity), ("older", _before_the_order_was_recorded)):
        other = tmp_path / label
        _crash(reference, src, other, single)
        _rewrite_identity(other, change)
        with pytest.raises(RuntimeError, match=r"changed: \[.*'config'.*\]"):
            _run(reference, src, other, staged, resume=True)
