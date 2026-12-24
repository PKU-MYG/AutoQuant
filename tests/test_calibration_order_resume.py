"""Run identity and resume of dependency-ordered runs (run identity v8).

* What a run records: ``calibration_order`` in the policy summary and in the
  run identity, and the Phase-2 targets of its objective.
* A checkpoint of an earlier release (run identity below v7, or none at all)
  is refused with an explanation, for RTN, GPTQ and GPTAQ, with or without
  ReQuant, whatever the registration order of the model: its configuration
  still had the compensation coefficient, and where it refined it did so under
  an objective and a collection order that no longer exist. (A coefficient-free
  v7 checkpoint that refined paired linears is refused too, see
  ``test_requant_fixed_compensation.py``.)
* A run interrupted and resumed with the same configuration finishes bit for
  bit like an uninterrupted one, including RTN + ReQuant on blocks whose
  residual writers are refined against residual-sum targets.
* A checkpoint is not continued by a configuration that computes something
  else: another ``mismatch``, margin (``min_gain_eps``), ``threshold`` or
  algorithm.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import re
import shutil
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from auto_quant.calibration import driver
from auto_quant.config import resolve_requant_policy
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.disk_layerwise import DiskLayerwiseContext
from auto_quant.modeling.resume_checkpoints import MANIFEST_NAME, identity_changes

import test_gptq_dependency_order as gptq_tests
import test_rtn_calibration_schedule as rtn_tests
from _dependency_models import build_model, calibration_batches
from _residual_models import build_native_model, expected_sites

STEPS = 6
LAYERS = ("linear_attention", "full_attention", "linear_attention")
ALGORITHMS = ("rtn", "gptq", "gptaq")

#: ``requant_objective["targets"]`` of a paired run: residual-stream writers are refined
#: against the residual sum, unless GPTQ / GPTAQ + ReQuant is asked for its former
#: objective (``requant.reference_scope=paired``).
TARGETS = dict.fromkeys(ALGORITHMS, "branch:paired_output,residual_writer:residual_sum,routed_expert:shared_input")

MODELS = {
    # Output projections registered before the projections they read (Qwen3.5 linear attention).
    "reversed": lambda: build_model(LAYERS),
    # Registered in forward order (Llama, dense Qwen3).
    "forward": lambda: build_model(LAYERS, reverse=False),
    # Blocks that add their branches directly: RTN + ReQuant uses residual-sum targets.
    "native-dense": lambda: build_native_model(LAYERS, mlp="dense"),
    "native-moe": lambda: build_native_model(LAYERS, mlp="moe"),
}


def _config(algorithm, **requant):
    """``algorithm`` + ReQuant with the helpers' defaults (paired, exact margin 0.2) and ``requant`` overrides."""
    if algorithm == "rtn":
        return rtn_tests._config(**requant)
    hparams = dataclasses.replace(gptq_tests._requant("paired"), **requant)
    return gptq_tests._config(algorithm, "paired", requant=hparams)


#: name: (model, configuration, ``calibration_order`` of the run identity)
RUNS = {
    "rtn-plain": ("reversed", lambda: rtn_tests._config(use_requant=False), None),
    "rtn": ("reversed", lambda: _config("rtn"), "rtn_dependency_stages"),
    "rtn-h-only": ("reversed", lambda: _config("rtn", mismatch="none"), "rtn_dependency_stages"),
    "rtn-forward": ("forward", lambda: _config("rtn"), "rtn_dependency_stages"),
    "rtn-native-dense": ("native-dense", lambda: _config("rtn"), "rtn_dependency_stages"),
    "rtn-native-moe": ("native-moe", lambda: _config("rtn"), "rtn_dependency_stages"),
    "gptq-plain": ("reversed", lambda: gptq_tests._config("gptq"), "dependency"),
    "gptq": ("reversed", lambda: _config("gptq"), "dependency"),
    "gptq-h-only": ("reversed", lambda: _config("gptq", mismatch="none"), "dependency"),
    "gptq-forward": ("forward", lambda: _config("gptq"), None),
    "gptq-plain-forward": ("forward", lambda: gptq_tests._config("gptq"), None),
    "gptaq-plain": ("reversed", lambda: gptq_tests._config("gptaq"), "dependency"),
    "gptaq": ("reversed", lambda: _config("gptaq"), "dependency"),
    "gptaq-forward": ("forward", lambda: _config("gptaq"), None),
}


def _source(root, kind="reversed"):
    reference = MODELS[kind]()
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in reference.state_dict().items()}, str(src / "model.safetensors"))
    return reference, src


def _case(root, run):
    kind, make_config, order = RUNS[run]
    reference, src = _source(root, kind)
    return reference, src, make_config(), order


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


def _files(out):
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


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


@contextlib.contextmanager
def _rtn_objectives():
    """``{layer: jobs per objective}`` of the RTN blocks a run refines (empty for the GPTQ family)."""
    seen: dict = {}
    real = driver._quantize_rtn_block

    def block_call(session, policy, block):
        times = real(session, policy, block)
        seen[block.index] = dict(block.objectives)
        return times

    with patch.object(driver, "_quantize_rtn_block", block_call):
        yield seen


# -- what a run records ---------------------------------------------------------------------


def test_calibration_order_of_a_run():
    """The summary says when statistics are collected; the identity records it where results depend on it."""
    reversed_model, forward_model = build_model(), build_model(reverse=False)
    order = driver._calibration_order_identity

    def summary(config):
        return resolve_requant_policy(config).summary()["calibration_order"]

    # GPTQ / GPTAQ: always in dependency order; recorded when it differs from the registration order.
    for algorithm in ("gptq", "gptaq"):
        for mismatch in (None, "none", "paired"):
            config = gptq_tests._config(algorithm, mismatch)
            assert summary(config) == "dependency"
            assert order(ModelAnalyzer(reversed_model), config) == "dependency"
            assert order(ModelAnalyzer(forward_model), config) is None
    # RTN + ReQuant: always one dependency stage at a time, whatever the model and the objective.
    for requant in ({}, {"mismatch": "none"}, {"threshold": "surrogate"}, {"min_gain_eps": 0.0}):
        config = rtn_tests._config(**requant)
        assert summary(config) == "dependency"
        for model in (reversed_model, forward_model, build_native_model(mlp="moe")):
            assert order(ModelAnalyzer(model), config) == "rtn_dependency_stages"
    # Plain RTN collects no statistics, also when ReQuant is configured without a sweep.
    for idle in (rtn_tests._config(use_requant=False), rtn_tests._config(num_sweeps=0)):
        assert summary(idle) is None
        assert order(ModelAnalyzer(reversed_model), idle) is None
    # Only skipped projections out of order: nothing the run solves moves.
    dense = build_model(("full_attention",), mlp="dense")
    skipping = gptq_tests._config("gptq", ignore_layers=("o_proj", "down_proj"))
    assert order(ModelAnalyzer(dense), skipping) is None
    assert order(ModelAnalyzer(dense), gptq_tests._config("gptq")) == "dependency"


def _shared_expert_first():
    """MoE blocks as transformers registers them: the gated shared expert before the routed experts."""
    model = MODELS["native-moe"]()
    for block in model.model.layers:
        children = block.mlp._modules
        children["experts"] = children.pop("experts")
    return model


@pytest.mark.parametrize("algorithm", ("gptq", "gptaq"))
def test_a_gated_shared_writer_is_solved_behind_the_routed_experts(algorithm, tmp_path, monkeypatch):
    """Where its target is a residual sum: that contains what the refined routed experts add.

    Earlier releases had this target for the research scopes only and solved the writer first. The identity says so for
    these scopes; the complete objective is new to GPTQ / GPTAQ, and its ``targets`` tell it apart.
    """
    model = _shared_expert_first()
    analyzer, writer = ModelAnalyzer(model), "mlp.shared_expert.down_proj"
    before = driver._calibration_order_identity(analyzer, gptq_tests._config(algorithm))
    last = "dependency_shared_writer_last"
    for options, order in (
        ({}, before), (dict(mismatch="none"), before), (dict(reference_scope="paired"), before),
        (dict(reference_scope="paired", token_weight="mismatch"), last),
        (dict(reference_scope="writers"), last), (dict(reference_scope="writers_stream"), last),
        (dict(reference_scope="stream_and_readers"), last),
    ):
        config = _config(algorithm, **{"strategy": "parallel_greedy", **options})
        assert driver._calibration_order_identity(analyzer, config) == order, options
    # Without a gated shared expert nothing moves.
    dense = ModelAnalyzer(MODELS["native-dense"]())
    writers = _config(algorithm, strategy="parallel_greedy", reference_scope="writers")
    assert driver._calibration_order_identity(dense, writers) == driver._calibration_order_identity(
        dense, gptq_tests._config(algorithm)
    )

    solved, real = [], driver._solve_serial_group
    monkeypatch.setattr(driver, "_solve_serial_group", lambda s, p, block, names: solved.append(names) or real(s, p, block, names))
    stages = driver._solve_expert_stage
    monkeypatch.setattr(driver, "_solve_expert_stage", lambda s, p, block, groups: solved.extend(groups) or stages(s, p, block, groups))
    src = tmp_path / "src"
    src.mkdir()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(src / "model.safetensors"))
    paired = _config(algorithm, strategy="parallel_greedy", reference_scope="paired")
    for config, behind in ((writers, True), (paired, False)):
        solved.clear()
        _run(model, src, tmp_path / f"full-{behind}", config)
        first_block = solved[: len(solved) // len(LAYERS)]
        assert ([writer] == first_block[-1]) is behind and [writer] in first_block

    out = tmp_path / "out"
    _crash(model, src, out, writers)
    assert _manifest(out)["run_identity"]["calibration_order"] == last
    kept = _files(out)
    _run(model, src, out, writers, resume=True)
    _assert_same_layers(out, tmp_path / "full-True")
    shutil.rmtree(out)
    for name, data in kept.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
    _rewrite_identity(out, lambda identity: dict(identity, calibration_order=before))
    with pytest.raises(RuntimeError, match=f"calibration order differs.*{last}"):
        _run(model, src, out, writers, resume=True)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_identities_separate_what_changes_the_computation(algorithm):
    """``mismatch``, the margin, the margin rule and the algorithm each have their own identity."""
    base = _config(algorithm)
    objective = driver._requant_objective_identity(base)
    assert objective["algorithm"] == algorithm and objective["mismatch"] == "paired"
    assert objective["targets"] == TARGETS[algorithm]
    assert objective["min_gain_eps"] == 0.2 and objective["threshold"] == "exact"
    # No trace of the removed options, in the objective or in what the fingerprint hashes.
    removed = {"beta", "beta_eff", "rtn_calibration_schedule"}
    assert not removed & set(objective)
    assert not removed & set(driver._fingerprint_payload(base)["requant"])

    variants = {
        "base": base,
        "mismatch": _config(algorithm, mismatch="none"),
        "min_gain_eps": _config(algorithm, min_gain_eps=0.0),
        "threshold": _config(algorithm, threshold="surrogate"),
        # The margin is part of the identity under either rule and either objective.
        "surrogate, min_gain_eps": _config(algorithm, threshold="surrogate", min_gain_eps=0.0),
        "h-only, min_gain_eps": _config(algorithm, mismatch="none", min_gain_eps=0.0),
    }
    for other in ALGORITHMS:
        if other != algorithm:
            variants[other] = _config(other)
    for fingerprint in (
        driver._config_fingerprint,
        driver._effective_config_fingerprint,
        lambda config: json.dumps(driver._requant_objective_identity(config), sort_keys=True),
    ):
        seen = {name: fingerprint(config) for name, config in variants.items()}
        assert len(set(seen.values())) == len(seen), seen
        # Deterministic: the same configuration built again has the same identity.
        assert fingerprint(_config(algorithm)) == seen["base"]

    h_only = driver._requant_objective_identity(variants["mismatch"])
    assert h_only["mismatch"] == "none" and h_only["targets"] is None and h_only["min_gain_eps"] == 0.2
    assert driver._requant_objective_identity(variants["min_gain_eps"])["min_gain_eps"] == 0.0
    # Still the exact rule at a zero margin: the row constant is collected for the reported loss.
    assert driver._requant_objective_identity(variants["min_gain_eps"])["threshold"] == "exact"
    assert "threshold" not in driver._requant_objective_identity(variants["threshold"])


def test_older_identities_name_the_migration():
    current = {"version": driver._RUN_IDENTITY_VERSION, "config": "c", "calibration_order": "dependency"}
    problem_of = driver._pre_coefficient_free_resume_problem
    for version in range(1, 7):
        before = {"version": version, "config": "c"}
        assert identity_changes(before, current) == []  # the generic comparison does not see it
        # Whatever order the resumed run records, also none (plain RTN, forward-registered models).
        for order in ("dependency", "rtn_dependency_stages", None):
            problem = problem_of(before, dict(current, calibration_order=order))
            assert f"run identity v{version}" in problem and "requant.beta" in problem
            assert "empty checkpoint directory" in problem
        # A generic refusal of such a checkpoint says so as well.
        hint = driver._identity_hint(dict(before, config="other"), current, ["config"])
        assert f"run identity v{version}" in hint and "requant.beta" in hint
    assert "run identity v1" in problem_of({"config": "c"}, current)  # written before versions existed
    assert problem_of(current, current) is None and problem_of(None, current) is None
    assert problem_of(dict(current, version=7), current) is None  # v7 has a refusal of its own
    assert problem_of(dict(current, version=driver._RUN_IDENTITY_VERSION + 1), current) is None

    # Second line: an identity without a recorded order is not continued by a run that records one.
    unordered = {"version": 7, "config": "c"}
    problem = driver._stale_order_resume_problem(unordered, current)
    assert "module registration order" in problem and "empty checkpoint directory" in problem
    staged = dict(current, calibration_order="rtn_dependency_stages")
    problem = driver._stale_order_resume_problem(unordered, staged)
    assert "whole RTN block at once" in problem and "empty checkpoint directory" in problem
    assert driver._stale_order_resume_problem(current, current) is None
    assert driver._stale_order_resume_problem(unordered, dict(current, calibration_order=None)) is None
    assert driver._stale_order_resume_problem(None, current) is None
    # Two recorded orders that differ are an ordinary identity change, with a hint.
    assert identity_changes(dict(current, calibration_order=None), current) == ["calibration_order"]
    hint = driver._identity_hint(dict(current, calibration_order=None), current, ["calibration_order"])
    assert "calibration order differs" in hint and "[dependency]" in hint


# -- resume ---------------------------------------------------------------------------------


@pytest.mark.parametrize("run", sorted(RUNS))
def test_interrupted_run_resumes_bit_for_bit(tmp_path, run):
    """Same configuration: the resumed run ends where an uninterrupted one does."""
    reference, src, config, order = _case(tmp_path, run)
    with _rtn_objectives() as whole:
        _run(reference, src, tmp_path / "expected", config)
    out = tmp_path / "out"
    _crash(reference, src, out, config)
    identity = _manifest(out)["run_identity"]
    assert identity["version"] == driver._RUN_IDENTITY_VERSION == 8
    assert identity["calibration_order"] == order
    policy = resolve_requant_policy(config)
    if policy.use_requant:
        assert identity["requant_objective"]["targets"] == (TARGETS[policy.algorithm] if policy.paired else None)
    else:
        assert identity["requant_objective"] is None

    with _rtn_objectives() as rest:
        resumed = _run(reference, src, out, config, resume=True)
    assert resumed.start_layer == 2
    _assert_same_layers(out, tmp_path / "expected")
    assert _manifest(out)["run_identity"] == identity
    if policy.algorithm == "rtn":
        # The resumed part is the last block, solved under the objectives of the uninterrupted run:
        # residual-sum targets at the writers the block definitions state, across the resume too.
        assert rest == {2: whole[2]}
        sites = expected_sites(reference)[2] if policy.paired else {}
        assert whole[2]["residual"] == len(sites)
        assert len(sites) == {"rtn-native-dense": 2, "rtn-native-moe": 2}.get(run, 0)
        assert (sum(whole[2].values()) > 0) == policy.enabled


@pytest.mark.parametrize("run", ["gptaq", "rtn-native-dense", "rtn-native-moe"])
def test_run_interrupted_twice_resumes_bit_for_bit(tmp_path, run):
    """Resumed after the first block and again after the second: every boundary seeds the same run."""
    reference, src, config, _order = _case(tmp_path, run)
    with _rtn_objectives() as whole:
        _run(reference, src, tmp_path / "expected", config)
    out = tmp_path / "out"
    _crash(reference, src, out, config, crash_at=1)
    with _rtn_objectives() as second, pytest.raises(RuntimeError, match="simulated crash"):
        _run(reference, src, out, config, resume=True, crash_at=2)
    with _rtn_objectives() as third:
        resumed = _run(reference, src, out, config, resume=True)
    assert resumed.start_layer == 2
    _assert_same_layers(out, tmp_path / "expected")
    if run.startswith("rtn"):
        # Each resumed block refined its residual writers against residual-sum targets again.
        assert second == {1: whole[1]} and third == {2: whole[2]}
        assert whole[1]["residual"] == whole[2]["residual"] == 2


def _as_release(version):
    """The manifest identity as a release with run identity ``version`` (< 7) would have left it."""
    added = {
        2: ("source", "model_semantics", "dtype"),
        3: ("requant_objective",),
        4: ("config_effective", "phase2_statistics"),
        5: ("phase2_stored_weights",),
        6: ("calibration_order",),
    }

    def change(identity):
        dropped = {field for since, fields in added.items() if since > version for field in fields}
        return dict({k: v for k, v in identity.items() if k not in dropped}, version=version)

    return change


@pytest.mark.parametrize("run", sorted(RUNS))
def test_checkpoint_of_an_earlier_release_is_refused(tmp_path, monkeypatch, run):
    """Run identities below v7 are never continued: plain or refining, any model, any objective.

    The switches that used to continue a checkpoint across earlier fixes do
    not unlock them, and nothing in the directory is adopted, pruned or
    rewritten: the untouched checkpoint still resumes afterwards.
    """
    reference, src, config, _order = _case(tmp_path, run)
    out = tmp_path / "out"
    _crash(reference, src, out, config)
    written = (out / MANIFEST_NAME).read_bytes()
    kept = _files(out)
    for vouch in (False, True):
        if vouch:
            monkeypatch.setenv(driver._PRE_FIX_RESUME_ENV, "1")
            monkeypatch.setenv(driver._PRE_STORED_WEIGHT_RESUME_ENV, "1")
        for version in (6, 5, 3, 1):
            _rewrite_identity(out, _as_release(version))
            before = _files(out)
            with pytest.raises(RuntimeError, match="cannot be resumed") as error:
                _run(reference, src, out, config, resume=True)
            message = str(error.value)
            assert f"run identity v{version}" in message and "requant.beta" in message
            assert "Start from an empty checkpoint directory" in message
            assert _files(out) == before
            (out / MANIFEST_NAME).write_bytes(written)
    assert _files(out) == kept
    monkeypatch.delenv(driver._PRE_FIX_RESUME_ENV)
    monkeypatch.delenv(driver._PRE_STORED_WEIGHT_RESUME_ENV)
    assert _run(reference, src, out, config, resume=True).start_layer == 2


@pytest.mark.parametrize("run", sorted(RUNS))
def test_checkpoint_without_any_identity_is_refused_where_it_matters(tmp_path, run):
    """A manifest that records no run identity was written by an earlier release too.

    Every release with the current objective records one, so such a directory
    predates run identity v7. It must not be continued by a run that refines
    with ReQuant (the objective changed with ``requant.beta``) or that records
    a calibration order. A run that does neither (plain RTN, plain GPTQ on a
    model registered in forward order) computes what it always did and still
    resumes such a directory, with the usual warning.
    """
    from auto_quant.config import resolve_requant_policy

    reference, src, config, order = _case(tmp_path, run)
    out = tmp_path / "out"
    _crash(reference, src, out, config)
    _rewrite_identity(out, lambda _identity: None)
    before = _files(out)
    if order is None and not resolve_requant_policy(config).enabled:
        assert _run(reference, src, out, config, resume=True).start_layer == 2
        return
    reason = "forward dependency order" if order is not None else "requant.beta was removed"
    with pytest.raises(RuntimeError, match="record no run identity") as error:
        _run(reference, src, out, config, resume=True)
    assert reason in str(error.value)
    assert _files(out) == before


CHANGES = {
    "mismatch": {"mismatch": "none"},
    "min_gain_eps": {"min_gain_eps": 0.0},
    "threshold": {"threshold": "surrogate"},
}


def _refused_as_another_run(reference, src, out, written, resumed):
    """Resume ``out`` (written by ``written``) with ``resumed``: refused, nothing touched. Returns the message."""
    before = _files(out)
    with pytest.raises(RuntimeError, match=r"produced by a different run \(changed: \[.*'config'.*\]\)") as error:
        _run(reference, src, out, resumed, resume=True)
    assert _files(out) == before
    # ... so the configuration that wrote it still continues it.
    assert _run(reference, src, out, written, resume=True).start_layer == 2
    return str(error.value)


@pytest.mark.parametrize("change", sorted(CHANGES))
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_checkpoint_of_another_objective_is_refused(tmp_path, algorithm, change):
    """Either way round: 0.2 vs 0.0 margin, paired vs H-only, exact vs surrogate margin rule."""
    reference, src = _source(tmp_path)
    base, changed = _config(algorithm), _config(algorithm, **CHANGES[change])
    for label, written, resumed in (("there", base, changed), ("back", changed, base)):
        out = tmp_path / label
        _crash(reference, src, out, written)
        message = _refused_as_another_run(reference, src, out, written, resumed)
        assert "'requant_objective'" in message and "'config_effective'" in message
        described = re.search(
            r"The ReQuant objective differs: .* written with \[(.*?)\], this run uses \[(.*?)\]", message
        )
        assert described and described.group(1) != described.group(2), message
        assert described.group(1) == driver._describe_objective(driver._requant_objective_identity(written))
        assert described.group(2) == driver._describe_objective(driver._requant_objective_identity(resumed))


@pytest.mark.parametrize("written,resumed", [("rtn", "gptq"), ("gptq", "rtn"), ("gptq", "gptaq"), ("gptaq", "gptq")])
def test_checkpoint_of_another_algorithm_is_refused(tmp_path, written, resumed):
    reference, src = _source(tmp_path)
    out = tmp_path / "out"
    _crash(reference, src, out, _config(written))
    message = _refused_as_another_run(reference, src, out, _config(written), _config(resumed))
    assert "'requant_objective'" in message
