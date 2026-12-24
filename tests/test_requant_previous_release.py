"""Runs and checkpoints of the coefficient-free release (run identity v7) under this one.

That release fitted every paired linear to its full reference target and scaled the two streams before
subtracting them. ``requant.compensation=1`` with ``requant.arithmetic=historical`` computes the same, so
such a run continues its checkpoints under their own identity; every other paired run refuses them. Runs
that never read the reference stream need no option. Also here: what else decides whether two runs may
share a checkpoint directory (the research switches of the environment), and option values a YAML file can
hold that are not of the option's type.
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import yaml

import test_calibration_order_resume as r
import test_requant_mismatch_policy as t
from auto_quant.calibration import driver
from auto_quant.config import REQUANT_COMPENSATION, ExperimentConfig, resolve_requant_policy
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.modeling.resume_checkpoints import identity_changes

ALGORITHMS = ("rtn", "gptq", "gptaq")
#: The objective and the arithmetic of the coefficient-free release.
FULL_TARGET = dict(compensation=1.0, arithmetic="historical")

OPTIONS = {
    "plain": dict(use_requant=False),
    "h-only": dict(mismatch="none"),
    "paired": {},
    "greedy": dict(strategy="parallel_greedy", threshold="exact", min_gain_eps=0.2),
}

#: ``_config_fingerprint`` and ``_effective_config_fingerprint`` computed by the code of that release.
FINGERPRINTS = {
    ("rtn", "plain"): (
        "67dfa69079c66659b9a1eba71b9f4daf4d4656547918135e43a2a315b65b7ffe",
        "acf957b259eb53b57e7e119aa92520751a25b0df261651b9d39a8f8fced604d0",
    ),
    ("rtn", "h-only"): (
        "7019edf36e59fdad54c49e735142805498dd1f98e970bb81dd5f89166245c156",
        "9d90d5d680760d4b53e6f22409d34f8c8b17c5392f482edeb5f26bafef75badd",
    ),
    ("rtn", "paired"): (
        "83f8b8923ae11c536353c127d54a9ec6b5e6e3a7d1719a19072fb4aecaf55b77",
        "83f8b8923ae11c536353c127d54a9ec6b5e6e3a7d1719a19072fb4aecaf55b77",
    ),
    ("rtn", "greedy"): (
        "0eda5fec52696c8edb692e17c9c2a5609dca406df24830f1d0c78cb5658a17f5",
        "0eda5fec52696c8edb692e17c9c2a5609dca406df24830f1d0c78cb5658a17f5",
    ),
    ("gptq", "plain"): (
        "51543655069ca46c2aad832ede4c8e9df74397be7857520092c92a89e85874cd",
        "5f3b1cb06e1bc2ee01a6b9e31abd2b12924e5f5535520bdf293fa04355c177e9",
    ),
    ("gptq", "h-only"): (
        "1d0b925369a0ab0fdb111242c37ada721e2be7bfe1ad304b699662a1e112c325",
        "2e87ac4367657192c9336b22c18b44465b29a0f412402c4353a0b26513b6b90d",
    ),
    ("gptq", "paired"): (
        "314f3f1386e5a7a54a3bf0dfbd2eb955d10bc330d1ab7ea88def44d368c6bee9",
        "6aa388f4dee9e51cd272bdc212b56e25173ae7c2c8eaf2499bd4b2cfd94ca63b",
    ),
    ("gptq", "greedy"): (
        "c8011dc39a4f02d418fd86163e21d50404863090d52a42ff3ae6fbbdfb9dd8ff",
        "bb7f63eee69280b9ffb14fdffdd71d7ecd6eff780795c427f239d31ee21bcdd9",
    ),
    ("gptaq", "plain"): (
        "9d453c38d27174efd7b8dff8f4d21cd776720698a4cffbe373aa2a79afa21a36",
        "eb14beeea2adf98e23c3a7a87954cbc779703427da72e85744ec16f8c8c06823",
    ),
    ("gptaq", "h-only"): (
        "bbc94440a5fff75bbe75991878a803bad6c38f9d8048356b8f7da9f9d96e1ca7",
        "75494946d9395912b6813821193167472f6c2d845e7f07e99b73de31f81d9f7e",
    ),
    ("gptaq", "paired"): (
        "44d0b2b798ab5b52ef3bb5d01725b3bf53de230c66e2a984a5b31d5848bb783d",
        "44d0b2b798ab5b52ef3bb5d01725b3bf53de230c66e2a984a5b31d5848bb783d",
    ),
    ("gptaq", "greedy"): (
        "5054d26b33448adcba9523befc98d5fd8c0ddeb42a3e367f1c7ca34b78e704f7",
        "5054d26b33448adcba9523befc98d5fd8c0ddeb42a3e367f1c7ca34b78e704f7",
    ),
}


@pytest.mark.parametrize("algorithm, name", FINGERPRINTS)
def test_configurations_keep_the_fingerprints_of_the_previous_release(algorithm, name):
    config = t._toy_config(algorithm, a_bits=4, **OPTIONS[name])
    expected = FINGERPRINTS[algorithm, name]
    assert (driver._config_fingerprint(config), driver._effective_config_fingerprint(config)) == expected


#: The same with ``rotation.online_compensation=False``, the default of the command line, in runs without rotation.
COMMAND_LINE = {
    ("rtn", "plain"): (
        "8c5892c8dd92c5129855a344c2b1cb7603f2c6111e9b6bfd8883f617ee558141",
        "79af28ea83f4c94f1b9d37c16f7e44bf8bfdd0d7cdd9b694b64de5da80f53d3a",
    ),
    ("rtn", "greedy"): (
        "519fd0739c39c44d20de391dd8573d4c7e8cb98a0314e4e7128a52b7f139a247",
        "519fd0739c39c44d20de391dd8573d4c7e8cb98a0314e4e7128a52b7f139a247",
    ),
    ("gptq", "h-only"): (
        "ca6ea556eef2cb7255aee992d5c027f9cac5a51f597e6cfb74fc65d1f49f107d",
        "63eb2ad768a81bbaef4aa9c6296eb65ef5e55627fa1fb038c7fcd0f083331927",
    ),
    ("gptaq", "paired"): (
        "2dfb3606149282d9f75f5096b7f1728b40e083a6580b9750336a5b8baa737df8",
        "2dfb3606149282d9f75f5096b7f1728b40e083a6580b9750336a5b8baa737df8",
    ),
}


@pytest.mark.parametrize("algorithm, name", COMMAND_LINE)
def test_an_unrotated_run_does_not_read_the_online_transform(algorithm, name):
    config = t._toy_config(algorithm, a_bits=4, **OPTIONS[name])
    for online in (False, True):
        config = replace(config, rotation=replace(config.rotation, enabled=False, online_compensation=online))
        assert tuple(driver._fingerprints(config).values()) == FINGERPRINTS[algorithm, name]
        assert tuple(driver._fingerprints(config, online_compensation=False).values()) == COMMAND_LINE[algorithm, name]
        for prints in (FINGERPRINTS, COMMAND_LINE):
            saved = dict(zip(("config", "config_effective"), prints[algorithm, name]), requant_objective={}, version=8)
            with patch.object(driver, "_saved_run_identity", lambda _context: saved):
                identity, _ = driver._as_written(None, dict(saved, config="", config_effective=""), config)
            assert identity == saved
            # The rotation is on by default now: such a checkpoint is refused, and the refusal names the option.
            rotated = replace(config, rotation=replace(config.rotation, enabled=True))
            assert "--no-rotate" in driver._identity_hint(saved, dict(saved, config=""), ["config"], rotated)
    on, off = (
        driver._config_fingerprint(replace(config, rotation=replace(config.rotation, enabled=True, online_compensation=value)))
        for value in (True, False)
    )
    assert on != off  # a rotated run reads it


def _identity(config):
    model = SimpleNamespace(config=SimpleNamespace(_name_or_path="m", _commit_hash=""))
    with patch.object(driver, "model_semantics", lambda _model: {}):
        return driver._checkpoint_run_identity(model, config, None, 4, 1, dtype=torch.float32)


def _as_previous_release(identity, config):
    """``identity`` as the coefficient-free release wrote it for ``config`` (its defaults, no newer option)."""
    objective = {k: v for k, v in identity["requant_objective"].items() if k not in ("compensation", "experimental")}
    kept = {k: v for k, v in identity.items() if k != "phase2_residuals"}
    return dict(kept, version=7, requant_objective=objective, config=driver._config_fingerprint(config),
                config_effective=driver._effective_config_fingerprint(config))


def _crash_in_previous_release(reference, src, out, config, theirs):
    """An interrupted run of ``config`` whose files carry the identity that release recorded for ``theirs``."""
    real = driver._checkpoint_run_identity

    def identity(*args, **kwargs):
        return _as_previous_release(real(*args, **kwargs), theirs)

    with patch.object(driver, "_checkpoint_run_identity", identity):
        r._crash(reference, src, out, config)
    assert r._manifest(out)["run_identity"]["version"] == 7


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_run_of_the_previous_objective_continues_its_checkpoints(algorithm, tmp_path):
    reference, src = r._source(tmp_path)
    config = r._config(algorithm, **FULL_TARGET)
    r._run(reference, src, tmp_path / "full", config)
    out = tmp_path / "out"
    _crash_in_previous_release(reference, src, out, config, r._config(algorithm))
    written, kept = r._manifest(out)["run_identity"], r._files(out)

    # Another objective or another arithmetic does not continue it, and nothing is touched.
    for other in ({}, dict(compensation=1.0), dict(arithmetic="historical")):
        with pytest.raises(RuntimeError, match="cannot be resumed") as error:
            r._run(reference, src, out, r._config(algorithm, **other), resume=True)
        assert "--requant-compensation 1 --requant-arithmetic historical" in str(error.value)
        assert r._files(out) == kept

    r._run(reference, src, out, config, resume=True)
    r._assert_same_layers(out, tmp_path / "full")
    assert r._manifest(out)["run_identity"] == written  # one directory, one identity


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("options", ({}, FULL_TARGET), ids=("this-release", "coefficient-free"))
def test_an_unrotated_checkpoint_of_the_command_line_continues(algorithm, options, tmp_path):
    """Its fingerprints say ``rotation.online_compensation=false``, which this run would write as true."""
    reference, src = r._source(tmp_path)
    config = r._config(algorithm, **options)
    r._run(reference, src, tmp_path / "full", config)
    real, out = driver._checkpoint_run_identity, tmp_path / "out"

    def identity(*args, **kwargs):
        own = dict(real(*args, **kwargs), **driver._fingerprints(config, online_compensation=False))
        return driver._coefficient_free_identity(own, config, online_compensation=False) if options else own

    with patch.object(driver, "_checkpoint_run_identity", identity):
        r._crash(reference, src, out, config)
    written = r._manifest(out)["run_identity"]
    assert written["version"] == (7 if options else 8)
    r._run(reference, src, out, config, resume=True)
    r._assert_same_layers(out, tmp_path / "full")
    assert r._manifest(out)["run_identity"] == written


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_an_h_only_checkpoint_of_the_previous_release_needs_no_option(algorithm, tmp_path):
    reference, src = r._source(tmp_path)
    config = r._config(algorithm, mismatch="none")
    r._run(reference, src, tmp_path / "full", config)
    out = tmp_path / "out"
    _crash_in_previous_release(reference, src, out, config, config)
    r._run(reference, src, out, config, resume=True)
    r._assert_same_layers(out, tmp_path / "full")


def test_only_the_same_computation_takes_the_previous_identity(monkeypatch):
    def adopted(algorithm="rtn", **options):
        config = t._toy_config(algorithm, a_bits=4, strategy="parallel_greedy", threshold="exact", **options)
        return driver._coefficient_free_identity(_identity(config), config)

    for algorithm in ALGORITHMS:
        identity = adopted(algorithm, **FULL_TARGET)
        assert identity["version"] == 7 and "phase2_residuals" not in identity
        assert not {"compensation", "experimental"} & set(identity["requant_objective"])
        plain = t._toy_config(algorithm, a_bits=4, strategy="parallel_greedy", threshold="exact")
        assert identity == _as_previous_release(_identity(plain), plain)
    for options in (
        {}, dict(compensation=1.0), dict(arithmetic="historical"), dict(FULL_TARGET, compensation=0.5),
        dict(FULL_TARGET, mismatch="none"), dict(FULL_TARGET, compensation_bound="local"),
        dict(FULL_TARGET, token_weight="norm_residual"), dict(FULL_TARGET, reference_scope="writers_stream"),
    ):
        try:
            identity = adopted(**options)
        except AutoQuantConfigurationError:
            raise AssertionError(f"not a configuration: {options}") from None
        assert identity is None, options
    monkeypatch.setenv("AQ_EXP_DROP_MISMATCH", "1")
    assert adopted(**FULL_TARGET) is None


def test_research_switches_are_part_of_the_run_identity(monkeypatch, tmp_path):
    for name in driver._RESEARCH_SWITCHES:
        monkeypatch.delenv(name, raising=False)
    config = t._toy_config("rtn", a_bits=4)
    ordinary = _identity(config)
    assert "research_environment" not in ordinary  # an ordinary run records what it always did
    for name, value in (
        ("AQ_ABLATION_ARM", "R"), ("AQ_EXP_DROP_MISMATCH", "1"), ("AQ_EXP_DROP_MISMATCH_AT", "1:mlp.down_proj"),
        ("AQ_EXP_READER_WEIGHT_CLASS", "8"),
    ):
        with monkeypatch.context() as scoped:
            scoped.setenv(name, value)
            switched = _identity(config)
            assert switched["research_environment"] == {name: value}
            assert _identity(t._toy_config("rtn", use_requant=False)).get("research_environment") is None
        changed = identity_changes(ordinary, switched)
        assert changed == ["research_environment"]
        assert f"{name}={value}" in driver._identity_hint(ordinary, switched, changed)
        assert f"{name}={value}" in driver._identity_hint(switched, ordinary, changed)
    # Switches that are not in force, and the arm the option reference_scope sets by itself, are not recorded.
    monkeypatch.setenv("AQ_EXP_DROP_MISMATCH", "0")
    monkeypatch.setenv("AQ_ABLATION_ARM", " ")
    assert _identity(config) == ordinary
    scoped = t._toy_config("rtn", a_bits=4, reference_scope="writers_stream")
    with driver.reference_scope_arm("writers_stream"):
        assert "research_environment" not in _identity(scoped)

    # End to end: blocks solved under a switch are not completed without it.
    reference, src = r._source(tmp_path)
    out, run = tmp_path / "out", r._config("rtn")
    with monkeypatch.context() as switched:
        switched.setenv("AQ_EXP_DROP_MISMATCH", "1")
        r._crash(reference, src, out, run)
    kept = r._files(out)
    with pytest.raises(RuntimeError, match="AQ_EXP_DROP_MISMATCH=1"):
        r._run(reference, src, out, run, resume=True)
    assert r._files(out) == kept


@pytest.mark.parametrize("arm", ["S-U", "S-UR"])
def test_block_wise_research_arms_refine_with_the_configured_objective(arm, monkeypatch):
    """Their single Phase-2 pass takes compensation and arithmetic from the configuration, like every other."""
    monkeypatch.setenv("AQ_ABLATION_ARM", arm)
    seen = []
    real = driver.requant_layer

    def record(*args, **kwargs):
        seen.append(next(a for a in (*args, *kwargs.values()) if hasattr(a, "requant_sweeps")))
        return real(*args, **kwargs)

    monkeypatch.setattr(driver, "requant_layer", record)
    for options in ({}, dict(compensation=0.25), FULL_TARGET):
        seen.clear()
        t._run_toy(t._toy_config("gptq", **options), n_layers=2)
        assert len(seen) == 2
        for args in seen:
            assert args.requant_compensation == options.get("compensation", REQUANT_COMPENSATION)
            assert args.requant_arithmetic == options.get("arithmetic", "corrected")


def test_cross_layer_validation_is_refused_for_a_disk_layerwise_run(tmp_path):
    """It scores a block through the one behind it, which such a run has not loaded yet."""
    reference, src = r._source(tmp_path, "native-dense")
    config = r._config("rtn", strategy="parallel_greedy", cross_layer_val="existing")
    with pytest.raises(AutoQuantConfigurationError, match="without --disk-layerwise"):
        r._run(reference, src, tmp_path / "out", config)
    assert not list((tmp_path / "out").rglob("layer_*.pt"))


def test_option_values_a_yaml_file_can_hold(tmp_path):
    """An empty value is the default, and the text ``false`` is not true."""
    cli = t._load_cli()
    experiment = cli._experiment_from_args(t._cli_args(cli, "--algorithm", "rtn", "--requant"))
    path = tmp_path / "run.yaml"
    experiment.save(str(path))
    saved = yaml.safe_load(path.read_text())
    default = driver._config_fingerprint(ExperimentConfig.load(str(path)).quant)

    def load(**options):
        changed = json.loads(json.dumps(saved))
        changed["quant"]["requant"].update(options)
        path.write_text(yaml.safe_dump(changed))
        args = t._cli_args(cli, "--config", str(path))
        return ExperimentConfig.load(str(path)).quant, cli._experiment_from_args(args).quant

    for config in load(compensation=None, reader_weight=None, token_weight=None, dir_comp_refresh=None):
        policy = resolve_requant_policy(config)
        assert policy.compensation == REQUANT_COMPENSATION and policy.experimental() == {}
        assert policy.reader_weight == policy.token_weight == "none"
        args = driver._requant_args(config, 1)
        assert args.requant_compensation == REQUANT_COMPENSATION
        assert args.requant_reader_weight == args.requant_token_weight == "none"
    for config in load(compensation=None):
        assert driver._config_fingerprint(config) == default
    for value, expected in (("false", False), (False, False), ("true", True), (True, True)):
        for config in load(dir_comp="gate", dir_comp_refresh=value):
            assert resolve_requant_policy(config).dir_comp_refresh is expected
    with pytest.raises(AutoQuantConfigurationError, match="dir_comp_refresh"):
        resolve_requant_policy(load(dir_comp="gate", dir_comp_refresh="sometimes")[0])


def test_model_dtype_switch(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_quantization.py"
    spec = importlib.util.spec_from_file_location("run_quantization_dtype", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.delenv("AQ_EXP_MODEL_DTYPE", raising=False)
    assert cli._model_dtype(False) is cli._model_dtype(True) is torch.bfloat16
    monkeypatch.setenv("AQ_EXP_MODEL_DTYPE", "float32")
    assert cli._model_dtype(False) is torch.float32
    with pytest.raises(SystemExit, match="disk-layerwise"):
        cli._model_dtype(True)
    for wrong in ("no_such_type", "float16", "nn"):
        monkeypatch.setenv("AQ_EXP_MODEL_DTYPE", wrong)
        with pytest.raises(SystemExit, match="must be bfloat16 or float32"):
            cli._model_dtype(False)
