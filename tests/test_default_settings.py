"""What a run does when nothing special is asked for, whichever way it is started.

Clip-scale search and all of QuaRot are on (R1 and R2 in the weights, R4 and the transform across the heads online, R3
while the K cache is quantized), ReQuant compensates with 0.5 (paired inputs and residual stream alike), and each can
be switched off, for every algorithm, from the command line, a preset and Python.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import yaml
from transformers import Qwen3Config, Qwen3ForCausalLM

from auto_quant import AutoQuant, CalibrationConfig, GPTAQConfig, GPTQConfig, RTNConfig
from auto_quant.config import ExperimentConfig, QuantConfig, ReQuantReferenceScope, resolve_requant_policy
from auto_quant.exceptions import AutoQuantConfigurationError

ROOT = Path(__file__).parents[1]
PRESETS = sorted((ROOT / "configs").rglob("*.yaml"))
#: Presets that leave the rotation out on purpose.
CONTROLS = {"llama2-7b-gptq-requant-wikitext2.yaml", "qwen3.5-35b-rtn-requant-norotate.yaml"}
#: Fingerprints (configured, effective) of the presets when they still spelled out every setting (commit e9fee0e), and
#: whether the run insists on its rotation, which the fingerprints do not tell.
RESOLVED = {
    "llama2/llama2-7b-gptq-requant-rotate-wikitext2.yaml": (
        "75ac170f8783bcdcedbc79d564a3dddf7a411a87bd7128ce97e7394e03e26215",
        "cfa2ec054ac51936a837780adb9825f705d75b249cda65d01840fcf83686630b", True,
    ),
    "llama2/llama2-7b-gptq-requant-wikitext2.yaml": (
        "d34befcb14d05b4f4bda46c416ddec09b769dc5b64e02a69094821e2f8ad07a3",
        "db757afed339f5a2a15c8df8aaa5da4596e905510422847f4f72ef9bc963ce81", False,
    ),
    "qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml": (
        "bc3875341e5fb0726d112d9edec830fd30e2f581cf02cf8cceaa74fc071a7908",
        "bc3875341e5fb0726d112d9edec830fd30e2f581cf02cf8cceaa74fc071a7908", False,
    ),
    "qwen3.5/qwen3.5-35b-rtn-rotate-requant.yaml": (
        "d35335fc95c4a67b1a29214f0ebf19561c4594e58aa3e1db36716647dff7f8ac",
        "d35335fc95c4a67b1a29214f0ebf19561c4594e58aa3e1db36716647dff7f8ac", True,
    ),
    "qwen3/qwen3-0.6b-gptq-requant-rotate.yaml": (
        "75ac170f8783bcdcedbc79d564a3dddf7a411a87bd7128ce97e7394e03e26215",
        "cfa2ec054ac51936a837780adb9825f705d75b249cda65d01840fcf83686630b", True,
    ),
    "qwen3/qwen3-8b-gptq-requant-rotate.yaml": (
        "966e981af3a106de6cdb5d476895cd76fc4734395bbe47cc1e26a0236c1208c8",
        "90d1b3d2fb9f8ea48b20fdb2df425b55fa0055c5bd91817763dadaefe1ca3604", True,
    ),
    "qwen4/qwen4-35b-a3b-rtn-requant-w4.yaml": (
        "5e26d6ee82728372c2f3fe4271f6ddbab7a36da458d3a7b118d21fa7f9d8814c",
        "5e26d6ee82728372c2f3fe4271f6ddbab7a36da458d3a7b118d21fa7f9d8814c", True,
    ),
    "w3a16/rtn-requant-token-mask.yaml": (
        "09822926561c033574bcfbf73e6e95740c1e7a838e980ebd55c7f8f3743317d1",
        "09822926561c033574bcfbf73e6e95740c1e7a838e980ebd55c7f8f3743317d1", True,
    ),
    "w4a16/gptaq.yaml": (
        "063c5fc58adefd40db071f5a8ed2d6d6d9de27470b5f8895f052910fc0eba89b",
        "c67a1ecc922642c53648dabf15dda7db3fe84801592aa95debd4eb63a6350527", False,
    ),
    "w4a16/gptq-requant.yaml": (
        "75ac170f8783bcdcedbc79d564a3dddf7a411a87bd7128ce97e7394e03e26215",
        "cfa2ec054ac51936a837780adb9825f705d75b249cda65d01840fcf83686630b", False,
    ),
    "w4a16/gptq.yaml": (
        "dfb5355ee3dc3feec8d0027d91785bec484f578c8a78876dcacd4dd530cc6138",
        "4e1d5e9f29f9e908b689a7dd945909a4f1ec8b4bdf62f36c6b426fe111d4c739", False,
    ),
    "w4a16/rtn-cdquant.yaml": (
        "f691eab23b62f7b312d32991f11648b6892c7f2eb5af4af10dd49a93a04fb734",
        "9110d5335d52e55a2a11bd8ecca1ac83775df8df6898aa7ca0ff9e8980dd92fe", False,
    ),
    "w4a16/rtn-rotate-requant.yaml": (
        "bce9cabd22433341aaffe8846abd8a1b4c9820e92b3059268d6f5c5ebe7cc58f",
        "bce9cabd22433341aaffe8846abd8a1b4c9820e92b3059268d6f5c5ebe7cc58f", False,
    ),
    "w4a16/rtn.yaml": (
        "ef839c3e0e2e11cd3caea6970db7718cf1f0f5c12c8d789829e44512b986be63",
        "70c37675a0c24998bb693e0e2dd20378df831ccb23973c3e9770096efce2db7d", False,
    ),
}
#: Presets of measured runs without one part of QuaRot, which they name.
WITHOUT = {"rtn-requant-token-mask.yaml": "cross_head_hadamard"}
#: Refinement after the first phase: its command-line options and the same thing as ``quant.*`` fields.
REFINEMENTS = {
    "none": ([], {}),
    "cdquant": (["--requant", "--requant-mismatch", "none"], {"use_requant": True, "requant": {"mismatch": "none"}}),
    "requant": (["--requant"], {"use_requant": True}),
}
CLASSES = {"rtn": RTNConfig, "gptq": GPTQConfig, "gptaq": GPTAQConfig}
METHODS = [(algorithm, refinement) for algorithm in CLASSES for refinement in REFINEMENTS]
#: The parts of QuaRot and what leaves each of them out: the option of the command line and the setting.
PARTS = {
    "online_compensation": ("--no-r4", False),
    "cross_head_hadamard": ("--no-cross-head-hadamard", False),
    "qk_hadamard": ("--no-qk-hadamard", False),
    "tie_gating": ("--tie-gating", True),
}


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("run_quantization_defaults", ROOT / "scripts" / "run_quantization.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _by_cli(cli, *options) -> ExperimentConfig:
    argv = ["run_quantization.py", "--pretrained-model", "model", "--quantized-model-dir", "out", *map(str, options)]
    with patch.object(sys, "argv", argv):
        return cli._experiment_from_args(cli.get_args())


def _driver_config(cli, *options) -> QuantConfig:
    argv = ["run_quantization.py", "--pretrained-model", "model", "--quantized-model-dir", "out", *map(str, options)]
    with patch.object(sys, "argv", argv):
        return cli._build_standalone_quant_config(cli.get_args())


def _fields(value, name="") -> dict:
    """``{"rotation.enabled": True, ...}`` of a configuration."""
    if dataclasses.is_dataclass(value):
        value = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    if not isinstance(value, dict) or not value:
        return {name: value}
    return {k: v for key, inner in value.items() for k, v in _fields(inner, f"{name}.{key}" if name else key).items()}


def _assert_quarot(rotation, without=None) -> None:
    assert rotation.enabled is True and str(rotation.scheme) == "auto" and str(rotation.mode) == "quarot"
    assert rotation.rotate_embeddings and rotation.rotate_attention and rotation.rotate_mlp and rotation.rotate_head
    assert {name: getattr(rotation, name) for name in PARTS} == {name: (not off) != (name == without) for name, (_, off) in PARTS.items()}


def _assert_default_settings(quant: QuantConfig) -> None:
    assert quant.clip_scale_search is True and (quant.a_bits, quant.k_bits) == (16, 16)
    _assert_quarot(quant.rotation)
    assert quant.requant.compensation == 0.5 and quant.requant.residual_compensation is None
    if quant.use_requant and str(quant.requant.mismatch) == "paired":
        policy = resolve_requant_policy(quant)
        assert policy.compensation == 0.5 and policy.reference_scope is not ReQuantReferenceScope.paired


@pytest.mark.parametrize("kind", (QuantConfig, *CLASSES.values()))
def test_a_dict_for_a_nested_config_is_not_ignored(kind):
    """``rotation={"scheme": "local"}`` used to leave the rotation out: a dict has no field ``enabled``."""
    nested = dict(rotation={"scheme": "local", "local_equalize": False}, requant={"compensation": 0.25, "qk": {"mode": "alternating"}})
    config = kind(**copy.deepcopy(nested))
    assert config == kind.new(**nested) and type(config.rotation) is type(QuantConfig().rotation)
    assert config.rotation.enabled and str(config.rotation.scheme) == "local" and config.rotation.local_equalize is False
    assert config.requant.compensation == 0.25 and str(config.requant.qk.mode) == "alternating"
    assert kind(rotation={"enabled": False}).rotation.enabled is False
    with pytest.raises(AutoQuantConfigurationError, match="Unknown field 'schema' for RotationConfig"):
        kind(rotation={"schema": "local"})


@pytest.mark.parametrize("algorithm,refinement", METHODS)
def test_command_line_preset_and_python_share_their_defaults(cli, tmp_path, algorithm, refinement):
    options, fields = REFINEMENTS[refinement]
    preset = tmp_path / "preset.yaml"
    preset.write_text(json.dumps({"pretrained_model": "model", "output_dir": "out", "quant": {"algorithm": algorithm, **fields}}))
    ways = {
        "command line": _by_cli(cli, "--algorithm", algorithm, *options).quant,
        "preset": _by_cli(cli, "--config", preset).quant,
        "python": CLASSES[algorithm]().update_with(**fields),
    }
    for quant in ways.values():
        _assert_default_settings(quant)
    expected = _fields(ways["python"])
    for way, quant in ways.items():
        differences = {name: (value, expected[name]) for name, value in _fields(quant).items() if value != expected[name]}
        # GPTQ's column order is a choice of the command line; RTN does not read it.
        assert set(differences) <= {"act_order"}, (way, differences)


@pytest.mark.parametrize("path", PRESETS, ids=lambda path: path.name)
def test_presets_use_the_default_settings(cli, path):
    quant = _by_cli(cli, "--config", path).quant
    assert quant.clip_scale_search is True and quant.requant.compensation == 0.5
    if path.name in CONTROLS:
        assert quant.rotation.enabled is False
    else:
        _assert_quarot(quant.rotation, WITHOUT.get(path.name))
    off = _by_cli(cli, "--config", path, "--no-rotate", "--no-clip-scale-search", "--requant-compensation", 0.25).quant
    assert (off.rotation.enabled, off.clip_scale_search, off.requant.compensation) == (False, False, 0.25)


@pytest.mark.parametrize("path", PRESETS, ids=lambda path: path.name)
def test_presets_resolve_to_the_runs_they_always_named(cli, path):
    """They leave the defaults out, so a default that changes would change them: this test then fails."""
    from auto_quant.calibration import driver

    quant = _by_cli(cli, "--config", path).quant
    *prints, required = RESOLVED[path.relative_to(ROOT / "configs").as_posix()]
    assert list(driver._fingerprints(_driver_config(cli, "--config", path)).values()) == prints
    assert quant.rotation.required is required


def test_the_methods_are_compared_under_the_same_settings(cli):
    methods = [_by_cli(cli, "--config", path).quant for path in PRESETS if path.parent.name == "w4a16"]
    varied = ("algorithm", "act_order", "use_requant", "requant.")
    shared = [{k: v for k, v in _fields(quant).items() if not k.startswith(varied)} for quant in methods]
    assert len(methods) == 6 and all(fields == shared[0] for fields in shared)


def test_the_paper_preset_resolves_completely(cli, tmp_path):
    """Its few lines, the command line and Python give one configuration, which is saved with every setting."""
    path = ROOT / "configs" / "w3a16" / "rtn-requant-token-mask.yaml"
    run = _by_cli(cli, "--config", path)
    expected = _fields(RTNConfig()) | {
        "bits": 3, "group_size": 128, "sym": True, "algorithm": "rtn", "clip_scale_search": True, "a_bits": 16, "k_bits": 16,
        "use_requant": True, "requant.mismatch": "paired", "requant.strategy": "parallel_greedy", "requant.num_sweeps": 4,
        "requant.num_candidates": 2, "requant.threshold": "exact", "requant.min_gain_eps": 0.2, "requant.compensation": 0.5,
        "requant.residual_compensation": 0.25, "requant.token_mask": "cumulative", "requant.token_mask_ratio": 0.001,
        "rotation.enabled": True, "rotation.required": True, "rotation.mode": "quarot", "rotation.seed": 0,
        "rotation.tie_gating": False, "rotation.online_compensation": True, "rotation.cross_head_hadamard": False,
        "rotation.qk_hadamard": True,
    }
    assert _fields(run.quant) == expected
    calibration = run.calibration
    assert (calibration.dataset, calibration.nsamples, calibration.seqlen, calibration.batch_size) == ("wikitext2", 512, 2048, 8)
    assert (calibration.seed, run.seed) == (0, 0)
    by_options = _by_cli(
        cli, "--algorithm", "rtn", "--bits", 3, "--group-size", 128, "--requant", "--rotate", "--no-cross-head-hadamard",
        "--requant-strategy", "parallel_greedy", "--requant-residual-compensation", 0.25, "--requant-token-mask", "cumulative",
    ).quant
    assert _fields(by_options) | {"act_order": False} == expected  # GPTQ's column order, which RTN does not read
    python = RTNConfig(
        bits=3, group_size=128, use_requant=True, rotation=dict(required=True, cross_head_hadamard=False),
        requant=dict(strategy="parallel_greedy", residual_compensation=0.25, token_mask="cumulative"),
    )
    assert _fields(python) == expected == _fields(ExperimentConfig.load(str(path)).quant) | {"rotation.required": True}
    run.save(str(tmp_path / "config.yaml"))
    saved = yaml.safe_load((tmp_path / "config.yaml").read_text())["quant"]
    assert _fields(saved).keys() == expected.keys() and _fields(saved) == {
        k: list(v) if isinstance(v, tuple) else v for k, v in expected.items()}


def test_options_override_the_paper_preset_also_with_zero_and_false(cli):
    path = ROOT / "configs" / "w3a16" / "rtn-requant-token-mask.yaml"
    before = _fields(_by_cli(cli, "--config", path).quant)
    for options, changed in (
        (("--requant-residual-compensation", 0), {"requant.residual_compensation": 0.0}),
        (("--requant-min-gain-eps", 0), {"requant.min_gain_eps": 0.0}), (("--requant-sweeps", 0), {"requant.num_sweeps": 0}),
        (("--no-clip-scale-search",), {"clip_scale_search": False}), (("--no-r4",), {"rotation.online_compensation": False}),
        (("--requant-token-mask", "none", "--requant-compensation", 0), {"requant.token_mask": "none", "requant.compensation": 0.0}),
        (("--cross-head-hadamard",), {"rotation.cross_head_hadamard": True}), (("--requant-calib-act-quant", "off"), {"requant.calib_act_quant": False}),
        (("--requant-token-mask", "none", "--requant-mismatch", "none", "--requant-residual-compensation", 0),
         {"requant.token_mask": "none", "requant.mismatch": "none", "requant.residual_compensation": 0.0}),
    ):
        assert _fields(_driver_config(cli, "--config", path, *options)) == before | changed, options


def test_every_requant_setting_has_an_option_and_survives_a_preset(cli, tmp_path):
    """The options take their defaults from the schema, and a value in a preset arrives as it is written."""
    assert _fields(_by_cli(cli).quant.requant) == _fields(QuantConfig().requant)
    given = {
        "num_sweeps": 0, "num_candidates": 1, "mismatch": "none", "calib_act_quant": False, "lambda_anchor": 0.0, "min_gain_eps": 0,
        "threshold": "surrogate", "compensation": 1, "residual_compensation": 0, "early_stop_consecutive_cols": 3, "dir_comp_refresh": False,
        "token_mask_ratio": 0.5, "strategy": "parallel_greedy", "qk": {"rounds": 1, "tile": 4},
    }
    path = tmp_path / "preset.yaml"
    path.write_text(json.dumps({"pretrained_model": "model", "output_dir": "out", "quant": {"requant": given}}))
    got, want = _fields(_by_cli(cli, "--config", path).quant.requant), _fields(QuantConfig().requant) | _fields(given)
    assert got == want and all(type(got[name]) is type(want[name]) for name in _fields(given))  # 1 and 1.0 have two fingerprints


def test_a_seed_that_is_not_used_is_reported(cli, tmp_path, capsys):
    path = tmp_path / "preset.yaml"
    for section, text in (("calibration.seed", {"calibration": {"seed": 5}}), ("quant.rotation.seed", {"quant": {"rotation": {"seed": 5}}})):
        path.write_text(json.dumps({"pretrained_model": "model", "output_dir": "out", **text}))
        run = _by_cli(cli, "--config", path)
        assert (run.seed, run.calibration.seed, run.quant.rotation.seed) == (0, 0, 0)
        assert f"{section}=5 is not used" in capsys.readouterr().out


@pytest.fixture
def corpora(monkeypatch, tmp_path):
    """A loader whose windows tell the corpus, and what it was asked for: ``[(corpus, seed, name of the cache)]``."""
    from auto_quant.calibration import data

    names, asked = list(data.SUPPORTED_DATASETS), []

    def load(name, split, tokenizer, seqlen, nsamples, *, datasets_root=None, save_path=None, seed=0):
        asked.append((name, seed, None if save_path is None else save_path.name))
        windows = [torch.full((seqlen,), names.index(name)) for _ in range(nsamples)]
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(windows, save_path)
        return windows

    monkeypatch.setattr(data, "load_text_tokens", load)
    monkeypatch.setenv("AUTOQUANT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("AUTOQUANT_DATA_ROOT", str(tmp_path))
    return SimpleNamespace(names=names, asked=asked)


def test_every_interface_calibrates_on_the_corpus_it_names(cli, corpora):
    """Down to the tokens, with a cache of its own for every corpus. Python used to load the default one always."""
    model = torch.nn.Identity()
    model.config = SimpleNamespace(_name_or_path="models/tiny")
    for name in (None, *corpora.names):
        calibration = CalibrationConfig(nsamples=3, seqlen=4, batch_size=2, **({} if name is None else {"dataset": name}))
        argv = ["x", "--pretrained-model", "m", "--quantized-model-dir", "out", "--n-samples", "3", "--seq-len", "4", "--batch-size", "2"]
        with patch.object(sys, "argv", argv + ([] if name is None else ["--dataset", name])):
            args = cli.get_args()
        assert cli._experiment_from_args(args).calibration == calibration
        want = corpora.names.index(name or "neuralmagic")
        for _ in range(2):  # loaded, then from the cache
            by_python = AutoQuant(model, RTNConfig(), calibration, tokenizer=object())._build_calib_batches()
            by_options = cli._load_calibration_dataset(args, object(), "other")
            for batches in (by_python, by_options):
                assert [batch.tolist() for batch in batches] == [[[want] * 4] * 2, [[want] * 4]]
    assert sorted(corpora.asked) == sorted(
        (name, 0, f"{model}-{name}_s3_blk4.pt") for name in corpora.names for model in ("tiny", "other"))
    with pytest.raises(ValueError, match="Unsupported dataset 'c4'"):
        AutoQuant(model, RTNConfig(), CalibrationConfig(dataset="c4"), tokenizer=object())._build_calib_batches()


def test_a_cache_says_that_it_does_not_follow_the_seed(corpora, caplog):
    from auto_quant.calibration.data import get_calibration_batches

    settings = dict(nsamples=2, seqlen=4, model_name="tiny", dataset="wikitext2")
    with caplog.at_level("WARNING", logger="auto_quant"):
        get_calibration_batches(object(), seed=1, **settings)
        get_calibration_batches(object(), seed=0, **settings)
        assert not caplog.records
        get_calibration_batches(object(), seed=2, **settings)
    assert "the calibration seed 2 does not change them" in caplog.text and len(corpora.asked) == 1


def test_a_python_run_exports_what_it_calibrated_on(corpora, tmp_path):
    from eval.model_loader import load_eval_model
    from test_checkpoint_integrity import _quantize
    from test_quarot import _original

    calibration = CalibrationConfig(dataset="wikitext2", nsamples=2, seqlen=16, seed=3)
    run = AutoQuant(_original("qwen3"), RTNConfig(use_requant=True), calibration, tokenizer=object(), device="cpu")
    run.quantize()
    run.export(str(tmp_path / "loaded"))
    recorded = json.loads((tmp_path / "loaded" / "quant_config.json").read_text())["calibration"]
    assert recorded == {"dataset": "wikitext2", "nsamples": 2, "seqlen": 16, "batch_size": 1, "seed": 3}
    load_eval_model(tmp_path / "loaded", dtype=torch.float32)
    _quantize(_original("qwen3")).export(str(tmp_path / "given"))  # windows of the caller: nothing is claimed about them
    assert "calibration" not in json.loads((tmp_path / "given" / "quant_config.json").read_text())


def test_python_calibrates_on_the_corpus_of_the_configuration(monkeypatch):
    """It used to load the default corpus whatever ``calibration.dataset`` said."""
    from auto_quant.calibration import data

    asked, preset = [], ExperimentConfig.load(str(ROOT / "configs" / "w3a16" / "rtn-requant-token-mask.yaml"))
    monkeypatch.setattr(data, "get_calibration_batches", lambda tokenizer, **options: asked.append(options) or [torch.zeros(2048, dtype=torch.long)])
    for calibration in (preset.calibration, CalibrationConfig()):
        AutoQuant(torch.nn.Identity(), preset.quant, calibration, tokenizer=object())._build_calib_batches()
    assert [(each["dataset"], each["nsamples"], each["seqlen"], each["seed"]) for each in asked] == [
        ("wikitext2", 512, 2048, 0), ("neuralmagic", 128, 2048, 0)]


def test_an_empty_requant_setting_is_its_default(cli, tmp_path):
    empty = [f.name for f in dataclasses.fields(QuantConfig().requant) if f.name not in ("mismatch", "threshold", "qk")]
    default, path = QuantConfig().requant, tmp_path / "preset.yaml"
    path.write_text(json.dumps({"pretrained_model": "m", "output_dir": "out", "quant": {"requant": dict.fromkeys(empty)}}))
    python = RTNConfig(requant=dict.fromkeys(empty)).requant
    assert python == default == _by_cli(cli, "--config", path).quant.requant == type(default)(**dict.fromkeys(empty))
    # 0 and False are values.
    zeros = dict(num_sweeps=0, min_gain_eps=0.0, compensation=0.0, residual_compensation=0.0, calib_act_quant=False, dir_comp_refresh=False)
    assert {name: _fields(RTNConfig(requant=zeros).requant)[name] for name in zeros} == zeros
    for name in ("mismatch", "threshold"):
        with pytest.raises(AutoQuantConfigurationError, match=f"requant.{name}"):
            resolve_requant_policy(RTNConfig(requant={name: None}))


def _settings(name="w3a16/rtn-requant-token-mask.yaml", model="qwen3", **rotation):
    """The settings a run of a preset reports, behind what the model does not get."""
    from auto_quant.algorithms.transforms.rotation.transform import available_rotation
    from auto_quant.calibration.run_settings import effective_settings
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from test_quarot import _original

    config = ExperimentConfig.load(str(ROOT / "configs" / name)).quant
    config.rotation = config.rotation.update_with(**rotation)
    if config.rotation.enabled:
        config.rotation = available_rotation(ModelAnalyzer(_original(model)), config.rotation)
    return config, effective_settings(config)


def test_the_paper_run_reports_its_settings():
    assert _settings()[1] == {
        "Quantization": "RTN", "Weight precision": "W3A16", "Group size": "128", "Rotation": "QuaRot", "R1": "enabled",
        "R2": "enabled", "R3": "inactive (K16)", "R4": "enabled", "Cross-head Hadamard": "disabled",
        "Clip-scale search": "enabled", "ReQuant": "enabled", "Solver": "parallel_greedy",
        "Input mismatch compensation (alpha)": "0.5", "Residual mismatch compensation (beta)": "0.25",
        "Token mask": "cumulative", "Token mask ratio": "0.001",
    }


def test_only_what_is_in_force_is_reported():
    from auto_quant.calibration.run_settings import effective_settings

    config, settings = _settings(rotate_mlp=False)
    assert settings["R4"] == "disabled"
    config.rotation.enabled = False
    config.requant.num_sweeps = 0
    assert effective_settings(config) == {
        "Quantization": "RTN", "Weight precision": "W3A16", "Group size": "128", "Rotation": "none",
        "Clip-scale search": "enabled", "ReQuant": "disabled",
    }
    settings = _settings("w4a16/rtn-cdquant.yaml")[1]
    assert settings["Mismatch compensation"].startswith("none") and "Token mask" not in settings
    config, settings = _settings("w4a16/gptaq.yaml")
    assert settings["Quantization"] == "GPTAQ (alpha 0.25)" and settings["ReQuant"] == "disabled"
    config.k_bits, config.a_bits = 4, 8
    assert effective_settings(config)["R3"] == "enabled" and effective_settings(config)["Weight precision"] == "W4A8K4"
    stream = RTNConfig(use_requant=True, requant=dict(compensation=0.0, residual_compensation=0.75))
    settings = effective_settings(stream)
    assert settings["Input mismatch compensation (alpha)"] == "none"
    assert settings["Residual mismatch compensation (beta)"] == "0.75" and "writers_stream" in settings["Experimental"]
    spinquant = effective_settings(RTNConfig(rotation=dict(mode="spinquant", spinquant_r4=True)))
    assert spinquant["Rotation"] == "SpinQuant" and spinquant["R4"] == "enabled" and "Cross-head Hadamard" not in spinquant


def test_r4_has_one_setting(cli, tmp_path):
    """Two names of one option, and the former second field turns the same setting off."""
    for on, off in (("--r4", "--no-r4"), ("--online-compensation", "--no-online-compensation"), ("--r4", "--no-online-compensation")):
        assert _by_cli(cli, off).quant.rotation.online_compensation is False
        assert _by_cli(cli, off, on).quant.rotation.online_compensation is True  # the last one counts
        assert _by_cli(cli, on, off).quant.rotation.online_compensation is False
    preset = tmp_path / "preset.yaml"
    for named in ({}, {"online_compensation": True}, {"online_compensation": False}):
        former = {"rotate_mlp": False, "cross_head_hadamard": False, **named}
        preset.write_text(json.dumps({"pretrained_model": "model", "output_dir": "out", "quant": {"rotation": former}}))
        rotations = _by_cli(cli, "--config", preset).quant.rotation, RTNConfig(rotation=former).rotation
        for rotation in (*rotations, dataclasses.replace(rotations[0])):
            assert rotation.online_compensation is False and not rotation.needs_runtime_hadamard
            assert rotation.rotates_down_input is False
    assert RTNConfig(rotation={"rotate_mlp": True, "online_compensation": False}).rotation.online_compensation is False
    assert RTNConfig().rotation.rotates_down_input is True
    with pytest.raises(AttributeError):
        RTNConfig().rotation.rotates_down_input = False  # for reading only
    spinquant = RTNConfig(rotation={"mode": "spinquant", "rotate_mlp": False, "online_compensation": True}).rotation
    assert spinquant.online_compensation is True  # its own switch, which never read ``rotate_mlp``


@pytest.mark.parametrize("name", PARTS)
def test_each_part_of_quarot_can_be_left_out(cli, tmp_path, name):
    """And nothing else changes with it: on the command line, over a preset that has it, in a preset, and in Python."""
    option, off = PARTS[name]
    preset = tmp_path / "preset.yaml"
    preset.write_text(json.dumps({"pretrained_model": "model", "output_dir": "out", "quant": {"rotation": {name: off}}}))
    full = ROOT / "configs" / "w4a16" / "rtn.yaml"
    for rotation in (
        _by_cli(cli, option).quant.rotation, _by_cli(cli, "--config", full, option).quant.rotation,
        _by_cli(cli, "--config", preset).quant.rotation, RTNConfig(rotation={name: off}).rotation,
        RTNConfig().update_with(rotation={name: off}).rotation,
    ):
        expected = {part: not default for part, (_, default) in PARTS.items()} | {name: off}
        assert rotation.enabled and {part: getattr(rotation, part) for part in PARTS} == expected
    opposite = option.replace("--no-", "--") if option.startswith("--no-") else "--no-" + option[2:]
    assert getattr(_by_cli(cli, "--config", preset, opposite).quant.rotation, name) is not off


def test_the_online_transforms_are_those_of_quarot(cli):
    """SpinQuant has switches of its own, also when it replaces the QuaRot of a preset."""
    preset = ("--config", ROOT / "configs" / "w4a16" / "gptq.yaml")
    for options in ((), preset):
        rotation = _by_cli(cli, *options, "--rotation-mode", "spinquant").quant.rotation
        assert not (rotation.online_compensation or rotation.cross_head_hadamard or rotation.qk_hadamard)
        assert _by_cli(cli, *options, "--rotation-mode", "spinquant", "--online-compensation").quant.rotation.online_compensation
        _assert_quarot(_by_cli(cli, *options, "--rotation-mode", "quarot").quant.rotation)


@pytest.mark.parametrize("options, settings", [
    ((), (16, False, 1.0, -1)), (("--k-bits", 4), (4, False, 1.0, -1)),
    (("--k-bits", 8, "--k-asym", "--k-clip-ratio", 0.95, "--k-groupsize", 64), (8, True, 0.95, 64)),
])
def test_the_quantization_of_the_k_cache_can_be_set(cli, tmp_path, options, settings):
    """With the defaults of the official code: off, symmetric, a range per token."""
    path = tmp_path / "config.yaml"
    _by_cli(cli, *options).save(str(path))
    for quant in (_by_cli(cli, *options).quant, _by_cli(cli, "--config", path).quant):
        assert (quant.k_bits, quant.k_asym, quant.k_clip_ratio, quant.k_groupsize) == settings
        assert quant.rotation.qk_hadamard


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=64, tie_word_embeddings=False,
    )).to(torch.bfloat16)
    with torch.no_grad():
        for layer in model.model.layers:  # an outlier for the clip search and the rotation to deal with
            for linear in (layer.self_attn.o_proj, layer.mlp.down_proj, layer.self_attn.v_proj):
                linear.weight[:, 3] *= 6
    return model, [torch.randint(0, 128, (1, 16)) for _ in range(6)]


def _quantized(tiny, quant: QuantConfig) -> dict[str, torch.Tensor]:
    model, batches = copy.deepcopy(tiny[0]), [batch.clone() for batch in tiny[1]]
    AutoQuant(model, quant, CalibrationConfig(nsamples=6, seqlen=16, batch_size=1), calib_data=batches, device="cpu").quantize()
    return {name: value.clone() for name, value in model.state_dict().items()}


def _same(a, b) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


@pytest.mark.parametrize("algorithm,refinement", METHODS)
def test_the_default_settings_take_effect(cli, tiny, algorithm, refinement):
    def run(*options):
        experiment = ("--algorithm", algorithm, "--bits", 4, "--group-size", 16, *REFINEMENTS[refinement][0], *options)
        return _quantized(tiny, _by_cli(cli, *experiment).quant)

    default = run()
    assert _same(default, run("--rotate", "--clip-scale-search", "--requant-compensation", 0.5))
    for option in ("--no-rotate", "--no-clip-scale-search", "--no-online-compensation", "--no-cross-head-hadamard"):
        assert not _same(default, run(option)), option
    assert _same(default, run("--no-qk-hadamard"))  # no K cache is quantized
    assert _same(default, run("--requant-compensation", 1)) is (refinement != "requant")
    if refinement == "requant":
        assert not _same(default, run("--requant-reference-scope", "paired"))
        assert not _same(default, run("--requant-mismatch", "none"))


@pytest.mark.parametrize("options,enabled", [([], True), (["--no-rotate"], False)], ids=["default", "off"])
def test_a_run_records_the_settings_it_used(tiny, tmp_path, options, enabled):
    from test_qwen35_mtp_rotation import _write_tokenizer

    source, out, tokens = tmp_path / "source", tmp_path / "out", tmp_path / "tokens.pt"
    tiny[0].save_pretrained(source)
    _write_tokenizer(source)
    torch.save([batch[0] for batch in tiny[1]], tokens)
    command = [
        sys.executable, str(ROOT / "scripts" / "run_quantization.py"), "--pretrained-model", source, "--quantized-model-dir", out,
        "--algorithm", "rtn", "--requant", "--bits", 4, "--group-size", 16, "--n-samples", 6, "--seq-len", 16, "--tokens-cache", tokens,
        "--device", "cpu", *options,
    ]
    done = subprocess.run(
        [str(part) for part in command], cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES=""),
        capture_output=True, text=True, timeout=600,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    quant = ExperimentConfig.load(str(out / "config.yaml")).quant
    assert (quant.rotation.enabled, quant.clip_scale_search, quant.requant.compensation) == (enabled, True, 0.5)
    record = json.loads((out / "run_summary.json").read_text())["quant_config"]
    assert (record["rotation"]["enabled"], record["clip_scale_search"], record["requant"]["compensation"]) == (enabled, True, 0.5)
