"""What a run does when nothing special is asked for, whichever way it is started.

Clip-scale search and rotation are on, ReQuant compensates with 0.5 (paired inputs and residual stream alike), and
each can be switched off, for every algorithm, from the command line, a preset and Python.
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
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from auto_quant import AutoQuant, CalibrationConfig, GPTAQConfig, GPTQConfig, RTNConfig
from auto_quant.config import ExperimentConfig, QuantConfig, ReQuantReferenceScope, resolve_requant_policy
from auto_quant.exceptions import AutoQuantConfigurationError

ROOT = Path(__file__).parents[1]
PRESETS = sorted((ROOT / "configs").rglob("*.yaml"))
#: Presets that leave the rotation out on purpose.
CONTROLS = {"llama2-7b-gptq-requant-wikitext2.yaml", "qwen3.5-35b-rtn-requant-norotate.yaml"}
#: Refinement after the first phase: its command-line options and the same thing as ``quant.*`` fields.
REFINEMENTS = {
    "none": ([], {}),
    "cdquant": (["--requant", "--requant-mismatch", "none"], {"use_requant": True, "requant": {"mismatch": "none"}}),
    "requant": (["--requant"], {"use_requant": True}),
}
CLASSES = {"rtn": RTNConfig, "gptq": GPTQConfig, "gptaq": GPTAQConfig}
METHODS = [(algorithm, refinement) for algorithm in CLASSES for refinement in REFINEMENTS]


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


def _fields(value, name="") -> dict:
    """``{"rotation.enabled": True, ...}`` of a configuration."""
    if dataclasses.is_dataclass(value):
        value = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    if not isinstance(value, dict) or not value:
        return {name: value}
    return {k: v for key, inner in value.items() for k, v in _fields(inner, f"{name}.{key}" if name else key).items()}


def _assert_default_settings(quant: QuantConfig) -> None:
    assert quant.clip_scale_search is True
    assert quant.rotation.enabled is True and str(quant.rotation.scheme) == "auto" and str(quant.rotation.mode) == "quarot"
    assert quant.rotation.online_compensation is False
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
    assert quant.rotation.enabled is (path.name not in CONTROLS)
    off = _by_cli(cli, "--config", path, "--no-rotate", "--no-clip-scale-search", "--requant-compensation", 0.25).quant
    assert (off.rotation.enabled, off.clip_scale_search, off.requant.compensation) == (False, False, 0.25)


def test_presets_state_what_they_do():
    """A preset that says nothing about rotation or clip-scale search would change with the defaults."""
    import yaml

    for path in PRESETS:
        quant = yaml.safe_load(path.read_text())["quant"]
        assert "clip_scale_search" in quant and "enabled" in quant["rotation"], path.name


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
    assert not _same(default, run("--no-rotate"))
    assert not _same(default, run("--no-clip-scale-search"))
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
