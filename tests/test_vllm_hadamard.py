"""The vLLM plugin for fused input scales (``eval/vllm_hadamard``) and which checkpoints the vLLM backends accept.

vLLM itself is not needed: its native transform is replaced by the same matrix. The last test runs where vLLM is installed.
"""

from __future__ import annotations

import importlib
import json
import sys
from importlib.metadata import distributions
from types import SimpleNamespace

import pytest
import torch

import eval.vllm_hadamard as plugin
from auto_quant import RTNConfig
from auto_quant.algorithms.transforms.rotation.config import INPUT_SCALES_NAME, RotationConfig
from auto_quant.algorithms.transforms.rotation.hadamard import get_hadK, matmul_hadU
from auto_quant.algorithms.transforms.rotation.input_scales import save_input_scales
from auto_quant.algorithms.transforms.rotation.record import FUSED_HADAMARD_METHOD, mark_checkpoint, refuse_rotated_source
from auto_quant.exceptions import AutoQuantConfigurationError
from auto_quant.export.exporter import write_quant_settings
from eval import qa_vllm, speed
from eval.qa import QAConfig

SITES = {"input_layernorm": {"width": 64, "layers": 2}, "mlp.experts.down_proj": {"width": 32, "layers": 1}}


@pytest.fixture
def checkpoint(tmp_path):
    """Writes the settings of a run next to a config.json, as every export does."""
    scales = str(tmp_path / "scales.safetensors")
    save_input_scales({"0.input_layernorm": torch.ones(64), "1.input_layernorm": torch.ones(64),
                       "1.mlp.experts.0.down_proj": torch.ones(32), "1.mlp.experts.1.down_proj": torch.ones(32)}, scales)

    def write(name="q", fuse=True, a_bits=16):
        path = tmp_path / name
        path.mkdir(exist_ok=True)
        if not (path / "config.json").exists():
            (path / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_attention_heads": 4}))
        mark_checkpoint(path, None)  # what both ways to export do first
        rotation = RotationConfig(enabled=True, mode="online_hadamard", online_compensation=False,
                                  input_scale_path=scales, fuse_input_scales=fuse)
        write_quant_settings(path, "auto_quant", RTNConfig(bits=4, a_bits=a_bits, rotation=rotation))
        return path

    return write


def _resolved(path, **kwargs):
    return speed.effective_checkpoint_config(str(path), **kwargs)


def test_the_record_lists_the_transforms_and_nothing_else_is_stored(checkpoint):
    path = checkpoint()
    assert plugin.METHOD == FUSED_HADAMARD_METHOD
    assert plugin.read_record(path) == {"format": 1, "a_bits": 16, "sites": SITES}
    assert not (path / INPUT_SCALES_NAME).exists()
    settings = json.loads((path / "quant_config.json").read_text())["rotation"]
    assert settings["fused_input_scales"] is True and settings["input_scales"] is False
    # The same directory written again without the option: no stale mark, and the scales are back.
    checkpoint(fuse=False)
    assert plugin.read_record(path) is None and (path / INPUT_SCALES_NAME).exists()
    assert "fused_input_scales" not in json.loads((path / "quant_config.json").read_text())["rotation"]
    checkpoint()
    assert not (path / INPUT_SCALES_NAME).exists()


def test_a_fused_checkpoint_is_no_source_of_another_run(checkpoint):
    from transformers import AutoConfig

    with pytest.raises(AutoQuantConfigurationError, match="original checkpoint"):
        refuse_rotated_source(SimpleNamespace(config=AutoConfig.from_pretrained(checkpoint())))


@pytest.mark.parametrize("record, error", [
    (None, "does not know"), ({"format": 2, "sites": SITES}, "does not know"), ({"format": 1, "sites": {}}, "does not know"),
    ({"format": 1, "sites": SITES, "a_bits": 4}, "4 bits"), ({"format": 1, "sites": {"x": {"width": 7, "layers": 1}}}, "size 7"),
])
def test_records_that_cannot_be_applied_are_refused(record, error):
    with pytest.raises(ValueError, match=error):
        plugin.check_record(record)


def test_the_vllm_backends_accept_fused_scales_only(checkpoint, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    one_gpu = speed.SpeedConfig(backend="vllm")
    fused = checkpoint()
    qa_vllm.check_vllm_qa_support(fused, _resolved(fused))
    speed.check_speed_support(fused, one_gpu, _resolved(fused))
    refused = {
        "every quantized input": (checkpoint("unfused", fuse=False), {}),
        "activation quantization": (checkpoint("a4", a_bits=4), {}),
        "switch off": (fused, {"rotate": False}),
    }
    for reason, (path, options) in refused.items():
        if reason == "activation quantization":
            with pytest.raises(ValueError, match="4 bits"):
                qa_vllm.check_vllm_qa_support(path, _resolved(path, **options))
            continue
        with pytest.raises(ValueError, match=reason):
            qa_vllm.check_vllm_qa_support(path, _resolved(path, **options))
        with pytest.raises(ValueError, match=reason):
            speed.check_speed_support(path, one_gpu, _resolved(path, **options))


def test_one_gpu_per_engine(checkpoint):
    fused, two = checkpoint(), QAConfig(backend="vllm", device_type="cpu", tp_size=2, dp_size=1)
    with pytest.raises(ValueError, match="--qa-tp-size 1"):
        qa_vllm.plan_vllm_qa(two, fused)
    qa_vllm.plan_vllm_qa(two, checkpoint("unfused", fuse=False))
    qa_vllm.plan_vllm_qa(QAConfig(backend="vllm", device_type="cpu", tp_size=1, dp_size=2), fused)


def test_the_report_does_not_claim_low_bit_kernels():
    fmt = speed.describe_runtime_format(backend="vllm", parameter_dtypes={"bfloat16": 0}, vllm_quantization=plugin.METHOD,
                                        autoquant={"bits": 4, "group_size": 128})
    assert fmt["low_bit_kernels"] is False and "dense bfloat16" in fmt["kernels"] and "vLLM plugin" in fmt["summary"]
    assert speed.describe_runtime_format(backend="vllm", parameter_dtypes={}, vllm_quantization="awq")["low_bit_kernels"]


@pytest.mark.parametrize("width", [32, 512, 2048, 4096, 192, 12288, 20 * 64])
def test_the_transform_is_the_one_of_the_exporter(width, monkeypatch):
    monkeypatch.setattr(plugin, "_native", lambda x, inplace: matmul_hadU(x))  # Sylvester's matrix, normalised
    k, block = plugin.split_width(width)
    assert k * block == width and k == get_hadK(width)[1]
    x = torch.randn(3, 5, width, dtype=torch.float64)
    transform = plugin.Hadamard(width, dtype=torch.float64)
    assert not transform.state_dict()  # nothing a checkpoint would have to contain
    assert (transform(x) - matmul_hadU(x)).abs().max() < 1e-12


def test_the_entry_points_name_the_plugin():
    found = [e for d in distributions(path=[str(plugin.ENTRY_POINT_PATH)]) for e in d.entry_points]
    assert [(e.group, e.value) for e in found] == [("vllm.general_plugins", "eval.vllm_hadamard:register")]
    module, name = found[0].value.split(":")
    assert callable(getattr(importlib.import_module(module), name))
    pyproject = (plugin.ENTRY_POINT_PATH.parents[2] / "pyproject.toml").read_text()
    assert f'{found[0].name} = "{found[0].value}"' in pyproject
    env = qa_vllm.worker_env(QAConfig(backend="vllm"), sys.executable)
    assert str(plugin.ENTRY_POINT_PATH) in env["PYTHONPATH"]


def test_only_verified_releases_are_accepted():
    plugin.check_version("0.31.0+cu129")
    for version in ("0.35.0", "0.3.1", "0.310.0"):
        with pytest.raises(RuntimeError, match="verified with vLLM 0.31"):
            plugin.check_version(version)


def test_the_quantization_method_selects_the_models():
    vllm = pytest.importorskip("vllm", reason="needs vLLM")
    pytest.importorskip("vllm.model_executor.layers.quantization", reason="needs vLLM")
    from eval.vllm_hadamard.config import MODELS, OnlineHadamardConfig, renamed

    if not vllm.__version__.startswith(plugin.VERIFIED_VLLM):
        with pytest.raises(RuntimeError, match="verified with vLLM"):
            OnlineHadamardConfig.from_config({"rotation": {"format": 1, "sites": SITES}})
        return

    plugin.register()
    config = OnlineHadamardConfig.from_config({"rotation": {"format": 1, "sites": SITES}})
    for name in MODELS:
        hf_config = SimpleNamespace(architectures=[name])
        for _ in range(2):  # vLLM may resolve its configuration again in another process
            config.maybe_update_config("", hf_config=hf_config)
            assert hf_config.architectures == [renamed(name)]
    with pytest.raises(ValueError, match="LlamaForCausalLM"):
        config.maybe_update_config("", hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]))
