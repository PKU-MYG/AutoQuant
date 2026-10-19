"""Failures must not leave temporary calibration / evaluation state behind.

Fault injection at block-0 capture, during GPTQ statistics collection, inside
the standalone ReQuant forward and during layer-wise evaluation. Afterwards
no forward hooks or capture wrappers remain, ``use_cache`` and the progress
bar are restored, and the same model can be processed again.

(Weights are not rolled back: a failure after a solve leaves that block
partly quantized; see ``auto_quant.calibration.driver._calibration_session``.)

Runs on CPU; no download.
"""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from auto_quant import GPTQConfig, RTNConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration import driver
from auto_quant.config import ReQuantHParams
from auto_quant.kernels.gptq import GPTQ
from auto_quant.modeling.analyzer import ModelAnalyzer
from eval.layerwise import get_hidden_states
from test_hybrid_requant import _build


class _Progress:
    def __init__(self):
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def add_task(self, *_args, **_kwargs):
        return 0

    def advance(self, *_args, **_kwargs):
        pass


@pytest.fixture
def progress(monkeypatch):
    bars = []

    def _make():
        bars.append(_Progress())
        return bars[-1]

    monkeypatch.setattr(driver, "get_progress_bar", _make)
    return bars


def _hook_count(model):
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules()
    )


def _gptq_config():
    return GPTQConfig(
        bits=4,
        sym=True,
        group_size=-1,
        act_order=False,
        clip_scale_search=False,
        rotation=RotationConfig(enabled=False),
    )


def _batches():
    generator = torch.Generator().manual_seed(3)
    return [torch.randint(0, 32, (2, 4), generator=generator) for _ in range(2)]


def _model():
    model = _build(n_layers=2, seed=19)
    model.config.use_cache = True
    return model


def _assert_clean(model, block0, progress):
    assert _hook_count(model) == 0
    assert ModelAnalyzer(model).get_layers()[0] is block0
    assert model.config.use_cache is True
    assert progress and progress[-1].stopped


def test_failure_during_block0_capture(progress):
    model = _model()
    block0 = ModelAnalyzer(model).get_layers()[0]
    embed = model.model.language_model.embed_tokens

    def _boom(*_args, **_kwargs):
        raise RuntimeError("embedding failed")

    embed.forward = _boom
    with pytest.raises(RuntimeError, match="embedding failed"):
        driver.run_gptq_family(model, _gptq_config(), _batches(), device="cpu", seqlen=4)
    _assert_clean(model, block0, progress)


def test_failure_during_gptq_statistics_then_retry(progress):
    model = _model()
    reference = copy.deepcopy(model)
    block0 = ModelAnalyzer(model).get_layers()[0]
    real_add_batch = GPTQ.add_batch
    calls = {"n": 0}

    def _flaky(self, inp, out):
        # Second calibration batch of the first group: hooks are live and the
        # group's statistics are half collected, but nothing is solved yet.
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("statistics failed")
        return real_add_batch(self, inp, out)

    with patch.object(GPTQ, "add_batch", _flaky):
        with pytest.raises(RuntimeError, match="statistics failed"):
            driver.run_gptq_family(model, _gptq_config(), _batches(), device="cpu", seqlen=4)
    _assert_clean(model, block0, progress)

    # The failure happened before any solve, so a retry on the same model
    # matches a run on an untouched copy, and leaves no duplicate hooks.
    driver.run_gptq_family(model, _gptq_config(), _batches(), device="cpu", seqlen=4)
    driver.run_gptq_family(reference, _gptq_config(), _batches(), device="cpu", seqlen=4)
    assert _hook_count(model) == 0
    expected = dict(reference.named_parameters())
    for name, param in model.named_parameters():
        assert torch.equal(param, expected[name]), name


def test_failure_inside_requant_forward(progress):
    model = _model()
    block0 = ModelAnalyzer(model).get_layers()[0]
    config = RTNConfig(
        bits=4,
        sym=True,
        group_size=-1,
        use_requant=True,
        requant=ReQuantHParams(num_sweeps=1, num_candidates=1),
        rotation=RotationConfig(enabled=False),
    )
    real_requant_layer = driver.requant_layer

    def _failing_requant_layer(layer, *args, **kwargs):
        # Fail inside requant_layer's own statistics forward.
        def _boom(*_a, **_k):
            raise RuntimeError("requant forward failed")

        layer.post_attention_layernorm.forward = _boom
        try:
            return real_requant_layer(layer, *args, **kwargs)
        finally:
            del layer.post_attention_layernorm.forward

    with patch.object(driver, "requant_layer", _failing_requant_layer):
        with pytest.raises(RuntimeError, match="requant forward failed"):
            driver.run_rtn(model, config, _batches(), device="cpu", seqlen=4)
    _assert_clean(model, block0, progress)


def test_eval_validates_before_touching_the_model():
    model = _model()
    with pytest.raises(ValueError, match="Not enough tokens"):
        get_hidden_states(model, torch.arange(3), seq_len=4, device=torch.device("cpu"))
    assert model.config.use_cache is True


def test_eval_restores_state_after_a_block_failure():
    model = _model()
    analyzer = ModelAnalyzer(model)
    block0 = analyzer.get_layers()[0]
    block1 = analyzer.get_layers()[1]

    def _boom(*_args, **_kwargs):
        raise RuntimeError("block failed")

    block1.forward = _boom
    with pytest.raises(RuntimeError, match="block failed"):
        get_hidden_states(model, torch.arange(8) % 32, seq_len=4, device=torch.device("cpu"))
    assert model.config.use_cache is True
    assert analyzer.get_layers()[0] is block0
    assert _hook_count(model) == 0
    del block1.forward
    hidden, _ = get_hidden_states(
        model, torch.arange(8) % 32, seq_len=4, device=torch.device("cpu")
    )
    assert hidden.shape == (2, 4, analyzer.hidden_size)


def test_requant_layer_removes_hooks_when_its_forward_fails():
    from auto_quant.kernels.quant_primitives import WeightQuantizer
    from auto_quant.kernels.requant import requant_layer

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)

        def forward(self, hidden, **_kwargs):
            self.proj(hidden)
            raise RuntimeError("block failed")

    block = _Block()
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=True)
    quantizer.find_params(block.proj.weight.data)
    args = type("Args", (), {"requant_sweeps": 1, "requant_candidates": 1})()
    with pytest.raises(RuntimeError, match="block failed"):
        requant_layer(
            block, {"proj": block.proj}, [["proj"]], 0, {"model.layers.0.proj": quantizer},
            {"model.layers.0.proj": block.proj.weight.data.clone()},
            torch.randn(2, 3, 4), None, None, None, args, torch.device("cpu"),
        )
    assert len(block.proj._forward_hooks) == 0
