"""Block replay contract shared by calibration and evaluation.

* Decoder blocks may return the hidden-state tensor itself (current
  transformers), a tuple starting with it, or an output object; replay must
  keep every sample of a batch, and reject a result of the wrong shape
  instead of broadcasting it into the activation bank.
* Per-layer-type kwargs of hybrid decoders are captured without moving or
  materializing any decoder block (streamed ``meta`` blocks stay ``meta``).

Runs on CPU; no download.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from auto_quant.calibration.driver import (
    _BlockContext,
    _block_layer_types,
    _build_block_context,
    _capture_block_inputs,
    _capture_per_type_kwargs,
    _forward_calibration_batches,
)
from auto_quant.modeling.analyzer import ModelAnalyzer
from test_hybrid_requant import _build


class _PlusOne(nn.Module):
    def __init__(self, form):
        super().__init__()
        self.form = form

    def forward(self, hidden, *args, **kwargs):
        out = hidden + 1
        if self.form == "tuple":
            return (out,)
        if self.form == "output":
            return SimpleNamespace(last_hidden_state=out)
        return out


class _FirstSample(nn.Module):
    """A buggy block that drops the batch dimension."""

    def forward(self, hidden, *args, **kwargs):
        return hidden[0]


@pytest.mark.parametrize("form", ["tensor", "tuple", "output"])
@pytest.mark.parametrize("n_windows,batch_size", [(2, 1), (2, 2), (5, 2)])
def test_replay_keeps_every_sample(form, n_windows, batch_size):
    bank = torch.arange(n_windows * 3 * 4, dtype=torch.float32).reshape(n_windows, 3, 4)
    expected = bank + 1
    ctx = _BlockContext((), {}, batch_size=batch_size)

    _forward_calibration_batches(
        _PlusOne(form), bank, range(n_windows), ctx, 0, torch.device("cpu"), update=True
    )

    assert torch.equal(bank, expected)


def test_replay_rejects_mis_shaped_block_output():
    bank = torch.zeros(2, 3, 4)
    ctx = _BlockContext((), {}, batch_size=2)
    with pytest.raises(ValueError, match="expected \\(2, 3, 4\\)"):
        _forward_calibration_batches(
            _FirstSample(), bank, range(2), ctx, 0, torch.device("cpu"), update=True
        )
    assert torch.equal(bank, torch.zeros(2, 3, 4))


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_multi_layer_replay_matches_model_forward(batch_size):
    """Unquantized block-wise replay of a tensor-returning hybrid stack is exact."""
    model = _build(n_layers=4, seed=5)
    analyzer = ModelAnalyzer(model)
    layers = analyzer.get_layers()
    generator = torch.Generator().manual_seed(3)
    ids = torch.randint(0, 32, (5, 6), generator=generator)
    batches = [ids[i : i + batch_size] for i in range(0, 5, batch_size)]

    final = {}
    handle = layers[-1].register_forward_hook(
        lambda _m, _a, out: final.setdefault("h", out.detach().clone())
    )
    with torch.no_grad():
        model.model.language_model(ids)
    handle.remove()

    dev = torch.device("cpu")
    bank, extra_args, kwargs = _capture_block_inputs(model, analyzer, batches, 6, dev)
    ctx = _build_block_context(model, analyzer, batches, dev, extra_args, kwargs)
    for i, layer in enumerate(layers):
        _forward_calibration_batches(layer, bank, range(5), ctx, i, dev, update=True)

    torch.testing.assert_close(bank, final["h"], rtol=0, atol=1e-6)
    # Distinct windows must stay distinct (the bug made them all equal).
    assert not torch.equal(bank[0], bank[1])


def test_per_type_capture_never_materializes_blocks():
    """Streamed (meta) decoder blocks stay on meta during kwarg discovery."""
    model = _build(n_layers=4, seed=7)
    for block in model.model.language_model.layers:
        block.to_empty(device="meta")
    analyzer = ModelAnalyzer(model)
    layer_types = _block_layer_types(analyzer)
    originals = list(analyzer.get_layers())

    per_type, shared, _ = _capture_per_type_kwargs(
        model, analyzer, torch.randint(0, 32, (1, 6)), torch.device("cpu"), layer_types
    )

    assert per_type["linear_attention"] is None
    assert per_type["full_attention"].shape == (1, 1, 6, 6)
    assert "position_embeddings" in shared
    layers = analyzer.get_layers()
    assert [id(block) for block in layers] == [id(block) for block in originals]
    assert all(p.is_meta for block in layers for p in block.parameters())


def test_capture_restores_block_and_placement_after_failure():
    model = _build(n_layers=2, seed=9)
    analyzer = ModelAnalyzer(model)
    block0 = analyzer.get_layers()[0]
    embed = model.model.language_model.embed_tokens
    calls = {"n": 0}

    def _boom(*_args, **_kwargs):
        calls["n"] += 1
        raise RuntimeError("embedding failed")

    embed.forward = _boom
    with pytest.raises(RuntimeError, match="embedding failed"):
        _capture_block_inputs(
            model, analyzer, [torch.randint(0, 32, (1, 4))], 4, torch.device("cpu")
        )
    assert calls["n"] == 1
    assert analyzer.get_layers()[0] is block0
    del embed.forward

    # The same model captures normally afterwards.
    bank, _, _ = _capture_block_inputs(
        model, analyzer, [torch.randint(0, 32, (2, 4))], 4, torch.device("cpu")
    )
    assert bank.shape == (2, 4, analyzer.hidden_size)
    assert analyzer.get_layers()[0] is block0


def test_rank_local_capture_holds_only_owned_windows():
    model = _build(n_layers=2, seed=11)
    analyzer = ModelAnalyzer(model)
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 32, (8, 4), generator=generator)
    batches = [ids[i : i + 3] for i in range(0, 8, 3)]
    dev = torch.device("cpu")
    full, full_args, full_kwargs = _capture_block_inputs(model, analyzer, batches, 4, dev)

    local, args, kwargs = _capture_block_inputs(
        model, analyzer, batches, 4, dev, sample_ids=range(2, 4)
    )
    assert local.shape == (2, 4, analyzer.hidden_size)
    assert torch.equal(local, full[2:4])
    assert args == full_args and kwargs.keys() == full_kwargs.keys()

    # An empty shard still captures the shared forward context.
    empty, _, empty_kwargs = _capture_block_inputs(
        model, analyzer, batches, 4, dev, sample_ids=[]
    )
    assert empty.shape == (0, 4, analyzer.hidden_size)
    assert empty_kwargs.keys() == full_kwargs.keys()
    with pytest.raises(ValueError, match="contiguous"):
        _capture_block_inputs(model, analyzer, batches, 4, dev, sample_ids=[0, 2])


def test_calibration_hessians_do_not_depend_on_batch_size():
    """With tensor-returning blocks, batch size must not change which windows
    later layers are calibrated on (the bug fed every window sample 0)."""
    from unittest.mock import patch

    from auto_quant import GPTQConfig
    from auto_quant.algorithms.transforms.rotation.config import RotationConfig
    from auto_quant.calibration import driver

    config = GPTQConfig(
        bits=4,
        sym=True,
        group_size=-1,
        act_order=False,
        clip_scale_search=False,
        rotation=RotationConfig(enabled=False),
    )
    generator = torch.Generator().manual_seed(13)
    ids = torch.randint(0, 32, (4, 4), generator=generator)

    def _hessians(batch_size):
        recorded = {}

        def _record(wrapper, _config, *, defer_requant=False, linear_name=""):
            # Skip the solve so every layer sees exact FP inputs.
            recorded[f"{id(wrapper.layer)}:{linear_name}"] = wrapper.H.clone()

        model = _build(n_layers=2, seed=17)
        batches = [ids[i : i + batch_size] for i in range(0, 4, batch_size)]
        with patch.object(driver, "_fasterquant", _record):
            driver.run_gptq_family(model, config, batches, device="cpu", seqlen=4)
        names = {id(m): n for n, m in model.named_modules()}
        return {
            f"{names[int(key.split(':')[0])]}": h for key, h in recorded.items()
        }

    one, two = _hessians(1), _hessians(2)
    assert one.keys() == two.keys() and one
    for name in one:
        torch.testing.assert_close(two[name], one[name], rtol=1e-4, atol=1e-6)
