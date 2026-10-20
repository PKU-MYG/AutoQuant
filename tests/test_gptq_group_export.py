"""Grouped GPTQ-family solves must export every group's scale / zero point.

With ``group_size > 0`` the GPTQ kernels refit (or, with static groups, swap)
the quantizer for each column group. The quantizer recorded for export must
carry the parameters of *all* groups in the compact ``[out, n_groups]``
layout, with a column -> group map (``g_idx``) for dynamic act-order groups,
so int4 packing reproduces each group's weights in the original column order.

Pack tolerance: the packed format stores scales in bfloat16, so dequantized
weights may differ from the fake-quant weights by the bf16 scale rounding
(relative ``2**-8``); integer codes and zero points must be exact.

Runs on CPU; no download.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from auto_quant import GPTAQConfig, GPTQConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration.driver import run_gptq_family
from auto_quant.config import ReQuantHParams
from auto_quant.export.int4_pack import (
    dequant_linear_entry,
    entry_from_dict,
    entry_to_dict,
    pack_linear_weight,
)
from auto_quant.kernels.gptaq import GPTAQ
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import GPTQReQuant, _recover_w_int
from auto_quant.modeling.analyzer import ModelAnalyzer
from test_hybrid_requant import _build

GROUPSIZE = 4
BF16_SCALE_RTOL = 2**-8


def _grouped_weight(rows=3, cols=16, seed=0):
    """Weight whose column groups have very different ranges."""
    generator = torch.Generator().manual_seed(seed)
    group_ranges = torch.tensor([0.01, 1.0, 10.0, 0.1])
    col_scale = group_ranges.repeat_interleave(cols // len(group_ranges))
    return torch.randn(rows, cols, generator=generator) * col_scale


def _calibration_inputs(cols=16, tokens=64, seed=1):
    generator = torch.Generator().manual_seed(seed)
    # Distinct per-column energy -> a non-trivial act-order permutation.
    col_energy = torch.linspace(0.5, 3.0, cols)[torch.randperm(cols, generator=generator)]
    return torch.randn(1, tokens, cols, generator=generator) * col_energy


def _solve(kind, *, sym, actorder, static_groups, groupsize=GROUPSIZE):
    torch.manual_seed(0)
    layer = nn.Linear(16, 3, bias=False)
    layer.weight.data = _grouped_weight()
    inputs = _calibration_inputs()
    if kind == "gptq":
        wrapper = GPTQ(layer)
    elif kind == "gptaq":
        wrapper = GPTAQ(layer)
        wrapper.fp_inp = [(inputs * 1.01).reshape(-1, 16).t()]
    else:
        wrapper = GPTQReQuant(layer, use_dxxt=False, use_phase1_dxxt=False)
    wrapper.add_batch(inputs, None)
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=sym)
    wrapper.quantizer = quantizer
    common = dict(groupsize=groupsize, actorder=actorder, static_groups=static_groups)
    if kind == "gptq+requant":
        wrapper.fasterquant(**common, requant_sweeps=1, requant_candidates=2)
    else:
        wrapper.fasterquant(**common)
    return layer.weight.data.clone(), wrapper.quantizer


def _assert_exports_every_group(weight, quantizer, groupsize=GROUPSIZE, *, act_order_map=None):
    n_groups = -(-weight.shape[1] // groupsize)
    assert tuple(quantizer.scale.shape) == (weight.shape[0], n_groups)
    assert tuple(quantizer.zero.shape) == (weight.shape[0], n_groups)
    assert quantizer.weight_groupsize == groupsize
    if act_order_map is not None:
        assert (quantizer.g_idx is not None) == act_order_map
    scale, zero = quantizer.expanded_params(weight.shape[1])

    # Full-precision metadata reproduces the fake-quant weight exactly.
    codes = _recover_w_int(weight, quantizer)
    zero = zero.float()
    exact = (codes - zero) * scale.float()
    assert torch.allclose(exact, weight.float(), rtol=1e-6, atol=1e-7)

    # The packed entry differs only by bf16 scale storage.
    entry = pack_linear_weight(weight, quantizer)
    assert entry.group_size == groupsize
    assert tuple(entry.scale.shape) == (weight.shape[0], n_groups)
    unpacked = dequant_linear_entry(entry, dtype=torch.float32)
    stored_scale = scale.to(torch.bfloat16).float()
    assert torch.equal(unpacked, (codes - zero) * stored_scale)
    error = (unpacked - weight.float()).abs()
    assert bool((error <= BF16_SCALE_RTOL * weight.float().abs() + 1e-8).all()), (
        f"max pack error {error.max().item():.4g}"
    )


@pytest.mark.parametrize("kind", ["gptq", "gptaq", "gptq+requant"])
@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
@pytest.mark.parametrize(
    "actorder,static_groups",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["dynamic", "actorder", "static", "static-actorder"],
)
def test_grouped_solve_exports_every_group(kind, sym, actorder, static_groups):
    weight, quantizer = _solve(kind, sym=sym, actorder=actorder, static_groups=static_groups)
    _assert_exports_every_group(
        weight, quantizer, act_order_map=actorder and not static_groups
    )


@pytest.mark.parametrize("kind", ["gptq", "gptaq", "gptq+requant"])
@pytest.mark.parametrize("groupsize", [1, GROUPSIZE, 16], ids=["g1", "g4", "full-width"])
@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
@pytest.mark.parametrize(
    "actorder,static_groups",
    [(True, False), (True, True), (False, False)],
    ids=["dynamic-actorder", "static-actorder", "no-actorder"],
)
def test_group_size_edge_cases_keep_the_column_map(kind, groupsize, sym, actorder, static_groups):
    """``group_size=1`` + dynamic act-order: compact metadata as wide as the weight (N5).

    Its ``g_idx`` used to be ignored because the scale width equals the input
    width (the legacy per-element shape): scales were applied in group order
    and int4 packing rejected every weight.
    """
    weight, quantizer = _solve(
        kind, sym=sym, actorder=actorder, static_groups=static_groups, groupsize=groupsize
    )
    columns = weight.shape[1]
    assert tuple(quantizer.scale.shape) == (weight.shape[0], columns // groupsize)
    dynamic = actorder and not static_groups
    assert (quantizer.g_idx is not None) == dynamic
    index = quantizer.g_idx if dynamic else torch.arange(columns) // groupsize
    if dynamic and groupsize < columns:
        assert not torch.equal(index, torch.arange(columns) // groupsize)  # a real permutation

    # Compute and code recovery use each column's own group.
    scale, zero = quantizer.expanded_params(columns)  # [out, 1] stays broadcastable
    assert torch.equal(scale.expand_as(weight), quantizer.scale[:, index])
    assert torch.equal(zero.expand_as(weight), quantizer.zero[:, index])
    codes = _recover_w_int(weight, quantizer)
    assert torch.allclose((codes - zero.float()) * scale.float(), weight.float(), rtol=1e-6, atol=1e-7)
    assert torch.equal(quantizer.quantize(weight), weight)

    # Pack -> serialize -> dequantize keeps the codes; only the bf16 scale storage differs.
    entry = entry_from_dict(entry_to_dict(pack_linear_weight(weight, quantizer)))
    unpacked = dequant_linear_entry(entry, dtype=torch.float32)
    assert torch.equal(unpacked, (codes - zero.float()) * scale.to(torch.bfloat16).float())


def test_group_index_rejects_a_column_map_of_another_width():
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=True, weight_groupsize=1)
    quantizer.scale = torch.ones(3, 8)
    quantizer.zero = torch.zeros(3, 8)
    quantizer.g_idx = torch.arange(8).flip(0)
    assert torch.equal(quantizer.group_index(8), torch.arange(8).flip(0))
    with pytest.raises(ValueError, match="maps 8 columns, the weight has 6"):
        quantizer.group_index(6)


def test_legacy_per_element_metadata_without_a_column_map_is_read_as_is():
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=True, weight_groupsize=4)
    quantizer.scale = torch.rand(3, 8) + 0.5  # per-element layout, no g_idx
    quantizer.zero = torch.zeros(3, 8)
    assert quantizer.group_index(8) is None
    assert torch.equal(quantizer.expanded_params(8)[0], quantizer.scale)


def test_review_example_round_trips():
    """``[0.1, 0.2, 8, 16]`` with groupsize 2 used to pack the first group as zeros."""
    layer = nn.Linear(4, 1, bias=False)
    layer.weight.data = torch.tensor([[0.1, 0.2, 8.0, 16.0]])
    wrapper = GPTQ(layer)
    wrapper.H = torch.eye(4)
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=True)
    wrapper.quantizer = quantizer
    wrapper.fasterquant(groupsize=2)
    weight = layer.weight.data
    _assert_exports_every_group(weight, wrapper.quantizer, groupsize=2)
    unpacked = dequant_linear_entry(
        pack_linear_weight(weight, wrapper.quantizer), dtype=torch.float32
    )
    assert unpacked[0, :2].abs().min().item() > 0.1


def _block_linears(model):
    analyzer = ModelAnalyzer(model)
    out = {}
    for layer_idx, block in enumerate(analyzer.get_layers()):
        for name, module in analyzer.find_block_linears(block).items():
            out[f"model.layers.{layer_idx}.{name}"] = module
    return out


def _grouped_config(algorithm, *, sym, act_order, static_groups, use_requant=False):
    config_cls = GPTAQConfig if algorithm == "gptaq" else GPTQConfig
    return config_cls(
        bits=4,
        sym=sym,
        group_size=GROUPSIZE,
        act_order=act_order,
        static_groups=static_groups,
        clip_scale_search=False,
        use_requant=use_requant,
        requant=ReQuantHParams(num_sweeps=1, num_candidates=2),
        rotation=RotationConfig(enabled=False),
    )


@pytest.mark.parametrize(
    "algorithm,use_requant", [("gptq", False), ("gptaq", False), ("gptq", True)]
)
@pytest.mark.parametrize(
    "sym,act_order,static_groups",
    [(True, False, False), (False, True, False), (True, True, True), (False, False, True)],
    ids=["sym-dynamic", "asym-actorder", "sym-static-actorder", "asym-static"],
)
def test_driver_records_complete_group_metadata(
    algorithm, use_requant, sym, act_order, static_groups
):
    model = _build(T=4, n_layers=1, seed=23)
    generator = torch.Generator().manual_seed(29)
    batches = [torch.randint(0, 32, (1, 4), generator=generator) for _ in range(4)]
    config = _grouped_config(
        algorithm,
        sym=sym,
        act_order=act_order,
        static_groups=static_groups,
        use_requant=use_requant,
    )
    quantizers = run_gptq_family(model, config, batches, device="cpu", seqlen=4)

    linears = _block_linears(model)
    assert quantizers
    for key, quantizer in quantizers.items():
        _assert_exports_every_group(linears[key].weight.data, quantizer)


def test_ungrouped_quantizers_keep_per_channel_layout():
    """``group_size=-1`` keeps the compact ``[out, 1]`` quantizer state."""
    model = _build(T=4, n_layers=1, seed=23)
    config = copy.deepcopy(
        _grouped_config("gptq", sym=True, act_order=False, static_groups=False)
    )
    config.group_size = -1
    quantizers = run_gptq_family(
        model, config, [torch.randint(0, 32, (1, 4))], device="cpu", seqlen=4
    )
    linears = _block_linears(model)
    for key, quantizer in quantizers.items():
        assert tuple(quantizer.scale.shape) == (linears[key].weight.shape[0], 1)
        pack_linear_weight(linears[key].weight.data, quantizer)
