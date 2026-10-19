"""Group-wise quantizers keep one (scale, zero) per column group.

Grouped GPTQ / GPTAQ / RTN used to store weight-sized fp32 ``scale`` and
``zero`` and the int4 packer copied the expanded scale, so a packed grouped
matrix was larger than its bf16 weight. Metadata is now compact
(``[out, n_groups]`` plus ``g_idx`` for act-order groups) in memory, in
checkpoints, in EP sync and in int4 packs, while older per-element
quantizers and packs still load.

Runs on CPU; no download.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from auto_quant import GPTQConfig, RTNConfig
from auto_quant.algorithms.transforms.rotation.config import RotationConfig
from auto_quant.calibration.driver import run_gptq_family, run_rtn
from auto_quant.export.int4_pack import (
    dequant_linear_entry,
    entry_from_dict,
    entry_to_dict,
    pack_linear_weight,
)
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import _recover_w_int
from auto_quant.utils.distributed import ensure_quantizer_sync_buffers_
from test_hybrid_requant import _build


def _tensor_bytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def _grouped_gptq(rows, cols, groupsize, *, sym=True, actorder=False, seed=0):
    generator = torch.Generator().manual_seed(seed)
    layer = nn.Linear(cols, rows, bias=False)
    layer.weight.data = torch.randn(rows, cols, generator=generator).to(torch.bfloat16).float()
    wrapper = GPTQ(layer)
    energy = torch.linspace(0.5, 3.0, cols)[torch.randperm(cols, generator=generator)]
    wrapper.add_batch(torch.randn(1, 4 * cols, cols, generator=generator) * energy, None)
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=sym)
    wrapper.quantizer = quantizer
    wrapper.fasterquant(groupsize=groupsize, actorder=actorder)
    return layer.weight.data.to(torch.bfloat16), wrapper.quantizer


def test_grouped_int4_pack_is_smaller_than_bf16():
    weight, quantizer = _grouped_gptq(2, 128, 64)
    assert tuple(quantizer.scale.shape) == (2, 2)
    entry = pack_linear_weight(weight, quantizer)

    bf16_bytes = _tensor_bytes(weight)
    payload = _tensor_bytes(entry.packed, entry.scale, entry.zero, entry.g_idx)
    assert bf16_bytes == 512
    assert payload == 128 + 8  # nibbles + bf16 [2, 2] scales; no symmetric zeros
    assert bf16_bytes / payload > 3.7
    # In-memory metadata: two fp32 [2, 2] tensors instead of two [2, 128].
    assert _tensor_bytes(quantizer.scale, quantizer.zero) == 32


@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
def test_act_order_groups_round_trip_through_pack(sym):
    weight, quantizer = _grouped_gptq(4, 128, 32, sym=sym, actorder=True, seed=3)
    assert quantizer.g_idx is not None and quantizer.g_idx.shape == (128,)
    assert not torch.equal(quantizer.g_idx, torch.arange(128) // 32)
    entry = entry_from_dict(entry_to_dict(pack_linear_weight(weight, quantizer)))

    assert entry.group_size == 32 and entry.g_idx.dtype == torch.int32
    assert tuple(entry.scale.shape) == (4, 4)
    scale, zero = quantizer.expanded_params(128)
    codes = _recover_w_int(weight, quantizer)
    expected = (codes - zero) * scale.to(torch.bfloat16).float()
    assert torch.equal(dequant_linear_entry(entry, dtype=torch.float32), expected)


def _legacy_per_element(quantizer, columns):
    """What group-wise quantizers looked like before the compact layout."""
    legacy = copy.deepcopy(quantizer)
    legacy.scale, legacy.zero = quantizer.expanded_params(columns)
    del legacy._buffers["g_idx"]  # unpickled objects from older releases
    return legacy


def test_legacy_contiguous_per_element_quantizer_is_compacted_on_pack():
    weight = torch.randn(8, 64, generator=torch.Generator().manual_seed(5))
    quantizer = WeightQuantizer()
    quantizer.configure(4, perchannel=True, sym=False, weight_groupsize=16)
    quantizer.find_params(weight)
    fake_quant, _, _ = quantizer.fake_quantize(weight)
    legacy = _legacy_per_element(quantizer, 64)

    legacy_fq, _, _ = legacy.fake_quantize(weight)
    assert torch.equal(legacy_fq, fake_quant)
    entry = pack_linear_weight(fake_quant, legacy)
    assert entry.group_size == 16 and tuple(entry.scale.shape) == (8, 4)
    assert torch.equal(
        dequant_linear_entry(entry, dtype=torch.float32),
        dequant_linear_entry(pack_linear_weight(fake_quant, quantizer), dtype=torch.float32),
    )


def test_legacy_act_order_per_element_quantizer_packs_per_element():
    weight, quantizer = _grouped_gptq(4, 64, 16, actorder=True, seed=9)
    legacy = _legacy_per_element(quantizer, 64)
    entry = pack_linear_weight(weight, legacy)
    # Non-contiguous groups cannot be recovered without g_idx: keep the layout.
    assert entry.group_size is None and tuple(entry.scale.shape) == (4, 64)
    assert torch.equal(
        dequant_linear_entry(entry, dtype=torch.float32),
        dequant_linear_entry(pack_linear_weight(weight, quantizer), dtype=torch.float32),
    )


def test_legacy_int4_entry_dicts_still_dequantize():
    weight, quantizer = _grouped_gptq(4, 64, 16, seed=11)
    entry = pack_linear_weight(weight, quantizer)
    scale, _ = quantizer.expanded_params(64)
    legacy = entry_to_dict(entry)
    legacy.pop("group_size")
    legacy["scale"] = scale.to(torch.bfloat16)  # old packs stored [out, in]
    assert torch.equal(
        dequant_linear_entry(entry_from_dict(legacy), dtype=torch.float32),
        dequant_linear_entry(entry, dtype=torch.float32),
    )


def _quantizer_bytes(quantizers):
    return sum(
        _tensor_bytes(q.scale, q.zero, getattr(q, "g_idx", None)) for q in quantizers.values()
    )


@pytest.mark.parametrize("n_layers", [1, 3])
def test_run_level_metadata_scales_with_groups_not_weights(n_layers):
    model = _build(n_layers=n_layers, seed=21)
    config = GPTQConfig(
        bits=4,
        sym=True,
        group_size=4,
        act_order=False,
        clip_scale_search=False,
        rotation=RotationConfig(enabled=False),
    )
    batches = [torch.randint(0, 32, (1, 4), generator=torch.Generator().manual_seed(2))]
    quantizers = run_gptq_family(model, config, batches, device="cpu", seqlen=4)

    weights = {
        name.replace("model.language_model.", "model.").removesuffix(".weight"): p
        for name, p in model.named_parameters()
    }
    groups = sum(
        weights[key].shape[0] * -(-weights[key].shape[1] // 4) for key in quantizers
    )
    assert _quantizer_bytes(quantizers) == 8 * groups  # fp32 scale + zero per group


def test_grouped_rtn_quantizers_are_compact():
    model = _build(n_layers=1, seed=21)
    config = RTNConfig(bits=4, sym=False, group_size=4, rotation=RotationConfig(enabled=False))
    quantizers = run_rtn(model, config, device="cpu", seqlen=4)
    for quantizer in quantizers.values():
        assert quantizer.scale.dim() == 2 and quantizer.g_idx is None


def test_ep_receivers_allocate_the_compact_layout():
    weight = torch.zeros(6, 10)
    receiver = WeightQuantizer()
    receiver.configure(4, perchannel=True, sym=True, weight_groupsize=4)
    ensure_quantizer_sync_buffers_(receiver, weight)
    assert tuple(receiver.scale.shape) == (6, 3) and receiver.g_idx is None

    receiver.g_idx = torch.zeros(1, dtype=torch.long)  # act-order placeholder
    ensure_quantizer_sync_buffers_(receiver, weight)
    assert tuple(receiver.g_idx.shape) == (10,)
