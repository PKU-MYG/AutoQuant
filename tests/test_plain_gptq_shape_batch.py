"""Pure GPTQ batching must preserve weights without enabling ReQuant."""
import copy
from types import SimpleNamespace

import torch

from auto_quant.calibration.driver import _run_owned_fasterquant_parallel
from auto_quant.kernels.gptq import GPTQ
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.kernels.requant import gptq_phase1_supports_shape_batch


def check_plain_gptq_batch_matches_serial(sym, uncalibrated, device="cpu"):
    torch.manual_seed(417)
    items = []
    for i in range(3):
        wrapper = GPTQ(torch.nn.Linear(24, 12, bias=False).to(device))
        wrapper.quantizer = WeightQuantizer()
        wrapper.quantizer.configure(4, perchannel=True, sym=sym,
                                    clip_scale_search=True, grid=8)
        if not uncalibrated:
            x = torch.randn(2, 32, 24, device=device)
            x[..., 0] = 0  # Exercise dead-column handling.
            wrapper.add_batch(x, None)
        items.append((f'mlp.experts.{i}.up_proj', wrapper))
    serial = copy.deepcopy(items)
    for _, wrapper in serial:
        wrapper.fasterquant(blocksize=8)
    config = SimpleNamespace(group_size=-1, act_order=False, static_groups=False,
                             block_size=8, damp_percent=0.01, use_requant=False,
                             requant=SimpleNamespace(num_sweeps=4))
    _run_owned_fasterquant_parallel(
        [([name], {name: wrapper}) for name, wrapper in items],
        config=config, workers=3, device=torch.device(device))
    for (_, actual), (_, expected) in zip(items, serial):
        torch.testing.assert_close(actual.layer.weight, expected.layer.weight,
                                   rtol=0, atol=0)
        torch.testing.assert_close(actual.quantizer.scale, expected.quantizer.scale,
                                   rtol=0, atol=0)
        assert not hasattr(actual, '_pending_requant')
        assert actual.H is None


def test_unsupported_settings_fall_back():
    wrapper = GPTQ(torch.nn.Linear(8, 4, bias=False))
    assert not gptq_phase1_supports_shape_batch(wrapper, actorder=True)
    assert not gptq_phase1_supports_shape_batch(wrapper, groupsize=4)
    assert not gptq_phase1_supports_shape_batch(wrapper, static_groups=True)


def test_plain_gptq_batch_matches_serial():
    for sym in (True, False):
        for uncalibrated in (True, False):
            check_plain_gptq_batch_matches_serial(sym, uncalibrated)


if __name__ == '__main__':
    for sym in (True, False):
        for uncalibrated in (True, False):
            check_plain_gptq_batch_matches_serial(sym, uncalibrated)
    test_unsupported_settings_fall_back()
    print('PASS: 4 serial/batched cases and unsupported-setting fallback')
