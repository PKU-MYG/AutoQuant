"""Activation banks on the host: ordinary tensors whose memory asks for huge pages."""

import sys

import pytest
import torch

from auto_quant.calibration import driver
from auto_quant.config import QuantConfig, ReQuantHParams
from auto_quant.utils import host_memory
from auto_quant.utils.host_memory import host_bank

from test_requant_dir_comp_and_cross_layer import _make_tiny_model


def _mapping_flags(tensor):
    """``VmFlags`` of the mapping that holds the middle of ``tensor``."""
    at = tensor.data_ptr() + tensor.numel() * tensor.element_size() // 2
    inside = False
    with open("/proc/self/smaps") as maps:
        for line in maps:
            head = line.split(maxsplit=1)[0]
            if "-" in head and not head.endswith(":"):
                low, high = (int(value, 16) for value in head.split("-"))
                inside = low <= at < high
            elif inside and head == "VmFlags:":
                return line.split()[1:]
    raise AssertionError("no mapping holds the tensor")


@pytest.mark.parametrize("shape,dtype", (((3, 5, 7), torch.bfloat16), ((9, 1 << 21), torch.float32)))
def test_a_bank_is_an_ordinary_tensor(shape, dtype):
    bank = host_bank(shape, dtype)
    assert bank.shape == shape and bank.dtype == dtype and bank.device.type == "cpu"
    assert bank.is_contiguous() and not bank.is_pinned()
    values = torch.randn(shape).to(dtype)
    assert torch.equal(bank.copy_(values), values)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="transparent huge pages are a Linux feature")
def test_a_large_bank_asks_for_huge_pages_and_a_small_one_does_not():
    large = host_bank((1 << 25,), torch.uint8)
    if not host_memory._ask_for_huge_pages(large):
        pytest.skip("this kernel has no transparent huge pages")
    assert "hg" in _mapping_flags(large)
    asked = []
    original = host_memory._ask_for_huge_pages
    try:
        host_memory._ask_for_huge_pages = asked.append
        host_bank((1 << 10,), torch.uint8)
        assert not asked
        host_bank((1 << 25,), torch.uint8)
        assert len(asked) == 1
    finally:
        host_memory._ask_for_huge_pages = original


@pytest.mark.parametrize("case", ("another system", "no madvise", "refused"))
def test_a_bank_without_huge_pages_still_works(monkeypatch, case):
    class Library:
        def __init__(self, *_args, **_kwargs):
            if case == "refused":
                class Refuses:
                    def __call__(self, *_args):
                        return -1
                self.madvise = Refuses()

    if case == "another system":
        monkeypatch.setattr(host_memory.sys, "platform", "darwin")
    else:
        monkeypatch.setattr(host_memory.ctypes, "CDLL", Library)
        monkeypatch.setattr(host_memory.sys, "platform", "linux")
    assert not host_memory._ask_for_huge_pages(torch.empty(1 << 25, dtype=torch.uint8))
    assert torch.equal(host_bank((1 << 25,), torch.uint8).fill_(3), torch.full((1 << 25,), 3, dtype=torch.uint8))


def test_the_calibration_banks_are_host_banks(monkeypatch):
    model = _make_tiny_model(seed=3)
    batches = [torch.randint(0, 64, (2, 16)) for _ in range(3)]
    made = []

    def record(shape, dtype, device="cpu"):
        made.append((tuple(shape), dtype))
        return host_bank(shape, dtype, device)

    monkeypatch.setattr(driver, "host_bank", record)
    requant = ReQuantHParams(num_sweeps=1, strategy="parallel_greedy", mismatch="paired")
    config = QuantConfig(algorithm="rtn", bits=3, group_size=16, sym=True, use_requant=True, requant=requant)
    with torch.no_grad():
        driver.run_rtn(model, config, batches, device="cpu", seqlen=16)
    hidden = model.config.hidden_size
    assert made == [((6, 16, hidden), next(model.parameters()).dtype)] * 2  # student and teacher
