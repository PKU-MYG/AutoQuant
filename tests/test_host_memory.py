"""Activation banks on the host: page-locked memory, or ordinary tensors whose memory asks for huge pages."""

import contextlib
import gc
import sys
from types import SimpleNamespace

import pytest
import torch

from auto_quant.algorithms.transforms.rotation import RotationConfig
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
def test_a_bank_is_an_ordinary_tensor(shape, dtype, monkeypatch):
    monkeypatch.setenv(host_memory.PIN_ENV, "0")
    bank = host_bank(shape, dtype)
    assert bank.shape == shape and bank.dtype == dtype and bank.device.type == "cpu"
    assert bank.is_contiguous() and not bank.is_pinned()
    values = torch.randn(shape).to(dtype)
    assert torch.equal(bank.copy_(values), values)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="transparent huge pages are a Linux feature")
def test_a_large_bank_asks_for_huge_pages_and_a_small_one_does_not(monkeypatch):
    monkeypatch.setenv(host_memory.PIN_ENV, "0")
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


@pytest.fixture
def pool(monkeypatch):
    """A host with 100 GiB, 60 of them available, and cards; sizes of the memory page-locked and unlocked, and for which card."""
    log = SimpleNamespace(new=[], back=[], cards=[], available=60 << 30, refuse=False)
    locked = {}

    def register(address, size, flags):
        assert flags == 1 and address not in locked
        if log.refuse:
            return 2
        log.new.append(size)
        locked[address] = size
        return 0

    @contextlib.contextmanager
    def device(which):
        log.cards.append(str(which))
        yield

    runtime = SimpleNamespace(
        cudaHostRegister=register, cudaHostUnregister=lambda address: log.back.append(locked.pop(address)),
        cudaError=SimpleNamespace(success=0),
    )
    monkeypatch.delenv(host_memory.PIN_ENV, raising=False)
    monkeypatch.setattr(host_memory, "_POOL", host_memory._PinnedPool())
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(host_memory, "_memory", lambda: (100 << 30, log.available))
    yield log
    host_memory.release_unused()


def _bank(shape, dtype=torch.uint8, near="cuda:1"):
    return host_bank(shape, dtype, near=near)


linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux pins banks")
MIB = 1 << 20


@linux
def test_banks_are_page_locked_where_that_helps(pool, monkeypatch):
    bank = _bank((4, MIB), torch.bfloat16)
    assert bank.shape == (4, MIB) and bank.dtype == torch.bfloat16 and pool.new == [8 * MIB]
    assert pool.cards == ["cuda:1"], "locked in the context of the card that uses the bank, not of the current one"
    _bank((1 << 10,))
    _bank((4, MIB), near="cpu"), _bank((4, MIB), near=None)  # a run on the CPU copies nothing to a card
    assert host_memory._pinned((1 << 36,), torch.uint8, "cuda:1") is None  # 64 GiB: more than there is
    monkeypatch.setenv(host_memory.PIN_ENV, "0")
    _bank((4, MIB))
    assert pool.new == [8 * MIB]
    monkeypatch.setenv(host_memory.PIN_ENV, "yes")
    with pytest.raises(ValueError, match=host_memory.PIN_ENV):
        _bank((4, MIB))


@linux
def test_pinned_memory_is_used_again_once_nobody_holds_it(pool):
    first = _bank((3, MIB)).fill_(1)
    row = first[2]
    second = _bank((3, MIB)).fill_(2)
    assert len(pool.new) == 2
    address = first.data_ptr()
    del first
    third = _bank((3, MIB)).fill_(3)  # a row of the first is still alive
    assert len(pool.new) == 3 and (row == 1).all() and (second == 2).all()
    del row
    fourth = _bank((3 * MIB - 5,))
    assert fourth.data_ptr() == address and fourth.numel() == 3 * MIB - 5 and len(pool.new) == 3
    _bank((2, MIB))  # what is left is too large for it
    assert len(pool.new) == 4 and (third == 3).all() and not pool.back
    host_memory.release_unused()
    assert pool.back == [2 * MIB]
    second[0].fill_(4), third.fill_(5)
    del second
    assert pool.back == [2 * MIB, 3 * MIB], "unlocked with its last tensor"
    del third, fourth
    assert sorted(pool.back) == [2 * MIB, 3 * MIB, 3 * MIB, 3 * MIB] and set(pool.cards) == {"cuda:1"}


@linux
def test_a_failed_run_gives_its_memory_back(pool):
    def run():
        bank = _bank((3, MIB))
        raise RuntimeError(f"{bank.numel()} bytes")

    with pytest.raises(RuntimeError) as failure:
        try:
            run()
        finally:
            host_memory.release_unused()
    assert not pool.back, "the frames of the traceback still hold the bank"
    del failure
    gc.collect()
    assert pool.back == [3 * MIB]


@linux
def test_pinning_leaves_memory_to_others(pool, monkeypatch):
    pool.available = (25 << 30) + 16 * MIB
    _bank((16, MIB))
    assert pool.new == [16 * MIB]
    pool.available = 25 << 30
    kept = _bank((16, MIB))  # what is there already may be used
    assert pool.new == [16 * MIB] and not pool.back
    _bank((4, MIB))
    assert pool.new == [16 * MIB] and not pool.back
    del kept
    _bank((4, MIB))  # and is given back before new memory is refused
    assert pool.new == [16 * MIB] and pool.back == [16 * MIB]
    monkeypatch.setenv(host_memory.PIN_ENV, "1")
    _bank((4, MIB))
    assert pool.new == [16 * MIB, 4 * MIB]


@linux
def test_a_driver_that_refuses_gives_ordinary_memory(pool):
    pool.refuse = True
    values = torch.arange(1 << 21, dtype=torch.int32)
    assert torch.equal(_bank(values.shape, values.dtype).copy_(values), values)
    assert not host_memory._POOL._slabs and not pool.back


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_copies_through_pinned_banks(monkeypatch):
    monkeypatch.setenv(host_memory.PIN_ENV, "1")
    bank = host_bank((8, 1 << 20), torch.bfloat16, near="cuda")
    assert bank.is_pinned() and bank[2:4].is_pinned()
    values = torch.randn(2, 1 << 20, device="cuda", dtype=torch.bfloat16)
    bank[2:4].copy_(values)
    assert torch.equal(bank[2:4].to("cuda"), values)
    kept = host_memory.stored_copy(values, "cpu")
    assert kept.is_pinned() and torch.equal(kept.to("cuda"), values)
    large = host_bank(((3 << 26) + 17,), torch.uint8, near="cuda:0")  # touched by several threads
    assert large.is_pinned() and large[-1:].is_pinned()
    address = large.data_ptr()
    large.fill_(3)
    del large
    again = host_bank(((3 << 26) + 17,), torch.uint8, near="cuda:0")
    assert again.data_ptr() == address and torch.equal(again.to("cuda"), torch.full_like(again, 3).to("cuda"))
    host_memory.release_unused()
    assert not host_memory._POOL._slabs
    assert bank.is_pinned() and torch.equal(bank[2:4].to("cuda"), values), "a bank in use stays page-locked"
    runtime, unlocked = torch.cuda.cudart(), []
    unlock = runtime.cudaHostUnregister
    monkeypatch.setattr(torch.cuda, "cudart", lambda: SimpleNamespace(
        cudaHostUnregister=lambda address: unlocked.append(unlock(address))))
    del again, bank, kept
    assert [int(code) for code in unlocked] == [0, 0, 0]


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


class _Clock:
    """A clock that advances by ``page`` seconds with every page that is touched."""

    def __init__(self, pages):
        self.now, self.pages, self.touched = 100.0, iter(pages), []

    def perf_counter(self):
        return self.now

    monotonic = perf_counter

    def memset(self, address, _value, _count):
        self.touched.append(address)
        self.now += next(self.pages)


@pytest.mark.parametrize("pages,expected", [
    ([0.0005] * 64, 64),  # at hand
    ([0.0005] * 16 + [0.03] * 48, 40),  # the bank's 64 * 8 ms are used up in the fifth group of eight
    ([0.0005] * 8 + [0.08] * 56, 16),  # hopeless
], ids=["fast", "slow", "hopeless"])
def test_slow_huge_pages_are_given_up(monkeypatch, pages, expected):
    clock, advised = _Clock(pages), []

    class Library:
        def __init__(self, *_args, **_kwargs):
            self.madvise = type("Madvise", (), {"__call__": lambda _self, *args: advised.append(args) or 0})()

    monkeypatch.setattr(host_memory.sys, "platform", "linux")
    monkeypatch.setattr(host_memory.ctypes, "CDLL", Library)
    monkeypatch.setattr(host_memory.ctypes, "memset", clock.memset)
    monkeypatch.setattr(host_memory, "time", clock)
    monkeypatch.setattr(host_memory, "_paused_until", float("-inf"))
    huge = host_memory._HUGE_PAGE
    memory = torch.empty(65 * huge, dtype=torch.uint8)
    offset = -memory.data_ptr() % huge
    tensor = memory[offset : offset + 64 * huge]
    start, stop = tensor.data_ptr(), tensor.data_ptr() + 64 * huge
    assert host_memory._ask_for_huge_pages(tensor) == (expected == 64)
    assert clock.touched == list(range(start, start + expected * huge, huge))
    assert advised[0] == (start, stop - start, 14)
    if expected == 64:
        assert len(advised) == 1
        return
    assert advised[1:] == [(start + expected * huge, stop - start - expected * huge, 15)]
    # No other bank tries for a while.
    assert not host_memory._ask_for_huge_pages(tensor) and len(advised) == 2
    clock.now += host_memory._PAUSE
    clock.pages = iter([0.0005] * 64)
    assert host_memory._ask_for_huge_pages(tensor)


def test_the_calibration_banks_are_host_banks(monkeypatch):
    model = _make_tiny_model(seed=3)
    batches = [torch.randint(0, 64, (2, 16)) for _ in range(3)]
    made = []

    def record(shape, dtype, device="cpu", *, near):
        assert torch.device(near).type == "cpu"
        made.append((tuple(shape), dtype))
        return host_bank(shape, dtype, device, near=near)

    monkeypatch.setattr(driver, "host_bank", record)
    requant = ReQuantHParams(num_sweeps=1, strategy="parallel_greedy", mismatch="paired")
    config = QuantConfig(algorithm="rtn", bits=3, group_size=16, sym=True, use_requant=True, requant=requant,
                         rotation=RotationConfig(enabled=False))
    with torch.no_grad():
        driver.run_rtn(model, config, batches, device="cpu", seqlen=16)
    hidden = model.config.hidden_size
    assert made == [((6, 16, hidden), next(model.parameters()).dtype)] * 2  # student and teacher
