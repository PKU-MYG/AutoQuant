"""Batches of host banks read ahead: every caller gets the rows it asked for, as they are at that moment."""
from __future__ import annotations

import pytest
import torch

from auto_quant.calibration import bank_reader, driver
from auto_quant.calibration.bank_reader import PREFETCH_ENV, BankReader
from auto_quant.utils import host_memory

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
ROWS, SHAPE = 11, (11, 64, 1024)


@pytest.fixture
def bank(monkeypatch):
    monkeypatch.setenv(host_memory.PIN_ENV, "1")
    monkeypatch.delenv(PREFETCH_ENV, raising=False)
    return _pinned()


def _pinned():
    return host_memory.host_bank(SHAPE, torch.float32, near="cuda").copy_(torch.randn(SHAPE))


def _batches(size=2):
    return [slice(first, min(first + size, ROWS)) for first in range(0, ROWS, size)]


def test_switch(monkeypatch):
    monkeypatch.delenv(PREFETCH_ENV, raising=False)
    assert BankReader.enabled()
    monkeypatch.setenv(PREFETCH_ENV, "0")
    assert not BankReader.enabled()
    monkeypatch.setenv(PREFETCH_ENV, "yes")
    with pytest.raises(ValueError, match=PREFETCH_ENV):
        BankReader.enabled()


@cuda
def test_a_pass_reads_ahead_and_gets_the_rows(bank):
    assert bank.is_pinned()
    reader, device = BankReader(), torch.device("cuda:0")
    for _ in range(3):
        for rows in _batches():
            batch = reader.read(bank, rows, device)
            assert batch.device == device and torch.equal(batch.cpu(), bank[rows])
            batch.zero_()  # a block may write into its input
        assert reader._banks[id(bank)].ahead is None, "nothing is left behind a pass"
    assert reader.hits == 3 * (len(_batches()) - 2), "the first two batches of a pass are not guessed"


@cuda
def test_a_device_without_an_index(bank):
    reader = BankReader()
    for rows in _batches():
        assert torch.equal(reader.read(bank, rows, torch.device("cuda")).cpu(), bank[rows])
    assert reader.hits == len(_batches()) - 2


@cuda
def test_the_rows_on_their_way_outlive_their_bank(bank):
    reader, device, gone = BankReader(), torch.device("cuda:0"), _pinned()
    for rows in _batches()[:2]:
        reader.read(gone, rows, device)
    travelling = reader._banks[id(gone)].ahead.source.data_ptr()
    del gone
    reader.read(bank, slice(0, 2), device)
    assert travelling in [source.data_ptr() for source, _copied in reader._under_way], "not unlocked or used again below a copy"
    for rows in _batches()[:2]:
        reader.read(bank, rows, device)
    reader.close()
    assert not reader._banks and not reader._under_way


@cuda
def test_wrong_guesses_and_two_banks(bank):
    reader, device = BankReader(), torch.device("cuda:0")
    other = bank.neg().pin_memory()
    order = [(0, 2), (2, 4), (4, 6), (3, 5), (5, 7), (0, 2), (2, 4), (4, 7), (7, 9), (9, 11), (0, 11), (0, 1), (1, 2), (2, 3)]
    for first, stop in order:
        for source in (bank, other):
            assert torch.equal(reader.read(source, slice(first, stop), device).cpu(), source[first:stop])
    assert reader.hits > 0


@cuda
def test_rows_written_since_are_read_again(bank):
    reader, device = BankReader(), torch.device("cuda:0")
    for rows in (slice(0, 2), slice(2, 4)):
        reader.read(bank, rows, device)
    reader.written(bank, slice(2, 4))  # not the rows on their way
    assert reader._banks[id(bank)].ahead is not None
    reader.written(bank, slice(5, 6))
    bank[5].fill_(7.0)
    assert reader._banks[id(bank)].ahead is None
    assert torch.equal(reader.read(bank, slice(4, 6), device).cpu(), bank[4:6])
    assert reader.hits == 0


@cuda
def test_nothing_is_fetched_from_ordinary_memory_when_switched_off_or_where_room_is_scarce(bank, monkeypatch):
    device = torch.device("cuda:0")

    def hits(source):
        reader = BankReader()
        for rows in _batches():
            assert torch.equal(reader.read(source, rows, device).cpu(), source[rows])
        return reader.hits

    assert hits(bank) > 0
    assert hits(torch.randn(SHAPE)) == 0
    with monkeypatch.context() as patch:
        patch.setenv(PREFETCH_ENV, "0")
        assert hits(bank) == 0
    monkeypatch.setattr(bank_reader, "_room_for", lambda *_: False)
    assert hits(bank) == 0


@cuda
def test_an_updating_pass_of_the_driver(bank, monkeypatch):
    """``_forward_bank_batch(update=True)`` writes the rows it has read while the next ones travel."""
    reader, device = BankReader(), torch.device("cuda:0")
    monkeypatch.setattr(driver, "_BANK_READER", reader)

    class Context:
        def resized(self, *_):
            return (), {}

    layer = torch.nn.Linear(1024, 1024, bias=False, device=device)
    want = torch.cat([layer(bank[rows].to(device)).cpu() for rows in _batches()]).detach()
    with torch.no_grad():
        for rows in _batches():
            driver._forward_bank_batch(layer, bank, list(range(rows.start, rows.stop)), Context(), 0, device, update=True)
    assert torch.equal(bank, want) and reader.hits == len(_batches()) - 2
