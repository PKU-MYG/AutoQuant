"""Hub dataset revisions and concurrent builders of derived eval caches.

* Hub eval texts are loaded at the commit their (pinned) revision resolves
  to, and that commit keys the token-encoding cache: a branch that moves
  invalidates the entry. Without a resolvable commit, entries are validated
  by text content. Pins also reach calibration loads.
* Concurrent builders of one cache entry compute it once: later builders
  wait on the entry's build lock and load the published result; a crashed
  builder releases the lock.

Runs on CPU with stub tokenizers / datasets and temporary directories; the
HF hub is never contacted.
"""

from __future__ import annotations

import multiprocessing
import threading
import time
from pathlib import Path

import pytest
import torch

import eval.data as data
import eval.kl as kl
from auto_quant.calibration import text_data
from eval import cache_store
from test_eval_cache_identity import _Tokenizer
from test_hybrid_requant import _build

SHA1, SHA2 = "1" * 40, "2" * 40


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Hub-only dataset resolution with a controllable commit and recorded loads."""
    monkeypatch.setenv("AUTOQUANT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("AUTOQUANT_DATA_ROOT", str(tmp_path / "unset"))
    monkeypatch.delenv("AUTOQUANT_DATASET_REVISIONS", raising=False)
    state = {"commit": SHA1, "texts": ["first text"], "loads": [], "resolved": []}

    def _resolve(repo, revision=None):
        state["resolved"].append((repo, revision))
        return state["commit"]

    def _load_dataset(path, config=None, **kwargs):
        state["loads"].append((path, config, kwargs.get("revision"), kwargs.get("split")))
        return {"text": list(state["texts"])}

    monkeypatch.setattr(text_data, "resolve_hub_revision", _resolve)
    monkeypatch.setattr(text_data, "load_dataset", _load_dataset)
    return state


def test_revision_pins_are_parsed_and_validated():
    pins = text_data.dataset_revision_pins(" wikitext2 = v1.0 ,ultrachat_2k=" + SHA1)
    assert pins == {"wikitext2": "v1.0", "ultrachat_2k": SHA1}
    for bad in ("wikitext2", "unknown=v1", "wikitext2="):
        with pytest.raises(ValueError, match="AUTOQUANT_DATASET_REVISIONS"):
            text_data.dataset_revision_pins(bad)


def test_hub_texts_load_at_the_resolved_commit(hub):
    tokenizer = _Tokenizer("/m/Tok", 32, [1, 2, 3])
    data.get_test_encoding(tokenizer, "wikitext2")
    assert hub["loads"] == [("Salesforce/wikitext", "wikitext-2-raw-v1", SHA1, "test")]


def test_moved_branch_invalidates_the_encoding(hub):
    tokenizer = _Tokenizer("/m/Tok", 32, [1, 2, 3])
    data.get_test_encoding(tokenizer, "wikitext2")
    data.get_test_encoding(tokenizer, "wikitext2")
    assert len(hub["loads"]) == 1
    hub["commit"] = SHA2  # ``main`` now names another commit
    data.get_test_encoding(tokenizer, "wikitext2")
    assert [load[2] for load in hub["loads"]] == [SHA1, SHA2]


def test_pinned_revision_is_requested_and_keys_the_entry(hub, monkeypatch):
    tokenizer = _Tokenizer("/m/Tok", 32, [1, 2, 3])
    monkeypatch.setenv("AUTOQUANT_DATASET_REVISIONS", "wikitext2=v1.0")
    data.get_test_encoding(tokenizer, "wikitext2")
    assert hub["resolved"][-1] == ("Salesforce/wikitext", "v1.0")
    source = text_data.dataset_source("wikitext2")
    assert source["revision"] == "v1.0" and source["commit"] == SHA1


def test_unresolvable_revision_validates_by_content(hub):
    hub["commit"] = None
    calls = []

    class _Counting(_Tokenizer):
        def __call__(self, text, return_tensors=None):
            calls.append(text)
            return super().__call__(text, return_tensors)

    def _encoded(text):  # (probe strings of the tokenizer fingerprint excluded)
        return sum(call == text for call in calls)

    tokenizer = _Counting("/m/Tok", 32, [1, 2, 3])
    data.get_test_encoding(tokenizer, "wikitext2")
    data.get_test_encoding(tokenizer, "wikitext2")
    assert len(hub["loads"]) == 2  # texts are read to validate the entry...
    assert _encoded("first text") == 1  # ...but tokenized once
    hub["texts"] = ["other text"]
    data.get_test_encoding(tokenizer, "wikitext2")
    assert _encoded("other text") == 1  # changed content: rebuilt


def test_pins_reach_calibration_loads(hub, monkeypatch):
    monkeypatch.setenv("AUTOQUANT_DATASET_REVISIONS", f"wikitext2={SHA2}")
    text_data.get_dataset_texts(None, "wikitext2", "train")
    assert hub["loads"][-1][2] == SHA2


def test_cached_ref_resolves_branches_offline(tmp_path, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    refs = tmp_path / "datasets--Salesforce--wikitext" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text(SHA1 + "\n", encoding="utf-8")
    assert text_data.resolve_hub_revision("Salesforce/wikitext") == SHA1
    assert text_data.resolve_hub_revision("Salesforce/wikitext", SHA2) == SHA2  # a commit is final
    assert text_data.resolve_hub_revision("Salesforce/wikitext", "v9") is None


# -- concurrent builders ------------------------------------------------------


def _build_slowly(builds, value):
    def _build():
        builds.append(value)
        time.sleep(0.2)
        return torch.full((4,), float(value))

    return _build


def test_concurrent_builders_compute_once(tmp_path):
    path = tmp_path / "entry.pt"
    builds, results = [], []
    barrier = threading.Barrier(4)

    def _worker(value):
        barrier.wait(timeout=10)
        payload, _ = cache_store.load_or_build(
            path, fmt="v1", meta={"k": 1}, payload_key="x", build=_build_slowly(builds, value)
        )
        results.append(payload)

    threads = [threading.Thread(target=_worker, args=(v,)) for v in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(builds) == 1
    assert len(results) == 4 and all(torch.equal(r, results[0]) for r in results)


def test_a_failed_builder_releases_the_lock(tmp_path):
    path = tmp_path / "entry.pt"

    def _fail():
        raise RuntimeError("builder crashed")

    with pytest.raises(RuntimeError, match="builder crashed"):
        cache_store.load_or_build(path, fmt="v1", meta={}, payload_key="x", build=_fail)
    payload, loaded = cache_store.load_or_build(
        path, fmt="v1", meta={}, payload_key="x", build=lambda: torch.ones(2)
    )
    assert not loaded and torch.equal(payload, torch.ones(2))
    payload, loaded = cache_store.load_or_build(
        path, fmt="v1", meta={}, payload_key="x", build=lambda: torch.zeros(2)
    )
    assert loaded and torch.equal(payload, torch.ones(2))


def _process_builder(path, log, start):
    while time.time() < start:
        time.sleep(0.01)

    def _build():
        with open(log, "a", encoding="utf-8") as handle:
            handle.write("built\n")
        time.sleep(0.3)
        return torch.arange(3)

    payload, _ = cache_store.load_or_build(Path(path), fmt="v1", meta={}, payload_key="x", build=_build)
    assert torch.equal(payload, torch.arange(3))


def test_builders_in_separate_processes_compute_once(tmp_path):
    context = multiprocessing.get_context("spawn")
    log = tmp_path / "builds.log"
    start = time.time() + 2.0
    processes = [
        context.Process(target=_process_builder, args=(str(tmp_path / "entry.pt"), str(log), start))
        for _ in range(3)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
    assert [process.exitcode for process in processes] == [0, 0, 0]
    assert log.read_text(encoding="utf-8").splitlines() == ["built"]


def test_concurrent_reference_builds_share_one_computation(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOQUANT_CACHE_DIR", str(tmp_path / "cache"))
    computed = []
    real_hidden = kl.get_hidden_states

    def _counting(model, *args, **kwargs):
        computed.append(id(model))
        time.sleep(0.2)
        return real_hidden(model, *args, **kwargs)

    monkeypatch.setattr(kl, "get_hidden_states", _counting)
    ids = torch.randint(0, 32, (1, 12), generator=torch.Generator().manual_seed(2))
    tokenizer = _Tokenizer("/m/Tok", 32, [1, 2, 3])
    teachers = [_build(n_layers=2, seed=1) for _ in range(2)]  # identical content
    identity = kl.checkpoint_identity(teachers[0], identity="strict")
    barrier = threading.Barrier(2)
    results = []

    def _worker(model):
        barrier.wait(timeout=10)
        hidden, _ = kl.get_or_build_ref_cache(
            model,
            tokenizer,
            "wikitext2",
            seq_len=6,
            max_batches=None,
            device=torch.device("cpu"),
            input_ids=ids,
            identity=identity,
        )
        results.append(hidden)

    threads = [threading.Thread(target=_worker, args=(m,)) for m in teachers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(computed) == 1 and len(results) == 2
    assert torch.equal(results[0], results[1])
