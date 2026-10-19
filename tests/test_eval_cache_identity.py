"""Derived eval caches: identity, publication and teacher fingerprints.

* Token-encoding caches are keyed and validated by tokenizer content and the
  dataset source, not by the tokenizer directory name (F3).
* Cache writers publish through unique temporary files, so concurrent writers
  of one key both succeed and readers see complete entries; unreadable
  entries are rebuilt (F9).
* Teacher identities hash every weight when no immutable file / revision
  identity exists; sampled digests are an explicit approximation (F12).

Runs on CPU with stub tokenizers and temporary directories; no download.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import eval.data as data
import eval.kl as kl
from auto_quant.calibration import text_data
from auto_quant.utils import atomic_io
from eval import cache_store


class _Encoding(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class _Tokenizer:
    """Stub with a name, chat template, vocabulary and a fixed encoding."""

    def __init__(self, name, vocab_size, ids):
        self.name_or_path = name
        self.chat_template = "{{ messages }}"
        self._vocab = {f"tok{i}": i for i in range(vocab_size)}
        self._ids = ids

    def get_vocab(self):
        return dict(self._vocab)

    def __len__(self):
        return len(self._vocab)

    def __call__(self, text, return_tensors=None):
        ids = torch.tensor([self._ids]) if return_tensors == "pt" else list(self._ids)
        return _Encoding(input_ids=ids)


HUB_COMMIT = "a" * 40


@pytest.fixture
def texts(monkeypatch, tmp_path):
    """Isolate the cache root, pin hub datasets to a fixed commit and count text loads."""
    monkeypatch.setenv("AUTOQUANT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("AUTOQUANT_DATA_ROOT", str(tmp_path / "unset"))
    monkeypatch.setattr(text_data, "resolve_hub_revision", lambda repo, revision=None: HUB_COMMIT)
    loads = []

    def _texts(tokenizer, dataset, split, datasets_root=None, revision=None):
        loads.append((dataset, datasets_root))
        return ["some text"]

    monkeypatch.setattr(data, "get_dataset_texts", _texts)
    return loads


def test_same_named_tokenizers_with_different_content_do_not_share(texts, tmp_path):
    first = _Tokenizer("/models/a/Tok", 32, [1, 2, 3, 4])
    second = _Tokenizer("/models/b/Tok", 33, [9, 8, 7, 6])
    assert data._tokenizer_cache_tag(first) == data._tokenizer_cache_tag(second)

    ids_first = data.get_test_encoding(first, "wikitext2")
    ids_second = data.get_test_encoding(second, "wikitext2")

    assert ids_first.tolist() == [[1, 2, 3, 4]]
    assert ids_second.tolist() == [[9, 8, 7, 6]]
    assert len(texts) == 2


def test_encoding_behaviour_change_invalidates_even_with_same_vocab(texts):
    """Same name, vocab size and template, different encodings -> rebuild."""
    data.get_test_encoding(_Tokenizer("/m/Tok", 32, [1, 2, 3, 4]), "wikitext2")
    ids = data.get_test_encoding(_Tokenizer("/m/Tok", 32, [5, 5, 5, 5]), "wikitext2")
    assert ids.tolist() == [[5, 5, 5, 5]]
    assert len(texts) == 2


def test_identical_tokenizer_copies_share_the_entry(texts):
    data.get_test_encoding(_Tokenizer("/fp/Tok", 32, [1, 2, 3]), "wikitext2")
    ids = data.get_test_encoding(_Tokenizer("/quant/Tok", 32, [1, 2, 3]), "wikitext2")
    assert ids.tolist() == [[1, 2, 3]]
    assert len(texts) == 1


def test_local_mirror_change_invalidates_entry(texts, tmp_path):
    root = tmp_path / "data"
    mirror = root / "datasets" / "wikitext"
    mirror.mkdir(parents=True)
    shard = mirror / "test.parquet"
    shard.write_bytes(b"v1")
    tokenizer = _Tokenizer("/m/Tok", 32, [1, 2, 3])

    data.get_test_encoding(tokenizer, "wikitext2", dataset_root=root)
    data.get_test_encoding(tokenizer, "wikitext2", dataset_root=root)
    assert len(texts) == 1
    shard.write_bytes(b"version-2")
    data.get_test_encoding(tokenizer, "wikitext2", dataset_root=root)
    assert len(texts) == 2


def test_legacy_or_unreadable_encoding_entries_are_rebuilt(texts, tmp_path):
    tokenizer = _Tokenizer("/m/Tok", 32, [4, 5, 6])
    data.get_test_encoding(tokenizer, "wikitext2")
    (entry,) = (tmp_path / "cache" / "eval_encodings").glob("*.pt")

    torch.save(torch.tensor([[0, 0, 0]]), entry)  # legacy raw tensor payload
    assert data.get_test_encoding(tokenizer, "wikitext2").tolist() == [[4, 5, 6]]
    entry.write_bytes(b"\x00 not a torch file")
    assert data.get_test_encoding(tokenizer, "wikitext2").tolist() == [[4, 5, 6]]
    assert len(texts) == 3
    assert torch.load(entry, weights_only=True)["format"] == data._ENCODING_CACHE_FORMAT


def test_concurrent_writers_of_one_key_both_publish(tmp_path, monkeypatch):
    path = tmp_path / "ref_logits" / "entry.cache"
    meta = {"checkpoint": "x"}
    barrier = threading.Barrier(2)
    real_replace = os.replace
    errors = []

    def _replace_after_both_wrote(src, dst):
        barrier.wait(timeout=10)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _replace_after_both_wrote)

    def _writer(value):
        try:
            kl._save_cache_entry(path, meta, "hidden", torch.full((4,), float(value)))
        except Exception as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(v,)) for v in (1, 2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    loaded = kl._load_cache_entry(path, meta, "hidden")
    assert loaded is not None and loaded.unique().numel() == 1
    assert sorted(p.name for p in path.parent.iterdir()) == ["entry.cache"]


def test_interrupted_write_publishes_nothing_and_cleans_up(tmp_path):
    class _Unpicklable:
        def __reduce__(self):
            raise RuntimeError("serialization failed")

    path = tmp_path / "entry.pt"
    with pytest.raises(RuntimeError, match="serialization failed"):
        atomic_io.atomic_torch_save({"payload": _Unpicklable()}, path)
    assert list(tmp_path.iterdir()) == []


def test_published_files_keep_the_umask_mode(tmp_path):
    path = atomic_io.atomic_torch_save({"x": 1}, tmp_path / "entry.pt")
    assert path.stat().st_mode & 0o777 == 0o666 & ~atomic_io._UMASK


def _linear():
    torch.manual_seed(0)
    return nn.Linear(128, 1, bias=False)


def test_in_memory_teacher_identity_covers_unsampled_weights():
    model = _linear()
    before = kl.checkpoint_identity(model)
    sampled_before = kl.checkpoint_identity(model, identity="sampled")
    with torch.no_grad():
        model.weight[0, 1] += 10.0

    assert kl.checkpoint_identity(model) != before  # auto -> strict without files
    assert kl.checkpoint_identity(model, identity="strict") != before
    # The sampled digest is documented as an approximation.
    assert kl.checkpoint_identity(model, identity="sampled") == sampled_before


def test_generation_label_invalidates_identity():
    model = _linear()
    first = kl.checkpoint_identity(model, identity="sampled", generation="g1")
    assert kl.checkpoint_identity(model, identity="sampled", generation="g2") != first
    with pytest.raises(ValueError):
        kl.checkpoint_identity(model, identity="fast")


def test_generation_contract_is_explicit():
    model = _linear()
    labelled = kl.checkpoint_identity(model, generation="teacher-v1")
    assert labelled["identity"] == "generation" and "params_full" not in labelled
    assert kl.checkpoint_identity(model, identity="generation", generation="teacher-v1") == labelled
    with pytest.raises(ValueError, match="generation label"):
        kl.checkpoint_identity(model, identity="generation")
    with torch.no_grad():
        model.weight[0, 1] += 10.0  # the caller must bump the label
    assert kl.checkpoint_identity(model, generation="teacher-v2") != labelled


def test_runner_declares_its_own_teacher_unmodified():
    from eval.runner import _runner_teacher_identity

    assert _runner_teacher_identity("auto", None) == "sampled"
    assert _runner_teacher_identity("auto", "g1") == "generation"
    assert _runner_teacher_identity("strict", None) == "strict"


def test_auto_identity_never_assumes_an_unmodified_teacher(tmp_path):
    """A teacher with checkpoint files may still have been changed in memory."""
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    model = _linear()
    auto = kl.checkpoint_identity(model, tmp_path)
    assert "files" in auto and "params_full" in auto and auto["identity"] == "strict"
    sampled = kl.checkpoint_identity(model, tmp_path, identity="sampled")
    assert "params" in sampled and "params_full" not in sampled
    assert kl.cache_store.digest(sampled) != kl.cache_store.digest(auto)

    with torch.no_grad():
        model.weight[0, 1] += 10.0  # unsampled element: only strict notices
    assert kl.checkpoint_identity(model, tmp_path) != auto
    assert kl.checkpoint_identity(model, tmp_path, identity="sampled") == sampled


def test_sampled_digest_matches_flat_sampling_on_non_contiguous_weights():
    weight = torch.randn(64, 48).t()  # non-contiguous view
    model = nn.Module()
    model.weight = nn.Parameter(weight)
    flat = weight.reshape(-1)
    step = max(1, flat.numel() // 64)
    import hashlib

    h = hashlib.sha256()
    h.update(f"weight|{tuple(weight.shape)}|{weight.dtype}|".encode("utf-8"))
    h.update(flat[::step][:64].float().numpy().tobytes())
    assert kl._parameter_sample_digest(model) == h.hexdigest()


def test_full_content_digest_reads_in_bounded_chunks(monkeypatch):
    monkeypatch.setattr(kl, "_PARAMETER_HASH_CHUNK_BYTES", 64)
    model = nn.Linear(32, 16)
    chunked = kl.model_content_digest(model)
    monkeypatch.setattr(kl, "_PARAMETER_HASH_CHUNK_BYTES", 2**30)
    assert kl.model_content_digest(model) == chunked
    with torch.no_grad():
        model.bias[3] += 1
    assert kl.model_content_digest(model) != chunked


def test_cache_store_rejects_other_formats(tmp_path):
    path = tmp_path / "entry.pt"
    cache_store.save_entry(path, fmt="v1", meta={"a": 1}, payload_key="x", payload=1)
    assert cache_store.load_entry(path, fmt="v1", meta={"a": 1}, payload_key="x") == 1
    assert cache_store.load_entry(path, fmt="v2", meta={"a": 1}, payload_key="x") is None
    assert cache_store.load_entry(path, fmt="v1", meta={"a": 2}, payload_key="x") is None
    assert cache_store.load_entry(Path(tmp_path / "missing"), fmt="v1", meta={}, payload_key="x") is None


def test_run_kl_ppl_hashes_an_in_memory_teacher_once(monkeypatch, tmp_path):
    from test_hybrid_requant import _build

    monkeypatch.setenv("AUTOQUANT_CACHE_DIR", str(tmp_path / "cache"))
    generator = torch.Generator().manual_seed(4)
    ids = torch.randint(0, 32, (1, 12), generator=generator)
    monkeypatch.setattr(kl, "get_test_encoding", lambda *a, **k: ids)
    digests = []
    real_digest = kl.model_content_digest

    def _counting(model):
        digests.append(id(model))
        return real_digest(model)

    monkeypatch.setattr(kl, "model_content_digest", _counting)
    teacher = _build(n_layers=2, seed=1)
    student = _build(n_layers=2, seed=2)
    tokenizer = _Tokenizer("/m/Tok", 32, [1, 2, 3])

    metrics = kl.run_kl_ppl(
        teacher, student, tokenizer, ["wikitext2", "ultrachat_2k"], seq_len=6
    )
    assert set(metrics) == {"PPL-wikitext2", "KL-wikitext2", "PPL-ultrachat_2k", "KL-ultrachat_2k"}
    assert digests == [id(teacher)]
