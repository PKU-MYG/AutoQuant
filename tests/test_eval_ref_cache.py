"""FP reference caches (hidden states + ``lm_head``) must be keyed by identity.

Two checkpoints sharing a directory name must never share entries, and an
entry must be rebuilt when the checkpoint, the tokenizer or the evaluated
token windows change, even when tensor shapes stay compatible.

Runs on CPU with the toy hybrid model and a stub tokenizer; no download.
"""

from __future__ import annotations

import json

import pytest
import torch

import eval.kl as kl
from eval.layerwise import get_hidden_states
from test_hybrid_requant import _build

SEQ_LEN = 6
DATASET = "wikitext2"


class _StubTokenizer:
    def __init__(self, vocab_size=32, chat_template=""):
        self._vocab = {f"tok{i}": i for i in range(vocab_size)}
        self.chat_template = chat_template

    def get_vocab(self):
        return dict(self._vocab)

    def __len__(self):
        return len(self._vocab)


@pytest.fixture
def builds(monkeypatch, tmp_path):
    """Isolate the cache dir and count FP hidden-state rebuilds."""
    monkeypatch.setenv("AUTOQUANT_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def counting(*args, **kwargs):
        calls.append(args[0])
        return get_hidden_states(*args, **kwargs)

    monkeypatch.setattr(kl, "get_hidden_states", counting)
    return calls


def _checkpoint(tmp_path, parent, seed):
    path = tmp_path / parent / "Model"
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
    return path, _build(n_layers=2, seed=seed)


def _ids(seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 32, (1, 2 * SEQ_LEN), generator=generator)


def _ref(model, path, ids, tokenizer=None, tmp_path=None):
    return kl.get_or_build_ref_cache(
        model,
        tokenizer or _StubTokenizer(),
        DATASET,
        seq_len=SEQ_LEN,
        max_batches=None,
        dataset_root=tmp_path,
        device=torch.device("cpu"),
        use_cache=True,
        fp_model_path=path,
        input_ids=ids,
    )


def _true_hidden(model, ids):
    hidden, _ = get_hidden_states(model, ids, seq_len=SEQ_LEN, device=torch.device("cpu"))
    return hidden


def test_same_named_checkpoints_do_not_share_entries(tmp_path, builds):
    path_a, model_a = _checkpoint(tmp_path, "original", seed=1)
    path_b, model_b = _checkpoint(tmp_path, "finetuned", seed=2)
    ids = _ids(0)
    assert kl._model_cache_tag(path=path_a) == kl._model_cache_tag(path=path_b)

    hidden_a, head_a = _ref(model_a, path_a, ids)
    hidden_b, head_b = _ref(model_b, path_b, ids)

    assert len(builds) == 2
    assert torch.equal(hidden_b, _true_hidden(model_b, ids))
    assert not torch.equal(hidden_a, hidden_b)
    assert torch.equal(head_b.weight, model_b.lm_head.weight)
    assert not torch.equal(head_a.weight, head_b.weight)
    cache_files = sorted(
        p.name
        for p in (tmp_path / "cache" / "ref_logits").iterdir()
        if not p.name.startswith(".")  # per-entry build locks
    )
    assert len(cache_files) == 4, cache_files


def test_identical_request_reuses_entries(tmp_path, builds):
    path, model = _checkpoint(tmp_path, "original", seed=1)
    ids = _ids(0)
    hidden, head = _ref(model, path, ids)
    again_hidden, again_head = _ref(model, path, ids)

    assert len(builds) == 1
    assert torch.equal(hidden, again_hidden)
    assert torch.equal(head.weight, again_head.weight)


def test_changed_tokens_invalidate_entry(tmp_path, builds):
    path, model = _checkpoint(tmp_path, "original", seed=1)
    first, second = _ids(0), _ids(1)
    assert first.shape == second.shape and not torch.equal(first, second)

    _ref(model, path, first)
    hidden, _ = _ref(model, path, second)

    assert len(builds) == 2
    assert torch.equal(hidden, _true_hidden(model, second))


def test_changed_tokenizer_invalidates_entry(tmp_path, builds):
    path, model = _checkpoint(tmp_path, "original", seed=1)
    ids = _ids(0)
    _ref(model, path, ids, tokenizer=_StubTokenizer(vocab_size=32))
    _ref(model, path, ids, tokenizer=_StubTokenizer(vocab_size=33))
    _ref(model, path, ids, tokenizer=_StubTokenizer(vocab_size=32, chat_template="{{x}}"))

    assert len(builds) == 3


def test_checkpoint_rewritten_in_place_invalidates_entry(tmp_path, builds):
    path, model = _checkpoint(tmp_path, "original", seed=1)
    ids = _ids(0)
    _ref(model, path, ids)

    with torch.no_grad():
        model.lm_head.weight.mul_(2.0)
        for block in model.model.language_model.layers:
            block.input_layernorm.weight.mul_(0.5)
    (path / "config.json").write_text(json.dumps({"seed": "updated"}), encoding="utf-8")
    hidden, head = _ref(model, path, ids)

    assert len(builds) == 2
    assert torch.equal(hidden, _true_hidden(model, ids))
    assert torch.equal(head.weight, model.lm_head.weight)


def test_legacy_or_mismatched_entry_is_rebuilt(tmp_path, builds):
    path, model = _checkpoint(tmp_path, "original", seed=1)
    ids = _ids(0)
    hidden, _ = _ref(model, path, ids)
    (entry,) = (tmp_path / "cache" / "ref_logits").glob("*.cache")
    # A legacy raw-tensor cache (no metadata) at the same path.
    torch.save(torch.zeros_like(hidden), entry)

    rebuilt, _ = _ref(model, path, ids)

    assert len(builds) == 2
    assert torch.equal(rebuilt, hidden)
    assert torch.load(entry, weights_only=False)["format"] == kl._REF_CACHE_FORMAT


def test_ppl_side_writer_shares_keys_with_kl_reader(tmp_path, builds):
    path, model = _checkpoint(tmp_path, "original", seed=1)
    model.config._name_or_path = str(path)
    ids = _ids(0)
    hidden = _true_hidden(model, ids)
    windows = ids.view(-1, SEQ_LEN)

    kl.save_ref_hidden_cache(
        model,
        _StubTokenizer(),
        windows,
        hidden,
        dataset=DATASET,
        max_batches=None,
        dataset_root=tmp_path,
    )
    cached, _ = _ref(model, path, ids)

    assert builds == []
    assert torch.equal(cached, hidden)


def _llama(hidden_act, *, state_dict=None):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(5)
    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, hidden_act=hidden_act,
    )
    model = LlamaForCausalLM(config).eval()
    if state_dict is not None:
        model.load_state_dict(state_dict)
    return model


@pytest.mark.parametrize("identity", ["strict", "sampled"])
def test_model_configuration_is_part_of_the_teacher_identity(tmp_path, builds, monkeypatch, identity):
    """Equal tensors, different activation function: different hidden states (N2)."""
    real = kl.checkpoint_identity
    monkeypatch.setattr(kl, "checkpoint_identity", lambda m, p, **k: real(m, p, identity=identity))
    silu = _llama("silu")
    relu = _llama("relu", state_dict=silu.state_dict())
    ids = _ids(0)
    assert kl.model_content_digest(silu) == kl.model_content_digest(relu)

    hidden_silu, _ = _ref(silu, None, ids)
    hidden_relu, _ = _ref(relu, None, ids)
    assert len(builds) == 2
    assert torch.equal(hidden_silu, _true_hidden(silu, ids))
    assert torch.equal(hidden_relu, _true_hidden(relu, ids))
    assert not torch.equal(hidden_silu, hidden_relu)

    # An equivalent copy (another instance: same class, config and tensors) reuses the entry.
    copy = _llama("silu", state_dict=silu.state_dict())
    copy.config.transformers_version = "0.0.0"  # provenance only
    hidden_copy, _ = _ref(copy, None, ids)
    assert len(builds) == 2
    assert torch.equal(hidden_copy, _true_hidden(copy, ids))


def test_model_semantics_covers_class_and_config():
    import torch.nn as nn

    silu, relu = _llama("silu"), _llama("relu")
    assert kl.model_semantics(silu)["class"] == "transformers.models.llama.modeling_llama.LlamaForCausalLM"
    assert kl.model_semantics(silu)["config"] != kl.model_semantics(relu)["config"]
    eps = _llama("silu")
    eps.config.rms_norm_eps = 1e-3
    assert kl.model_semantics(eps)["config"] != kl.model_semantics(silu)["config"]
    assert kl.model_semantics(nn.Linear(2, 2))["class"] == "torch.nn.modules.linear.Linear"
    # The toy hybrid model's namespace config is fingerprinted as well.
    toy = _build(n_layers=2, seed=1)
    before = kl.model_semantics(toy)["config"]
    toy.config.text_config.num_experts += 1
    assert kl.model_semantics(toy)["config"] != before
