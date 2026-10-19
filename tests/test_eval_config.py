"""Eval settings: checkpoint defaults vs explicit arguments.

* ``eval_max_batches`` from ``config.yaml``: missing / null keep the default
  (16); zero and negative values are preserved and mean the full test set.
* Datasets are resolved after checkpoint defaults are applied, so a dataset
  root that only the checkpoint knows works with hub fallback disabled, while
  an explicit caller root still wins.

Runs on CPU; uses temporary directories only (no model or dataset download).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.checkpoint import load_eval_checkpoint_config
from eval.runner import resolve_eval_settings


def _write_config(directory: Path, body: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.yaml").write_text(body, encoding="utf-8")
    return directory


def _dataset_root(path: Path, *mirrors: str) -> Path:
    for mirror in mirrors:
        (path / "datasets" / mirror).mkdir(parents=True)
    return path


@pytest.fixture(autouse=True)
def _no_ambient_dataset_root(monkeypatch, tmp_path):
    # Point the env fallback at a missing directory so ~/dataset is never used.
    monkeypatch.setenv("AUTOQUANT_DATA_ROOT", str(tmp_path / "unset"))


@pytest.mark.parametrize(
    "line,expected",
    [
        ("", 16),
        ("eval_max_batches: null\n", 16),
        ("eval_max_batches: 0\n", 0),
        ("eval_max_batches: -1\n", -1),
        ("eval_max_batches: 8\n", 8),
    ],
    ids=["missing", "null", "zero", "negative", "positive"],
)
def test_checkpoint_eval_max_batches(tmp_path, line, expected):
    quant = _write_config(tmp_path / "quant", "eval_seqlen: 512\n" + line)
    assert load_eval_checkpoint_config(quant).eval_max_batches == expected


def _settings(quant, **overrides):
    kwargs = dict(
        quant_model=str(quant),
        dataset_root=None,
        eval_datasets=["wikitext2"],
        eval_seq_len=2048,
        max_batches=None,
        rotate=None,
        auto_config=True,
        allow_hub_fallback=True,
    )
    kwargs.update(overrides)
    return resolve_eval_settings(**kwargs)


@pytest.mark.parametrize(
    "line,cli,expected",
    [
        ("eval_max_batches: 0\n", None, None),  # checkpoint: full set
        ("eval_max_batches: -3\n", None, None),  # checkpoint: full set
        ("eval_max_batches: 8\n", None, 8),
        ("", None, 16),  # default limit
        ("eval_max_batches: 0\n", 4, 4),  # explicit limit wins
        ("eval_max_batches: 8\n", 0, None),  # explicit full set wins
        ("eval_max_batches: 8\n", -1, None),
    ],
    ids=["ckpt-zero", "ckpt-negative", "ckpt-positive", "ckpt-missing",
         "cli-limit", "cli-zero", "cli-negative"],
)
def test_effective_max_batches(tmp_path, line, cli, expected):
    quant = _write_config(tmp_path / "quant", line)
    assert _settings(quant, max_batches=cli).max_batches == expected


def test_checkpoint_dataset_root_resolves_without_hub_fallback(tmp_path):
    root = _dataset_root(tmp_path / "ckpt_data", "wikitext")
    quant = _write_config(tmp_path / "quant", f"dataset_root: {root}\n")

    settings = _settings(quant, allow_hub_fallback=False)

    assert settings.dataset_root == str(root)
    assert settings.eval_datasets == ["wikitext2"]


def test_explicit_dataset_root_overrides_checkpoint(tmp_path):
    ckpt_root = _dataset_root(tmp_path / "ckpt_data", "ultrachat_2k")
    cli_root = _dataset_root(tmp_path / "cli_data", "wikitext")
    quant = _write_config(tmp_path / "quant", f"dataset_root: {ckpt_root}\n")

    settings = _settings(
        quant, dataset_root=str(cli_root), allow_hub_fallback=False
    )
    assert settings.dataset_root == str(cli_root)
    assert settings.eval_datasets == ["wikitext2"]

    # The checkpoint root lacks wikitext; using it would have failed.
    with pytest.raises(FileNotFoundError):
        _settings(quant, allow_hub_fallback=False)


def test_run_benchmark_uses_checkpoint_root_before_resolving(tmp_path, monkeypatch):
    """``run_benchmark`` must reach model loading with a checkpoint-only root."""
    import transformers

    from eval.runner import run_benchmark

    class _ReachedTokenizer(Exception):
        pass

    def _stop(*_args, **_kwargs):
        raise _ReachedTokenizer

    root = _dataset_root(tmp_path / "ckpt_data", "wikitext")
    quant = _write_config(tmp_path / "quant", f"dataset_root: {root}\n")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", _stop)

    with pytest.raises(_ReachedTokenizer):
        run_benchmark(
            quant_model=str(quant),
            output_dir=tmp_path / "out",
            eval_datasets=["wikitext2"],
            allow_hub_fallback=False,
        )
