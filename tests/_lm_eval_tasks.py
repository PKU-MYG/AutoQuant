"""Local lm-eval tasks over the vocabulary of ``_tiny_lm`` (offline, a few docs each).

``write_local_tasks(root)`` writes ``<root>/lm_eval_configs/tasks/*.yaml`` plus the
JSONL data, the layout :func:`eval.qa._resolve_custom_task_dir` finds under a
``dataset_root``. Tasks:

* ``aq_mc``: multiple choice scored by likelihood (``acc`` and ``acc_norm``);
* ``aq_mc_norm``: the same documents with ``acc_norm`` only;
* ``aq_gen``: ``generate_until`` with ``exact_match``;
* ``aq_missing``: its data file does not exist (a dataset that cannot be loaded);
* ``aq_boom``: one prompt contains :data:`BOOM_WORD`, which the vLLM test double
  refuses (a request that fails during inference).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

#: A word of the tiny vocabulary that makes the vLLM test double raise.
BOOM_WORD = "w62"

TASKS = ("aq_mc", "aq_mc_norm", "aq_gen", "aq_missing", "aq_boom")


def _words(rng: random.Random, count: int) -> str:
    return " ".join(f"w{rng.randrange(3, 60)}" for _ in range(count))


def _mc_docs(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    docs = []
    for _ in range(count):
        choices = [_words(rng, rng.randrange(1, 4)) for _ in range(rng.randrange(2, 5))]
        docs.append({"query": _words(rng, rng.randrange(3, 9)), "choices": choices, "label": rng.randrange(len(choices))})
    return docs


def _gen_docs(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    return [{"prompt": _words(rng, rng.randrange(3, 8)), "answer": _words(rng, 1)} for _ in range(count)]


def _write_jsonl(path: Path, docs: list[dict]) -> None:
    path.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")


def _mc_yaml(name: str, data: Path, metrics: list[str]) -> str:
    metric_list = "".join(f"  - metric: {m}\n" for m in metrics)
    return (
        f"task: {name}\n"
        "dataset_path: json\n"
        "dataset_kwargs:\n"
        "  data_files:\n"
        f"    test: {data}\n"
        "test_split: test\n"
        "output_type: multiple_choice\n"
        "doc_to_text: query\n"
        "doc_to_choice: choices\n"
        "doc_to_target: label\n"
        f"metric_list:\n{metric_list}"
    )


def write_local_tasks(root: Path, *, docs: int = 12) -> Path:
    """Write the tasks under ``root`` and return ``root`` (use it as ``dataset_root``)."""
    root = Path(root)
    tasks = root / "lm_eval_configs" / "tasks"
    data = root / "data"
    tasks.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)

    mc = data / "mc.jsonl"
    _write_jsonl(mc, _mc_docs(0, docs))
    (tasks / "aq_mc.yaml").write_text(_mc_yaml("aq_mc", mc, ["acc", "acc_norm"]), encoding="utf-8")
    (tasks / "aq_mc_norm.yaml").write_text(_mc_yaml("aq_mc_norm", mc, ["acc_norm"]), encoding="utf-8")
    (tasks / "aq_missing.yaml").write_text(
        _mc_yaml("aq_missing", data / "does_not_exist.jsonl", ["acc"]), encoding="utf-8"
    )

    boom_docs = _mc_docs(1, 4)
    boom_docs[2]["query"] = f"{boom_docs[2]['query']} {BOOM_WORD}"
    boom = data / "boom.jsonl"
    _write_jsonl(boom, boom_docs)
    (tasks / "aq_boom.yaml").write_text(_mc_yaml("aq_boom", boom, ["acc"]), encoding="utf-8")

    gen = data / "gen.jsonl"
    _write_jsonl(gen, _gen_docs(2, docs))
    (tasks / "aq_gen.yaml").write_text(
        "task: aq_gen\n"
        "dataset_path: json\n"
        "dataset_kwargs:\n"
        "  data_files:\n"
        f"    test: {gen}\n"
        "test_split: test\n"
        "output_type: generate_until\n"
        "doc_to_text: prompt\n"
        "doc_to_target: answer\n"
        "generation_kwargs:\n"
        "  until: [\"w61\"]\n"
        "  max_gen_toks: 3\n"
        "  do_sample: false\n"
        "metric_list:\n"
        "  - metric: exact_match\n",
        encoding="utf-8",
    )
    return root
