"""lm-eval QA accuracy wrapper."""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

logger = logging.getLogger("auto_quant.eval")

DEFAULT_QA_TASKS = (
    "piqa",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "openbookqa",
    "social_iqa",
    "boolq",
    "lambada_openai",
    "ceval-valid",
)


def _resolve_custom_task_dir(dataset_root: str | Path | None) -> str | None:
    candidates: list[Path] = []
    if dataset_root is not None:
        root = Path(dataset_root)
        candidates.append(root / "lm_eval_configs" / "tasks")
        candidates.append(root / "datasets" / "lm_eval_configs" / "tasks")
    candidates.append(Path.home() / "dataset" / "lm_eval_configs" / "tasks")
    for c in candidates:
        if c.is_dir():
            return str(c.resolve())
    return None


def run_qa_eval(
    model,
    tokenizer,
    *,
    tasks: Sequence[str] = DEFAULT_QA_TASKS,
    batch_size: int = 4,
    dataset_root: str | Path | None = None,
) -> OrderedDict[str, float]:
    """Run lm-eval accuracy tasks; returns per-task acc (%) plus ``acc_avg``."""
    try:
        # lm-eval>=0.4.9 lazy-exports only evaluate/simple_evaluate on the
        # top-level package; import tasks/evaluator modules explicitly.
        from lm_eval import utils as lm_eval_utils
        from lm_eval.evaluator import simple_evaluate
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager
    except ImportError as exc:
        raise ImportError(
            "lm-eval is required for QA eval. Install with: pip install 'lm-eval>=0.4.4'"
        ) from exc

    import torch

    try:
        from lm_eval.models.huggingface import eval_logger

        eval_logger.setLevel(logging.ERROR)
    except Exception:
        pass
    os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for name in ("lm_eval", "datasets", "huggingface_hub", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)

    hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    # Avoid lm-eval trying to resolve a Hub SHA for a local path.
    hflm.pretrained = "local-autoquant"

    tm_kwargs: dict = {"include_defaults": True}
    custom = _resolve_custom_task_dir(dataset_root)
    if custom is not None:
        tm_kwargs["include_path"] = custom
        logger.info("lm-eval custom tasks from %s", custom)
    task_manager = TaskManager(**tm_kwargs)
    task_names = lm_eval_utils.pattern_match(list(tasks), task_manager.all_tasks)
    if not task_names:
        logger.warning("No lm-eval tasks matched %s", list(tasks))
        return OrderedDict()

    results: OrderedDict[str, float] = OrderedDict()
    for task_name in task_names:
        logger.info("Evaluating QA task %s ...", task_name)
        current_bs = max(1, int(batch_size))
        out = None
        while True:
            hflm.batch_size_per_gpu = current_bs
            try:
                out = simple_evaluate(
                    hflm, tasks=[task_name], task_manager=task_manager
                )["results"][task_name]
                break
            except Exception as e:
                is_oom = isinstance(e, torch.OutOfMemoryError) or (
                    "out of memory" in str(e).lower()
                )
                if is_oom:
                    if current_bs <= 1:
                        logger.warning("OOM on %s even at batch_size=1; skipping", task_name)
                        out = None
                        break
                    current_bs = max(1, current_bs // 2)
                    logger.warning("OOM on %s; retry batch_size=%d", task_name, current_bs)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                # Match ReQuant: skip tasks that fail on dataset/network issues.
                skip_types = ()
                try:
                    from datasets.exceptions import DatasetNotFoundError

                    skip_types = (
                        ConnectionError,
                        DatasetNotFoundError,
                        FileNotFoundError,
                        OSError,
                    )
                except ImportError:
                    skip_types = (ConnectionError, FileNotFoundError, OSError)
                try:
                    from requests.exceptions import ConnectionError as RequestsConnectionError

                    skip_types = skip_types + (RequestsConnectionError,)
                except ImportError:
                    pass
                if isinstance(e, skip_types):
                    logger.warning("Skipping task %s due to dataset/load issue: %s", task_name, e)
                    out = None
                    break
                logger.warning("Skipping task %s: %s", task_name, e)
                out = None
                break
        if out is None:
            continue
        if "acc_norm,none" in out or "acc,none" in out:
            acc = round(out.get("acc_norm,none", out["acc,none"]) * 100, 2)
            results[task_name] = acc
            logger.info("%s acc=%.2f%%", task_name, acc)
        else:
            logger.warning("Unsupported metrics for %s: %s", task_name, list(out.keys()))

    if results:
        acc_avg = round(sum(results.values()) / len(results), 2)
        results["acc_avg"] = acc_avg
        from eval.ppl import pretty_print_metrics

        pretty_print_metrics(results)
    return results
