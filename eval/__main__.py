#!/usr/bin/env python3
"""CLI for AutoQuant-MoE evaluation (PPL / KL / lm-eval QA).

Examples::

    # Quant-only wikitext PPL
    python -m eval \\
        --quant-model outputs/qwen35-35b-rtn-rq-norotate \\
        --dataset-root /home/mayongge/dataset \\
        --eval-mode ppl --eval-datasets wikitext2 \\
        --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval

    # FP vs quant PPL+KL + QA
    python -m eval \\
        --fp-model /home/mayongge/models/Qwen3.5-35B-A3B \\
        --quant-model outputs/qwen35-35b-rtn-rq-norotate \\
        --dataset-root /home/mayongge/dataset \\
        --eval-mode both \\
        --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow ``python -m eval`` from the repo root without an editable install.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fp-model", default=None, help="Full-precision HF model path")
    p.add_argument("--quant-model", default=None, help="Quantized HF checkpoint path")
    p.add_argument("--dataset-root", default=None, help="Offline dataset mirrors (default: ~/dataset)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--eval-mode", default="both", choices=("ppl", "qa", "both"))
    p.add_argument(
        "--eval-datasets",
        default="wikitext2,ultrachat_2k,numinamath",
        help="Comma-separated corpora for PPL/KL",
    )
    p.add_argument("--eval-seq-len", type=int, default=2048)
    p.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit number of seq_len windows (None = full test set)",
    )
    p.add_argument(
        "--tasks",
        default=None,
        help="Comma-separated lm-eval tasks (default: built-in QA set)",
    )
    p.add_argument("--lm-eval-batch-size", type=int, default=4)
    p.add_argument("--placement", default="auto", choices=("auto", "single", "dispatch"))
    p.add_argument("--skip-fp", action="store_true")
    p.add_argument("--skip-quant", action="store_true")
    p.add_argument(
        "--rotate",
        action="store_true",
        help="Quant checkpoint used online Hadamard; restore wrappers after load.",
    )
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    args = _parse_args()
    if not args.fp_model and not args.quant_model:
        raise SystemExit("Provide --fp-model and/or --quant-model")

    from eval.qa import DEFAULT_QA_TASKS
    from eval.runner import run_benchmark

    datasets = [x.strip() for x in args.eval_datasets.split(",") if x.strip()]
    tasks = (
        [x.strip() for x in args.tasks.split(",") if x.strip()]
        if args.tasks
        else list(DEFAULT_QA_TASKS)
    )
    run_benchmark(
        fp_model=args.fp_model,
        quant_model=args.quant_model,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        eval_mode=args.eval_mode,
        eval_datasets=datasets,
        eval_seq_len=args.eval_seq_len,
        max_batches=args.max_batches,
        qa_tasks=tasks,
        lm_eval_batch_size=args.lm_eval_batch_size,
        placement=args.placement,
        skip_fp=args.skip_fp,
        skip_quant=args.skip_quant,
        rotate=args.rotate,
    )


if __name__ == "__main__":
    main()
