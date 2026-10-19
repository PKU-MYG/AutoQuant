#!/usr/bin/env python3
"""CLI for AutoQuant-MoE evaluation (layerwise PPL / KL / lm-eval QA).

Examples::

    # Quant-only wikitext PPL (default; does NOT load FP)
    python -m eval \\
        --quant-model outputs/qwen35-35b-gptq-rq-norotate \\
        --dataset-root /home/mayongge/dataset \\
        --output-dir outputs/qwen35-35b-gptq-rq-norotate/eval

    # Quant PPL + top-20 KL (FP is teacher only)
    python -m eval \\
        --quant-model outputs/qwen35-35b-gptq-rq-norotate \\
        --fp-model /share/models/Qwen3.5-35B-A3B \\
        --dataset-root /home/mayongge/dataset \\
        --eval-mode ppl \\
        --output-dir outputs/qwen35-35b-gptq-rq-norotate/eval

    # Shell wrapper
    bash scripts/eval_quant_model.sh outputs/qwen35-35b-gptq-rq-norotate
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
    p.add_argument(
        "--fp-model",
        default=None,
        help="FP teacher for top-20 KL (ReQuant-style). Builds/loads ref hidden "
        "caches then is freed; does NOT report FP PPL unless --eval-fp.",
    )
    p.add_argument(
        "--eval-fp",
        action="store_true",
        help="Also measure FP baseline PPL/QA (not needed for ReQuant-style quant eval).",
    )
    p.add_argument("--quant-model", default=None, help="Quantized HF checkpoint path")
    p.add_argument(
        "--dataset-root",
        default=None,
        help="Offline dataset root (default: AUTOQUANT_DATA_ROOT / ~/dataset). "
        "Mirrors live under {root}/datasets/ — see scripts/cache_eval_datasets.sh",
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--eval-mode", default="ppl", choices=("ppl", "qa", "both"))
    p.add_argument(
        "--eval-datasets",
        default="wikitext2",
        help="Comma-separated corpora for PPL/KL (default: wikitext2)",
    )
    p.add_argument("--eval-seq-len", type=int, default=2048)
    p.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit number of seq_len windows (<=0 or omit = full test set)",
    )
    p.add_argument(
        "--local-only",
        action="store_true",
        help="Skip eval datasets that have no local mirror under datasets/",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable local caches for tokenized encodings and FP ref hidden",
    )
    p.add_argument(
        "--tasks",
        default=None,
        help="Comma-separated lm-eval tasks (default: built-in QA set)",
    )
    p.add_argument("--lm-eval-batch-size", type=int, default=4)
    p.add_argument("--placement", default="auto", choices=("auto", "single", "dispatch"))
    p.add_argument(
        "--skip-fp",
        action="store_true",
        help="Deprecated no-op when --fp-model is omitted (quant-only is default).",
    )
    p.add_argument("--skip-quant", action="store_true")
    p.add_argument(
        "--rotate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Restore QuaRot/SpinQuant inference wrappers after load. "
        "Default: auto-detect from quant checkpoint config.yaml.",
    )
    p.add_argument(
        "--ref-cache-identity",
        default="auto",
        choices=("auto", "strict", "sampled", "generation"),
        help="How FP reference caches identify the teacher: 'strict' hashes every "
        "weight once per run; 'sampled' trusts the checkpoint files / revision plus "
        "strided weight samples (the teacher is loaded unmodified from --fp-model); "
        "'generation' trusts --fp-model-generation. 'auto' = 'sampled', or "
        "'generation' when a label is given.",
    )
    p.add_argument(
        "--fp-model-generation",
        default=None,
        help="Caller-managed label of the teacher's state; changing it invalidates "
        "FP reference caches.",
    )
    p.add_argument(
        "--no-auto-config",
        action="store_true",
        help="Disable reading pretrained_model / rotate / dataset_root from "
        "the quant model's config.yaml.",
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
        auto_config=not args.no_auto_config,
        allow_hub_fallback=not args.local_only,
        use_cache=not args.no_cache,
        eval_fp=args.eval_fp,
        ref_cache_identity=args.ref_cache_identity,
        fp_model_generation=args.fp_model_generation,
    )


if __name__ == "__main__":
    main()
