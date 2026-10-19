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

    # Inference speed + int4 correctness checks (Qwen3.5-MoE; exports <quant>-w4a16 if missing)
    python -m eval \\
        --quant-model outputs/qwen35-35b-rtn-rot-rq-sweep2-clipfix \\
        --eval-mode speed --fla \\
        --output-dir outputs/qwen35-35b-rtn-rot-rq-sweep2-clipfix/eval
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
        "caches then is freed; does NOT report FP PPL unless --eval-fp. Also the model "
        "for the bf16_hf speed baseline (default: pretrained_model from config.yaml).",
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
    p.add_argument(
        "--eval-mode",
        default="ppl",
        help="Comma-separated subset of ppl, qa, speed (both = ppl,qa; all = ppl,qa,speed)",
    )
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
        "--no-auto-config",
        action="store_true",
        help="Disable reading pretrained_model / rotate / dataset_root from "
        "the quant model's config.yaml.",
    )
    p.add_argument(
        "--fla",
        action="store_true",
        help="Use flash-linear-attention's Triton GatedDeltaNet kernels from third_party/bench_deps "
        "(all modes; without it Qwen3.5 prefill uses the slow torch fallback).",
    )
    s = p.add_argument_group("speed (--eval-mode speed)")
    s.add_argument(
        "--w4a16-model",
        default=None,
        help="Packed W4A16 checkpoint (default: <quant-model>-w4a16; exported if missing)",
    )
    s.add_argument("--export-device", default="cuda", help="Device for packing a missing W4A16 export")
    s.add_argument(
        "--speed-modes",
        default="w4a16_graph,w4a16_hf",
        help="Comma-separated: w4a16_graph, w4a16_static, w4a16_graph_hflayers, w4a16_hf, "
        "bf16_hf (original bf16 model via HF generate; ~65 GiB, uses --placement)",
    )
    s.add_argument("--speed-batch-sizes", default="1")
    s.add_argument("--speed-prompt-lens", default="128,1024", help="Prompt lengths (wikitext-2 tokens)")
    s.add_argument("--speed-gen-tokens", type=int, default=64)
    s.add_argument("--speed-runs", type=int, default=5)
    s.add_argument("--speed-warmup", type=int, default=2)
    s.add_argument(
        "--check-windows",
        type=int,
        default=4,
        help="wikitext-2 windows (--eval-seq-len) for the int4 vs fake-quant check; 0 disables",
    )
    s.add_argument(
        "--check-decode-tokens",
        type=int,
        default=64,
        help="Teacher-forced decode steps for the fused vs reference check; 0 disables",
    )
    return p.parse_args()


def _csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    args = _parse_args()
    if not args.fp_model and not args.quant_model:
        raise SystemExit("Provide --fp-model and/or --quant-model")
    from eval.qa import DEFAULT_QA_TASKS
    from eval.runner import parse_eval_mode, run_benchmark
    from eval.speed import SpeedConfig, enable_fla

    if args.fla:
        try:
            enable_fla(_ROOT / "third_party" / "bench_deps")
        except RuntimeError as exc:
            raise SystemExit(f"--fla: {exc}") from exc
    try:
        modes = parse_eval_mode(args.eval_mode)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    speed = None
    if "speed" in modes:
        speed = SpeedConfig(
            w4a16_model=args.w4a16_model,
            export_device=args.export_device,
            modes=tuple(_csv(args.speed_modes)),
            batch_sizes=tuple(int(x) for x in _csv(args.speed_batch_sizes)),
            prompt_lens=tuple(int(x) for x in _csv(args.speed_prompt_lens)),
            gen_tokens=args.speed_gen_tokens,
            runs=args.speed_runs,
            warmup=args.speed_warmup,
            check_windows=args.check_windows,
            check_decode_tokens=args.check_decode_tokens,
        )

    datasets = [x.strip() for x in args.eval_datasets.split(",") if x.strip()]
    tasks = (
        [x.strip() for x in args.tasks.split(",") if x.strip()]
        if args.tasks
        else list(DEFAULT_QA_TASKS)
    )
    summary = run_benchmark(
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
        speed=speed,
    )
    if speed is not None and not summary["speed"]["passed"]:
        failed = [k for k, c in summary["speed"]["checks"].items() if not c["passed"]]
        raise SystemExit(f"speed eval FAILED checks {failed} (see {args.output_dir}/speed_results.json)")


if __name__ == "__main__":
    main()
