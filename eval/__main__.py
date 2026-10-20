#!/usr/bin/env python3
"""CLI for AutoQuant-MoE evaluation (layerwise PPL / KL, lm-eval QA, inference speed).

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

    # PPL + accuracy + inference speed in one invocation (phases run in that order;
    # speed uses 4 replicas of the model, one per GPU)
    python -m eval \\
        --quant-model outputs/llama2-7b-gptq-requant \\
        --eval-mode all --speed-gpus 0,1,2,3 \\
        --speed-batch-size 8 --speed-num-batches 16 \\
        --output-dir outputs/llama2-7b-gptq-requant/eval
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


def _csv_ints(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    return tuple(int(part) for part in value.split(",") if part.strip())


def _parse_args(argv: list[str] | None = None):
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
    p.add_argument(
        "--eval-mode",
        default="ppl",
        help="Comma list of phases: ppl (PPL / KL), qa (lm-eval accuracy; alias acc), "
        "speed (inference speed). both = ppl,qa; all = ppl,qa,speed.",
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
    s = p.add_argument_group(
        "speed (--eval-mode speed)",
        "Replicas are independent model copies that split the batches (aggregate "
        "throughput); --speed-gpus-per-replica > 1 shards one copy over several GPUs "
        "(--speed-sharding tensor = tensor parallelism, layers = layer split). "
        "GPUs used = replicas x GPUs per replica.",
    )
    s.add_argument("--speed-backend", default="hf", choices=("hf", "vllm"),
                   help="hf: transformers generate (default); vllm: vLLM offline engine (if installed)")
    s.add_argument("--speed-gpus", default=None,
                   help="Comma list of GPU indices (cuda:N numbering of the visible GPUs) for speed")
    s.add_argument("--speed-num-gpus", type=int, default=1,
                   help="Use the first N visible GPUs (ignored with --speed-gpus; default 1)")
    s.add_argument("--speed-gpus-per-replica", "--speed-tp-size", dest="speed_gpus_per_replica",
                   type=int, default=1, help="GPUs one model copy is sharded over (default 1)")
    s.add_argument("--speed-sharding", default="tensor", choices=("tensor", "layers"),
                   help="How a multi-GPU replica is sharded (default tensor parallelism)")
    s.add_argument("--speed-batch-size", type=int, default=1, help="Sequences per batch")
    s.add_argument("--speed-num-batches", type=int, default=4,
                   help="Batches per repeat, split across replicas")
    s.add_argument("--speed-input-len", type=int, default=128, help="Prompt tokens per sequence")
    s.add_argument("--speed-gen-tokens", type=int, default=128, help="Generated tokens per sequence")
    s.add_argument("--speed-warmup", type=int, default=1, help="Untimed generate calls per replica")
    s.add_argument("--speed-repeats", type=int, default=3, help="Timed passes over all batches")
    s.add_argument("--speed-dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    s.add_argument("--speed-prompts", default="wikitext2", choices=("wikitext2", "random"),
                   help="Prompt token source (wikitext-2 test windows or seeded random ids)")
    s.add_argument("--no-speed-ttft", action="store_true", help="Skip the separate TTFT pass")
    s.add_argument("--speed-device", default="cuda", choices=("cuda", "cpu"),
                   help="cpu runs the replicas as CPU processes (dry run / debugging only)")
    s.add_argument("--speed-timeout", type=float, default=3600.0, help="Seconds for the whole speed phase")
    s.add_argument("--speed-vllm-max-model-len", type=int, default=None)
    s.add_argument("--speed-vllm-gpu-memory-utilization", type=float, default=0.9)
    s.add_argument("--speed-vllm-enforce-eager", action="store_true")
    return p.parse_args(argv)


def build_speed_config(args):
    """:class:`eval.speed.SpeedConfig` from the ``--speed-*`` arguments."""
    from eval.speed import SpeedConfig

    return SpeedConfig(
        backend=args.speed_backend,
        gpus=_csv_ints(args.speed_gpus),
        num_gpus=args.speed_num_gpus,
        gpus_per_replica=args.speed_gpus_per_replica,
        sharding=args.speed_sharding,
        batch_size=args.speed_batch_size,
        num_batches=args.speed_num_batches,
        input_len=args.speed_input_len,
        gen_tokens=args.speed_gen_tokens,
        warmup=args.speed_warmup,
        repeats=args.speed_repeats,
        measure_ttft=not args.no_speed_ttft,
        dtype=args.speed_dtype,
        prompt_source=args.speed_prompts,
        device_type=args.speed_device,
        timeout_s=args.speed_timeout,
        vllm_max_model_len=args.speed_vllm_max_model_len,
        vllm_gpu_memory_utilization=args.speed_vllm_gpu_memory_utilization,
        vllm_enforce_eager=args.speed_vllm_enforce_eager,
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    args = _parse_args(argv)
    if not args.fp_model and not args.quant_model:
        raise SystemExit("Provide --fp-model and/or --quant-model")

    from eval.qa import DEFAULT_QA_TASKS
    from eval.runner import parse_eval_modes, run_benchmark

    try:
        modes = parse_eval_modes(args.eval_mode)
        speed = build_speed_config(args) if "speed" in modes else None
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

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
        speed=speed,
    )


if __name__ == "__main__":
    main()
