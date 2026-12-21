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

    # Accuracy through lm-eval's vLLM adapter: one engine, tensor-parallel over
    # every visible GPU, loaded straight from the checkpoint (no HF model in the
    # eval process). The workers run this interpreter if it imports vLLM, else
    # the python of the conda env named "vllm" (or --qa-vllm-python).
    CUDA_VISIBLE_DEVICES=0,1,2,3 python -m eval \\
        --quant-model outputs/qwen35-35b-gptq-rq-norotate \\
        --eval-mode qa --qa-backend vllm \\
        --output-dir outputs/qwen35-35b-gptq-rq-norotate/eval

    # The same with 4 replicas (one engine per GPU) splitting the requests
    python -m eval \\
        --quant-model outputs/llama2-7b-gptq-requant \\
        --eval-mode qa --qa-backend vllm --qa-gpus 0,1,2,3 --qa-tp-size 1 \\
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


def _key_values(items: list[str] | None, *, json_values: bool) -> dict:
    """``["k=v", ...]`` -> dict; with ``json_values`` a value parses as JSON when it can."""
    import json

    out: dict = {}
    for item in items or ():
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        if json_values:
            try:
                value = json.loads(value)
            except ValueError:
                pass
        out[key.strip()] = value
    return out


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
        "--kl-top-k",
        type=int,
        default=0,
        help="Primary KL metric mode: <=0 (default) reports full-vocabulary KL(teacher||student); "
        ">0 reports renormalized teacher top-k KL. Both full and top-20 KL are always recorded.",
    )
    p.add_argument(
        "--kl-position-mask",
        default="next_token",
        choices=("next_token", "all_tokens"),
        help="Positions included in KL: 'next_token' ([:, :-1], matching NLL targets) or 'all_tokens' ([:, :]).",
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
    q = p.add_argument_group(
        "accuracy (--eval-mode qa)",
        "lm-eval tasks through --qa-backend hf (HFLM around the loaded model; default) or vllm "
        "(lm-eval's official vLLM adapter, model 'vllm': the same tasks, log-likelihood scoring for "
        "multiple choice; loaded from the checkpoint in fresh worker processes after the PPL / KL "
        "models are freed, bfloat16, no image / video inputs, VLLM_USE_FLASHINFER_SAMPLER=0). vllm "
        "refuses checkpoints that need online rotation or activation-quantization wrappers (use hf). "
        "vllm GPUs: --qa-gpus / --qa-num-gpus, else all visible; one engine is tensor-parallel over "
        "them unless --qa-dp-size / --qa-tp-size split them into replicas.",
    )
    q.add_argument("--qa-backend", default="hf", choices=("hf", "vllm"),
                   help="hf: lm-eval HFLM on the loaded model (default); vllm: lm-eval's vLLM model")
    q.add_argument("--lm-eval-batch-size", "--qa-batch-size", dest="qa_batch_size", default=None,
                   help="Requests per backend call: an integer or 'auto' (default: 4 for hf, auto for vllm)")
    q.add_argument("--qa-max-batch-size", type=int, default=None,
                   help="Upper bound for automatic batching (hf auto detection; vllm max_num_seqs default)")
    q.add_argument("--qa-limit", type=float, default=None,
                   help="Documents per task: a count, or a fraction < 1 (default: all)")
    q.add_argument("--qa-num-fewshot", type=int, default=None, help="Few-shot examples (default: each task's)")
    q.add_argument("--qa-seed", type=int, default=None,
                   help="Seed for lm-eval's python / numpy / torch / few-shot generators (default: lm-eval's)")
    q.add_argument("--qa-apply-chat-template", action="store_true", help="Format prompts with the chat template")
    q.add_argument("--qa-fewshot-as-multiturn", action=argparse.BooleanOptionalAction, default=None,
                   help="Few-shot examples as chat turns (default: with --qa-apply-chat-template)")
    q.add_argument("--qa-log-samples", action="store_true",
                   help="Also write lm-eval's per-document samples under <output-dir>/lm_eval/")
    q.add_argument("--qa-max-length", type=int, default=None,
                   help="Context length: hf max_length (default: the model's), vllm max_model_len (default 4096)")
    q.add_argument("--qa-gpus", default=None,
                   help="vllm: comma list of GPU indices (cuda:N numbering of the visible GPUs)")
    q.add_argument("--qa-num-gpus", type=int, default=None,
                   help="vllm: use the first N visible GPUs (default: --qa-tp-size x --qa-dp-size when "
                   "both are given, else all visible GPUs)")
    q.add_argument("--qa-tp-size", type=int, default=None,
                   help="vllm: GPUs one engine is tensor-parallel over (default: all the GPUs // --qa-dp-size)")
    q.add_argument("--qa-dp-size", type=int, default=None,
                   help="vllm: replicas, independent engines splitting the requests (default: GPUs // "
                   "--qa-tp-size, or 1)")
    q.add_argument("--qa-dp-mode", default="replicas", choices=("replicas", "harness"),
                   help="vllm: replicas = one engine per worker process (default); harness = the adapter's "
                   "own data_parallel_size (Ray; engines rebuilt per request type)")
    q.add_argument("--qa-dtype", default="bfloat16", choices=("auto", "bfloat16", "float16", "float32"),
                   help="vllm: engine dtype (default bfloat16, as the hf eval model)")
    q.add_argument("--qa-gpu-memory-utilization", type=float, default=0.9)
    q.add_argument("--qa-max-num-seqs", type=int, default=None)
    q.add_argument("--qa-max-num-batched-tokens", type=int, default=None)
    q.add_argument("--qa-enforce-eager", action="store_true", help="vllm: no CUDA graphs")
    q.add_argument("--qa-vllm-arg", action="append", default=None, metavar="KEY=VALUE",
                   help="vllm: extra engine argument (repeatable; VALUE parsed as JSON when possible)")
    q.add_argument("--qa-vllm-env", action="append", default=None, metavar="KEY=VALUE",
                   help="vllm: extra worker environment variable (repeatable; overrides the defaults, "
                   "e.g. VLLM_USE_FLASHINFER_SAMPLER)")
    q.add_argument("--qa-vllm-python", default=None,
                   help="vllm: interpreter of the workers, e.g. another conda env's python (default: "
                   "$AUTOQUANT_VLLM_PYTHON, else this interpreter if it imports vllm, else the python of "
                   "the conda env named 'vllm'); it must import vllm and lm_eval")
    q.add_argument("--qa-revision", default=None, help="vllm: hub revision of the checkpoint and tokenizer")
    q.add_argument("--qa-device", default="cuda", choices=("cuda", "cpu"),
                   help="vllm: cpu runs the replicas without GPUs (a CPU vLLM build or a test double)")
    q.add_argument("--qa-timeout", type=float, default=6 * 3600.0, help="vllm: seconds for one accuracy phase")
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


def build_qa_config(args):
    """:class:`eval.qa.QAConfig` from the ``--qa-*`` / ``--lm-eval-batch-size`` arguments."""
    from eval.qa import QAConfig

    return QAConfig(
        backend=args.qa_backend,
        batch_size=args.qa_batch_size,
        max_batch_size=args.qa_max_batch_size,
        limit=args.qa_limit,
        num_fewshot=args.qa_num_fewshot,
        seed=args.qa_seed,
        apply_chat_template=args.qa_apply_chat_template,
        fewshot_as_multiturn=args.qa_fewshot_as_multiturn,
        log_samples=args.qa_log_samples,
        max_length=args.qa_max_length,
        gpus=_csv_ints(args.qa_gpus),
        num_gpus=args.qa_num_gpus,
        tp_size=args.qa_tp_size,
        dp_size=args.qa_dp_size,
        dp_mode=args.qa_dp_mode,
        dtype=args.qa_dtype,
        gpu_memory_utilization=args.qa_gpu_memory_utilization,
        max_num_seqs=args.qa_max_num_seqs,
        max_num_batched_tokens=args.qa_max_num_batched_tokens,
        enforce_eager=args.qa_enforce_eager,
        engine_args=_key_values(args.qa_vllm_arg, json_values=True),
        python=args.qa_vllm_python,
        env=_key_values(args.qa_vllm_env, json_values=False),
        revision=args.qa_revision,
        device_type=args.qa_device,
        timeout_s=args.qa_timeout,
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
        qa = build_qa_config(args)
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
        lm_eval_batch_size=qa.resolved_batch_size,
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
        kl_top_k=args.kl_top_k,
        kl_position_mask=args.kl_position_mask,
        speed=speed,
        qa=qa,
    )


if __name__ == "__main__":
    main()
