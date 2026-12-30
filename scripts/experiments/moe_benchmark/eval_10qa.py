#!/usr/bin/env python3
"""Strict 10-Task QA evaluator for Qwen3.5-35B-A3B and Qwen4-35B-A3B (vLLM + EngineEvidence, or HF multi-GPU).

Evaluates all 10 tasks from `eval.qa.DEFAULT_QA_TASKS`:
  piqa, hellaswag, arc_easy, arc_challenge, winogrande, openbookqa,
  social_iqa, boolq, lambada_openai, ceval-valid

Verifies 10/10 task completion before computing ACC-10.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import auto_quant
from eval.checkpoint import load_eval_checkpoint_config
from eval.qa import DEFAULT_QA_TASKS, QAConfig, run_qa_eval
from eval.qa_vllm import run_vllm_qa

assert Path(auto_quant.__file__).resolve().is_relative_to(REPO_ROOT.resolve()), f"Wrong auto_quant: {auto_quant.__file__}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--vllm-python", default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.86)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--batch-size", default=None)
    p.add_argument("--enforce-eager", action="store_true", default=False)
    p.add_argument("--cpu-offload-gb", type=float, default=0.0)
    p.add_argument("--triton-attn", action="store_true", default=False)
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--max-num-batched-tokens", type=int, default=None)
    p.add_argument("--hf-max-mem-gib", type=int, default=20, help="Per-GPU VRAM cap (GiB) for HF accelerate dispatch")
    p.add_argument("--offline", action="store_true", default=False)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tasks", default=",".join(DEFAULT_QA_TASKS))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "qa10_summary.json"
    if summary_file.is_file() and not args.force:
        print(f"[10QA] Already exists, skipping: {summary_file}", flush=True)
        return

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    t0 = time.time()
    ckpt_cfg = load_eval_checkpoint_config(args.model_path)

    if args.backend == "vllm":
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        os.environ.setdefault("VLLM_DISABLE_PYNCCL", "1")
        worker_env = {
            "PYTHONPATH": os.environ.get("PYTHONPATH", str(REPO_ROOT)),
            "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER", "0"),
            "VLLM_DISABLE_PYNCCL": os.environ.get("VLLM_DISABLE_PYNCCL", "1"),
            "VLLM_PLUGINS": os.environ.get("VLLM_PLUGINS", "auto_quant"),
        }
        for key in ("HF_HOME", "HF_DATASETS_CACHE", "HF_ENDPOINT"):
            if key in os.environ:
                worker_env[key] = os.environ[key]
        if args.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            worker_env["HF_HUB_OFFLINE"] = "1"
            worker_env["HF_DATASETS_OFFLINE"] = "1"

        engine_args: dict = {}
        eff_gpu_util = float(args.gpu_memory_utilization)
        eff_offload = float(args.cpu_offload_gb or 0.0)
        if eff_offload > 0:
            engine_args["cpu_offload_gb"] = eff_offload
        if args.triton_attn:
            engine_args["attention_config"] = {"backend": "TRITON_ATTN"}

        qa_cfg = QAConfig(
            backend="vllm",
            batch_size=args.batch_size or "auto",
            limit=args.limit,
            seed=0,
            max_length=args.max_length,
            tp_size=args.tp_size,
            dp_size=1,
            dtype="bfloat16",
            gpu_memory_utilization=eff_gpu_util,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            enforce_eager=bool(args.enforce_eager),
            engine_args=engine_args,
            python=args.vllm_python or sys.executable,
            env=worker_env,
        )
        res = run_vllm_qa(
            args.model_path,
            qa_cfg,
            tasks=tasks,
            work_dir=out_dir / "workers",
            tokenizer_source=args.model_path,
            dataset_root=args.dataset_root,
            role="quant",
            ckpt_cfg=ckpt_cfg,
            rotate=ckpt_cfg.rotate,
            output_dir=out_dir / "lm_eval",
        )
        report = res.report
    else:
        os.environ["USE_HUB_KERNELS"] = "0"
        import torch
        from accelerate import dispatch_model, infer_auto_device_map
        from eval.model_loader import load_eval_model
        from transformers import AutoTokenizer

        qa_cfg = QAConfig(
            backend="hf",
            batch_size=int(args.batch_size) if args.batch_size and str(args.batch_size).isdigit() else 8,
            limit=args.limit,
            seed=0,
            max_length=args.max_length,
        )
        tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        model, _ = load_eval_model(args.model_path, dtype=torch.bfloat16, ckpt_cfg=ckpt_cfg, device_map="cpu")
        # Pin Qwen4's large (>38 GiB) HostNGramEmbedding tables on CPU while dispatching decoder blocks across GPUs
        saved_ngrams = []
        for mname, mod in model.named_modules():
            tbl = getattr(mod, "ngram_embedding", None)
            if tbl is not None and isinstance(tbl, torch.nn.Embedding):
                saved_ngrams.append((mname, mod, tbl))
                mod.ngram_embedding = torch.nn.Identity()
        n_gpu = torch.cuda.device_count()
        if n_gpu >= 1:
            max_mem = {i: f"{args.hf_max_mem_gib}GiB" for i in range(n_gpu)}
            max_mem["cpu"] = "512GiB"
            no_split = list(getattr(model, "_no_split_modules", None) or [])
            if not no_split:
                no_split = ["Qwen4MoeTextDecoderLayer", "Qwen3_5MoeDecoderLayer", "LlamaDecoderLayer"]
            dmap = infer_auto_device_map(model, max_memory=max_mem, no_split_module_classes=no_split)
            dispatch_model(model, device_map=dmap, offload_buffers=False)
            for _mname, mod, tbl in saved_ngrams:
                mod.ngram_embedding = tbl
        else:
            for _mname, mod, tbl in saved_ngrams:
                mod.ngram_embedding = tbl
        res = run_qa_eval(
            model,
            tok,
            tasks=tasks,
            batch_size=qa_cfg.resolved_batch_size,
            dataset_root=args.dataset_root,
            config=qa_cfg,
            output_dir=out_dir / "lm_eval",
        )
        report = res.report

    per_task = {}
    missing = []
    pct_values = []
    task_entries = report.get("tasks", {})
    for t in tasks:
        entry = task_entries.get(t)
        val = None if not entry else entry.get("value")
        pct = None if not entry else entry.get("percent")
        if pct is None and val is not None:
            pct = float(val) * 100.0
        if not entry or entry.get("status") != "completed" or (val is None and pct is None):
            missing.append(t)
            continue
        exact_pct = float(val) * 100.0 if val is not None else float(pct)
        ex_info = entry.get("examples") or {}
        per_task[t] = {
            "metric": entry.get("metric"),
            "value": float(val) if val is not None else float(pct) / 100.0,
            "percent": round(exact_pct, 4),
            "stderr": entry.get("stderr"),
            "n_samples": ex_info.get("effective") or ex_info.get("original"),
        }
        pct_values.append(exact_pct)

    full_10 = len(missing) == 0 and len(per_task) == 10 and args.limit is None and set(tasks) == set(DEFAULT_QA_TASKS)
    acc_10 = round(sum(pct_values) / len(pct_values), 4) if full_10 else None

    out = {
        "model_path": str(args.model_path),
        "backend": args.backend,
        "limit": args.limit,
        "complete_10": full_10,
        "completed_tasks": len(per_task),
        "requested_tasks": len(tasks),
        "missing_tasks": missing,
        "acc_10": acc_10,
        "elapsed_s": round(time.time() - t0, 2),
        "tasks": per_task,
        "raw_report_summary": {
            "coverage": report.get("coverage"),
            "runtime_format": report.get("runtime_format"),
            "engine_evidence": report.get("engine_evidence") or (report.get("backend_config") or {}).get("engine_evidence"),
            "average": report.get("average"),
        },
    }
    (out_dir / "qa_raw_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    if missing:
        raise RuntimeError(f"10-QA incomplete, missing tasks: {missing}")
    summary_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[10QA DONE] completed={len(per_task)}/{len(tasks)} ACC-10={acc_10} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
