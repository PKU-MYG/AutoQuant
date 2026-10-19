#!/usr/bin/env python3
"""Inference speed benchmark: real W4A16 (int4) Qwen3.5-MoE vs the bf16 fake-quant model.

Metrics follow the platform's ``_evaluate_inference_benchmark`` (code/backend):
``ttft_ms`` (prefill + first token), ``tps`` (generated tokens / end-to-end time),
``latency_ms`` and ``memory_gb`` (peak allocated GiB), plus gpt-fast style decode
throughput and achieved weight bandwidth. The benchmark functions live in
:mod:`eval.speed`, which also backs ``python -m eval --eval-mode speed``.

Modes:
  w4a16_graph           int4 kernels + fused decode step + StaticCache + CUDA graph (single GPU)
  w4a16_static          same without CUDA graph (eager fused decode step)
  w4a16_graph_hflayers  int4 kernels, HF decoder-layer forward, StaticCache + CUDA graph
  w4a16_hf              int4 kernels through HF ``generate`` (DynamicCache, eager)
  bf16_hf               fake-quant bf16 checkpoint through HF ``generate`` (device_map=auto)

``--fla`` puts ``third_party/bench_deps`` (``pip install --target`` of flash-linear-attention)
on ``sys.path`` so HF uses fla's Triton GatedDeltaNet kernels for prefill instead of the
pure-torch chunked fallback.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.speed import (  # noqa: E402
    active_decode_bytes,
    bench_hf_generate,
    bench_static,
    enable_fla,
    free_cuda as _free,
    gated_deltanet_backend,
    peak_memory_gb as _peak_gb,
    prompt_batch as _prompt_batch,
    reset_peak_memory as _reset_peak,
)

logger = logging.getLogger("bench_w4a16")


def _wikitext_ids(tokenizer, dataset_root: str | None) -> torch.Tensor:
    from datasets import load_dataset

    from auto_quant.calibration.data import resolve_data_root, resolve_datasets_dir

    datasets_dir = resolve_datasets_dir(resolve_data_root(dataset_root))
    wiki_local = datasets_dir / "wikitext" if datasets_dir is not None else None
    if wiki_local is not None and wiki_local.is_dir():
        data = load_dataset(str(wiki_local), "wikitext-2-raw-v1", split="test")
    else:
        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids


@torch.no_grad()
def _w4a16_ppl(model, corpus: torch.Tensor, seqlen: int = 2048, max_batches: int = 16, chunk: int = 512) -> float:
    """Same windows / formula as ``scripts/run_quantization.eval_wikitext2_ppl``; lm_head chunked."""
    device = model.lm_head.weight.device
    limit = min(corpus.shape[1] // seqlen, max_batches) * seqlen
    nll, ntok = 0.0, 0
    for i in range(0, limit, seqlen):
        ids = corpus[:, i : i + seqlen].to(device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        loss_sum = 0.0
        for s in range(0, seqlen - 1, chunk):
            e = min(s + chunk, seqlen - 1)
            logits = model.lm_head(hidden[:, s:e]).float()
            loss_sum += torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), ids[:, s + 1 : e + 1].reshape(-1), reduction="sum"
            ).item()
        nll += loss_sum
        ntok += seqlen - 1
    return math.exp(nll / ntok)


def _load_bf16(path: str):
    from eval.model_loader import load_eval_model

    model, _ = load_eval_model(path)
    from accelerate import dispatch_model, infer_auto_device_map

    no_split = ["Qwen3_5MoeDecoderLayer", "Qwen3_5MoeVisionBlock"]
    device_map = infer_auto_device_map(model, no_split_module_classes=no_split, dtype=torch.bfloat16)
    return dispatch_model(model, device_map=device_map)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--w4a16-dir", default=None)
    p.add_argument("--bf16-dir", default=None, help="Fake-quant HF dir for the bf16_hf baseline")
    p.add_argument("--modes", default="w4a16_graph,w4a16_graph_hflayers,w4a16_hf")
    p.add_argument("--prompt-lens", default="128,1024")
    p.add_argument("--batch-sizes", default="1")
    p.add_argument("--gen-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--ppl", action="store_true", help="wikitext-2 PPL of the W4A16 model (seqlen 2048, 16 windows)")
    p.add_argument("--num-layers", type=int, default=None, help="Debug: truncate the W4A16 decoder")
    p.add_argument("--dataset-root", default="/home/mayongge/dataset")
    p.add_argument("--output-json", default=None)
    p.add_argument("--fla", action="store_true", help="Use flash-linear-attention from third_party/bench_deps")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if args.fla:
        enable_fla(ROOT / "third_party" / "bench_deps")
    fla_active = gated_deltanet_backend() == "fla"
    logger.info("GatedDeltaNet kernels: %s", "fla (Triton)" if fla_active else "torch fallback")
    modes = [m for m in args.modes.split(",") if m]
    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    from transformers import AutoTokenizer

    tok_dir = args.w4a16_dir or args.bf16_dir
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    corpus = _wikitext_ids(tokenizer, args.dataset_root)
    results: dict = {
        "config": {k: v for k, v in vars(args).items()},
        "gpu": torch.cuda.get_device_name(0),
        "gated_deltanet_kernels": "fla" if fla_active else "torch",
        "results": [],
    }

    w4_modes = [m for m in modes if m.startswith("w4a16")]
    if w4_modes:
        from auto_quant.export.w4a16_runtime import load_w4a16_model

        _reset_peak()
        t0 = time.perf_counter()
        model = load_w4a16_model(args.w4a16_dir, "cuda:0", num_layers=args.num_layers)
        results["w4a16_load_s"] = time.perf_counter() - t0
        results["w4a16_weights_gb"] = torch.cuda.memory_allocated(0) / 1e9
        results["w4a16_active_decode_gb"] = active_decode_bytes(model) / 1e9
        if args.ppl:
            t0 = time.perf_counter()
            results["w4a16_wikitext2_ppl"] = _w4a16_ppl(model, corpus)
            logger.info("W4A16 wikitext-2 PPL = %.4f (%.0fs)", results["w4a16_wikitext2_ppl"], time.perf_counter() - t0)
        for B in batch_sizes:
            for S in prompt_lens:
                ids = _prompt_batch(corpus, B, S, "cuda:0")
                for mode in w4_modes:
                    _free()
                    _reset_peak()
                    if mode == "w4a16_hf":
                        r = bench_hf_generate(model, ids, args.gen_tokens, args.runs, args.warmup)
                    elif mode == "w4a16_graph_hflayers":
                        r = bench_static(model, ids, args.gen_tokens, args.runs, args.warmup, True, fused=False)
                    elif mode in ("w4a16_graph", "w4a16_static"):
                        r = bench_static(model, ids, args.gen_tokens, args.runs, args.warmup, mode == "w4a16_graph")
                    else:
                        raise SystemExit(f"unknown mode {mode}")
                    r["memory_gb"] = _peak_gb()
                    if B == 1:
                        r["bandwidth_gb_s"] = results["w4a16_active_decode_gb"] * r["decode_tok_s"]
                    r.update(mode=mode, batch_size=B, prompt_len=S, gen_tokens=args.gen_tokens)
                    results["results"].append(r)
                    logger.info(
                        "%-20s B=%d S=%-5d TTFT %.1f ms | decode %.1f tok/s (%.2f ms/step) | TPS %.1f | mem %.2f GB",
                        mode, B, S, r["ttft_ms"], r["decode_tok_s"], r["decode_ms_per_step"], r["tps"], r["memory_gb"],
                    )
        del model
        _free()

    if "bf16_hf" in modes:
        if not args.bf16_dir:
            raise SystemExit("--bf16-dir is required for bf16_hf")
        _reset_peak()
        t0 = time.perf_counter()
        model = _load_bf16(args.bf16_dir)
        results["bf16_load_s"] = time.perf_counter() - t0
        in_dev = model.get_input_embeddings().weight.device
        for B in batch_sizes:
            for S in prompt_lens:
                ids = _prompt_batch(corpus, B, S, in_dev)
                _reset_peak()
                r = bench_hf_generate(model, ids, args.gen_tokens, args.runs, args.warmup)
                r["memory_gb"] = _peak_gb()
                r.update(mode="bf16_hf", batch_size=B, prompt_len=S, gen_tokens=args.gen_tokens)
                results["results"].append(r)
                logger.info(
                    "%-20s B=%d S=%-5d TTFT %.1f ms | decode %.1f tok/s (%.2f ms/step) | TPS %.1f | mem %.2f GB",
                    "bf16_hf", B, S, r["ttft_ms"], r["decode_tok_s"], r["decode_ms_per_step"], r["tps"], r["memory_gb"],
                )
        del model
        _free()

    by_key: dict = {}
    for r in results["results"]:
        by_key.setdefault((r["batch_size"], r["prompt_len"]), {})[r["mode"]] = r
    for (B, S), group in by_key.items():
        ref = group.get("w4a16_hf") or group.get("bf16_hf")
        for mode, r in group.items():
            if ref is not None and r is not ref:
                a, b = r["tokens"], ref["tokens"]
                n = min(a.shape[1], b.shape[1])
                same = (a[:, :n] == b[:, :n]).all(0)
                r["greedy_prefix_match_vs_" + ref["mode"]] = int(same.long().cumprod(0).sum())
    for r in results["results"]:
        r.pop("tokens", None)

    print("\n" + json.dumps(results, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
