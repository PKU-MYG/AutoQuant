#!/usr/bin/env python3
"""Inference speed of a checkpoint served by vLLM (run in the ``vllm`` conda env).

Reports the platform metrics of ``eval/speed.py`` per batch size / prompt length:
``ttft_ms`` (mean wall time of ``max_tokens=1``), ``latency_ms`` (mean wall time of
``--gen-tokens`` forced tokens), ``tps`` = generated tokens / latency and
``decode_tok_s`` = B * (gen - 1) / (latency - ttft). Prompts are consecutive wikitext-2
test tokens from ``--tokens-file`` (``torch.save`` of the eval encoding), so the PPL
(``--ppl-windows`` windows of ``--ppl-seq-len`` via prompt logprobs) is comparable with
``python -m eval`` at the same ``--eval-seq-len`` / ``--max-batches``.

    CUDA_VISIBLE_DEVICES=0,1,2,6 python scripts/bench_vllm_speed.py \\
        --model outputs/qwen35-35b-gptq-rq-norotate-gptq --tp 4 \\
        --tokens-file /tmp/wikitext2_qwen35.pt --output vllm_int4_tp4.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402


def _csv_ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _weights_gib(worker) -> float:
    model = worker.model_runner.model
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors) / 1024**3


def _prompts(tokens: torch.Tensor, batch: int, length: int) -> list[dict]:
    if tokens.numel() < batch * length:
        raise ValueError(f"need {batch * length} tokens, corpus has {tokens.numel()}")
    rows = tokens[: batch * length].view(batch, length).tolist()
    return [{"prompt_token_ids": r} for r in rows]


def _timed(llm: LLM, prompts, params, runs: int) -> float:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        llm.generate(prompts, params, use_tqdm=False)
        times.append(time.perf_counter() - t0)
    return sum(times) / runs


def bench(llm: LLM, tokens: torch.Tensor, B: int, S: int, gen: int, runs: int, warmup: int) -> dict:
    prompts = _prompts(tokens, B, S)
    first = SamplingParams(temperature=0.0, max_tokens=1)
    full = SamplingParams(temperature=0.0, max_tokens=gen, min_tokens=gen, ignore_eos=True)
    for _ in range(warmup):
        llm.generate(prompts, full, use_tqdm=False)
    ttft = _timed(llm, prompts, first, runs)
    total = _timed(llm, prompts, full, runs)
    return {
        "batch_size": B,
        "prompt_len": S,
        "gen_tokens": gen,
        "ttft_ms": ttft * 1e3,
        "latency_ms": total * 1e3,
        "tps": B * gen / total,
        "decode_tok_s": B * (gen - 1) / max(total - ttft, 1e-9),
        "decode_ms_per_step": max(total - ttft, 1e-9) / (gen - 1) * 1e3,
    }


def wikitext_ppl(llm: LLM, tokens: torch.Tensor, windows: int, seq_len: int) -> dict:
    n = min(windows, tokens.numel() // seq_len)
    rows = tokens[: n * seq_len].view(n, seq_len).tolist()
    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    nll, count = 0.0, 0
    for row in rows:
        (out,) = llm.generate([{"prompt_token_ids": row}], params, use_tqdm=False)
        for tok, lp in zip(row[1:], out.prompt_logprobs[1:]):
            nll -= lp[tok].logprob
            count += 1
    return {"windows": n, "seq_len": seq_len, "tokens": count, "ppl": math.exp(nll / count)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--tokens-file", required=True, help="torch.save'd wikitext-2 test token ids")
    p.add_argument("--output", required=True, help="Result JSON path")
    p.add_argument("--label", default=None)
    p.add_argument("--batch-sizes", default="1,4")
    p.add_argument("--prompt-lens", default="128,1024")
    p.add_argument("--gen-tokens", type=int, default=64)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--ppl-windows", type=int, default=4)
    p.add_argument("--ppl-seq-len", type=int, default=512)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--enforce-eager", action="store_true")
    args = p.parse_args()

    tokens = torch.load(args.tokens_file).reshape(-1)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enforce_eager=args.enforce_eager,
    )
    load_s = time.perf_counter() - t0
    try:
        weights = llm.collective_rpc(_weights_gib)
    except Exception as exc:  # noqa: BLE001
        print(f"weights_gib unavailable: {exc}")
        weights = None
    quant = getattr(llm.llm_engine.model_config, "quantization", None)

    results = []
    for B in _csv_ints(args.batch_sizes):
        for S in _csv_ints(args.prompt_lens):
            r = bench(llm, tokens, B, S, args.gen_tokens, args.runs, args.warmup)
            results.append(r)
            print(
                f"[vllm] B={B} S={S}: TTFT {r['ttft_ms']:.1f} ms | decode {r['decode_tok_s']:.1f} tok/s | "
                f"TPS {r['tps']:.1f} | latency {r['latency_ms']:.1f} ms",
                flush=True,
            )
    ppl = wikitext_ppl(llm, tokens, args.ppl_windows, args.ppl_seq_len) if args.ppl_windows > 0 else None
    if ppl:
        print(f"[vllm] wikitext-2 PPL {ppl['ppl']:.4f} ({ppl['windows']} x {ppl['seq_len']})", flush=True)

    summary = {
        "label": args.label or os.path.basename(os.path.normpath(args.model)),
        "model": os.path.abspath(args.model),
        "quantization": quant,
        "tensor_parallel_size": args.tp,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "vllm_config": {
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "enforce_eager": args.enforce_eager,
            "prefix_caching": False,
        },
        "load_s": load_s,
        "weights_gib_per_gpu": weights,
        "results": results,
        "wikitext2": ppl,
    }
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[vllm] wrote {args.output}")


if __name__ == "__main__":
    main()
