#!/usr/bin/env python3
"""Do vLLM and transformers compute the same for one checkpoint? Log-probabilities of the same prompt tokens in both.

    verify_vllm_parity.py capture --backend vllm --model CKPT --data-dir RC_DATA --out vllm.json --tp-size 2 ...
    verify_vllm_parity.py capture --backend hf   --model CKPT --data-dir RC_DATA --out hf.json
    verify_vllm_parity.py compare hf.json vllm.json

The two captures may run in different environments. Each stores, for every prompt position, the log-probability of the token
that follows and the 20 most likely tokens. ``compare`` reports the differences of the former, the agreement of the most
likely token, and the same over the positions where transformers prefers its first token to its second by more than 0.5, where
rounding should not decide. The figures of a quantized checkpoint are to be read next to those of the BF16 model: the kernels
of the engines round differently without any plugin. The vLLM capture also stores the evidence of every rank (which includes
``Site.check``) and its generation speed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
TOP = 20


def _prompts(model: str, data_dir: Path, count: int, length: int) -> list[list[int]]:
    """Problems with their solutions, in equal parts of the three RC datasets."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    fields = {"gsm8k": ("question", "answer"), "math500": ("problem", "solution", "answer"), "humanevalplus": ("prompt", "canonical_solution")}
    texts = []
    for name, keys in fields.items():
        with (data_dir / f"{name}.jsonl").open(encoding="utf-8") as lines:
            rows = [json.loads(line) for _, line in zip(range(math.ceil(count / 3)), lines)]
        texts += ["\n".join(str(row[key]) for key in keys if key in row) for row in rows]
    return [tokenizer(text)["input_ids"][:length] for text in texts[:count]]


def _capture_vllm(args, prompts) -> dict:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("VLLM_DISABLE_PYNCCL", "1")
    os.environ.setdefault("VLLM_PLUGINS", "auto_quant")
    from vllm import LLM, SamplingParams

    from eval.checkpoint import load_eval_checkpoint_config
    from eval.vllm_serving import EngineEvidence, check_ranks, engine_kwargs, plan_vllm

    plan = plan_vllm(args.model, load_eval_checkpoint_config(args.model))
    check_ranks(plan, args.tp_size)
    kwargs = dict(
        model=args.model, dtype="bfloat16", tensor_parallel_size=args.tp_size, max_model_len=args.max_model_len, seed=0,
        gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs, enforce_eager=args.enforce_eager,
        trust_remote_code=True, enable_prefix_caching=False,
    )
    if args.cpu_offload_gb > 0:
        kwargs["cpu_offload_gb"] = args.cpu_offload_gb
    if args.triton_attn:
        kwargs["attention_config"] = {"backend": "TRITON_ATTN"}
    if "vision_config" in json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8")):
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    start = time.time()
    llm = LLM(**(kwargs if plan is None else engine_kwargs(plan, kwargs)))
    evidence = None if plan is None else EngineEvidence(llm, plan)
    loaded = time.time() - start
    requests = [{"prompt_token_ids": ids} for ids in prompts]
    outputs = llm.generate(requests, SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=TOP))
    rows = []
    for ids, output in zip(prompts, outputs, strict=True):
        positions = output.prompt_logprobs[1:]
        rows.append({
            "ids": ids,
            "next": [at[token].logprob for at, token in zip(positions, ids[1:], strict=True)],
            "top": [sorted(((t, p.logprob) for t, p in at.items()), key=lambda item: -item[1])[:TOP] for at in positions],
        })
    start = time.time()
    outputs = llm.generate(requests * args.speed_repeats, SamplingParams(temperature=0, max_tokens=256, ignore_eos=True))
    seconds = time.time() - start
    generated = sum(len(output.outputs[0].token_ids) for output in outputs)
    return {
        "rows": rows, "load_seconds": round(loaded, 1), "generated_tokens": generated, "generation_seconds": round(seconds, 1),
        "tokens_per_second": round(generated / seconds, 1), "evidence": None if evidence is None else evidence.finish(),
    }


def _capture_hf(args, prompts) -> dict:
    os.environ["USE_HUB_KERNELS"] = "0"
    import torch
    from accelerate import dispatch_model, infer_auto_device_map

    from eval.model_loader import load_eval_model

    model, _ = load_eval_model(args.model, dtype=torch.bfloat16, device_map="cpu")
    tables = [(module, module.ngram_embedding) for module in model.modules()
              if isinstance(getattr(module, "ngram_embedding", None), torch.nn.Embedding)]
    for module, _ in tables:  # the n-gram table (41 GB) stays in host memory
        module.ngram_embedding = torch.nn.Identity()
    if torch.cuda.is_available():
        memory = {**{gpu: f"{args.hf_max_mem_gib}GiB" for gpu in range(torch.cuda.device_count())}, "cpu": "512GiB"}
        blocks = list(getattr(model, "_no_split_modules", None) or ["Qwen4MoeTextDecoderLayer", "Qwen3_5MoeDecoderLayer", "LlamaDecoderLayer"])
        dispatch_model(model, device_map=infer_auto_device_map(model, max_memory=memory, no_split_module_classes=blocks), offload_buffers=False)
    for module, table in tables:
        module.ngram_embedding = table
    model.eval()
    device, rows = "cuda:0" if torch.cuda.is_available() else "cpu", []
    for ids in prompts:  # one by one: no padding that could matter
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0, :-1]
        logprobs = logits.float().log_softmax(-1)
        values, tokens = logprobs.topk(TOP, -1)
        following = logprobs.gather(1, torch.tensor(ids[1:], device=logprobs.device)[:, None])[:, 0]
        rows.append({"ids": ids, "next": following.tolist(),
                     "top": [list(zip(t, v, strict=True)) for t, v in zip(tokens.tolist(), values.tolist(), strict=True)]})
    return {"rows": rows}


def compare(reference: dict, other: dict) -> dict:
    """The figures described above; ``reference`` is the capture of transformers."""
    differences, agree, clear, top = [], [], [], []
    for a, b in zip(reference["rows"], other["rows"], strict=True):
        if a["ids"] != b["ids"]:
            raise ValueError("the captures are of different prompts")
        for x, y, first, second in zip(a["next"], b["next"], a["top"], b["top"], strict=True):
            differences.append(abs(x - y))
            agree.append(first[0][0] == second[0][0])
            if first[0][1] - first[1][1] > 0.5:
                clear.append(agree[-1])
            found = dict(map(tuple, second))
            top += [abs(value - found[token]) for token, value in first[:5] if token in found]
    ordered = sorted(differences)

    def mean(values):
        return sum(values) / len(values)

    nll = [-mean([v for row in capture["rows"] for v in row["next"]]) for capture in (reference, other)]
    return {
        "positions": len(differences), "mean_abs": mean(differences), "p99_abs": ordered[int(0.99 * (len(ordered) - 1))],
        "max_abs": ordered[-1], "mean_abs_top5": mean(top), "top1_agreement": mean(agree),
        "top1_agreement_clear": mean(clear) if clear else None, "clear_positions": len(clear),
        "nll_reference": nll[0], "nll_other": nll[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--backend", choices=("vllm", "hf"), required=True)
    capture.add_argument("--model", required=True)
    capture.add_argument("--data-dir", type=Path, required=True)
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--prompts", type=int, default=24)
    capture.add_argument("--length", type=int, default=512)
    capture.add_argument("--speed-repeats", type=int, default=4)
    capture.add_argument("--tp-size", type=int, default=2)
    capture.add_argument("--max-model-len", type=int, default=4096)
    capture.add_argument("--max-num-seqs", type=int, default=128)
    capture.add_argument("--gpu-memory-utilization", type=float, default=0.86)
    capture.add_argument("--cpu-offload-gb", type=float, default=0.0)
    capture.add_argument("--enforce-eager", action="store_true")
    capture.add_argument("--triton-attn", action="store_true")
    capture.add_argument("--hf-max-mem-gib", type=int, default=20)
    against = commands.add_parser("compare")
    against.add_argument("reference", type=Path)
    against.add_argument("other", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        print(json.dumps(compare(*(json.loads(path.read_text()) for path in (args.reference, args.other))), indent=2))
        return
    prompts = _prompts(args.model, args.data_dir, args.prompts, args.length)
    record = (_capture_vllm if args.backend == "vllm" else _capture_hf)(args, prompts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"backend": args.backend, "model": args.model, **record}))
    print(json.dumps({key: value for key, value in record.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
