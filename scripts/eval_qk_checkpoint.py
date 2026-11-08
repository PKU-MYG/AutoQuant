#!/usr/bin/env python
"""Evaluate a quantized checkpoint: wikitext-2 PPL and held-out q/k logit MSE.

PPL uses the pipeline's evaluator (``run_quantization.eval_wikitext2_ppl``:
wikitext-2-raw-v1 test, non-overlapping ``--seq-len`` windows). The logit MSE
compares every layer's q/k logits with the FP model on the first
``--logit-windows`` test windows (teacher and student each propagated through
their own weights).

  python scripts/eval_qk_checkpoint.py --checkpoint runs/alt --fp-model /path/Qwen2.5-1.5B \\
      --dataset-root /path/datasets --device mps --output runs/alt/eval.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auto_quant.calibration.qk_refinement import checkpoint_sha256, heldout_logit_mse  # noqa: E402


def _ppl_evaluator():
    spec = importlib.util.spec_from_file_location("run_quantization", os.path.join(ROOT, "scripts", "run_quantization.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.eval_wikitext2_ppl


def _test_windows(tokenizer, dataset_root, seqlen, n):
    from datasets import load_dataset

    from auto_quant.calibration.data import resolve_data_root, resolve_datasets_dir

    wiki = resolve_datasets_dir(resolve_data_root(dataset_root)) / "wikitext"
    data = load_dataset(str(wiki), "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids
    return [ids[:, i * seqlen:(i + 1) * seqlen] for i in range(n)]


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fp-model", default=None, help="FP model for the held-out logit MSE")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-batches", type=int, default=0, help="PPL windows (<=0: the full test set)")
    parser.add_argument("--logit-windows", type=int, default=8)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    result = dict(checkpoint=args.checkpoint, sha256=checkpoint_sha256(args.checkpoint), seq_len=args.seq_len,
                  max_batches=args.max_batches, dtype="float32", device=str(device))
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float32).to(device)
    model.config.use_cache = False
    evaluate = _ppl_evaluator()
    _sync(device)
    start = time.perf_counter()
    result["wikitext2_ppl"] = evaluate(model, tokenizer, device, seqlen=args.seq_len,
                                      max_batches=args.max_batches, dataset_root=args.dataset_root)
    _sync(device)
    result["ppl_eval_s"] = time.perf_counter() - start
    print(f"wikitext2 PPL {result['wikitext2_ppl']:.4f} ({result['ppl_eval_s']:.1f}s)", flush=True)
    del model
    if args.fp_model and args.logit_windows > 0:
        windows = _test_windows(tokenizer, args.dataset_root, args.seq_len, args.logit_windows)
        start = time.perf_counter()
        result.update(heldout_logit_mse(args.fp_model, args.checkpoint, windows, args.device))
        result["logit_eval_s"] = time.perf_counter() - start
        print(f"held-out q/k logit MSE {result['heldout_logit_mse']:.5e} ({result['logit_eval_s']:.1f}s)", flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
