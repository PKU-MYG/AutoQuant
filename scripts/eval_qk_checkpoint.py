#!/usr/bin/env python
"""Evaluate a quantized checkpoint: wikitext-2 PPL and held-out attention fidelity.

PPL uses the pipeline's evaluator (``run_quantization.eval_wikitext2_ppl``:
wikitext-2-raw-v1 ``--split``, non-overlapping ``--seq-len`` windows; use
``--split validation`` for model selection and keep ``test`` for the final
numbers). On the first ``--logit-windows`` windows of the same split, every
layer is compared with the FP model (teacher and student each propagated
through their own weights): q/k logit MSE, attention KL(p* || p) per query,
and the attention block output error.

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

from auto_quant.calibration.qk_refinement import (  # noqa: E402
    checkpoint_sha256,
    heldout_attention_metrics,
    token_windows_sha256,
    runtime_metadata,
)


def _ppl_evaluator():
    spec = importlib.util.spec_from_file_location("run_quantization", os.path.join(ROOT, "scripts", "run_quantization.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.eval_wikitext2_ppl


def _test_windows(tokenizer, dataset_root, seqlen, n, split="test"):
    from datasets import load_dataset

    from auto_quant.calibration.data import resolve_data_root, resolve_datasets_dir

    root = resolve_datasets_dir(resolve_data_root(dataset_root))
    wiki = root / "wikitext" if root else None
    data = load_dataset(str(wiki) if wiki and wiki.exists() else "Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids
    if ids.shape[1] < n * seqlen:
        raise ValueError(f"{split} contains fewer than {n} complete {seqlen}-token windows")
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
    parser.add_argument("--logit-windows", type=int, default=8, help="held-out windows for the per-layer metrics")
    parser.add_argument("--split", choices=("test", "validation"), default="test",
                        help="wikitext-2 split for PPL and the held-out metrics")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--windows-file", default=None, help="frozen [windows, seq_len] tokens for both PPL and attention")
    parser.add_argument("--tile", type=int, default=32)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from eval.model_loader import load_eval_model

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    result = dict(checkpoint=args.checkpoint, sha256=checkpoint_sha256(args.checkpoint), seq_len=args.seq_len,
                  max_batches=args.max_batches, dtype="float32", device=str(device), split=args.split,
                  runtime=runtime_metadata(device))
    frozen = None
    if args.windows_file:
        frozen = torch.load(args.windows_file, map_location="cpu", weights_only=True)
        if not torch.is_tensor(frozen) or frozen.ndim != 2 or frozen.shape[1] != args.seq_len:
            raise ValueError("windows-file must be a [windows, seq_len] integer token tensor")
        frozen = list(frozen.to(torch.int64).split(1))
        result["evaluation_windows_sha256"] = token_windows_sha256(frozen)
    if not args.skip_ppl:
        # With the online rotations and activation quantizers its weights were made for.
        model = load_eval_model(args.checkpoint, dtype=torch.float32)[0].to(device)
        model.config.use_cache = False
        evaluate = _ppl_evaluator()
        _sync(device)
        start = time.perf_counter()
        if frozen is None:
            result["wikitext2_ppl"] = evaluate(model, tokenizer, device, seqlen=args.seq_len,
                                              max_batches=args.max_batches, dataset_root=args.dataset_root,
                                              split=args.split)
        else:
            # The same shifted-token cross entropy and non-overlapping windows as
            # the repository evaluator, with the input tokens frozen across arms.
            import torch.nn.functional as F
            nll, count = 0.0, 0
            model.eval()
            with torch.no_grad():
                for batch in frozen[:args.max_batches if args.max_batches > 0 else len(frozen)]:
                    batch = batch.to(device)
                    logits = model(batch).logits[:, :-1].float()
                    labels = batch[:, 1:]
                    nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"))
                    count += labels.numel()
            result["wikitext2_ppl"] = float(torch.exp(torch.tensor(nll / count, dtype=torch.float64)))
            result["ppl_target_tokens"] = count
            result["ppl_evaluator"] = "frozen windows, FP32 logits, shifted-token cross entropy, sum NLL / target-token count"
        _sync(device)
        result["ppl_eval_s"] = time.perf_counter() - start
        print(f"wikitext2 {args.split} PPL {result['wikitext2_ppl']:.4f} ({result['ppl_eval_s']:.1f}s)", flush=True)
        del model
    if args.fp_model and args.logit_windows > 0:
        windows = (frozen[:args.logit_windows] if frozen is not None else
                   _test_windows(tokenizer, args.dataset_root, args.seq_len, args.logit_windows, args.split))
        start = time.perf_counter()
        result.update(heldout_attention_metrics(args.fp_model, args.checkpoint, windows, args.device, tile=args.tile))
        result["logit_eval_s"] = time.perf_counter() - start
        print(f"held-out q/k logit MSE {result['heldout_logit_mse']:.5e} | mean attention KL "
              f"{result['mean_kl']:.4e} (max {result['max_kl']:.4e}) | mean attention-output error "
              f"{result['mean_attn_out_err']:.4e} ({result['logit_eval_s']:.1f}s)", flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
