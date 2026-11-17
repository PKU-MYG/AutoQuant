#!/usr/bin/env python
"""Evaluate a Gated Linear Attention (GLA) checkpoint: wikitext-2 PPL and held-out readout errors.

PPL uses the pipeline's evaluator (``run_quantization.eval_wikitext2_ppl``:
wikitext-2-raw-v1 ``--split``, non-overlapping ``--seq-len`` windows):
``wikitext2_ppl``. On the first ``--heldout-windows`` windows of the same split
every layer is compared with the FP model (teacher and student each propagated
through their own weights):

* before the RMSNorm (the ``gla_readout_mse`` objective on held-out tokens):
  ``heldout_head_output_mse``, ``heldout_head_output_relative_error`` (pooled
  over layers), ``heldout_head_output_relative_error_mean_over_layers``,
  ``per_layer_head_output_relative_error``;
* after the per-head RMSNorm (gate excluded):
  ``heldout_postnorm_readout_mse`` (pooled, per readout entry),
  ``heldout_postnorm_readout_relative_error`` (pooled),
  ``heldout_postnorm_readout_relative_error_mean_over_layers``,
  ``per_layer_postnorm_readout_relative_error``;
* after the norm, output gate and ``o_proj``:
  ``heldout_attention_output_relative_error``,
  ``per_layer_attention_output_relative_error``;
* the recurrent state ``S_t = diag(alpha_t) S_(t-1) + k_t v_t^T`` (teacher and
  student each from their own keys, values and gates):
  ``heldout_state_mse`` (per-entry MSE pooled over layers),
  ``heldout_state_mse_mean_over_layers``, ``heldout_state_relative_error``,
  ``per_layer_state_mse``, ``per_layer_state_relative_error``.

  python scripts/eval_gla_checkpoint.py --checkpoint runs/gla-w3 --fp-model /path/gla-fp \\
      --dataset-root /path/datasets --device mps --output runs/gla-w3/eval.json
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

from auto_quant.calibration.gla_refinement import heldout_gla_metrics  # noqa: E402
from auto_quant.calibration.qk_refinement import (  # noqa: E402
    checkpoint_sha256,
    runtime_metadata,
    token_windows_sha256,
)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fp-model", default=None, help="FP model for the held-out per-layer metrics")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-batches", type=int, default=0, help="PPL windows (<=0: the full split)")
    parser.add_argument("--heldout-windows", type=int, default=8)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    import auto_quant  # noqa: F401  (registers model_type "gla")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    result = dict(checkpoint=args.checkpoint, sha256=checkpoint_sha256(args.checkpoint), seq_len=args.seq_len,
                  max_batches=args.max_batches, dtype="float32", device=str(device), split=args.split,
                  runtime=runtime_metadata(device))
    if not args.skip_ppl:
        model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float32).to(device)
        model.config.use_cache = False
        evaluate = _load_script("run_quantization").eval_wikitext2_ppl
        start = time.perf_counter()
        result["wikitext2_ppl"] = evaluate(model, tokenizer, device, seqlen=args.seq_len, max_batches=args.max_batches,
                                           dataset_root=args.dataset_root, split=args.split)
        result["ppl_eval_s"] = time.perf_counter() - start
        print(f"wikitext2 {args.split} PPL {result['wikitext2_ppl']:.4f} ({result['ppl_eval_s']:.1f}s)", flush=True)
        del model
    if args.fp_model and args.heldout_windows > 0:
        windows = _load_script("eval_qk_checkpoint")._test_windows(tokenizer, args.dataset_root, args.seq_len,
                                                                   args.heldout_windows, args.split)
        result["heldout_windows_sha256"] = token_windows_sha256(windows)
        start = time.perf_counter()
        result.update(heldout_gla_metrics(args.fp_model, args.checkpoint, windows, args.device))
        result["heldout_eval_s"] = time.perf_counter() - start
        print(f"held-out head-output MSE {result['heldout_head_output_mse']:.5e} (relative "
              f"{result['heldout_head_output_relative_error']:.4e}, mean over layers "
              f"{result['heldout_head_output_relative_error_mean_over_layers']:.4e}) | after RMSNorm MSE "
              f"{result['heldout_postnorm_readout_mse']:.5e}, relative "
              f"{result['heldout_postnorm_readout_relative_error']:.4e} (mean over layers "
              f"{result['heldout_postnorm_readout_relative_error_mean_over_layers']:.4e}) | attention-output "
              f"relative error {result['heldout_attention_output_relative_error']:.4e} | recurrent-state MSE "
              f"{result['heldout_state_mse']:.5e} (relative {result['heldout_state_relative_error']:.4e}) "
              f"({result['heldout_eval_s']:.1f}s)", flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
