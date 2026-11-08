#!/usr/bin/env python
"""Refine the q/k integer codes of a saved quantized checkpoint.

  --mode independent   original ReQuant Phase-2 on q_proj and k_proj separately
  --mode alternating   alternating Q/K sweeps on the joint pre-softmax logits

The checkpoint must come from ``scripts/run_quantization.py --disk-layerwise``
(``quantizers.pt`` holds the fixed scales / zero-points). Output: the same
checkpoint format with refined q/k weights and ``qk_refinement.json``
(settings, source hash, wall time, peak allocated memory, per-layer moves and
calibration logit MSE).

  python scripts/refine_qk_checkpoint.py --mode alternating \\
      --fp-model /path/Qwen2.5-1.5B --checkpoint runs/ptq --output-dir runs/alt \\
      --dataset wikitext2 --dataset-root /path/datasets --device mps
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.calibration.qk_refinement import QKRefineSettings, refine_checkpoint  # noqa: E402
from auto_quant.kernels.qk_refine import QK_MODES  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=QK_MODES, required=True)
    parser.add_argument("--fp-model", required=True, help="full-precision teacher model directory")
    parser.add_argument("--checkpoint", required=True, help="quantized checkpoint to start from")
    parser.add_argument("--output-dir", default=None, help="where to write the refined checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=4, help="Q and K sweeps (independent: ReQuant sweeps)")
    parser.add_argument("--radius", type=int, default=2, help="integer search radius (ReQuant candidates)")
    parser.add_argument("--beta", type=float, default=0.3, help="independent: ReQuant beta")
    parser.add_argument("--min-gain-eps", type=float, default=0.2, help="independent: ReQuant min gain eps")
    parser.add_argument("--no-act-order", action="store_true", help="independent: natural column order")
    parser.add_argument("--block", type=int, default=64, help="alternating: column block size")
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default="wikitext2")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--max-layers", type=int, default=None, help="refine only the first N layers (smoke runs)")
    parser.add_argument("--mem-poll-ms", type=float, default=2.0, help="MPS peak-memory polling period")
    parser.add_argument("--json", default=None, help="also write the result JSON here")
    args = parser.parse_args()

    settings = QKRefineSettings(
        mode=args.mode, rounds=args.rounds, radius=args.radius, beta=args.beta,
        min_gain_eps=args.min_gain_eps, act_order=not args.no_act_order, block=args.block,
        nsamples=args.n_samples, seqlen=args.seq_len, seed=args.seed, dataset=args.dataset,
        dataset_root=args.dataset_root,
    )
    result = refine_checkpoint(
        args.fp_model, args.checkpoint, args.output_dir, settings, args.device,
        log=lambda msg: print(msg, flush=True), mem_poll_s=args.mem_poll_ms / 1e3, max_layers=args.max_layers,
    )
    summary = {k: v for k, v in result.items() if k != "per_layer"}
    print(json.dumps(summary, indent=2), flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
