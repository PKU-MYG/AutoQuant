#!/usr/bin/env python3
"""Balanced input scales for ``--rotate --rotation-mode online_hadamard``.

One pass of the full-precision model over the calibration tokens; the scales go to ``--input-scale-path`` of
``scripts/run_quantization.py`` and from there into the exported checkpoint. They do not depend on the bit widths.

Example::

    python scripts/balance_input_scales.py --pretrained-model /models/Qwen3.5-35B-A3B --device-map auto \\
        --tokens-cache tokens_512x2048.pt --n-samples 512 --seq-len 2048 --output scales.safetensors
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pretrained-model", type=str, required=True)
    p.add_argument("--output", type=str, required=True, help="Scale file to write (.safetensors).")
    p.add_argument("--device-map", type=str, default="auto", help="For from_pretrained ('auto', 'cuda:0', 'cpu').")
    p.add_argument("--n-samples", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", type=str, default="neuralmagic")
    p.add_argument("--dataset-root", type=str, default=None)
    p.add_argument("--tokens-cache", type=str, default=None, help="Token cache of the quantization run.")
    p.add_argument(
        "--tied", action="store_true",
        help="Scales for --fuse-input-scales: equal for attention heads that share a value head (all heads of a "
        "GatedDeltaNet), and matched to the rounding of the norm gains.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from auto_quant.algorithms.transforms.rotation.input_scales import compute_input_scales, save_input_scales
    from auto_quant.calibration.data import build_calibration_batches, get_calibration_batches
    from auto_quant.modeling.moe_unfuse import require_unfused_experts

    config = AutoConfig.from_pretrained(args.pretrained_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.pretrained_model, config=config, dtype=torch.bfloat16, device_map=args.device_map, trust_remote_code=True
    ).eval()
    require_unfused_experts(model, "Balancing the input scales")
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, trust_remote_code=True)
    raw = get_calibration_batches(
        tokenizer, nsamples=args.n_samples, seqlen=args.seq_len, seed=args.seed,
        model_name=Path(args.pretrained_model).resolve().name, dataset=args.dataset, dataset_root=args.dataset_root,
        tokens_cache=args.tokens_cache,
    )
    batches = build_calibration_batches(raw, seqlen=args.seq_len, batch_size=args.batch_size, device="cpu")
    scales = compute_input_scales(model, batches, tied=args.tied)
    save_input_scales(scales, args.output)
    spread = max(float(s.max() / s.min()) for s in scales.values())
    print(f"[Info] {len(scales)} input scales from {len(batches)} batches (max / min up to {spread:.1f}) -> {args.output}")


if __name__ == "__main__":
    main()
