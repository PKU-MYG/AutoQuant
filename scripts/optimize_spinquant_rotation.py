#!/usr/bin/env python3
"""Train SpinQuant R1/R2 (Cayley SGD) and export a Meta-compatible R.bin.

Supports dense (Llama / Qwen2 / Qwen3) and homogeneous MoE full-attention
stacks (Qwen2-MoE / Mixtral-style). Hybrid attention (Qwen3.5) is unsupported.

Example:

  python scripts/optimize_spinquant_rotation.py \\
    --pretrained-model /path/to/Qwen3-0.6B \\
    --output-rotation-path outputs/qwen3_R.bin \\
    --iters 50 --seq-len 512 --n-samples 32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Allow running without installing the package.
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrained-model", type=str, required=True)
    p.add_argument(
        "--output-rotation-path",
        type=str,
        required=True,
        help="Destination for Meta-compatible R.bin (R1 + per-layer R2).",
    )
    p.add_argument("--device", type=str, default=None, help="e.g. cuda:0 (default: cuda if available).")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-samples", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument(
        "--dataset",
        type=str,
        default="neuralmagic",
        choices=("neuralmagic", "wikitext2", "ultrachat_2k", "numinamath"),
    )
    p.add_argument("--dataset-root", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    from auto_quant.algorithms.transforms.rotation.spinquant import (
        SpinQuantConfig,
        SpinQuantPreprocessor,
        export_optimized_rotations,
    )
    from auto_quant.algorithms.transforms.rotation.transform import (
        _assert_spinquant_supported,
        _calib_batches_to_dataloader,
    )
    from auto_quant.calibration.data import (
        build_calibration_batches,
        get_calibration_batches,
    )
    from auto_quant.modeling.analyzer import ModelAnalyzer
    from auto_quant.modeling.moe_unfuse import (
        patch_fused_moe_loading,
        prepare_fused_moe_after_load,
    )

    print(f"[Info] loading {args.pretrained_model} on {device}")
    from auto_quant.modeling.qwen35_mtp import install_qwen35_mtp_support

    install_qwen35_mtp_support()
    moe_patched = patch_fused_moe_loading(args.pretrained_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.pretrained_model,
        dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
    )
    prepare_fused_moe_after_load(model, moe_patched)
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model, trust_remote_code=True
    )

    analyzer = ModelAnalyzer(model)
    _assert_spinquant_supported(analyzer)

    model_name = Path(args.pretrained_model).resolve().name
    raw = get_calibration_batches(
        tokenizer,
        nsamples=args.n_samples,
        seqlen=args.seq_len,
        model_name=model_name,
        seed=args.seed,
        dataset=args.dataset,
        dataset_root=args.dataset_root,
    )
    batches = build_calibration_batches(
        raw, seqlen=args.seq_len, batch_size=args.batch_size, device="cpu"
    )
    dataloader = _calib_batches_to_dataloader(batches)

    cfg = SpinQuantConfig(
        r1=True,
        r2=True,
        r3=False,
        r4=False,
        trainable_rotation=True,
        online_r1_rotation=False,
        fuse_rmsnorm=True,
        untie_embeddings=True,
        iters=args.iters,
        lr=args.lr,
        device=str(device),
    )
    print(
        f"[Info] training SpinQuant rotations for {args.iters} iters "
        f"(lr={args.lr}, samples={len(batches)})"
    )
    with torch.enable_grad():
        SpinQuantPreprocessor(model, cfg).preprocess(dataloader)

    out = export_optimized_rotations(
        model,
        args.output_rotation_path,
        head_dim=analyzer.head_dim,
    )
    print(f"[Info] optimized rotations saved -> {out}")


if __name__ == "__main__":
    main()
