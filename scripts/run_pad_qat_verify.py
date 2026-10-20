#!/usr/bin/env python3
"""PAD-QAT paper verification suite (Experiments 1–5).

Minimal go/no-go: Exp1 + Exp3 + Exp5 (real Llama-3-8B block).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_quant.research.pad_qat.llm_block import DEFAULT_MODEL_PATH
from auto_quant.research.pad_qat.suite import run_suite


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bits", type=int, default=2, choices=[2, 3, 4])
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--skip-traj", action="store_true")
    p.add_argument("--n-single", type=int, default=2000)
    p.add_argument("--n-double", type=int, default=2000)
    p.add_argument("--n-group", type=int, default=500)
    p.add_argument("--out-dir", default=str(ROOT / "outputs" / "pad_qat_verify"))
    args = p.parse_args()

    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            args.device = "cpu"

    suite = run_suite(
        bits=args.bits,
        skip_llm=args.skip_llm,
        skip_traj=args.skip_traj,
        model_path=args.model_path,
        device=args.device,
        out_dir=args.out_dir,
        n_single=args.n_single,
        n_double=args.n_double,
        n_group=args.n_group,
    )
    return 0 if suite.get("all_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
