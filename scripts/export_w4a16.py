#!/usr/bin/env python3
"""Export a fake-quant AutoQuant run to a real packed W4A16 (int4) safetensors checkpoint."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_quant.export.int4_checkpoint import export_w4a16_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-quant-dir", required=True, help="AutoQuant output dir with safetensors + quantizers.pt")
    parser.add_argument("--output-dir", default=None, help="Default: <fake-quant-dir>-w4a16")
    parser.add_argument("--device", default="cpu", help="Device used to recover/pack codes (e.g. cuda)")
    parser.add_argument("--max-shard-gb", type=float, default=5.0)
    parser.add_argument(
        "--drop-prefix",
        action="append",
        default=None,
        help="Tensor-name prefix to omit (repeatable; default: mtp.)",
    )
    parser.add_argument("--no-strict", action="store_true", help="Do not fail on fake-quant round-trip mismatches")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    src = Path(args.fake_quant_dir)
    out = Path(args.output_dir) if args.output_dir else src.with_name(src.name + "-w4a16")
    meta = export_w4a16_checkpoint(
        src,
        out,
        drop_prefixes=tuple(args.drop_prefix) if args.drop_prefix else ("mtp.",),
        device=args.device,
        max_shard_gb=args.max_shard_gb,
        strict=not args.no_strict,
    )
    print(json.dumps(meta, indent=2))
    print(f"W4A16 checkpoint -> {out}")


if __name__ == "__main__":
    main()
