#!/usr/bin/env python3
"""Pack fake-quant layer checkpoints into uint8 int4 shards."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_quant.export.int4_runtime import pack_model_from_layer_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fake-quant-dir",
        required=True,
        help="Assembled fake-quant output dir containing layers/layer_*.pt",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where to write int4_*.pt shards (default: <fake-quant-dir>/int4)",
    )
    parser.add_argument("--layers-subdir", default="layers")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    fake_quant_dir = Path(args.fake_quant_dir)
    output_dir = Path(args.output_dir or (fake_quant_dir / "int4"))
    out = pack_model_from_layer_dir(fake_quant_dir, output_dir, layers_subdir=args.layers_subdir)
    print(f"Packed int4 checkpoint -> {out}")


if __name__ == "__main__":
    main()
