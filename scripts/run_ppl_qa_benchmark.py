#!/usr/bin/env python3
"""Backward-compatible entry point → ``python -m eval``.

Prefer::

    python -m eval --quant-model ... --dataset-root /home/mayongge/dataset \\
        --output-dir .../eval
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

if __name__ == "__main__":
    sys.argv[0] = "eval"
    runpy.run_module("eval", run_name="__main__")
