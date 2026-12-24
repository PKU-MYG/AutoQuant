"""Where the rotation study of Qwen4-35B-A3B reads and writes. Every path can be set in the environment."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: The original checkpoint.
MODEL = os.environ.get("QWEN4_MODEL", "Qwen4-35B-A3B")
#: The data sets, as ``--dataset-root`` of scripts/run_quantization.py.
DATASETS = Path(os.environ.get("QWEN4_DATASETS", "dataset"))
#: Everything the study writes: tokens, fitted rotations, states, scores, tables. The paths in the plans (*.json) are relative to it.
WORK = Path(os.environ.get("QWEN4_WORK", "qwen4_rotation")).absolute()
RESULTS = WORK / "results"
#: Evaluation windows and the calibration tokens (both written by make_tokens.py).
WINDOWS = WORK / "tokens" / "eval_windows.pt"
CALIBRATION = WORK / "tokens" / "calibration.pt"
