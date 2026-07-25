#!/usr/bin/env bash
# Mirror eval/PPL datasets into AUTOQUANT_DATA_ROOT/datasets/ for offline eval.
#
# Usage:
#   bash scripts/cache_eval_datasets.sh
#   SKIP_NUMINAMATH=1 bash scripts/cache_eval_datasets.sh
#
# Layout (matches auto_quant.calibration.text_data):
#   ${AUTOQUANT_DATA_ROOT}/datasets/wikitext
#   ${AUTOQUANT_DATA_ROOT}/datasets/ultrachat_2k
#   ${AUTOQUANT_DATA_ROOT}/datasets/NuminaMath-1.5
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export AUTOQUANT_DATA_ROOT="${AUTOQUANT_DATA_ROOT:-/root/autodl-tmp/dataset}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
TARGET="${AUTOQUANT_DATA_ROOT}/datasets"
SKIP_NUMINAMATH="${SKIP_NUMINAMATH:-0}"

mkdir -p "${TARGET}"
echo "[cache] HF_ENDPOINT=${HF_ENDPOINT}"
echo "[cache] target=${TARGET}"

python - <<PY
import os
import sys
import traceback
from pathlib import Path

from huggingface_hub import snapshot_download
from datasets import load_dataset

target = Path("${TARGET}")
skip_numina = os.environ.get("SKIP_NUMINAMATH", "0") == "1"

PLAN = [
    {
        "repo_id": "Salesforce/wikitext",
        "local": target / "wikitext",
        "verify": dict(name="wikitext-2-raw-v1", split="test"),
    },
    {
        "repo_id": "HuggingFaceH4/ultrachat_200k",
        "local": target / "ultrachat_2k",
        "verify": dict(split="test_sft[:4]"),
    },
    {
        "repo_id": "AI-MO/NuminaMath-1.5",
        "local": target / "NuminaMath-1.5",
        "verify": dict(split="train[:4]"),
        "skip": skip_numina,
    },
]

ALLOW = ["*.parquet", "*.json", "*.jsonl", "*.arrow", "*.csv", "README.md", "LICENSE*"]
ok, failed, skipped = [], [], []

for item in PLAN:
    repo_id = item["repo_id"]
    local_dir = item["local"]
    if item.get("skip"):
        skipped.append(repo_id)
        print(f"[SKIP] {repo_id}")
        continue
    print(f"\n[Step] {repo_id} -> {local_dir}")
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(local_dir),
            allow_patterns=ALLOW,
        )
        verify = item["verify"]
        split = verify.pop("split", None)
        name = verify.pop("name", None)
        if name is not None:
            ds = load_dataset(str(local_dir), name, split=split)
        else:
            ds = load_dataset(str(local_dir), split=split)
        print(f"[OK] verify n={len(ds)}")
        ok.append(repo_id)
    except Exception as e:
        failed.append((repo_id, str(e)))
        print(f"[FAIL] {repo_id}: {e}")
        traceback.print_exc(limit=2)

print("\n==== Summary ====")
print("OK:", ok)
print("Skipped:", skipped)
if failed:
    print("Failed:", failed)
    sys.exit(1)
PY

echo "[Done] offline eval datasets under ${TARGET}"
