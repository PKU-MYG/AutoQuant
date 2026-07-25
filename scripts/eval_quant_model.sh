#!/usr/bin/env bash
# Evaluate an AutoQuant HF checkpoint (PPL / KL / lm-eval QA).
#
# Usage:
#   bash scripts/eval_quant_model.sh <quant_model_dir> [GPU or GPU list]
#
# Examples:
#   bash scripts/eval_quant_model.sh outputs/llama2-7b-gptq-requant-rotate-wikitext2-s512
#   EVAL_MODE=both LM_EVAL_BATCH_SIZE=8 bash scripts/eval_quant_model.sh outputs/... 0,1
#
# Optional env:
#   EVAL_MODE=ppl|qa|both          (default: ppl; quant-only, no FP load)
#   EVAL_DATASETS=wikitext2        (default: wikitext2)
#   LM_EVAL_BATCH_SIZE=4
#   MAX_BATCHES=16                 (PPL window limit; <=0 = full test set)
#   FP_MODEL=/path/to/fp           (optional; only then loads FP for KL/baseline)
#   AUTOQUANT_DATA_ROOT=/path      (dataset mirrors under {root}/datasets/)
#   LOCAL_ONLY=1                   (refuse HF hub if mirror missing)
#   HF_ENDPOINT=https://hf-mirror.com
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

QUANT_MODEL="${1:?Usage: $0 <quant_model_dir> [GPU]}"
DEVICE="${2:-0}"

if [[ "${QUANT_MODEL}" != /* ]]; then
  QUANT_MODEL="${ROOT}/${QUANT_MODEL}"
fi

export CUDA_VISIBLE_DEVICES="${DEVICE}"
export AUTOQUANT_DATA_ROOT="${AUTOQUANT_DATA_ROOT:-/root/autodl-tmp/dataset}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

EVAL_MODE="${EVAL_MODE:-ppl}"
EVAL_DATASETS="${EVAL_DATASETS:-wikitext2}"
LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-4}"
EVAL_SEQ_LEN="${EVAL_SEQ_LEN:-2048}"
MAX_BATCHES="${MAX_BATCHES:-16}"
FP_MODEL="${FP_MODEL:-}"
LOCAL_ONLY="${LOCAL_ONLY:-0}"
EVAL_FP="${EVAL_FP:-0}"

if [[ "${DEVICE}" == *,* ]]; then
  PLACEMENT="${PLACEMENT:-dispatch}"
else
  PLACEMENT="${PLACEMENT:-auto}"
fi

OUT_DIR="${QUANT_MODEL}/eval"
LOG="${OUT_DIR}/eval.log"
mkdir -p "${OUT_DIR}"

DATASET_ROOT="${DATASET_ROOT:-${AUTOQUANT_DATA_ROOT}}"

# Hint when mirrors are missing (non-fatal unless LOCAL_ONLY=1).
if [[ ! -d "${DATASET_ROOT}/datasets/wikitext" && ! -d "${DATASET_ROOT}/wikitext" ]]; then
  echo "[eval] WARN: no local wikitext mirror under ${DATASET_ROOT}." >&2
  echo "[eval]       Prefetch: bash scripts/cache_eval_datasets.sh" >&2
fi

EXTRA=()
if [[ -n "${FP_MODEL}" ]]; then
  EXTRA+=(--fp-model "${FP_MODEL}")
fi
if [[ "${EVAL_FP}" == "1" ]]; then
  EXTRA+=(--eval-fp)
fi
if [[ -n "${MAX_BATCHES}" ]]; then
  EXTRA+=(--max-batches "${MAX_BATCHES}")
fi
if [[ "${LOCAL_ONLY}" == "1" ]]; then
  EXTRA+=(--local-only)
fi

echo "[eval] quant_model=${QUANT_MODEL}"
echo "[eval] output_dir=${OUT_DIR}"
echo "[eval] mode=${EVAL_MODE} datasets=${EVAL_DATASETS}"
echo "[eval] dataset_root=${DATASET_ROOT} local_only=${LOCAL_ONLY}"
echo "[eval] fp_model=${FP_MODEL:-<none; quant-only>}"
echo "[eval] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} placement=${PLACEMENT}"
echo "[eval] log=${LOG}"

PYTHONPATH="${ROOT}" python -m eval \
  --quant-model "${QUANT_MODEL}" \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir "${OUT_DIR}" \
  --eval-mode "${EVAL_MODE}" \
  --eval-datasets "${EVAL_DATASETS}" \
  --eval-seq-len "${EVAL_SEQ_LEN}" \
  --lm-eval-batch-size "${LM_EVAL_BATCH_SIZE}" \
  --placement "${PLACEMENT}" \
  "${EXTRA[@]}" \
  2>&1 | tee "${LOG}"

echo "[eval] summary -> ${OUT_DIR}/summary.json"
if [[ -f "${OUT_DIR}/quant_results.json" ]]; then
  python - <<PY
import json
from pathlib import Path
p = Path("${OUT_DIR}") / "quant_results.json"
data = json.loads(p.read_text())
flat = {k: v for k, v in data.items() if not isinstance(v, dict)}
if flat:
    headers = list(flat.keys())
    print("[eval] quant metrics:")
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    print("| " + " | ".join(str(flat[h]) for h in headers) + " |")
qa = data.get("qa")
if isinstance(qa, dict) and qa.get("acc_avg") is not None:
    print(f"[eval] QA acc_avg={qa['acc_avg']}%")
PY
fi
