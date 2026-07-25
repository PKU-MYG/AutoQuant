#!/usr/bin/env bash
# Evaluate a full-precision HF model (PPL + lm-eval QA), ReQuant-style.
#
# Usage:
#   bash scripts/eval_fp_model.sh <fp_model_path> [GPU or GPU list]
#
# Example:
#   bash scripts/eval_fp_model.sh /root/autodl-tmp/models/Llama-2-7b 0
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

FP_MODEL="${1:?Usage: $0 <fp_model_path> [GPU]}"
DEVICE="${2:-0}"

if [[ "${FP_MODEL}" != /* ]]; then
  FP_MODEL="${ROOT}/${FP_MODEL}"
fi

export CUDA_VISIBLE_DEVICES="${DEVICE}"
export AUTOQUANT_DATA_ROOT="${AUTOQUANT_DATA_ROOT:-/root/autodl-tmp/dataset}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

EVAL_MODE="${EVAL_MODE:-both}"
EVAL_DATASETS="${EVAL_DATASETS:-wikitext2,ultrachat_2k,numinamath}"
LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-4}"
EVAL_SEQ_LEN="${EVAL_SEQ_LEN:-2048}"
MAX_BATCHES="${MAX_BATCHES:-16}"
DATASET_ROOT="${DATASET_ROOT:-${AUTOQUANT_DATA_ROOT}}"

MODEL_TAG="$(basename "${FP_MODEL}")"
OUT_DIR="${ROOT}/outputs/${MODEL_TAG}/fp_eval"
LOG="${OUT_DIR}/eval.log"
mkdir -p "${OUT_DIR}"

if [[ "${DEVICE}" == *,* ]]; then
  PLACEMENT="${PLACEMENT:-dispatch}"
else
  PLACEMENT="${PLACEMENT:-auto}"
fi

EXTRA=()
if [[ -n "${MAX_BATCHES}" ]]; then
  EXTRA+=(--max-batches "${MAX_BATCHES}")
fi

echo "[eval_fp] model=${FP_MODEL}"
echo "[eval_fp] output_dir=${OUT_DIR}"
echo "[eval_fp] mode=${EVAL_MODE}"

PYTHONPATH="${ROOT}" python -m eval \
  --fp-model "${FP_MODEL}" \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir "${OUT_DIR}" \
  --eval-mode "${EVAL_MODE}" \
  --eval-datasets "${EVAL_DATASETS}" \
  --eval-seq-len "${EVAL_SEQ_LEN}" \
  --lm-eval-batch-size "${LM_EVAL_BATCH_SIZE}" \
  --placement "${PLACEMENT}" \
  --no-auto-config \
  "${EXTRA[@]}" \
  2>&1 | tee "${LOG}"

echo "[eval_fp] summary -> ${OUT_DIR}/summary.json"
