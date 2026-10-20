#!/usr/bin/env bash
# ReQuant-style eval on a quantized HF checkpoint:
#   quant PPL + top-20 KL + QA accuracy.
#
# FP_MODEL is the KL teacher only (ref_logits cache + lm_head). It is NOT
# evaluated for PPL/QA unless EVAL_FP=1.
#
# Usage:
#   bash scripts/eval_ppl_kl_acc.sh [quant_model_dir] [GPU]
#
# Defaults:
#   quant: outputs/llama2-7b-gptq-requant-rotate-wikitext2-s512
#   fp:    /root/autodl-tmp/models/Llama-2-7b  (required for KL)
#
# Optional env overrides:
#   FP_MODEL=/path/to/fp
#   EVAL_FP=1                   # also measure FP baseline (usually off)
#   EVAL_DATASETS=wikitext2,ultrachat_2k,numinamath
#   MAX_BATCHES=-1              # full test set; use 16 for a quick smoke
#   LM_EVAL_BATCH_SIZE=4         # default: 4 for QA_BACKEND=hf, auto for vllm
#   EVAL_SEQ_LEN=2048
#   LOCAL_ONLY=1                # require datasets/ mirrors
#   AUTOQUANT_DATA_ROOT=/root/autodl-tmp/dataset
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

QUANT_MODEL="${1:-outputs/qwen35-35b-gptq-rq-norotate}"
DEVICE="${2:-0}"

export AUTOQUANT_DATA_ROOT="${AUTOQUANT_DATA_ROOT:-/home/mayongge/dataset}"
export FP_MODEL="${FP_MODEL:-/share/models/Qwen3.5-35B-A3B}"
export EVAL_MODE=both
export EVAL_DATASETS="${EVAL_DATASETS:-wikitext2}"
export MAX_BATCHES="${MAX_BATCHES:-16}"
export LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-}"
export EVAL_SEQ_LEN="${EVAL_SEQ_LEN:-2048}"
export LOCAL_ONLY="${LOCAL_ONLY:-0}"
export EVAL_FP="${EVAL_FP:-0}"

if [[ ! -e "${FP_MODEL}" ]]; then
  echo "[eval] ERROR: FP_MODEL not found: ${FP_MODEL}" >&2
  echo "[eval] Set FP_MODEL=/path/to/fp for KL teacher." >&2
  exit 1
fi

if [[ ! -d "${AUTOQUANT_DATA_ROOT}/datasets/wikitext" && ! -d "${AUTOQUANT_DATA_ROOT}/wikitext" ]]; then
  echo "[eval] Local PPL datasets missing under ${AUTOQUANT_DATA_ROOT}."
  echo "[eval] Caching mirrors now (SKIP_NUMINAMATH=${SKIP_NUMINAMATH:-1}) ..."
  SKIP_NUMINAMATH="${SKIP_NUMINAMATH:-1}" bash "${ROOT}/scripts/cache_eval_datasets.sh"
fi

echo "[eval] quant PPL + KL + Acc (ReQuant-style; FP is teacher only)"
echo "[eval] quant=${QUANT_MODEL}"
echo "[eval] fp_teacher=${FP_MODEL} eval_fp=${EVAL_FP}"
echo "[eval] datasets=${EVAL_DATASETS} max_batches=${MAX_BATCHES}"
echo "[eval] data_root=${AUTOQUANT_DATA_ROOT}"

bash "${ROOT}/scripts/eval_quant_model.sh" "${QUANT_MODEL}" "${DEVICE}"
