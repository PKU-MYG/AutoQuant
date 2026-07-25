#!/usr/bin/env bash
# Eval PPL + top-20 KL + Acc for Meta-Llama-3-8B RTN+QuaRot sweep checkpoints
# (T ∈ {0,1,2,4,8}).
#
# Usage:
#   bash scripts/eval_rtn_quarot_sweeps.sh
#   SWEEPS="0 1 2" bash scripts/eval_rtn_quarot_sweeps.sh
#   GPU=0 bash scripts/eval_rtn_quarot_sweeps.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export FP_MODEL="${FP_MODEL:-/root/autodl-tmp/models/Meta-Llama-3-8B}"
export LOCAL_ONLY="${LOCAL_ONLY:-1}"
export AUTOQUANT_DATA_ROOT="${AUTOQUANT_DATA_ROOT:-/root/autodl-tmp/dataset}"
export EVAL_DATASETS="${EVAL_DATASETS:-wikitext2,ultrachat_2k,numinamath}"
export MAX_BATCHES="${MAX_BATCHES:--1}"
export LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-4}"

GPU="${GPU:-0}"
SWEEPS="${SWEEPS:-0 1 2 4 8}"
BASE="outputs/Meta-Llama-3-8B/rtn"

out_dir_for_sweep() {
  local t="$1"
  if [[ "${t}" == "0" ]]; then
    echo "${BASE}/rtn_w4_ns512_rot"
  else
    echo "${BASE}/rtn_w4_ns512_rot_requant_s${t}_c2"
  fi
}

echo "[eval sweeps] FP_MODEL=${FP_MODEL}"
echo "[eval sweeps] SWEEPS=${SWEEPS} GPU=${GPU}"
echo "[eval sweeps] data_root=${AUTOQUANT_DATA_ROOT} local_only=${LOCAL_ONLY}"

for T in ${SWEEPS}; do
  QUANT_MODEL="$(out_dir_for_sweep "${T}")"
  if [[ ! -d "${QUANT_MODEL}" ]]; then
    echo "[eval sweeps] SKIP T=${T}: missing ${QUANT_MODEL}" >&2
    continue
  fi
  echo
  echo "============================================================"
  echo "[eval sweeps] T=${T} → ${QUANT_MODEL}"
  echo "============================================================"
  bash scripts/eval_ppl_kl_acc.sh "${QUANT_MODEL}" "${GPU}"
done

echo
echo "[eval sweeps] all requested sweeps finished."
