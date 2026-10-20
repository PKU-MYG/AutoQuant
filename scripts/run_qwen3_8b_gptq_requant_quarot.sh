#!/usr/bin/env bash
# Qwen3-8B W4A16: GPTQ + ReQuant + QuaRot, 8-GPU disk-layerwise.
#
#   conda activate autoquant
#   bash scripts/run_qwen3_8b_gptq_requant_quarot.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="${PYTHONPATH:-$ROOT}"
export AUTOQUANT_ACT_KEEP="${AUTOQUANT_ACT_KEEP:-50}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

NPROC="${NPROC:-8}"
OUT="${1:-outputs/Qwen3-8B/w4a16-quarot-gptq-requant}"
mkdir -p "$OUT"

exec torchrun --nproc_per_node="$NPROC" scripts/run_quantization.py \
  --config configs/qwen3/qwen3-8b-gptq-requant-rotate.yaml \
  --quantized-model-dir "$OUT" \
  2>&1 | tee "$OUT/run.log"
