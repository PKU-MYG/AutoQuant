#!/usr/bin/env bash
# Launch the resumable Qwen3.5-35B-A3B quantization & 10+3 evaluation benchmark.
#
# Example:
#   MODEL_PATH=/share/models/Qwen3.5-35B-A3B \
#   DATASET_ROOT=/path/to/datasets \
#   RC_DATA_DIR=/path/to/rc_data \
#   GPUS=0,1 VLLM_PYTHON=/path/to/vllm-env/bin/python \
#   bash scripts/run_qwen35_35b_a3b_benchmark.sh --precisions W3A16,W4A16,W4A4,W2A16
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

PYTHON="${PYTHON:-python3}"
MODEL_PATH="${MODEL_PATH:-/share/models/Qwen3.5-35B-A3B}"
DATASET_ROOT="${DATASET_ROOT:-datasets}"
RC_DATA_DIR="${RC_DATA_DIR:-datasets/rc_data}"
OUT_DIR="${OUT_DIR:-outputs/qwen35_35b_a3b_benchmark}"
GPUS="${GPUS:-0,1}"
PRECISIONS="${PRECISIONS:-W3A16,W4A16,W4A4,W2A16}"
VLLM_CPU_OFFLOAD_GB="${VLLM_CPU_OFFLOAD_GB:-12}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.86}"

ARGS=(
  --model qwen3.5-35b-a3b
  --model-path "$MODEL_PATH"
  --dataset-root "$DATASET_ROOT"
  --rc-data-dir "$RC_DATA_DIR"
  --output-dir "$OUT_DIR"
  --gpus "$GPUS"
  --precisions "$PRECISIONS"
  --quant-python "$PYTHON"
  --vllm-cpu-offload-gb "$VLLM_CPU_OFFLOAD_GB"
  --vllm-gpu-memory-utilization "$VLLM_GPU_MEM_UTIL"
)

if [[ -n "${VLLM_PYTHON:-}" ]]; then
  ARGS+=(--vllm-python "$VLLM_PYTHON")
fi
if [[ -n "${METHODS:-}" ]]; then
  ARGS+=(--methods "$METHODS")
fi

exec "$PYTHON" -B -u scripts/experiments/moe_benchmark/run_moe_benchmark.py "${ARGS[@]}" "$@"
