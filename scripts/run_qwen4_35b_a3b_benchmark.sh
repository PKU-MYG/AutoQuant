#!/usr/bin/env bash
# Launch the resumable Qwen4-35B-A3B quantization & 10+3 evaluation benchmark.
# Requires transformers >= 5.26 (Python >= 3.11) and tiktoken, and vLLM >= 0.36 for the evaluation
# (or EVAL_BACKEND=hf for transformers on several GPUs, about 4-5x slower).
#
# Example:
#   MODEL_PATH=/share/models/Qwen4-35B-A3B \
#   DATASET_ROOT=/path/to/datasets \
#   RC_DATA_DIR=/path/to/rc_data \
#   GPUS=0,1 EVAL_GPUS=0,1 VLLM_PYTHON=/path/to/vllm-0.36/bin/python \
#   bash scripts/run_qwen4_35b_a3b_benchmark.sh --precisions W3A16,W4A16,W4A4,W2A16
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-0}"

PYTHON="${PYTHON:-python3}"
MODEL_PATH="${MODEL_PATH:-/share/models/Qwen4-35B-A3B}"
DATASET_ROOT="${DATASET_ROOT:-datasets}"
RC_DATA_DIR="${RC_DATA_DIR:-datasets/rc_data}"
OUT_DIR="${OUT_DIR:-outputs/qwen4_35b_a3b_benchmark}"
GPUS="${GPUS:-0,1}"
EVAL_GPUS="${EVAL_GPUS:-$GPUS}"
PRECISIONS="${PRECISIONS:-W3A16,W4A16,W4A4,W2A16}"
HF_BATCH_SIZE="${HF_BATCH_SIZE:-24}"
HF_QA_BATCH_SIZE="${HF_QA_BATCH_SIZE:-8}"
HF_MAX_MEM_GIB="${HF_MAX_MEM_GIB:-20}"

ARGS=(
  --model qwen4-35b-a3b
  --model-path "$MODEL_PATH"
  --dataset-root "$DATASET_ROOT"
  --rc-data-dir "$RC_DATA_DIR"
  --output-dir "$OUT_DIR"
  --gpus "$GPUS"
  --eval-gpus "$EVAL_GPUS"
  --precisions "$PRECISIONS"
  --quant-python "$PYTHON"
  --hf-batch-size "$HF_BATCH_SIZE"
  --hf-qa-batch-size "$HF_QA_BATCH_SIZE"
  --hf-max-mem-gib "$HF_MAX_MEM_GIB"
)

if [[ -n "${EVAL_BACKEND:-}" ]]; then
  ARGS+=(--eval-backend "$EVAL_BACKEND")
fi
if [[ -n "${VLLM_PYTHON:-}" ]]; then
  ARGS+=(--vllm-python "$VLLM_PYTHON")
fi
if [[ -n "${VLLM_CPU_OFFLOAD_GB:-}" ]]; then
  ARGS+=(--vllm-cpu-offload-gb "$VLLM_CPU_OFFLOAD_GB")
fi
if [[ -n "${VLLM_GPU_MEM_UTIL:-}" ]]; then
  ARGS+=(--vllm-gpu-memory-utilization "$VLLM_GPU_MEM_UTIL")
fi
if [[ -n "${METHODS:-}" ]]; then
  ARGS+=(--methods "$METHODS")
fi
if [[ -n "${LOCAL_ROTATION_CACHE:-}" ]]; then
  ARGS+=(--local-rotation-cache "$LOCAL_ROTATION_CACHE")
fi

exec "$PYTHON" -B -u scripts/experiments/moe_benchmark/run_moe_benchmark.py "${ARGS[@]}" "$@"
