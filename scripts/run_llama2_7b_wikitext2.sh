#!/usr/bin/env bash
# Quantize Llama-2-7B with AutoQuant (GPTQ + ReQuant, WikiText-2, 512 samples).
# Default: 4-GPU data-parallel calibration via torchrun.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

# Default: with QuaRot. No-rotate: CONFIG=configs/llama2/llama2-7b-gptq-requant-wikitext2.yaml
CONFIG="${CONFIG:-configs/llama2/llama2-7b-gptq-requant-rotate-wikitext2.yaml}"
NPROC="${NPROC:-4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export AUTOQUANT_DATA_ROOT="${AUTOQUANT_DATA_ROOT:-/root/autodl-tmp/dataset}"
# huggingface.co is often unreachable on AutoDL; use mirror for WikiText etc.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "${AUTOQUANT_DATA_ROOT}" outputs

# Log name follows output_dir basename from config when possible
RUN_TAG="$(basename "${CONFIG}" .yaml)"
LOG="outputs/${RUN_TAG}.log"
echo "[run] config=${CONFIG}"
echo "[run] nproc=${NPROC} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[run] log=${LOG}"

torchrun --nproc_per_node="${NPROC}" scripts/run_quantization.py \
  --config "${CONFIG}" \
  "$@" \
  2>&1 | tee "${LOG}"
