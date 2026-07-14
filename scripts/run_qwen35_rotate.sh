#!/usr/bin/env bash
# Qwen3.5-35B RTN + ReQuant + Hadamard rotation (disk-layerwise + torchrun).
# Same launch pattern as the norotate run; rotation is applied per-block on hydrate.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export AUTOQUANT_ACT_KEEP="${AUTOQUANT_ACT_KEEP:-50}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
NPROC="${NPROC:-8}"
OUT="${1:-outputs/qwen35-35b-rtn-rot-rq}"
mkdir -p "$OUT"

exec torchrun --nproc_per_node="$NPROC" scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-rotate-requant.yaml \
  --quantized-model-dir "$OUT" \
  2>&1 | tee "$OUT/run.log"
