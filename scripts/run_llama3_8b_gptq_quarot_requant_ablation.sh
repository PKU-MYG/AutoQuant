#!/usr/bin/env bash
# Llama-3-8B weight-only GPTQ + QuaRot, with / without ReQuant.
# ``rq`` and ``rq_noqk`` both run per-layer ReQuant (QK-coupled ReQuant was removed).
#
#   conda activate autoquant
#   bash scripts/run_llama3_8b_gptq_quarot_requant_ablation.sh base      # GPTQ + QuaRot
#   bash scripts/run_llama3_8b_gptq_quarot_requant_ablation.sh rq        # + ReQuant
#   bash scripts/run_llama3_8b_gptq_quarot_requant_ablation.sh rq_noqk   # same as rq
#
# Env: GPUS (default 0,1,2,3,4,5,6,7), BITS (3), A_BITS (16), N_SAMPLES (512),
#      DATASET (wikitext2), MODEL, OUT_ROOT, MASTER_PORT.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VARIANT="${1:?usage: $0 base|rq|rq_noqk}"
MODEL="${MODEL:-/share/models/Meta-Llama-3-8B}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
BITS="${BITS:-3}"
A_BITS="${A_BITS:-16}"
A_CLIP_RATIO="${A_CLIP_RATIO:-0.9}"
N_SAMPLES="${N_SAMPLES:-512}"
DATASET="${DATASET:-wikitext2}"
OUT_ROOT="${OUT_ROOT:-outputs/Meta-Llama-3-8B}"
MASTER_PORT="${MASTER_PORT:-29500}"

export PYTHONPATH="${PYTHONPATH:-$ROOT}"
export AUTOQUANT_ACT_KEEP="${AUTOQUANT_ACT_KEEP:-50}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export CUDA_VISIBLE_DEVICES="$GPUS"

NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
DEVICE_MAP=$(seq -s, 0 $((NPROC - 1)))

case "$VARIANT" in
  base)    RQ_ARGS=() ;;
  rq|rq_noqk) RQ_ARGS=(--requant) ;;
  *) echo "unknown variant: $VARIANT (base|rq|rq_noqk)" >&2; exit 2 ;;
esac

OUT="${OUT_ROOT}/w${BITS}a${A_BITS}-quarot-gptq-${VARIANT}-${DATASET}-n${N_SAMPLES}"
mkdir -p "$OUT"
echo "[run] variant=${VARIANT} W${BITS}A${A_BITS} gpus=${GPUS} out=${OUT}"

torchrun --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" scripts/run_quantization.py \
  --pretrained-model "$MODEL" \
  --quantized-model-dir "$OUT" \
  --algorithm gptq --bits "$BITS" --group-size -1 --w-asym \
  --a-bits "$A_BITS" --a-group-size -1 --a-asym --a-clip-ratio "$A_CLIP_RATIO" \
  --act-order --clip-scale-search \
  --rotate --rotation-mode quarot --online-compensation --no-tie-gating \
  --dataset "$DATASET" --dataset-root /home/mayongge/dataset \
  --n-samples "$N_SAMPLES" --seq-len 2048 --seed 0 \
  --device-map "$DEVICE_MAP" --acts-device cpu --disk-layerwise \
  --requant-sweeps 4 --requant-candidates 2 --requant-beta 0.25 --requant-min-gain-eps 0.2 \
  "${RQ_ARGS[@]}" \
  --eval-ppl --eval-seq-len 2048 --eval-max-batches 0 \
  2>&1 | tee "$OUT/run.log"
