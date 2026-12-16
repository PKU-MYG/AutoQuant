#!/usr/bin/env bash
# Acceptance matrix for the calibration-order changes (docs/calibration_order.md).
#
# Prints one command per run; RUN=1 executes them one after another on the
# devices named below. Every run loads its checkpoint from disk, uses the same
# 512 disjoint WikiText-2 training windows of 1024 tokens (seed 20261215),
# evaluates on held-out WikiText-2 test windows, exports nothing and writes
# $OUT/<run>/result.json. A run whose directory exists is skipped, never
# overwritten.
#
#   Experiment A  GPTQ family, group order: registration (before the fix) vs dependency
#   Experiment B  RTN + ReQuant, statistics schedule: single_pass vs dependency_aware
#
# Fixed: BF16, symmetric G128, GPTQ block 128, activation ordering, damping
# 0.01, no rotation, no clip search, GPTAQ alpha 0.25, ReQuant parallel_greedy
# / exact threshold / paired / 4 sweeps / 2 candidates / min_gain_eps 0.2 /
# lambda_anchor 0. Varied: W4 and W3; ReQuant off, and on with beta 0, 0.25, 1.
#
# Usage:
#   scripts/acceptance/calibration_order_matrix.sh                 # list the commands
#   RUN=1 GPUS=6 EXPERIMENTS=B MODELS=dense scripts/acceptance/calibration_order_matrix.sh
#   RUN=1 GPUS=4,5,6,7 MODELS=moe BITS=4 scripts/acceptance/calibration_order_matrix.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=${PY:-/root/miniconda3/envs/autoquant/bin/python}
MOE=${MOE:-/share/models/Qwen3.5-35B-A3B}
DENSE=${DENSE:-/share/models/Qwen3-0.6B}
DATA=${DATA:-/home/mayongge/dataset}
OUT=${OUT:-outputs/calibration_order_acceptance}
# Physical devices of this run. Calibration uses the first one; the MoE model
# (70 GB in BF16) is evaluated spread over all of them, so it needs four.
GPUS=${GPUS:-4,5,6,7}
VISIBLE=$GPUS
EVAL_GPUS=$(seq -s, 0 $(( $(tr ',' '\n' <<<"$GPUS" | wc -l) - 1 )))
EXPERIMENTS=${EXPERIMENTS:-"A B"}
MODELS=${MODELS:-"dense moe"}
BITS=${BITS:-"4 3"}
BETAS=${BETAS:-"none 0 0.25 1"}
N=${N:-512}; SEQ=${SEQ:-1024}; SEED=${SEED:-20261215}
DIAG=${DIAG:-4}                  # calibration windows per block for the residual diagnostics
RUN=${RUN:-0}

emit() {  # emit <run name> <args...>
  local name=$1; shift
  local dir="$OUT/$name"
  local cmd=(env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
             PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="$VISIBLE"
             "$PY" -u scripts/acceptance/calibration_order_run.py "$@"
             --n-samples "$N" --seq-len "$SEQ" --seed "$SEED" --dataset-root "$DATA"
             --diagnose-windows "$DIAG" --out "$dir")
  if [ -e "$dir" ]; then echo "# skip (exists): $dir"; return; fi
  echo "${cmd[*]}"
  if [ "$RUN" = 1 ]; then mkdir -p "$OUT"; "${cmd[@]}" 2>&1 | tee "$OUT/$name.log"; fi
}

for model in $MODELS; do
  if [ "$model" = moe ]; then
    if [ "$(tr ',' '\n' <<<"$GPUS" | wc -l)" -lt 4 ]; then
      echo "# MODELS=moe needs four devices in GPUS (got $GPUS) to evaluate the 35B model" >&2; exit 2
    fi
    # 35B does not fit one 24 GB device: blocks stream CPU <-> GPU, activations stay on the host.
    place=(--model "$MOE" --device cuda:0 --device-map 0,cpu --acts-device cpu --hessian-device cuda
           --batch-size 8 --eval-device-map "$EVAL_GPUS" --eval-batch-size 2)
  else
    place=(--model "$DENSE" --device cuda:0 --batch-size 8)
  fi
  for bits in $BITS; do
    for beta in $BETAS; do
      tag="${model}_w${bits}_beta${beta}"
      for experiment in $EXPERIMENTS; do
        if [ "$experiment" = A ]; then
          for algorithm in gptq gptaq; do
            for order in registration dependency; do
              emit "A_${algorithm}_${order}_${tag}" "${place[@]}" --algorithm "$algorithm" --order "$order" \
                   --bits "$bits" --group-size 128 --requant-beta "$beta"
            done
          done
        elif [ "$beta" != none ]; then  # Experiment B needs ReQuant: plain RTN has no schedule
          for schedule in single_pass dependency_aware; do
            emit "B_rtn_${schedule}_${tag}" "${place[@]}" --algorithm rtn --schedule "$schedule" \
                 --bits "$bits" --group-size 128 --requant-beta "$beta"
          done
        fi
      done
    done
  done
done
