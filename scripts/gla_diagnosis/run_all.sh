#!/usr/bin/env bash
# GLA Q/K refinement regression: build every arm from one GPTQ W3A16 start, evaluate, diagnose, summarize.
#
#   FP=/path/to/gla-340M-15B RUN=/path/to/run [DATA=/path/to/datasets] [GPUS="0 1 2 3 4 5 6 7"] \
#       bash scripts/gla_diagnosis/run_all.sh
#
# FP    full-precision fla-hub/gla-340M-15B directory (teacher, GPTQ source)
# RUN   output directory (created); one subdirectory per checkpoint, eval/, logs/, diagnosis/
# DATA  dataset root holding a ``wikitext`` mirror (optional; unset: the Hugging Face Hub)
# GPUS  CUDA device indices to use (default: every GPU nvidia-smi lists); one job per GPU at a time
# STEPS subset of "1 2 3 4 5 6" (default all); PY python executable (default python)
#
# Every refinement uses the same start checkpoint, calibration (16 x 1024 WikiText-2 train tokens, seed 0) and
# radius 2; every evaluation uses the same WikiText-2 test windows. Steps skip outputs that already exist.
#
#  1  start            GPTQ W3A16 (group 128, asymmetric, act order; 128 x 2048 WikiText-2 train tokens, seed 0)
#  2  refinements (parallel)
#       independent_requant_qk  ReQuant per projection (4 rounds, act order)                      [baseline]
#       gla_readout_mse         one qk sweep, tau 0, block 512, verify=block, --compare            [new method]
#       projection_tau0         ReQuant's objective, one sweep in the readout kernel's order, tau 0
#       readout_tau0_n16        gla_readout_mse, verify=none (16 x 1024)
#       weighted_tau0           gla_readout_mse --weighting rmsnorm, verify=none
#       readout_tau0_n64        gla_readout_mse, verify=none, 64 x 1024 calibration tokens
#  3  matched budgets (parallel; per-layer, per-side tau search)
#       readout_at_proj         gla_readout_mse at projection_tau0's code counts
#       weighted_at_proj        weighted at projection_tau0's code counts
#       readout_at_indep        gla_readout_mse at independent_requant_qk's code counts
#  4  evaluation: eval_gla_checkpoint.py per checkpoint ($RUN/eval/NAME.json) and paired per-token NLL plus
#     q/k hybrids (scripts/gla_diagnosis/evaluate.py -> $RUN/diagnosis/eval, nll)
#  5  diagnostics: replay (layers 0, 1, L/4, L/2, 3L/4, L-1), stages, per-layer generalization, edits
#  6  summary: $RUN/diagnosis/summary.md
set -euo pipefail

: "${FP:?set FP to the full-precision gla-340M-15B directory}"
: "${RUN:?set RUN to the output directory}"
PY=${PY:-python}
STEPS=${STEPS:-"1 2 3 4 5 6"}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIAG="$REPO/scripts/gla_diagnosis"
if [[ -z ${GPUS:-} ]]; then
  GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')
fi
read -r -a GPU_LIST <<< "$GPUS"
(( ${#GPU_LIST[@]} > 0 )) || { echo "no GPUs (set GPUS)"; exit 1; }
mkdir -p "$RUN/logs" "$RUN/eval" "$RUN/queue"
export GLA_FP="$FP" GLA_RUN="$RUN" GLA_DATA="${DATA:-}" GLA_OUT="$RUN/diagnosis"
DR=()
[[ -n ${DATA:-} ]] && DR=(--dataset-root "$DATA")
START="$RUN/gptq_w3g128"
CALIB=(--n-samples 16 --seq-len 1024 --seed 0 --dataset wikitext2 "${DR[@]}" --radius 2)
CALIB64=(--n-samples 64 --seq-len 1024 --seed 0 --dataset wikitext2 "${DR[@]}" --radius 2)
L=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['num_hidden_layers'])" "$FP/config.json")
Q1=$((L / 4)); H=$((L / 2)); Q3=$((3 * L / 4))
cd "$REPO"

has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$RUN/logs/queue.log"; }

# Queue of shell commands, one per line; ``stage NAME`` runs it with one worker per GPU (CUDA_VISIBLE_DEVICES
# pins the GPU, so every command addresses cuda:0) and stops the script if a job failed.
QFILE=""
begin() { QFILE="$RUN/queue/$1.cmds"; : > "$QFILE"; rm -f "$RUN/queue/$1.failed"; }
job() {  # job LOGNAME cmd args...   (output -> $RUN/logs/LOGNAME.log)
  local name=$1; shift
  printf '%q ' "$@" >> "$QFILE"
  printf '> %q 2>&1\n' "$RUN/logs/$name.log" >> "$QFILE"
}
stage() {
  local name=$1 q="$RUN/queue/$1"
  local n; n=$(wc -l < "$q.cmds")
  if (( n == 0 )); then log "stage $name: nothing to do"; return; fi
  log "stage $name: $n job(s) on GPUs ${GPU_LIST[*]}"
  echo 0 > "$q.next"
  for g in "${GPU_LIST[@]}"; do
    (
      while true; do
        i=$(flock "$q.lock" bash -c 'i=$(cat "$1"); echo $((i + 1)) > "$1"; echo "$i"' _ "$q.next")
        (( i < n )) || break
        cmd=$(sed -n "$((i + 1))p" "$q.cmds")
        log "  gpu $g start: $cmd"
        rc=0
        CUDA_VISIBLE_DEVICES=$g bash -c "$cmd" || rc=$?
        log "  gpu $g end (exit $rc): $cmd"
        if (( rc != 0 )); then flock "$q.lock" bash -c 'echo "$2" >> "$1"' _ "$q.failed" "$cmd"; fi
      done
    ) &
  done
  wait
  if [[ -s $q.failed ]]; then log "stage $name: failed jobs:"; cat "$q.failed"; exit 1; fi
  log "stage $name: done"
}
refine() {  # refine NAME args...
  local name=$1; shift
  [[ -f $RUN/$name/gla_qk_refinement.json ]] && return
  job "refine_$name" "$PY" scripts/refine_gla_checkpoint.py --fp-model "$FP" --checkpoint "$START" \
    --output-dir "$RUN/$name" --device cuda:0 "$@"
}

if has 1; then
  begin start
  [[ -f $START/quantizers.pt ]] || job gptq_w3g128 "$PY" scripts/run_quantization.py --pretrained-model "$FP" \
    --quantized-model-dir "$START" --algorithm gptq --bits 3 --group-size 128 --w-asym --act-order \
    --n-samples 128 --seq-len 2048 --seed 0 --dataset wikitext2 "${DR[@]}" --device cuda:0 --disk-layerwise
  stage start
fi

if has 2; then
  begin refine
  refine independent_requant_qk --mode independent "${CALIB[@]}"
  refine gla_readout_mse --mode gla_readout_mse "${CALIB[@]}" --block 512 --order qk --tau 0 --verify block --compare
  refine projection_tau0 --mode requant_sweep "${CALIB[@]}" --order qk --tau 0
  refine readout_tau0_n16 --mode gla_readout_mse "${CALIB[@]}" --block 512 --order qk --tau 0 --verify none
  refine weighted_tau0 --mode gla_readout_mse "${CALIB[@]}" --block 512 --order qk --tau 0 --verify none \
    --weighting rmsnorm
  refine readout_tau0_n64 --mode gla_readout_mse "${CALIB64[@]}" --block 512 --order qk --tau 0 --verify none
  stage refine
fi

if has 3; then
  begin budget
  P="$RUN/projection_tau0/gla_qk_refinement.json"
  I="$RUN/independent_requant_qk/gla_qk_refinement.json"
  refine readout_at_proj --mode gla_readout_mse "${CALIB[@]}" --block 512 --order qk --verify none --budget "$P"
  refine weighted_at_proj --mode gla_readout_mse "${CALIB[@]}" --block 512 --order qk --verify none \
    --weighting rmsnorm --budget "$P"
  refine readout_at_indep --mode gla_readout_mse "${CALIB[@]}" --block 512 --order qk --verify none --budget "$I"
  stage budget
fi

ARMS=(gptq_w3g128 independent_requant_qk gla_readout_mse projection_tau0 readout_tau0_n16 weighted_tau0
      readout_tau0_n64 readout_at_proj weighted_at_proj readout_at_indep)
alias_of() { case $1 in gptq_w3g128) echo start ;; independent_requant_qk) echo indep ;;
                        gla_readout_mse) echo gla ;; *) echo "$1" ;; esac; }

if has 4; then
  begin eval
  for a in "${ARMS[@]}"; do
    [[ -d $RUN/$a ]] || continue
    [[ -f $RUN/eval/$a.json ]] || job "eval_$a" "$PY" scripts/eval_gla_checkpoint.py --checkpoint "$RUN/$a" \
      --fp-model "$FP" "${DR[@]}" --device cuda:0 --seq-len 2048 --heldout-windows 8 --output "$RUN/eval/$a.json"
    n=$(alias_of "$a")
    job "nll_$n" "$PY" "$DIAG/evaluate.py" --device cuda:0 "$n=$n"
  done
  # Causal reverts of gla_readout_mse (codes of a layer group / side back to the start), at full strength.
  S=start
  for spec in "gla_rev_L0=gla;0:qk:$S" "gla_only_L0=$S;0:qk:gla" "gla_rev_L0-$((Q1 - 1))=gla;0-$((Q1 - 1)):qk:$S" \
              "gla_rev_L$Q1-$((H - 1))=gla;$Q1-$((H - 1)):qk:$S" "gla_rev_L$H-$((Q3 - 1))=gla;$H-$((Q3 - 1)):qk:$S" \
              "gla_rev_L$Q3-$((L - 1))=gla;$Q3-$((L - 1)):qk:$S" "gla_rev_L0-$((H - 1))=gla;0-$((H - 1)):qk:$S" \
              "gla_rev_L$H-$((L - 1))=gla;$H-$((L - 1)):qk:$S" "gla_rev_Q=gla;all:q:$S" "gla_rev_K=gla;all:k:$S"; do
    job "nll_${spec%%=*}" "$PY" "$DIAG/evaluate.py" --device cuda:0 "$spec"
  done
  # Matched budgets: readout / weighted arms with layer groups / sides from the projection arm.
  if [[ -d $RUN/readout_at_proj && -d $RUN/projection_tau0 ]]; then
    P=projection_tau0
    for spec in "rap_L0proj=readout_at_proj;0:qk:$P" "rap_L1-$((H - 1))proj=readout_at_proj;1-$((H - 1)):qk:$P" \
                "rap_L$H-$((L - 1))proj=readout_at_proj;$H-$((L - 1)):qk:$P" "rap_Qproj=readout_at_proj;all:q:$P" \
                "rap_Kproj=readout_at_proj;all:k:$P" "wap_L0proj=weighted_at_proj;0:qk:$P"; do
      job "nll_${spec%%=*}" "$PY" "$DIAG/evaluate.py" --device cuda:0 "$spec"
    done
  fi
  stage eval
fi

if has 5; then
  begin diagnose
  for li in $(printf '%s\n' 0 1 "$Q1" "$H" "$Q3" $((L - 1)) | sort -nu); do
    [[ -f $GLA_OUT/replay/layer$li.json ]] || job "replay_layer$li" "$PY" "$DIAG/replay.py" --layer "$li" --device cuda:0
  done
  [[ -f $GLA_OUT/stages.json ]] || job stages "$PY" "$DIAG/stages.py" --device cuda:0 \
    --layers "$(printf '%s\n' 0 1 3 "$Q1" "$H" "$Q3" $((L - 1)) | sort -nu | paste -sd, -)" --arms start,indep,gla
  for a in gla indep projection_tau0 readout_at_proj weighted_at_proj; do
    [[ -f $GLA_OUT/generalization_$a.json ]] || job "generalization_$a" "$PY" "$DIAG/generalization.py" \
      --device cuda:0 "$a"
  done
  job edits "$PY" "$DIAG/edits.py"
  stage diagnose
fi

if has 6; then
  "$PY" "$DIAG/summarize.py" > "$RUN/logs/summarize.log" 2>&1 || { cat "$RUN/logs/summarize.log"; exit 1; }
  log "summary: $GLA_OUT/summary.md"
fi
