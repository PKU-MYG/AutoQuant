#!/usr/bin/env bash
# Run the matched Qwen3 RTN + QuaRot ablation matrix (Priority 1–3) and evaluate
# full WikiText-2 test PPL, full-vocabulary KL(teacher || student), and
# separately renormalized teacher-top-20 KL across available GPUs.
#
# Usage:
#   MODEL=/path/to/Qwen3-8B DATASET_ROOT=/path/to/dataset OUT_ROOT=./outputs/qwen3_rtn_ablation \
#     GPUS=0,1,2,3,4,5,6,7 bash scripts/run_qwen3_rtn_quarot_ablation.sh
#
# Optional env vars:
#   PYTHON          Python executable (default: python)
#   N_SAMPLES       Calibration sample count for reference metadata (default: 256)
#   EVAL_MAX_BATCHES 0 = full WikiText-2 test set (default: 0)
#   KL_MASK         KL position mask: next_token or all_tokens (default: next_token)
#   DISK_LAYERWISE  1 to enable --disk-layerwise (default: 0)

set -euo pipefail

MODEL="${MODEL:?Set MODEL=/path/to/Qwen3-8B}"
DATASET_ROOT="${DATASET_ROOT:-}"
OUT_ROOT="${OUT_ROOT:?Set OUT_ROOT=/path/to/output_root}"
PYTHON="${PYTHON:-python}"
GPUS="${GPUS:-0}"
N_SAMPLES="${N_SAMPLES:-256}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-0}"
KL_MASK="${KL_MASK:-next_token}"
DISK_LAYERWISE="${DISK_LAYERWISE:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NUM_GPUS="${#GPU_ARR[@]}"
if [ "${NUM_GPUS}" -lt 1 ]; then
  echo "GPUS must contain at least one GPU index." >&2
  exit 1
fi

mkdir -p "${OUT_ROOT}/logs"

COMMON_DATA_ARGS=()
if [ -n "${DATASET_ROOT}" ]; then
  COMMON_DATA_ARGS+=(--dataset-root "${DATASET_ROOT}")
fi

DISK_ARGS=()
if [ "${DISK_LAYERWISE}" = "1" ]; then
  DISK_ARGS+=(--disk-layerwise)
fi

run_quant() {
  local gpu="$1"
  local name="$2"
  shift 2
  local ckpt_dir="${OUT_ROOT}/${name}"
  if [ -f "${ckpt_dir}/run_summary.json" ] && [ -f "${ckpt_dir}/config.json" ]; then
    echo "[Skip quant] ${name} already exists at ${ckpt_dir}"
    return 0
  fi
  echo "[Quant GPU ${gpu}] ${name} -> ${ckpt_dir}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${REPO_ROOT}/scripts/run_quantization.py" \
    --pretrained-model "${MODEL}" \
    --quantized-model-dir "${ckpt_dir}" \
    --device-map 0,cpu --device cuda:0 \
    --algorithm rtn --group-size 128 --clip-scale-search --clip-scale-search-chunk 16 \
    --clip-norm 2.4 --clip-grid 50 --clip-search-impl auto --fit-dtype native \
    --rotate --rotation-mode quarot --no-tie-gating \
    --seed 0 --rotation-seed 0 --calib-seed 0 \
    --dataset wikitext2 --n-samples "${N_SAMPLES}" --seq-len 2048 \
    --eval-seq-len 2048 --eval-max-batches "${EVAL_MAX_BATCHES}" \
    "${COMMON_DATA_ARGS[@]}" "${DISK_ARGS[@]}" \
    "$@" > "${OUT_ROOT}/logs/quant_${name}.log" 2>&1
}

link_akv_arm() {
  local base_name="$1"
  local arm_name="$2"
  shift 2
  local base_dir="${OUT_ROOT}/${base_name}"
  local arm_dir="${OUT_ROOT}/${arm_name}"
  mkdir -p "${arm_dir}"
  for f in "${base_dir}"/*; do
    local bn
    bn="$(basename "${f}")"
    case "${bn}" in
      config.yaml|quant_config.json|run_summary.json|eval*) continue ;;
    esac
    ln -sfn "${f}" "${arm_dir}/${bn}"
  done
  "${PYTHON}" - "${base_dir}" "${arm_dir}" "$@" << 'PYEOF'
import json, sys, yaml
from pathlib import Path

base_dir = Path(sys.argv[1])
arm_dir = Path(sys.argv[2])
overrides = {}
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    if v in ("true", "True"):
        v = True
    elif v in ("false", "False"):
        v = False
    else:
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
    overrides[k] = v

cfg = yaml.safe_load((base_dir / "config.yaml").read_text(encoding="utf-8"))
cfg["run_name"] = arm_dir.name
cfg["output_dir"] = str(arm_dir)
for k, v in overrides.items():
    if k.startswith("rotation."):
        cfg["quant"]["rotation"][k.split(".", 1)[1]] = v
    else:
        cfg["quant"][k] = v
(arm_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

qcfg = json.loads((base_dir / "quant_config.json").read_text(encoding="utf-8"))
for k, v in overrides.items():
    qcfg[k.split(".", 1)[-1]] = v
(arm_dir / "quant_config.json").write_text(json.dumps(qcfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PYEOF
}

run_eval() {
  local gpu="$1"
  local name="$2"
  local ckpt_dir="${OUT_ROOT}/${name}"
  local eval_dir="${ckpt_dir}/eval_${KL_MASK}"
  if [ -f "${eval_dir}/summary.json" ]; then
    echo "[Skip eval] ${name} already evaluated at ${eval_dir}"
    return 0
  fi
  echo "[Eval GPU ${gpu}] ${name} -> ${eval_dir}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" -m eval \
    --fp-model "${MODEL}" \
    --quant-model "${ckpt_dir}" \
    --eval-mode ppl \
    --eval-datasets wikitext2 \
    --eval-seq-len 2048 \
    --max-batches "${EVAL_MAX_BATCHES}" \
    --kl-top-k 0 \
    --kl-position-mask "${KL_MASK}" \
    --output-dir "${eval_dir}" \
    "${COMMON_DATA_ARGS[@]}" > "${OUT_ROOT}/logs/eval_${name}.log" 2>&1
}

wait_pids() {
  local failed=0
  for pid in "$@"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if [ "${failed}" -ne 0 ]; then
    echo "One or more parallel jobs failed; inspect ${OUT_ROOT}/logs/" >&2
    exit 1
  fi
}

# Step 0: Warm FP reference hidden cache and measure FP baseline PPL once on GPU 0.
FP_EVAL_DIR="${OUT_ROOT}/fp_baseline_${KL_MASK}"
if [ ! -f "${FP_EVAL_DIR}/summary.json" ]; then
  echo "[FP Baseline GPU ${GPU_ARR[0]}] Building shared teacher cache -> ${FP_EVAL_DIR}"
  CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "${PYTHON}" -m eval \
    --fp-model "${MODEL}" \
    --eval-fp \
    --eval-mode ppl \
    --eval-datasets wikitext2 \
    --eval-seq-len 2048 \
    --max-batches "${EVAL_MAX_BATCHES}" \
    --output-dir "${FP_EVAL_DIR}" \
    "${COMMON_DATA_ARGS[@]}" > "${OUT_ROOT}/logs/fp_baseline.log" 2>&1
fi

# Step 1: Quantize all 6 unique weight checkpoints (Priority 1 & 2) in parallel across GPUs.
QUANT_SPECS=(
  "w2a16_r4off_ms05|--bits 2 --no-online-compensation --clip-maxshrink 0.5"
  "w2a16_r4on_ms05|--bits 2 --online-compensation --clip-maxshrink 0.5"
  "w2a16_r4off_ms08|--bits 2 --no-online-compensation --clip-maxshrink 0.8"
  "w2a16_r4on_ms08|--bits 2 --online-compensation --clip-maxshrink 0.8"
  "w3a16_r4off_ms05|--bits 3 --no-online-compensation --clip-maxshrink 0.5"
  "w3a16_r4on_ms05|--bits 3 --online-compensation --clip-maxshrink 0.5"
)

pids=()
idx=0
for spec in "${QUANT_SPECS[@]}"; do
  name="${spec%%|*}"
  flags="${spec#*|}"
  gpu="${GPU_ARR[$((idx % NUM_GPUS))]}"
  # shellcheck disable=SC2086
  run_quant "${gpu}" "${name}" ${flags} &
  pids+=("$!")
  idx=$((idx + 1))
  if [ "${#pids[@]}" -ge "${NUM_GPUS}" ]; then
    wait_pids "${pids[@]}"
    pids=()
  fi
done
if [ "${#pids[@]}" -gt 0 ]; then
  wait_pids "${pids[@]}"
fi

# Step 2: Materialize Priority 3 A4 / KV4 ladder arms (pure RTN weights are activation-independent).
link_akv_arm w3a16_r4off_ms05 w3a4_r4off_asym_kv16 a_bits=4 a_asym=true a_clip_ratio=0.9 k_bits=16 v_bits=16
link_akv_arm w3a16_r4on_ms05  w3a4_r4on_asym_kv16  a_bits=4 a_asym=true a_clip_ratio=0.9 k_bits=16 v_bits=16
link_akv_arm w3a16_r4on_ms05  w3a4_r4on_sym_kv16   a_bits=4 a_asym=false a_clip_ratio=0.9 k_bits=16 v_bits=16
link_akv_arm w3a16_r4on_ms05  w3a4_r4on_sym_kv4    a_bits=4 a_asym=false a_clip_ratio=0.9 k_bits=4 k_asym=false k_clip_ratio=0.9 v_bits=4 v_asym=false v_clip_ratio=0.9

link_akv_arm w2a16_r4off_ms05 w2a4_r4off_asym_kv16 a_bits=4 a_asym=true a_clip_ratio=0.9 k_bits=16 v_bits=16
link_akv_arm w2a16_r4on_ms05  w2a4_r4on_asym_kv16  a_bits=4 a_asym=true a_clip_ratio=0.9 k_bits=16 v_bits=16
link_akv_arm w2a16_r4on_ms05  w2a4_r4on_sym_kv16   a_bits=4 a_asym=false a_clip_ratio=0.9 k_bits=16 v_bits=16
link_akv_arm w2a16_r4on_ms05  w2a4_r4on_sym_kv4    a_bits=4 a_asym=false a_clip_ratio=0.9 k_bits=4 k_asym=false k_clip_ratio=0.9 v_bits=4 v_asym=false v_clip_ratio=0.9

# Step 3: Evaluate all 14 arms in parallel across GPUs.
ALL_ARMS=(
  w2a16_r4off_ms05
  w2a16_r4on_ms05
  w2a16_r4off_ms08
  w2a16_r4on_ms08
  w3a16_r4off_ms05
  w3a16_r4on_ms05
  w3a4_r4off_asym_kv16
  w3a4_r4on_asym_kv16
  w3a4_r4on_sym_kv16
  w3a4_r4on_sym_kv4
  w2a4_r4off_asym_kv16
  w2a4_r4on_asym_kv16
  w2a4_r4on_sym_kv16
  w2a4_r4on_sym_kv4
)

pids=()
idx=0
for name in "${ALL_ARMS[@]}"; do
  gpu="${GPU_ARR[$((idx % NUM_GPUS))]}"
  run_eval "${gpu}" "${name}" &
  pids+=("$!")
  idx=$((idx + 1))
  if [ "${#pids[@]}" -ge "${NUM_GPUS}" ]; then
    wait_pids "${pids[@]}"
    pids=()
  fi
done
if [ "${#pids[@]}" -gt 0 ]; then
  wait_pids "${pids[@]}"
fi

# Step 4: Print summary table.
"${PYTHON}" - "${OUT_ROOT}" "${KL_MASK}" << 'PYEOF'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
mask = sys.argv[2]
fp_path = root / f"fp_baseline_{mask}" / "summary.json"
if fp_path.is_file():
    fp = json.loads(fp_path.read_text(encoding="utf-8"))
    print("FP baseline:", json.dumps(fp.get("fp_metrics", {}), indent=2))

arms = [
    "w2a16_r4off_ms05",
    "w2a16_r4on_ms05",
    "w2a16_r4off_ms08",
    "w2a16_r4on_ms08",
    "w3a16_r4off_ms05",
    "w3a16_r4on_ms05",
    "w3a4_r4off_asym_kv16",
    "w3a4_r4on_asym_kv16",
    "w3a4_r4on_sym_kv16",
    "w3a4_r4on_sym_kv4",
    "w2a4_r4off_asym_kv16",
    "w2a4_r4on_asym_kv16",
    "w2a4_r4on_sym_kv16",
    "w2a4_r4on_sym_kv4",
]
print(f"\n{'Arm':<24} {'PPL':>14} {'mean_NLL':>10} {'KL_full':>10} {'KL_top20':>10} {'win':>5} {'nll_tok':>8} {'kl_tok':>8}")
print("-" * 98)
for name in arms:
    p = root / name / f"eval_{mask}" / "summary.json"
    if not p.is_file():
        print(f"{name:<24} MISSING")
        continue
    s = json.loads(p.read_text(encoding="utf-8"))
    d = (s.get("kl_details") or {}).get("wikitext2", {})
    print(
        f"{name:<24} {d.get('ppl', float('nan')):>14.4f} {d.get('mean_nll', float('nan')):>10.6f} "
        f"{d.get('kl_full', float('nan')):>10.6f} {d.get('kl_topk', float('nan')):>10.6f} "
        f"{d.get('windows', 0):>5d} {d.get('nll_tokens', 0):>8d} {d.get('kl_tokens', 0):>8d}"
    )
PYEOF
