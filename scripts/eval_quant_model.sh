#!/usr/bin/env bash
# Evaluate an AutoQuant HF checkpoint (PPL / KL, lm-eval QA, inference speed).
#
# Usage:
#   bash scripts/eval_quant_model.sh <quant_model_dir> [GPU or GPU list]
#
# Examples:
#   bash scripts/eval_quant_model.sh outputs/llama2-7b-gptq-requant-rotate-wikitext2-s512
#   EVAL_MODE=both LM_EVAL_BATCH_SIZE=8 bash scripts/eval_quant_model.sh outputs/... 0,1
#   EVAL_MODE=all SPEED_GPUS=0,1,2,3 SPEED_BATCH_SIZE=8 SPEED_NUM_BATCHES=16 \
#     bash scripts/eval_quant_model.sh outputs/... 0,1,2,3     # 4 replicas, one per GPU
#
# Optional env:
#   EVAL_MODE=ppl|qa|speed|both|all or a comma list such as ppl,speed
#                                  (default: ppl; quant-only, no FP load)
#   SPEED_GPUS=0,1                 speed GPUs (indices into the GPU list argument; default: first GPU)
#   SPEED_GPUS_PER_REPLICA=2       shard one model copy over N GPUs (default 1 = one replica per GPU)
#   SPEED_SHARDING=tensor|layers   multi-GPU replica sharding (default tensor parallelism)
#   SPEED_BACKEND=hf|vllm          SPEED_BATCH_SIZE=1  SPEED_NUM_BATCHES=4  SPEED_INPUT_LEN=128
#   SPEED_GEN_TOKENS=128  SPEED_WARMUP=1  SPEED_REPEATS=3
#   SPEED_PROMPTS=wikitext2|random  SPEED_DEVICE=cpu (dry run of the speed phase without GPUs)
#   EVAL_DATASETS=wikitext2        (default: wikitext2)
#   LM_EVAL_BATCH_SIZE=4|auto      (default: 4 for QA_BACKEND=hf, auto for vllm)
#   QA_BACKEND=hf|vllm             accuracy backend (default hf; vllm = lm-eval's vLLM adapter)
#   QA_GPUS=0,1  QA_NUM_GPUS=4  QA_TP_SIZE=1  QA_DP_SIZE=4  QA_LIMIT=100  QA_MAX_LENGTH=4096
#                                  (vllm default: one engine tensor-parallel over all visible GPUs)
#   QA_GPU_MEMORY_UTILIZATION=0.9  QA_VLLM_PYTHON=/path/to/vllm-env/bin/python
#                                  (default: this python if it imports vllm, else conda env "vllm")
#   MAX_BATCHES=16                 (PPL window limit; <=0 = full test set)
#   FP_MODEL=/path/to/fp           (optional; only then loads FP for KL/baseline)
#   AUTOQUANT_DATA_ROOT=/path      (dataset mirrors under {root}/datasets/)
#   LOCAL_ONLY=1                   (refuse HF hub if mirror missing)
#   HF_ENDPOINT=https://hf-mirror.com
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

QUANT_MODEL="${1:?Usage: $0 <quant_model_dir> [GPU]}"
DEVICE="${2:-0}"

if [[ "${QUANT_MODEL}" != /* ]]; then
  QUANT_MODEL="${ROOT}/${QUANT_MODEL}"
fi

export CUDA_VISIBLE_DEVICES="${DEVICE}"
export AUTOQUANT_DATA_ROOT="${AUTOQUANT_DATA_ROOT:-/home/mayongge/dataset}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

EVAL_MODE="${EVAL_MODE:-ppl}"
EVAL_DATASETS="${EVAL_DATASETS:-wikitext2}"
LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-}"
EVAL_SEQ_LEN="${EVAL_SEQ_LEN:-2048}"
MAX_BATCHES="${MAX_BATCHES:-16}"
FP_MODEL="${FP_MODEL:-}"
LOCAL_ONLY="${LOCAL_ONLY:-0}"
EVAL_FP="${EVAL_FP:-0}"

if [[ "${DEVICE}" == *,* ]]; then
  PLACEMENT="${PLACEMENT:-dispatch}"
else
  PLACEMENT="${PLACEMENT:-auto}"
fi

OUT_DIR="${QUANT_MODEL}/eval"
LOG="${OUT_DIR}/eval.log"
mkdir -p "${OUT_DIR}"

DATASET_ROOT="${DATASET_ROOT:-${AUTOQUANT_DATA_ROOT}}"

# Hint when mirrors are missing (non-fatal unless LOCAL_ONLY=1).
if [[ ! -d "${DATASET_ROOT}/datasets/wikitext" && ! -d "${DATASET_ROOT}/wikitext" ]]; then
  echo "[eval] WARN: no local wikitext mirror under ${DATASET_ROOT}." >&2
  echo "[eval]       Prefetch: bash scripts/cache_eval_datasets.sh" >&2
fi

EXTRA=()
if [[ -n "${FP_MODEL}" ]]; then
  EXTRA+=(--fp-model "${FP_MODEL}")
fi
if [[ "${EVAL_FP}" == "1" ]]; then
  EXTRA+=(--eval-fp)
fi
if [[ -n "${MAX_BATCHES}" ]]; then
  EXTRA+=(--max-batches "${MAX_BATCHES}")
fi
if [[ "${LOCAL_ONLY}" == "1" ]]; then
  EXTRA+=(--local-only)
fi
[[ -n "${LM_EVAL_BATCH_SIZE}" ]] && EXTRA+=(--lm-eval-batch-size "${LM_EVAL_BATCH_SIZE}")
[[ -n "${QA_BACKEND:-}" ]] && EXTRA+=(--qa-backend "${QA_BACKEND}")
[[ -n "${QA_GPUS:-}" ]] && EXTRA+=(--qa-gpus "${QA_GPUS}")
[[ -n "${QA_NUM_GPUS:-}" ]] && EXTRA+=(--qa-num-gpus "${QA_NUM_GPUS}")
[[ -n "${QA_TP_SIZE:-}" ]] && EXTRA+=(--qa-tp-size "${QA_TP_SIZE}")
[[ -n "${QA_DP_SIZE:-}" ]] && EXTRA+=(--qa-dp-size "${QA_DP_SIZE}")
[[ -n "${QA_LIMIT:-}" ]] && EXTRA+=(--qa-limit "${QA_LIMIT}")
[[ -n "${QA_MAX_LENGTH:-}" ]] && EXTRA+=(--qa-max-length "${QA_MAX_LENGTH}")
[[ -n "${QA_GPU_MEMORY_UTILIZATION:-}" ]] && EXTRA+=(--qa-gpu-memory-utilization "${QA_GPU_MEMORY_UTILIZATION}")
[[ -n "${QA_VLLM_PYTHON:-}" ]] && EXTRA+=(--qa-vllm-python "${QA_VLLM_PYTHON}")
[[ -n "${SPEED_BACKEND:-}" ]] && EXTRA+=(--speed-backend "${SPEED_BACKEND}")
[[ -n "${SPEED_GPUS:-}" ]] && EXTRA+=(--speed-gpus "${SPEED_GPUS}")
[[ -n "${SPEED_GPUS_PER_REPLICA:-}" ]] && EXTRA+=(--speed-gpus-per-replica "${SPEED_GPUS_PER_REPLICA}")
[[ -n "${SPEED_SHARDING:-}" ]] && EXTRA+=(--speed-sharding "${SPEED_SHARDING}")
[[ -n "${SPEED_BATCH_SIZE:-}" ]] && EXTRA+=(--speed-batch-size "${SPEED_BATCH_SIZE}")
[[ -n "${SPEED_NUM_BATCHES:-}" ]] && EXTRA+=(--speed-num-batches "${SPEED_NUM_BATCHES}")
[[ -n "${SPEED_INPUT_LEN:-}" ]] && EXTRA+=(--speed-input-len "${SPEED_INPUT_LEN}")
[[ -n "${SPEED_GEN_TOKENS:-}" ]] && EXTRA+=(--speed-gen-tokens "${SPEED_GEN_TOKENS}")
[[ -n "${SPEED_WARMUP:-}" ]] && EXTRA+=(--speed-warmup "${SPEED_WARMUP}")
[[ -n "${SPEED_REPEATS:-}" ]] && EXTRA+=(--speed-repeats "${SPEED_REPEATS}")
[[ -n "${SPEED_PROMPTS:-}" ]] && EXTRA+=(--speed-prompts "${SPEED_PROMPTS}")
[[ -n "${SPEED_DEVICE:-}" ]] && EXTRA+=(--speed-device "${SPEED_DEVICE}")

echo "[eval] quant_model=${QUANT_MODEL}"
echo "[eval] output_dir=${OUT_DIR}"
echo "[eval] mode=${EVAL_MODE} datasets=${EVAL_DATASETS}"
echo "[eval] dataset_root=${DATASET_ROOT} local_only=${LOCAL_ONLY}"
echo "[eval] fp_model=${FP_MODEL:-<none; quant-only>}"
echo "[eval] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} placement=${PLACEMENT}"
echo "[eval] log=${LOG}"

rc=0
PYTHONPATH="${ROOT}" python -m eval \
  --quant-model "${QUANT_MODEL}" \
  --dataset-root "${DATASET_ROOT}" \
  --output-dir "${OUT_DIR}" \
  --eval-mode "${EVAL_MODE}" \
  --eval-datasets "${EVAL_DATASETS}" \
  --eval-seq-len "${EVAL_SEQ_LEN}" \
  --placement "${PLACEMENT}" \
  "${EXTRA[@]}" \
  2>&1 | tee "${LOG}" || rc=$?

echo "[eval] summary -> ${OUT_DIR}/summary.json"
if [[ -f "${OUT_DIR}/quant_results.json" ]]; then
  python - <<PY
import json
from pathlib import Path
p = Path("${OUT_DIR}") / "quant_results.json"
data = json.loads(p.read_text())
flat = {k: v for k, v in data.items() if not isinstance(v, dict)}
if flat:
    headers = list(flat.keys())
    print("[eval] quant metrics:")
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    print("| " + " | ".join(str(flat[h]) for h in headers) + " |")
qa = data.get("qa")
if isinstance(qa, dict) and qa.get("acc_avg") is not None:
    print(f"[eval] QA acc_avg={qa['acc_avg']}%")
PY
fi
if [[ -f "${OUT_DIR}/qa_results.json" ]]; then
  python - <<PY
import json
from pathlib import Path
r = json.loads((Path("${OUT_DIR}") / "qa_results.json").read_text())
cov, tp = r["coverage"], r["performance"]["throughput"]
fmt = lambda v: "n/a" if v is None else f"{v:.1f}"
print(f"[eval] QA ({r['backend']}): {len(cov['completed'])}/{len(cov['resolved'])} tasks completed, "
      f"failed={cov['failed']} skipped={cov['skipped']} unmatched={cov['unmatched']}")
print(f"[eval] QA throughput: {fmt(tp['examples_per_s'])} examples/s, {fmt(tp['requests_per_s'])} requests/s, "
      f"{fmt(tp['scored_tokens_per_s'])} scored tok/s, {fmt(tp['generated_tokens_per_s'])} generated tok/s")
PY
fi
if [[ -f "${OUT_DIR}/speed_results.json" ]]; then
  python - <<PY
import json
from pathlib import Path
s = json.loads((Path("${OUT_DIR}") / "speed_results.json").read_text())
par, work, tp, lat = s["parallelism"], s["workload"], s["throughput"], s["latency_ms"]
print(f"[eval] speed: {s['backend']} | {s['runtime_format']['summary']}")
print(f"[eval] speed: {par['replicas']} replica(s) x {par['gpus_per_replica']} GPU(s) ({par['model_sharding']}); "
      f"B={work['batch_size']} x {work['num_batches']} batches, in={work['input_len']} out={work['gen_tokens']}")
ttft = f" | TTFT {lat['ttft']['mean']:.1f} ms" if lat.get("ttft") else ""
print(f"[eval] speed: {tp['output_tokens_per_s']['mean']:.1f} output tok/s, {tp['sequences_per_s']['mean']:.2f} seq/s, "
      f"batch latency {lat['batch']['mean']:.1f} ms (p90 {lat['batch']['p90']:.1f}){ttft}")
PY
fi
exit "${rc}"
