#!/usr/bin/env bash
# Evaluate an AutoQuant HF checkpoint (PPL / KL / lm-eval QA).
#
# Usage:
#   bash scripts/eval_quant_model.sh <quant_model_dir> [GPU or GPU list]
#
# Examples:
#   bash scripts/eval_quant_model.sh outputs/llama2-7b-gptq-requant-rotate-wikitext2-s512
#   EVAL_MODE=both LM_EVAL_BATCH_SIZE=8 bash scripts/eval_quant_model.sh outputs/... 0,1
#
# Optional env:
#   EVAL_MODE=ppl|qa|speed|both|all or a comma list such as ppl,speed
#                                  (default: ppl; quant-only, no FP load)
#   FLA=1                          use fla Triton GatedDeltaNet kernels (third_party/bench_deps)
#   W4A16_MODEL=/path              int4 export for speed (default <quant>-w4a16, exported if missing)
#   SPEED_MODES=w4a16_graph,w4a16_hf   add bf16_hf for the original-model bf16 baseline
#                                  (FP_MODEL, else pretrained_model from config.yaml; ~65 GiB)
#   SPEED_BATCH_SIZES=1  SPEED_PROMPT_LENS=128,1024  SPEED_GEN_TOKENS=64
#   EVAL_DATASETS=wikitext2        (default: wikitext2)
#   LM_EVAL_BATCH_SIZE=4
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
LM_EVAL_BATCH_SIZE="${LM_EVAL_BATCH_SIZE:-4}"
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
if [[ "${FLA:-0}" == "1" ]]; then
  EXTRA+=(--fla)
fi
if [[ -n "${W4A16_MODEL:-}" ]]; then
  EXTRA+=(--w4a16-model "${W4A16_MODEL}")
fi
[[ -n "${SPEED_MODES:-}" ]] && EXTRA+=(--speed-modes "${SPEED_MODES}")
[[ -n "${SPEED_BATCH_SIZES:-}" ]] && EXTRA+=(--speed-batch-sizes "${SPEED_BATCH_SIZES}")
[[ -n "${SPEED_PROMPT_LENS:-}" ]] && EXTRA+=(--speed-prompt-lens "${SPEED_PROMPT_LENS}")
[[ -n "${SPEED_GEN_TOKENS:-}" ]] && EXTRA+=(--speed-gen-tokens "${SPEED_GEN_TOKENS}")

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
  --lm-eval-batch-size "${LM_EVAL_BATCH_SIZE}" \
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
if [[ -f "${OUT_DIR}/speed_results.json" ]]; then
  python - <<PY
import json
from pathlib import Path
s = json.loads((Path("${OUT_DIR}") / "speed_results.json").read_text())
print("[eval] speed:")
print("| mode | B | prompt | ttft_ms | tps | decode_tok_s | latency_ms | memory_gb |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for r in s["results"]:
    print(f"| {r['mode']} | {r['batch_size']} | {r['prompt_len']} | {r['ttft_ms']:.1f} | {r['tps']:.1f} "
          f"| {r['decode_tok_s']:.1f} | {r['latency_ms']:.1f} | {r['memory_gb']:.2f} |")
for x in s.get("speedup_vs_bf16", []):
    print(f"[eval] {x['mode']} B={x['batch_size']} S={x['prompt_len']} vs bf16_hf: "
          f"tps x{x['tps_x']:.2f}  decode x{x['decode_x']:.2f}  ttft x{x['ttft_x']:.2f}  memory x{x['memory_x']:.2f}")
if s.get("bf16_hf_skipped"):
    print(f"[eval] bf16_hf skipped: {s['bf16_hf_skipped']}")
for name, c in s["checks"].items():
    print(f"[eval] check {name}: {'PASS' if c['passed'] else 'FAIL'}")
print(f"[eval] speed {'PASSED' if s['passed'] else 'FAILED'}")
PY
fi
exit "${rc}"
