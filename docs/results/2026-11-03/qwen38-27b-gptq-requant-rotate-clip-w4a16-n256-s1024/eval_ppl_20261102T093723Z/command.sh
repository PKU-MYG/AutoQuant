#!/usr/bin/env bash
set -euo pipefail
cd /mdata/mayongge/AutoQuant
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AUTOQUANT_CACHE_DIR=/mdata/mayongge/AutoQuant/outputs/.eval_cache
/mdata/mayongge/miniconda3/envs/AutoQuant/bin/python -u -m eval --quant-model /mdata/mayongge/AutoQuant/outputs/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024 --dataset-root /mdata/mayongge/dataset/datasets --eval-mode ppl --eval-datasets wikitext2 --eval-seq-len 2048 --max-batches 0 --rotate --placement single --output-dir /mdata/mayongge/AutoQuant/outputs/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z
