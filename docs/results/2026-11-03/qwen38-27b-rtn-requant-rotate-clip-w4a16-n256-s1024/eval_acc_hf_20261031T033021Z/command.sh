#!/usr/bin/env bash
set -euo pipefail
cd /mdata/mayongge/AutoQuant
export PYTHONPATH=/mdata/mayongge/AutoQuant
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR=/tmp/autoquant-q38-rot-acc-1hti6e2h/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/autoquant-q38-rot-acc-1hti6e2h/inductor
export AUTOQUANT_CACHE_DIR=/mdata/mayongge/AutoQuant/outputs/.eval_cache
/mdata/mayongge/.venvs/autoquant-vllm/bin/python -u -m eval --quant-model /mdata/mayongge/AutoQuant/outputs/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024 --output-dir /mdata/mayongge/AutoQuant/outputs/qwen38-27b-rtn-requant-rotate-clip-w4a16-n256-s1024/eval_acc_hf_20261031T033021Z --eval-mode qa --dataset-root /mdata/mayongge/dataset --tasks piqa,hellaswag,arc_easy,arc_challenge,winogrande,openbookqa,social_iqa,boolq,lambada_openai,ceval-valid --rotate --qa-backend hf --placement dispatch --lm-eval-batch-size auto:8 --qa-num-fewshot 0 --qa-seed 0 --qa-max-length 2048 --qa-max-batch-size 64
