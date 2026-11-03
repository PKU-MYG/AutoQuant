#!/usr/bin/env bash
set -euo pipefail
cd /mdata/mayongge/AutoQuant
export PYTHONPATH=/mdata/mayongge/AutoQuant
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export AUTOQUANT_CACHE_DIR=/mdata/mayongge/AutoQuant/outputs/.eval_cache
export TRITON_CACHE_DIR=/tmp/autoquant-vllm-quarot-r10p_0ah/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/autoquant-vllm-quarot-r10p_0ah/inductor
export TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
/mdata/mayongge/.venvs/autoquant-vllm/bin/python -u -m eval --quant-model /mdata/mayongge/AutoQuant/outputs/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024 --output-dir /mdata/mayongge/AutoQuant/outputs/qwen38-27b-rtn-requant4-rotate-clip-w4a16-n256-s1024/eval_acc_vllm_20261103T102641Z --eval-mode qa --rotate --dataset-root /mdata/mayongge/dataset --tasks piqa,hellaswag,arc_easy,arc_challenge,winogrande,openbookqa,social_iqa,boolq,lambada_openai,ceval-valid --qa-backend vllm --qa-gpus 0,1,2,3 --qa-tp-size 4 --qa-dp-size 1 --qa-dtype bfloat16 --qa-batch-size auto --qa-max-length 2048 --qa-num-fewshot 0 --qa-seed 0 --qa-gpu-memory-utilization 0.7 --qa-max-num-seqs 32 --qa-max-num-batched-tokens 2048 --qa-enforce-eager --qa-vllm-python /mdata/mayongge/.venvs/autoquant-vllm/bin/python --qa-vllm-env TQDM_DISABLE=
