#!/usr/bin/env bash
set -euo pipefail
cd /mdata/mayongge/AutoQuant
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export AUTOQUANT_CACHE_DIR=/mdata/mayongge/AutoQuant/outputs/.eval_cache
export TRITON_CACHE_DIR=/tmp/autoquant-qwen38-bf16-8zihovhl/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/autoquant-qwen38-bf16-8zihovhl/inductor
export TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=0
/mdata/mayongge/miniconda3/envs/AutoQuant/bin/python -u -m eval --fp-model /mdata/llm/models/Qwen3.8-27B --eval-fp --dataset-root /mdata/mayongge/dataset --eval-mode ppl,qa --eval-datasets wikitext2 --eval-seq-len 2048 --max-batches 0 --no-rotate --output-dir /mdata/mayongge/AutoQuant/outputs/qwen38-27b-bf16/eval_ppl_acc_20261031T015039Z --tasks piqa,hellaswag,arc_easy,arc_challenge,winogrande,openbookqa,social_iqa,boolq,lambada_openai,ceval-valid --qa-backend vllm --qa-gpus 0,1,2,3 --qa-tp-size 4 --qa-dtype bfloat16 --qa-batch-size auto --qa-max-length 2048 --qa-num-fewshot 0 --qa-seed 0 --qa-gpu-memory-utilization 0.7 --qa-max-num-seqs 32 --qa-max-num-batched-tokens 2048 --qa-enforce-eager --qa-vllm-python /mdata/mayongge/.venvs/autoquant-vllm/bin/python --qa-vllm-env TRITON_CACHE_DIR=/tmp/autoquant-qwen38-bf16-8zihovhl/triton --qa-vllm-env TORCHINDUCTOR_CACHE_DIR=/tmp/autoquant-qwen38-bf16-8zihovhl/inductor --qa-vllm-env TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=0 --qa-vllm-env TQDM_DISABLE=
