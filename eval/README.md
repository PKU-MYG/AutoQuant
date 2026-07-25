# AutoQuant evaluation

Aligned with **FlexRound** [`eval/bench`](../../FlexRound-main/eval/bench) and
ReQuant `eval_utils.py`.

## FlexRound-style flow

```
load FP (CPU) + quant (CPU)
    │
    ▼
for each dataset:          # run_kl_ppl
    ref_logits cache (FP layerwise) + lm_head copy
    quant hidden (layerwise)
    PPL + top-20 KL  →  report quant metrics only
    del per-dataset tensors
    │
    ▼
del FP
    │
    ▼
quant → GPU → lm-eval Acc   # only step that needs full-model VRAM
```

| Step | GPU residency |
|------|----------------|
| PPL / KL | one decoder block (+ act buffer if VRAM allows) |
| Acc | full quantized model |

If the card is almost full (e.g. a CUDA-acts sweep), layerwise / lm_head
automatically fall back to CPU so PPL/KL still finish; Acc is skipped on OOM.

## Offline data

```bash
export AUTOQUANT_DATA_ROOT=/root/autodl-tmp/dataset
bash scripts/cache_eval_datasets.sh
```

```
${AUTOQUANT_DATA_ROOT}/
  datasets/wikitext|ultrachat_2k|NuminaMath-1.5/
  cache/eval_encodings/
  cache/ref_logits/
```

## Commands

```bash
cd /root/autodl-tmp/AutoQuant

# sweep=0 (RTN+QuaRot, no ReQuant)
FP_MODEL=/root/autodl-tmp/models/Meta-Llama-3-8B \
LOCAL_ONLY=1 \
bash scripts/eval_ppl_kl_acc.sh outputs/Meta-Llama-3-8B/rtn/rtn_w4_ns512_rot

# PPL+KL only (no Acc)
FP_MODEL=/root/autodl-tmp/models/Meta-Llama-3-8B \
EVAL_MODE=ppl LOCAL_ONLY=1 \
bash scripts/eval_quant_model.sh outputs/Meta-Llama-3-8B/rtn/rtn_w4_ns512_rot
```

`--fp-model` is the KL teacher only (no FP PPL unless `--eval-fp`).

## Layout

```
eval/
  runner.py      # FlexRound run_eval.py orchestration
  kl.py          # run_kl_ppl / get_or_build_ref_cache
  layerwise.py   # get_hidden_states (one layer on GPU)
  ppl.py qa.py data.py ...
```
