# AutoQuant-MoE evaluation

Ported from AutoQuant-v2 / FlexRound-style layerwise PPL+KL. Designed for
large MoE (e.g. Qwen3.5-35B) so PPL/KL never need the full model on one GPU.

## Flow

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

## Offline data

```bash
export AUTOQUANT_DATA_ROOT=/home/mayongge/dataset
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
cd /home/mayongge/AutoQuant-MoE

# Quant-only PPL (layerwise; no FP)
bash scripts/eval_quant_model.sh outputs/qwen35-35b-gptq-rq-norotate

# PPL + KL + Acc (FP is KL teacher only)
FP_MODEL=/share/models/Qwen3.5-35B-A3B \
EVAL_MODE=both \
bash scripts/eval_ppl_kl_acc.sh outputs/qwen35-35b-gptq-rq-norotate

# Or directly:
python -m eval \
  --quant-model outputs/qwen35-35b-gptq-rq-norotate \
  --fp-model /share/models/Qwen3.5-35B-A3B \
  --dataset-root /home/mayongge/dataset \
  --eval-mode ppl \
  --eval-datasets wikitext2 \
  --max-batches 16 \
  --output-dir outputs/qwen35-35b-gptq-rq-norotate/eval
```

`--fp-model` is the KL teacher only (no FP PPL unless `--eval-fp`).
`config.yaml` beside the quant checkpoint auto-fills rotate / dataset_root /
eval_seqlen when present.

## Layout

```
eval/
  runner.py      # orchestration
  kl.py          # run_kl_ppl / get_or_build_ref_cache
  layerwise.py   # get_hidden_states (one layer on GPU)
  ppl.py qa.py data.py checkpoint.py model_loader.py ...
```
