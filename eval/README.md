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

Both caches hold versioned entries published atomically through a unique
temporary file, so readers never see a partial file. A missing, unreadable,
legacy or mismatched entry is rebuilt with a warning. Builders of one entry
are serialized by an advisory `flock` on `.<entry>.lock` beside it: concurrent
evaluations compute an entry once and the others load it (the lock dies with
its holder; where `flock` is unavailable builders proceed unlocked and the
last complete write wins).

`eval_encodings/` entries are keyed and validated by the tokenizer content
fingerprint (vocabulary, added / special tokens, chat template, encoding
settings, fast-backend serialization, probe encodings) and the dataset source:
a local mirror's file manifest, or the hub id / config plus the **commit** the
requested revision resolves to. Hub texts are loaded at that commit. Pin a
revision per corpus with `AUTOQUANT_DATASET_REVISIONS="wikitext2=<rev>,..."`
(branch, tag or commit; default `main`); a moved branch rebuilds the entry.
When no commit can be resolved (offline without a cached ref), the texts are
loaded on every call and the entry is validated by their content. Identical
tokenizer copies share entries.

`ref_logits/` entries (FP hidden states and the `lm_head` copy) are keyed and
validated by the FP checkpoint identity (resolved path, hub revision, file
manifest, parameter digest and the identity contract); hidden states
additionally by the tokenizer fingerprint, the evaluated token windows,
`seq_len` and the window count. How the teacher's weights are identified is
explicit:

| `--ref-cache-identity` | Contract |
| --- | --- |
| `strict` | Full content hash of every weight (once per run); correct for any teacher |
| `sampled` | Checkpoint files / revision plus strided weight samples: the teacher is unmodified since it was loaded |
| `generation` | `--fp-model-generation LABEL` identifies the teacher's state (bump it when the teacher changes) |
| `auto` (default) | `python -m eval` loads the teacher itself, unmodified: `sampled` (or `generation` with a label) |

Through the Python API (`run_kl_ppl`, `get_or_build_ref_cache`,
`checkpoint_identity`), `auto` never assumes an unmodified teacher: it means
`strict` unless a generation label is given.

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
