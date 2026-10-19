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

## Inference speed (`--eval-mode speed`)

Qwen3.5-MoE, weight-only checkpoints only. `--eval-mode` takes a comma list
(`ppl,speed`, `all` = ppl,qa,speed). The fake-quant checkpoint runs at bf16
speed, so speed is measured on its real int4 export
(`<quant>-w4a16`, written by `auto_quant.export.int4_checkpoint` if missing)
with the single-GPU W4A16 runtime:

```bash
python -m eval \
  --quant-model outputs/qwen35-35b-rtn-rot-rq-sweep2-clipfix \
  --eval-mode speed --fla \
  --speed-batch-sizes 1,4 \
  --output-dir outputs/qwen35-35b-rtn-rot-rq-sweep2-clipfix/eval
# + --speed-modes w4a16_graph,w4a16_hf,bf16_hf with ~4 GPUs visible for the bf16 baseline
```

Per mode / batch / prompt length it reports the platform metrics `ttft_ms`,
`tps`, `latency_ms`, `memory_gb` (peak GiB) plus `decode_tok_s`, and
`speedup_vs_bf16` when `bf16_hf` ran. Modes: `w4a16_graph` (fused decode step
+ StaticCache + CUDA graph, the deployed path), `w4a16_static`,
`w4a16_graph_hflayers`, `w4a16_hf` (HF `generate` on int4 kernels), and
`bf16_hf`: the original unquantized model (`--fp-model`, else `pretrained_model`
from the checkpoint's `config.yaml`) through HF `generate`, placed with
`--placement` after the int4 runs (~65 GiB across GPUs).

The run fails (non-zero exit) unless every check passes:

| Check | What is compared | Pass |
|-------|------------------|------|
| `export_exact` | packed int4 vs fake-quant weights; export source = `--quant-model` | bit-exact |
| `int4_vs_fake_quant` | int4 runtime vs fake-quant bf16 (layer-wise) on `--check-windows` wikitext-2 windows | PPL rel diff, full-vocab KL, top-1 agreement within `SpeedTolerances` |
| `fused_vs_reference` | fused CUDA-graph decode vs eager HF-layer decode, teacher-forced on the reference's greedy tokens (`--check-decode-tokens`) | KL, top-1 agreement within `SpeedTolerances` |

Greedy-continuation prefix match is not used: one near-tie flips every later
token, so it cannot tell a kernel bug from rounding noise.

Results go to `speed_results.json` and `summary.json["speed"]`.
`scripts/bench_w4a16_speed.py` reuses the same benchmark functions for ad-hoc sweeps.

### vLLM comparison (non-rotated checkpoints)

`scripts/export_gptq.py` writes a GPTQ checkpoint (`<quant>-gptq`, int4 Marlin,
per-channel, codes checked bit-exact against the fake-quant weights) that vLLM
serves; rotated checkpoints are rejected (vLLM has no online Hadamard).
`scripts/bench_vllm_speed.py` runs in the `vllm` conda env and reports the same
TTFT / TPS / latency metrics plus wikitext-2 PPL via prompt logprobs on the
eval token windows, for the int4 export and the original bf16 model:

```bash
python scripts/export_gptq.py --fake-quant-dir outputs/qwen35-35b-gptq-rq-norotate --device cuda
conda activate vllm
CUDA_VISIBLE_DEVICES=0,1,2,6 python scripts/bench_vllm_speed.py --tp 4 \
  --model outputs/qwen35-35b-gptq-rq-norotate-gptq \
  --tokens-file <torch.save of eval.data.get_test_encoding(...)> --output int4_tp4.json
```

## Layout

```
eval/
  runner.py      # orchestration
  speed.py       # int4 inference speed + correctness checks
  kl.py          # run_kl_ppl / get_or_build_ref_cache
  layerwise.py   # get_hidden_states (one layer on GPU)
  ppl.py qa.py data.py checkpoint.py model_loader.py ...
```
