# AutoQuant

Weight-only post-training quantization (PTQ) for causal LMs. First-class support for **dense** models (Qwen3, Llama) and **MoE / Qwen3.5 hybrid** decoders (linear attention + full attention).

Typical recipe: **W4A16**, per-channel scales, optional **QuaRot**, then **RTN / GPTQ / GPTAQ**, optionally refined by **ReQuant**.

```
HF model  →  [QuaRot]  →  Phase-1 (RTN | GPTQ | GPTAQ)  →  [ReQuant]  →  HF checkpoint
```

| Stage | What it does | Scale | Weights |
| --- | --- | --- | --- |
| **Phase-1** | Fit per-channel `scale` / `zero` and an initial int grid | Clip-based scale search (on by default) | RTN: round-to-nearest; GPTQ / GPTAQ: Hessian column updates |
| **Phase-2 (ReQuant)** | Coordinate descent on the **fixed** int grid | Frozen from phase-1 | Search integer codes only |

ReQuant does **not** re-search scale. GPTAQ is GPTQ plus a phase-1 `dXXT` correction (`--alpha`, default `0.25`).

---

## Install

Python ≥ 3.10, a recent CUDA PyTorch, and Transformers ≥ 4.38 (Qwen3.5 needs a new enough build).

```bash
git clone git@github.com:PKU-MYG/AutoQuant.git
cd AutoQuant
conda create -n autoquant python=3.10 -y
conda activate autoquant

pip install -e .
pip install -e ".[rotation]"   # fast-hadamard-transform (QuaRot / SpinQuant)
pip install -e ".[eval]"       # lm-eval
```

`pip install -e .` is required so `torchrun` workers can `import auto_quant`. If you skip it:

```bash
export PYTHONPATH=$PWD
```

Optional: pin versions from a known-good env with `requirements.txt` if present.

### Data

Calibration and PPL loaders look for an offline mirror, then the Hugging Face hub.

```bash
export AUTOQUANT_DATA_ROOT=$HOME/dataset   # default if ~/dataset exists
```

Expected layout:

```
$AUTOQUANT_DATA_ROOT/
  LLM_compression_calibration/   # default calib set (neuralmagic)
  wikitext/
  cache/                         # tokenized windows
```

See `datasets/README.md`. Models are ordinary Hugging Face directories (local path or hub id).

---

## Quick start

### 1. Copy a YAML, edit paths

```yaml
pretrained_model: /path/to/Qwen3-8B
output_dir: outputs/Qwen3-8B/w4a16-quarot-gptq-requant
dataset_root: /path/to/dataset
device_map: "0"                  # or "0,1,2,3,4,5,6,7" for torchrun
disk_layerwise: true             # required with torchrun + --rotate
eval_ppl: true

quant:
  algorithm: gptq                # rtn | gptq | gptaq | requant
  bits: 4
  group_size: -1                 # -1 = per-output-channel
  sym: false                     # false = asymmetric (zero-point)
  act_order: true
  clip_scale_search: true
  use_requant: true
  requant:
    num_sweeps: 4
    num_candidates: 2
  rotation:
    enabled: true
    mode: quarot
    online_compensation: true
    tie_gating: false            # Qwen3 dense: full R1+R2 (untie lm_head)

calibration:
  dataset: neuralmagic
  nsamples: 512
  seqlen: 2048
```

`algorithm: requant` is an alias for **RTN + ReQuant**.

### 2. Run

Single GPU:

```bash
python scripts/run_quantization.py \
  --config configs/qwen3/qwen3-8b-gptq-requant-rotate.yaml
```

Eight GPUs (`torchrun` shards calibration samples; Hessian is all-reduced):

```bash
PYTHONPATH=$PWD torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3/qwen3-8b-gptq-requant-rotate.yaml
```

CLI flags override YAML. The resolved config is written to `{output_dir}/config.yaml`.

Equivalent CLI without a file:

```bash
python scripts/run_quantization.py \
  --pretrained-model /path/to/Qwen3-8B \
  --quantized-model-dir outputs/Qwen3-8B/w4a16-quarot-gptq-requant \
  --algorithm gptq --requant --bits 4 --w-asym --act-order \
  --rotate --rotation-mode quarot --online-compensation --no-tie-gating \
  --n-samples 512 --seq-len 2048 --eval-ppl
```

---

## Ready-made configs

| Preset | Model | Method |
| --- | --- | --- |
| `configs/qwen3/qwen3-8b-gptq-requant-rotate.yaml` | Qwen3-8B | QuaRot + GPTQ + ReQuant, W4A16, asymmetric |
| `configs/qwen3/qwen3-8b-gptaq-requant-rotate.yaml` | Qwen3-8B | QuaRot + GPTAQ + ReQuant, W4A16, asymmetric |
| `configs/qwen3/qwen3-0.6b-gptq-requant-rotate.yaml` | Qwen3-0.6B | QuaRot + GPTQ + ReQuant (parity / smoke) |
| `configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml` | Qwen3.5-35B-A3B | **RTN + ReQuant**, no rotation (recommended) |
| `configs/qwen3.5/qwen3.5-35b-rtn-rotate-requant.yaml` | Qwen3.5-35B-A3B | RTN + ReQuant + QuaRot |
| `configs/w4a16/*.yaml` | any HF causal LM | generic RTN / GPTQ / GPTAQ ablations |

**Qwen3.5-35B-A3B:** use RTN + ReQuant. GPTQ / GPTAQ block drivers do **not** support hybrid (linear + full attention) Qwen3.5 decoders yet.

```bash
export AUTOQUANT_ACT_KEEP=50
PYTHONPATH=$PWD torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml
```

---

## Multi-GPU rules

- `torchrun --nproc_per_node=N` + `device_map: "0,1,...,N-1"`.
- Each rank uses `cuda:{LOCAL_RANK}`, shards `nsamples / N` windows, all-reduces Hessians.
- **`torchrun` + QuaRot requires `disk_layerwise: true`.** Otherwise every rank loads a full CPU replica and the process aborts.
- Disk-layerwise hydrates one decoder block, quantizes it, writes `layers/layer_XXXX.pt`, then releases it. The HF checkpoint is assembled at the end.
- MoE: `expert_parallel_solve: auto` shards solves by expert id (`e % world_size`). Dense models ignore this; 8 GPUs still help via sample sharding.
- `solve_intra_parallel: 0` = auto batch same-shaped experts on one rank (ReQuant). Use `1` for serial.

### Activation placement (`acts_device`)

The **full** `nsamples × seqlen × hidden` cache (`inps` and, for GPTQ-family, `fp_inps`) lives on `acts_device` on **every** rank — not only the local shard.

| Setting | When to use |
| --- | --- |
| `cpu` | Dense 8B+ on 24 GB GPUs (512 × 2048 × 4096 × 2 tensors ≈ 17 GB if left on CUDA) |
| `cuda` | Large MoE where per-rank working set is small and you want faster block forwards |
| `auto` | Single GPU → compute device; multi-GPU / offload → CPU |

---

## Resume

Interrupted disk-layerwise runs can continue from the last finished block:

```bash
PYTHONPATH=$PWD torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3/qwen3-8b-gptaq-requant-rotate.yaml \
  --resume-from outputs/Qwen3-8B/w4a16-quarot-gptaq-requant
```

Rules:

- Same config, same `nproc`, same `nsamples` / `seqlen` / calibration set.
- Restarts at `max(layer_XXXX) + 1` and reloads `activations/layer_{N}_inps_rank{R}.pt`.
- Do **not** delete `layers/` or `activations/`.
- `AUTOQUANT_ACT_KEEP` must be high enough that the last block’s shards are still on disk (use `50` for 35B).

```bash
ls outputs/.../layers/layer_*.pt | wc -l    # Qwen3-8B = 36, Qwen3.5-35B = 40
```

---

## Evaluate

`--eval-ppl` in the quant YAML runs a WikiText-2 subset after export.

Full eval (PPL / KL / lm-eval) after the run:

```bash
python -m eval \
  --quant-model outputs/Qwen3-8B/w4a16-quarot-gptq-requant \
  --dataset-root $HOME/dataset \
  --eval-mode ppl \
  --eval-datasets wikitext2 \
  --output-dir outputs/Qwen3-8B/w4a16-quarot-gptq-requant/eval
```

FP vs quant (PPL + top-20 KL + QA):

```bash
python -m eval \
  --fp-model /path/to/Qwen3-8B \
  --quant-model outputs/Qwen3-8B/w4a16-quarot-gptq-requant \
  --dataset-root $HOME/dataset \
  --eval-mode both \
  --output-dir outputs/Qwen3-8B/w4a16-quarot-gptq-requant/eval
```

See `eval/README.md`. Optional int4 pack:

```bash
python scripts/pack_int4_checkpoint.py --fake-quant-dir outputs/my-run
```

---

## Output layout

```
outputs/my-run/
  config.yaml                 # resolved ExperimentConfig
  run_summary.json            # timing, layer count, optional PPL
  layers/layer_XXXX.pt        # per-block state + quantizers
  activations/                # per-rank shards (resume)
  model.safetensors*          # assembled HF weights (fake-quant)
  quantizers.pt
  tokenizer / config files
```

Accuracy eval uses the **fake-quant** HF checkpoint (dequantized W4 in BF16/FP16), not the packed int4 shards.

---

## What is quantized

**Quantized (W4):** decoder `nn.Linear` — attention, MLP, and (after unfuse) per-expert gate / up / down.

**Left in full precision:**

- `lm_head` (unless `quant.quant_lm_head: true`)
- MoE routers (`mlp.gate`, `mlp.shared_expert_gate`)
- Norms, embeddings, SSM `conv1d`, vision / MTP
  (`Qwen3_5ForConditionalGeneration` keeps `mtp.*` and `mtp_logits`; MoE MTP tensors are copied through on export)
- Names matching `quant.ignore_layers`

MoE notes:

- Fused Qwen3.5 expert tensors are unfused for per-expert quant, then re-fused on export.
- Routed experts use **H-only** ReQuant (no `dXXT`); the shared expert may use `dXXT`.
- `act_order: true` disables same-shape expert batching (each linear gets its own `invperm`). Dense GPTQ/GPTAQ YAMLs often keep it on.

---

## Python API

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from auto_quant import AutoQuant, CalibrationConfig, GPTAQConfig

model = AutoModelForCausalLM.from_pretrained("path/to/model", torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained("path/to/model")

config = GPTAQConfig(bits=4, sym=False, use_requant=True, alpha=0.25)
quant = AutoQuant(
    model,
    quant_config=config,
    calibration_config=CalibrationConfig(nsamples=128, seqlen=2048),
    tokenizer=tokenizer,
    device="cuda:0",
)
quant.quantize()
quant.export("./outputs/my-model-w4")
```

---

## Key flags

| Flag / YAML | Default | Meaning |
| --- | --- | --- |
| `--algorithm` / `quant.algorithm` | `gptq` | `rtn`, `gptq`, `gptaq` (`requant` in YAML → RTN+ReQuant) |
| `--requant` / `quant.use_requant` | off | Phase-2 integer refinement |
| `--w-asym` / `quant.sym: false` | symmetric | Asymmetric weights (zero-point) |
| `--act-order` / `quant.act_order` | off (CLI) | Hessian-diagonal column order; YAML may set `true` |
| `--clip-scale-search` | on | Phase-1 clip grid for scale |
| `--bits` / `--group-size` | `4` / `-1` | Bit width; `-1` = per-channel |
| `--rotate` / `quant.rotation.enabled` | off | QuaRot (default) or SpinQuant |
| `--no-tie-gating` / `tie_gating: false` | gated | Full R1+R2; recommended for Qwen3 dense |
| `--online-compensation` | off | Keep `down_proj` online Hadamard |
| `--alpha` | `0.25` | GPTAQ correction strength (CLI only; not a YAML field) |
| `--disk-layerwise` | off | Stream blocks from disk |
| `--resume-from` | — | Resume a disk-layerwise run |
| `--eval-ppl` | off | WikiText-2 subset after export |
| `--acts-device` | `auto` | Where the calib activation cache lives |

Environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PYTHONPATH` | — | Set to repo root if the package is not installed |
| `AUTOQUANT_ACT_KEEP` | `2` | Activation shards kept per rank (raise for resume) |
| `AUTOQUANT_RANK_LOG_DIR` | `/tmp` | Non-rank-0 logs (`autoquant_rank{R}.log`) |
| `AUTOQUANT_DATA_ROOT` | `~/dataset` | Offline datasets |
| `AUTOQUANT_SHOW_ALL_RANK_LOGS` | off | Print every rank to the terminal |

If `torchrun` dies on a non-zero rank, the traceback is in `/tmp/autoquant_rank{R}.log`, not the terminal.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No module named 'auto_quant'` | `pip install -e .` or `PYTHONPATH=$PWD` |
| `torchrun + rotate without --disk-layerwise` | Set `disk_layerwise: true` |
| CUDA OOM on first block (`online_hadamard` / 17 GB activations) | `acts_device: cpu` |
| Resume: “shard covers N samples but this run expects M” | Same `nproc` and `nsamples` as the original run |
| Rank 3 failed, no traceback on screen | `tail /tmp/autoquant_rank3.log` |

---

## Tests

```bash
PYTHONPATH=$PWD python tests/test_kernel_equivalence.py
PYTHONPATH=$PWD python tests/test_hybrid_requant.py
PYTHONPATH=$PWD python tests/test_qwen35_rotation.py
PYTHONPATH=$PWD python tests/test_spinquant_dense.py
PYTHONPATH=$PWD python tests/test_spinquant_moe.py
PYTHONPATH=$PWD python tests/test_rmsnorm_fuse.py
```

---

## Project layout

```
auto_quant/
  algorithms/quantization/    # RTN / GPTQ / GPTAQ / ReQuant
  algorithms/transforms/rotation/
  calibration/                # block-wise driver
  kernels/                    # Hessian, GPTQ, GPTAQ, ReQuant
  modeling/                   # analyzer, disk-layerwise, fused MoE
  export/
scripts/run_quantization.py
eval/                         # python -m eval
configs/
tests/
```

---

## Limitations

- Accuracy numbers are **fake-quant** (dequant W4). Packed int4 is a separate export.
- GPTQ / GPTAQ do not yet run on hybrid Qwen3.5 decoders; use RTN + ReQuant.
- SpinQuant (`rotation.mode: spinquant`) is wired for dense and homogeneous MoE full-attention; hybrid and disk-layerwise SpinQuant are unsupported.
- Resume needs the same world size and calibration settings.
- `quant.alpha` is **not** a YAML field; override GPTAQ α with `--alpha`.

---

## Citation

```bibtex
@misc{requant2025,
  title  = {ReQuant: Discrete Grid Refinement for Post-Training Quantization},
  author = {PKU-MYG},
  year   = {2025},
  url    = {https://github.com/PKU-MYG/AutoQuant}
}
```

Layout follows [Intel AutoRound](https://github.com/intel/auto-round). Also cite [GPTQ](https://arxiv.org/abs/2210.17323), [GPTAQ](https://github.com/GPTAQ), [QuaRot](https://arxiv.org/abs/2404.00456), [AWQ](https://arxiv.org/abs/2306.00978) as applicable.
