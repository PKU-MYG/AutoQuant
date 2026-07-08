# AutoQuant

AutoQuant is a standalone weight-only post-training quantization (PTQ) framework
for causal LMs. This fork adds **MoE** and **Qwen3.5 hybrid attention**
(linear attention + full attention) support, **disk-layerwise** streaming for
large models, and **checkpoint resume**.

Core numerics (weight quantizer, Hessian Cholesky, GPTQ / GPTAQ error feedback,
ReQuant coordinate descent) are ported verbatim from
[GPTQ_plus-main](https://github.com/...) and verified bit-identical in
`tests/test_kernel_equivalence.py`.

## Features

- **Algorithms**: RTN, GPTQ, GPTAQ, each optionally combined with ReQuant
- **Rotation**: QuaRot / SpinQuant-style Hadamard (not yet with disk-layerwise)
- **MoE**: per-expert unfusing for Qwen3.5-MoE fused checkpoints
- **Hybrid decoders**: per-layer-type calibration kwargs for Qwen3.5
- **Multi-GPU**: data-parallel calibration via `torchrun` (Hessian all-reduce)
- **Disk-layerwise**: meta-model skeleton; hydrate one block at a time from
  safetensors; save incremental checkpoints; assemble final HF model at the end
- **Resume**: restart from `layers/layer_*.pt` + saved activations

## Supported methods

| Config | `use_requant` | Method |
| --- | --- | --- |
| `RTNConfig` | `False` | RTN |
| `RTNConfig` / `ReQuantConfig` | `True` | RTN + ReQuant |
| `GPTQConfig` | `False` | GPTQ |
| `GPTQConfig` | `True` | GPTQ + ReQuant |
| `GPTAQConfig` | `False` | GPTAQ |
| `GPTAQConfig` | `True` | GPTAQ + ReQuant |

Set `rotation=RotationConfig(enabled=True)` for QuaRot / SpinQuant before
quantization. **Disk-layerwise does not support rotation yet.**

## Installation

```bash
cd AutoQuant-MoE
pip install -e .

# optional
pip install -e ".[rotation]"   # fast-hadamard-transform
pip install -e ".[eval]"       # lm-eval
```

`pip install -e .` is required so `torchrun` workers can import `auto_quant`
without setting `PYTHONPATH`.

## Quick start (Python API)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from auto_quant import AutoQuant, CalibrationConfig, GPTAQConfig

model = AutoModelForCausalLM.from_pretrained("path/to/model", torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained("path/to/model")

config = GPTAQConfig(bits=4, sym=True, use_requant=True, alpha=0.25)
quant = AutoQuant(
    model,
    quant_config=config,
    calibration_config=CalibrationConfig(nsamples=128, seqlen=2048),
    tokenizer=tokenizer,
    device="cuda:0",
)
quantizers = quant.quantize()
quant.export("./outputs/my-model-w4")
```

## CLI: `scripts/run_quantization.py`

### Small model (single GPU)

```bash
python scripts/run_quantization.py \
  --pretrained-model /path/to/Qwen3-0.6B \
  --quantized-model-dir ./outputs/qwen3-0.6b-w4 \
  --algorithm gptaq --requant \
  --bits 4 --n-samples 128 --seq-len 2048 \
  --device cuda:0
```

### YAML preset

```bash
python scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml
```

CLI flags override values from the YAML. The resolved config is written to
`{output_dir}/config.yaml`.

### Qwen3.5-35B (8× GPU, disk-layerwise)

Recommended for models that do not fit in CPU RAM per rank:

```bash
cd /path/to/AutoQuant-MoE
conda activate gptq

export AUTOQUANT_ACT_KEEP=50   # keep enough activation boundaries for resume

torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml \
  2>&1 | tee qwen35-35b.log
```

Under `torchrun`, each rank uses its local GPU (`cuda:{LOCAL_RANK}`) and shards
calibration samples. Layer checkpoints are saved by rank 0 only; each rank saves
its own activation shard for resume.

### Resume from checkpoint

If a disk-layerwise run stops mid-way, continue from the same output directory:

```bash
cd /path/to/AutoQuant-MoE

export AUTOQUANT_ACT_KEEP=50

torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml \
  --resume-from outputs/qwen35-35b-rtn-rq-norotate \
  2>&1 | tee qwen35-35b-resume.log
```

**Resume rules**

- Requires `--disk-layerwise` (enabled in the YAML or via `--disk-layerwise`)
- Reads `layers/layer_*.pt`; restarts at `max(index) + 1`
- Loads `activations/layer_{N}_inps_rank{R}.pt` instead of re-capturing from
  block 0
- **Must match** the original run: same `torchrun` world size, `n_samples`,
  `seq_len`, and calibration data
- Log should show: `disk-layerwise resume: skipping blocks 0..N, restarting at block N+1.`

**Monitor progress**

```bash
# always run from the repo root, or use absolute paths
cd /path/to/AutoQuant-MoE

tail -f qwen35-35b-resume.log
ls outputs/qwen35-35b-rtn-rq-norotate/layers/ | wc -l
```

## Disk-layerwise output layout

```
outputs/my-run/
  config.yaml              # resolved run config
  layers/
    layer_0000.pt          # quantized block state + quantizers
    layer_0001.pt
    ...
  activations/             # per-rank calibration activations (for resume)
    layer_0000_inps_rank0.pt
    layer_0000_inps_rank1.pt
    ...
  model.safetensors        # assembled after all blocks finish
  model.safetensors.index.json   # if sharded
  quantizers.pt
  tokenizer files (copied)
```

Each `layer_XXXX.pt` contains `state_dict`, `quantizers`, and `layer_index`.
After the last block, `assemble_hf_checkpoint` streams layers into a standard
HF safetensors checkpoint (MoE experts re-fused into checkpoint layout).

## Key CLI flags

| Flag | Default | Description |
| --- | --- | --- |
| `--pretrained-model` | (required) | HF model directory |
| `--quantized-model-dir` | (required) | Output directory |
| `--config` | — | YAML preset under `configs/` |
| `--algorithm` | `gptq` | `rtn`, `gptq`, `gptaq` |
| `--requant` | off | Enable ReQuant phase-2 |
| `--bits` | 4 | Weight bit width |
| `--n-samples` | 128 | Calibration windows (wikitext-2) |
| `--seq-len` | 2048 | Tokens per calibration window |
| `--device-map` | `0` | `0`, `0,1,2,3`, or `auto` |
| `--disk-layerwise` | off | Stream blocks from disk |
| `--resume-from` | — | Resume directory (disk-layerwise) |
| `--eval-ppl` | off | Wikitext-2 PPL subset after quant |
| `--rotate` | off | Hadamard rotation (no disk-layerwise) |

Environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `AUTOQUANT_ACT_KEEP` | `2` | Max activation checkpoints kept per rank |
| `AUTOQUANT_RANK_LOG_DIR` | `/tmp` | Per-rank log files under torchrun |
| `GPTQ_PLUS_ROOT` | — | Local mirror for datasets / token cache |

## Config presets

```
configs/
  qwen3/          # Qwen3-0.6B examples
  qwen3.5/        # Qwen3.5-35B-A3B (RTN+ReQuant, with/without rotation)
  w4a16/          # generic W4 ablations
```

Example (`configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml`):

```yaml
pretrained_model: /path/to/Qwen3.5-35B-A3B
output_dir: outputs/qwen35-35b-rtn-rq-norotate
disk_layerwise: true
device_map: "0,1,2,3,4,5,6,7"
eval_ppl: true

quant:
  algorithm: requant      # maps to RTN + use_requant
  bits: 4
  use_requant: true
  requant:
    num_sweeps: 2
    num_candidates: 2
  rotation:
    enabled: false

calibration:
  nsamples: 256
  seqlen: 1024
```

## Project layout

```
auto_quant/
  algorithms/
    quantization/   # rtn / gptq / gptaq / requant configs + quantizers
    transforms/
      rotation/       # QuaRot Hadamard rotation
  calibration/        # block-wise driver, calibration data
  kernels/            # quant primitives, hessian, gptq, gptaq, requant
  modeling/
    analyzer.py       # block / linear discovery, MoE grouping
    disk_layerwise.py # meta model, hydrate, save layer, assemble, resume
    fused_moe/        # Qwen3.5 MoE unfuse / refuse
  export/
scripts/
  run_quantization.py # main CLI
configs/              # YAML presets
tests/
```

## MoE notes

- **Unfused experts** (per-expert `nn.Linear`): fully supported; gate/up share
  Hessian, down is solo; router stays FP.
- **Fused experts** (Qwen3.5 stacked tensors): unfused in-memory for
  per-expert quantization, re-fused when assembling the HF checkpoint.
- **Routed experts**: ReQuant uses H-only (no `dXXT`) when an expert receives
  zero tokens, matching the reference behavior.

## Tests

```bash
# kernel bit-exact equivalence vs GPTQ_plus-main
PYTHONPATH=/path/to/GPTQ_plus-main:$PWD python tests/test_kernel_equivalence.py

# end-to-end on a tiny model (all method combos)
PYTHONPATH=$PWD python tests/test_end_to_end.py

# MoE analyzer
PYTHONPATH=$PWD python tests/test_moe.py

# QuaRot rotation
PYTHONPATH=$PWD python tests/test_rotation.py
```

## Limitations

- Disk-layerwise + rotation: not supported yet
- SpinQuant training path: requires optional deps; not wired for disk-layerwise
- Resume: requires identical DP world size and calibration settings
- GPTQ / GPTAQ block-wise driver: not supported on hybrid Qwen3.5 decoders
  (use RTN+ReQuant for Qwen3.5)
