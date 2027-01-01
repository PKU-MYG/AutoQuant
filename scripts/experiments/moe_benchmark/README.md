# Qwen3.5-35B-A3B & Qwen4-35B-A3B Benchmark Suite

Reproducible quantization and evaluation scripts for large MoE models on AutoQuant (`main` @ `de715b35+`):

- **Models**: `Qwen3.5-35B-A3B` (QuaRot R1+R2+R4 + vLLM TP evaluation with `EngineEvidence`) and `Qwen4-35B-A3B` (architecture-specific local rotation + HF multi-GPU evaluation with CPU-pinned `HostNGramEmbedding`, or vLLM TP evaluation with `EngineEvidence` through `--eval-backend vllm`, which needs vLLM >= 0.36).
- **Precisions**: `W3A16`, `W4A16`, `W4A4`, `W2A16` (symmetric weight quantization, `group_size=128`, `clip_scale_search=true`, WikiText-2 `512 × 2048`, `batch_size=8`, `seed=0`).
- **Methods**:
  - `A0`: BF16 reference
  - `A1`: RTN (rotated)
  - `A2`: GPTQ (`act_order=true`, `damp_percent=0.01`, `block_size=128`)
  - `A3`: GPTAQ (`alpha=0.25`, `act_order=true`, `damp_percent=0.01`, `block_size=128`)
  - `A4`: Standalone AWQ (`awq_adapter.py`, Lin et al. MLSys 2024, unrotated symmetric G128)
  - `A5`: CDQuant-style H-only refinement (`mismatch=none`, 4 sweeps, 2 candidates, `min_gain_eps=0.2`)
  - `A6_std`: ReQuant standard paired (`alpha=0.5`, `beta=0.25`, `token_mask=none`, 4 sweeps, 2 candidates, `min_gain_eps=0.2`). Cumulative token masking (Scheme C) is explicitly omitted on these MoE architectures because gated shared experts / hyper-connections are unsupported.
- **Evaluation Pipeline**:
  1. Fresh-reload WikiText-2 test PPL + full-vocabulary `KL(BF16 || Quantized)` + `KL@20` (`eval_lm.py`)
  2. Strict 10-task QA (`eval_10qa.py`: PIQA, HellaSwag, ARC-E, ARC-C, WinoGrande, OpenBookQA, SIQA, BoolQ, LAMBADA OpenAI, C-Eval Valid)
  3. Strict 3-RC reasoning & coding (`eval_rc.py`: GSM8K 1,319, MATH-500 500, HumanEval+ 164 in an isolated subprocess sandbox, greedy decoding temp=0 seed=0, thinking disabled)
  4. Automatic checkpoint cleanup after verifying all three evaluation summaries (pass `--keep-checkpoints` to preserve weights).

## Quick Start

### Qwen3.5-35B-A3B (e.g., 2× RTX 5090 or 2× RTX 4090)

```bash
MODEL_PATH=/path/to/Qwen3.5-35B-A3B \
DATASET_ROOT=/path/to/datasets \
RC_DATA_DIR=/path/to/rc_data \
OUT_DIR=outputs/qwen35_35b_a3b_bench \
GPUS=0,1 \
VLLM_PYTHON=/path/to/vllm/bin/python \
VLLM_CPU_OFFLOAD_GB=12 \
VLLM_GPU_MEM_UTIL=0.86 \
bash scripts/run_qwen35_35b_a3b_benchmark.sh
```

Run a subset of arms in an explicit order:

```bash
MODEL_PATH=/path/to/Qwen3.5-35B-A3B \
DATASET_ROOT=/path/to/datasets \
RC_DATA_DIR=/path/to/rc_data \
bash scripts/run_qwen35_35b_a3b_benchmark.sh \
  --only Q35_W4A16_A6_std_requant_std Q35_W3A16_A1_rtn
```

### Qwen4-35B-A3B (requires `transformers >= 5.26`, Python >= 3.11, `tiktoken`)

```bash
MODEL_PATH=/path/to/Qwen4-35B-A3B \
DATASET_ROOT=/path/to/datasets \
RC_DATA_DIR=/path/to/rc_data \
OUT_DIR=outputs/qwen4_35b_a3b_bench \
GPUS=0,1 \
EVAL_GPUS=0,1 \
EVAL_BACKEND=vllm \
VLLM_PYTHON=/path/to/vllm-0.36/bin/python \
bash scripts/run_qwen4_35b_a3b_benchmark.sh
```

The defaults of vLLM (24 GB offloaded per GPU, memory utilization 0.95) are the fastest measured on 2x RTX 4090. Arms of one table must share an engine: leave out `EVAL_BACKEND` to continue a table whose earlier rows came from HF. `verify_vllm_parity.py` compares the two engines on one checkpoint.

Single-arm YAML configs are also provided under `configs/qwen3.5/` and `configs/qwen4/` for direct `torchrun ... scripts/run_quantization.py --config ...` launches.
