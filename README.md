# AutoQuant

Standalone **weight-only post-training quantization (PTQ)** for causal LMs, with first-class support for **MoE** and **Qwen3.5 hybrid decoders** (linear attention + full attention).

This repository extends [AutoQuant](https://github.com/PKU-MYG/AutoQuant) with:

- **[ReQuant](https://github.com/PKU-MYG/AutoQuant)** — plug-and-play phase-2 refinement on the discrete quantization grid (orthogonal to RTN / GPTQ / GPTAQ / AWQ)
- **Disk-layerwise streaming** — quantize 35B+ models without a full CPU replica per rank
- **Checkpoint resume** — restart from `layers/layer_*.pt` + per-rank activations
- **Int4 packing** — pack fake-quant weights into compact `uint8` shards for deployment smoke tests

Core numerics (weight quantizer, Hessian Cholesky, GPTQ / GPTAQ error feedback, ReQuant coordinate descent) are ported from the reference implementation and verified bit-identical in `tests/test_kernel_equivalence.py`.

**Quantization results:** [Qwen3.5 / Qwen3.8 results (2026-11-03)](docs/quantization_results.md), including PPL, 10-task accuracy, evaluation settings, and [archived source records](docs/results/2026-11-03/README.md).

---

## Method overview

PTQ in AutoQuant is a **two-stage** pipeline when ReQuant is enabled:

| Stage | What happens | Scale | Weights |
| --- | --- | --- | --- |
| **Phase-1** (RTN / GPTQ / GPTAQ) | Per-channel quant params + initial fake-quant | Clip-based scale search when `--clip-scale-search` / `quant.clip_scale_search` (default on; [QuaRot](https://arxiv.org/abs/2404.00456)-style) | RTN: round-to-nearest; GPTQ-family: greedy column-wise |
| **Phase-2** (**ReQuant**, optional) | Coordinate descent on the **fixed** int grid | **Fixed** from phase-1 | Search integer codes `W_int` with Hessian (+ optional `dXXT`) |

ReQuant reuses phase-1 scales/zero-points and only refines **integer weight codes** — it does not re-search scale. See the ReQuant repository for the full objective and acceptance rule.

Two descent orders share that objective (`quant.requant.strategy`): `cyclic` (default) sweeps the columns `num_sweeps` times; `parallel_greedy` evaluates every coordinate's best integer step in closed form, applies the best move of every output channel at once (channels are independent), updates the gradient incrementally, and stops when no channel has an acceptable move (`num_sweeps * in_features` steps at most). `scripts/bench_requant_strategies.py` compares them.

**Q/K refinement of a saved checkpoint** (`scripts/refine_qk_checkpoint.py`, `auto_quant/kernels/qk_refine.py`): refines only the `q_proj` / `k_proj` codes of a checkpoint quantized with `--disk-layerwise` (its `quantizers.pt` holds the fixed grid). `--mode independent` runs the original ReQuant Phase-2 on each projection. `--mode alternating` scores every integer move by its effect on the joint attention scores `q̂·k̂` against the teacher's (causal mask, GQA, bias and RoPE). Each round sweeps Q with K fixed, then K with the updated Q. The objective (`--objective`) is one of:
- `attention_kl` (default): full teacher-to-student attention KL over every visible key, with student-based block curvature and exact full-key acceptance.
- `attention_prob_mse`: half squared **post-softmax probability** error, with Gauss–Newton block proposals and exact full-key acceptance. Both full objectives support Q/K RMSNorm, including changes to its denominator.
- `teacher_topk_kl_surrogate` (legacy, only when named): the second-order expansion of the attention KL at the teacher, `Σ_t Σ_{u∈top-k} p*_tu (δ_tu − δ̄_t)²` with `δ = (q̂·k̂ − q*·k*)/√h` and `δ̄_t` its `p*`-weighted mean, over each query's `--topk` largest teacher probabilities. Q moves use the exact curvature. K moves use a majorizer that guarantees a cumulative decrease from each row's start.
- `logit` (legacy, only when named): the original raw squared logit error `Σ (q̂·k̂ − q*·k*)²` over all visible pairs, computed with running sums instead of a `T×T` score matrix.

The old name `softmax` (it meant the top-k surrogate) is rejected as ambiguous, both on the command line and in configs, so a stale setting can neither silently run the surrogate nor silently become full KL. `--topk` / `--temperature` apply only to `teacher_topk_kl_surrogate` and `--proj-weight` only to the legacy objectives; giving them with a full objective is an error, not a no-op.

Full objectives separate the statistics block from the acceptance granularity (`--acceptance`). `--block` sets how many columns share one gradient/curvature estimate. With `scalar` (default), each column's move is proposed from that block's statistics, accounting for the moves already committed in the block. The proposed code is scored exactly as a one-code change of the latest committed state, and committed alone only on a strict decrease, so every committed update lowers the exact loss. With `block`, a whole proposed block is committed on one endpoint check: the block's total loss decreases, but individual codes inside it can raise it. An update is accepted only if it lowers the loss by more than `tau = max(--accept-atol, --qk-min-gain-eps * L_A / D_A)`, ReQuant's `min_gain_eps * L_row / d_in` rule on the attention loss: `L_A` is the current mean loss of the affected heads (one query head for Q, every head sharing the KV head for K), `D_A = head_dim * in_features` (default coefficient 0: `--accept-atol` alone). Scalar `attention_kl` scores proposals from per-channel caches (`--scoring cached`, default): K steps exactly from the cached FP64 probabilities and logit directions of every visible query–key pair, Q steps from a central-moment bracket (`--q-moment-order` 4, default, or 6) that falls back to the exact cached score when inconclusive. `--scoring direct` recomputes every candidate's logits. Both take the same decisions in FP64; with FP32 projections (the default solver dtype) near-threshold decisions can differ, because the direct step also carries FP32 logit rounding. Q/K RMSNorm, `attention_prob_mse`, block acceptance and pair caches above `--cache-mb` use the direct scorer; at `seq_len` 2048 a K channel's cache is about 36 MiB per window and query head sharing the KV head, so large calibration sets need a larger `--cache-mb` (see the docs). The result JSON records `acceptance`, `scoring`, `min_gain_eps`, `cache` (builds, fallbacks, bracket and exact decisions, timings), `commit_granularity`, `committed_updates` (count, codes per update, the largest exact or certified delta and how well the summed deltas account for the end-to-end change) and `strict_descent_every_code`. See [full attention objectives and the matched benchmark](docs/qk_attention_objectives.md) for formulas, budgets, validation selection, metric definitions and reproducible commands. [Cached scoring validation](docs/qk_cached_scoring_validation.md) lists what has been measured (CPU, Apple MPS) and the pending CUDA and multi-GPU experiments.

`--proj-weight` adds a term that keeps the q/k projections near the teacher's (legacy objectives). `--guard` rolls back any sweep that raises the attention block's output error `‖O − O*‖²/‖O*‖²` on the calibration windows. It is on by default for the legacy objectives, and off for the full ones, whose acceptance loss is the objective itself; `--guard` / `--no-guard` override this. `scripts/eval_qk_checkpoint.py` reports wikitext-2 PPL (`--split validation` for selection, `test` for final numbers) and, per layer on held-out windows, the q/k logit MSE, the attention KL and the attention-output error.

Why `logit` is no longer the default: on Qwen2.5-1.5B (GPTQ W4), the `logit` objective cut layer 0's logit MSE but raised test PPL from 13.70 to 16837. Most of that layer's logit error is constant along each query's row (large q/k biases), and the softmax ignores that component. Reducing it moved 72% of q codes and 92% of k codes, and attention KL rose about 14,000×.

**Joint Q/K Phase-2 inside the pipeline** (`quant.requant.qk.mode: alternating`, `--requant-qk-mode alternating`; GPTQ / GPTAQ + ReQuant only, opt-in). `q_proj` / `k_proj` get GPTQ Phase-1 followed by the joint alternating solver above, instead of ordinary ReQuant. The objective defaults to `attention_kl` with scalar acceptance and no guard. Every other linear keeps ordinary ReQuant (`quant.requant.strategy`), all in the same block-wise run. Per block, the update order is:
1. FP-stream forward: teacher inputs, captured before anything in the block is quantized.
2. q/k/v statistics: the student's actual q/k inputs.
3. Phase-1 of q, k and v.
4. Ordinary ReQuant of v.
5. Joint q/k solve. The guard (legacy objectives, or `guard: true`) compares the block's output (student inputs, current q/k, final v, o_proj still FP) with the FP block on the FP stream.
6. o_proj statistics (these see the final q/k).
7. The rest of the block.

The teacher uses the FP weights on the FP stream. Under QuaRot both streams are the rotated model, including the online `down_proj` Hadamard. The solver's attention formula is checked against the attention module (mask, GQA, bias, RMSNorm, RoPE, scaling); unsupported variants raise.

Under `torchrun` each rank keeps its calibration shard. The solver's token sums are all-reduced, so every rank takes the same decisions, and a checksum confirms identical codes. Per-rank memory grows with the local tokens: the student inputs, fp32 teacher q*/k*, and the solver's fp32 working copy.

Settings:
- `rounds`, `radius`, `block`, `objective`, `acceptance`, `scoring`, `q_moment_order`, `min_gain_eps`, `cache_mb`, `topk`, `temperature`, `proj_weight`, `guard` apply only to the joint solver. Unset (`null`) options take the objective's defaults. Options that do not apply to the selected objective are rejected: `topk` / `temperature` (surrogate only), `proj_weight` (legacy only), `acceptance` / `scoring` / `min_gain_eps` (full objectives only), `scoring: cached` (scalar `attention_kl` only), `q_moment_order` (cached scoring only). `teacher_topk_kl_surrogate` and `proj_weight > 0` reject per-head q/k RMSNorm (Qwen3); `logit`, `attention_kl` and `attention_prob_mse` support it.
- `num_sweeps`, `num_candidates`, `beta`, `min_gain_eps`, `lambda_anchor`, `strategy` apply only to the other linears (the joint solver's relative threshold is `requant.qk.min_gain_eps`). The joint solver accepts a move only when it lowers its objective by more than `tau`.

Not supported (rejected explicitly): A4 activations, RTN + ReQuant, SpinQuant, fused QKV and gated attention. Validate PPL before relying on it (see the saved-checkpoint results above).

**Recommended for Qwen3.5-35B-A3B:** `RTN + ReQuant`, no rotation (`configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml`). GPTQ / GPTAQ block drivers do not yet support hybrid Qwen3.5 decoders.

---

## Features

| Area | Support |
| --- | --- |
| **Algorithms** | RTN, GPTQ, GPTAQ — each optionally `+ ReQuant` |
| **Rotation** | QuaRot / SpinQuant-style Hadamard; **disk-layerwise uses streaming rotate-on-hydrate** |
| **MoE** | Qwen3.5 fused-expert unfuse → per-expert quant → re-fuse on export; router stays FP |
| **Hybrid decoders** | Per-layer-type calibration kwargs (Qwen3.5 linear / full attention mix) |
| **Multi-GPU** | Data-parallel calibration via `torchrun` (Hessian all-reduce); optional `expert_parallel_solve` shards solves by expert; `solve_intra_parallel` runs owned experts concurrently per rank |
| **Disk-layerwise** | Meta-model skeleton; hydrate one block at a time; assemble HF checkpoint at end |
| **Resume** | Continue from `layers/layer_*.pt` + `activations/` |
| **Export** | HF safetensors + `quantizers.pt`; optional int4 pack |
| **Eval** | Layer-wise PPL / KL, lm-eval accuracy and inference speed (replicas, tensor parallelism) in one `python -m eval --eval-mode all` run |

---

## Supported method matrix

| Config | `use_requant` | Method |
| --- | --- | --- |
| `RTNConfig` | `False` | RTN |
| `RTNConfig` / `ReQuantConfig` | `True` | RTN + ReQuant |
| `GPTQConfig` | `False` | GPTQ |
| `GPTQConfig` | `True` | GPTQ + ReQuant |
| `GPTAQConfig` | `False` | GPTAQ |
| `GPTAQConfig` | `True` | GPTAQ + ReQuant |

Set `rotation.enabled: true` (or `--rotate`) for rotation before quantization.
Default `rotation.mode: quarot`. SpinQuant: `mode: spinquant` (R1/R2 offline,
optional R3/R4 online; dense + homogeneous MoE full-attention; hybrid /
disk-layerwise unsupported).

Train learned R1/R2 (Meta-style Cayley) then quantize:

```bash
python scripts/optimize_spinquant_rotation.py \
  --pretrained-model /path/to/dense-model \
  --output-rotation-path outputs/R.bin --iters 200

python scripts/run_quantization.py \
  --pretrained-model /path/to/dense-model \
  --quantized-model-dir outputs/spinquant-ptq \
  --rotate --rotation-mode spinquant \
  --optimized-rotation-path outputs/R.bin --online-compensation
```

---

## Installation

```bash
cd AutoQuant-MoE
pip install -e .

# optional
pip install -e ".[rotation]"   # fast-hadamard-transform
pip install -e ".[eval]"       # lm-eval
pip install -e ".[eval-vllm]"  # lm-eval's vLLM adapter (--qa-backend vllm); may live in another env
```

`pip install -e .` is required so `torchrun` workers can import `auto_quant` without setting `PYTHONPATH`.

**Dependencies:** PyTorch, Transformers ≥ 4.38, safetensors. Calibration loaders are in-tree. Offline mirrors default to ``~/dataset`` (e.g. `/home/mayongge/dataset`); models used by configs live under ``~/models``.

---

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

---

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

CLI flags override YAML values. The resolved config is written to `{output_dir}/config.yaml`.

### Qwen3.5-35B-A3B (8× GPU, disk-layerwise)

For models that do not fit in CPU RAM per rank:

```bash
cd /path/to/AutoQuant-MoE
conda activate gptq   # or your env with torch + transformers

export AUTOQUANT_ACT_KEEP=50   # keep enough activation checkpoints for resume

torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml \
  2>&1 | tee qwen35-35b.log
```

Under `torchrun`, each rank uses `cuda:{LOCAL_RANK}`, shards calibration samples, and saves its own activation shard. Rank 0 writes layer checkpoints. With `expert_parallel_solve: auto` (Qwen3.5 configs), RTN/ReQuant linears and GPTQ/GPTAQ sequential groups are sharded by expert id (`e % world_size`); weights and quantizer state are broadcast so every rank stays in sync — see `docs/todo_expert_parallel_solve.md`.

### Resume from checkpoint

```bash
export AUTOQUANT_ACT_KEEP=50

torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml \
  --resume-from outputs/qwen35-35b-rtn-rq-norotate \
  2>&1 | tee qwen35-35b-resume.log
```

**Resume rules**

- Requires `--disk-layerwise` (on in the Qwen3.5 YAML)
- Restarts after the newest **committed generation** in `checkpoint_manifest.json`: a boundary after block N is committed only after rank 0 wrote `layers/layer_0000..N.pt` and every rank published `activations/layer_{N}_acts_rank{R}.bin`; a crash before the commit leaves the previous boundary in force
- Every rank validates the candidate boundary before anything changes: layer files (rank 0: size and the attempt that wrote them), its own activation file (size, attempt, CRC32 checksums, tensors, shapes, sample ids) and the run identity. The newest boundary valid on **all** ranks wins; an incomplete or corrupt newest boundary falls back to an older committed one, an incompatible run (different calibration tokens, model, source weights, model configuration, execution dtype, quantization / rotation settings, `seq_len` or world size) stops every rank with the reason
- **Must match** the original run: same `torchrun` world size, `n_samples`, `seq_len`, and calibration data
- The source checkpoint is identified by content, once per run: each safetensors shard's size, header and a strided data sample (about 1 MiB read per shard), plus `config.json` and the shard index. Replacing the weights at the same path (even keeping the modification time) stops the resume before anything is adopted or pruned; a byte-identical copy at another path (e.g. node-local disks) resumes. Checkpoints from the previous release (run identity v1, no source fingerprint) still resume, with a warning naming the fields that could not be checked
- Activation files are pruned only after a commit or an agreed resume: the newest `AUTOQUANT_ACT_KEEP` committed generations are kept (minimum 2 under data parallelism), together with nothing else of this rank (older or uncommitted boundaries, stale temporary files); other ranks' and unrelated files are untouched
- Activation banks are written and restored through a host staging buffer of `AUTOQUANT_ACT_STAGE_BYTES` (no full host copy of a GPU bank, no full materialization on restore); committed files are flushed to stable storage unless `AUTOQUANT_CKPT_FSYNC=0`
- Committed blocks' quantizers are served from their layer files, so host memory holds only the block being solved; the run's returned mapping loads them on access
- Directories written before manifests (`activations/layer_{N}_inps_rank{R}.pt`, no manifest) still resume: boundaries are found by filename, validated the same way, and adopted into a new manifest (with a warning). Adopted boundaries are marked `legacy` and accept only token-less legacy files, so an interruption after adoption resumes from the same boundary again

**Monitor progress**

```bash
tail -f qwen35-35b-resume.log
ls outputs/qwen35-35b-rtn-rq-norotate/layers/ | wc -l   # expect 40 for Qwen3.5-35B
```

---

## Post-quant: int4 pack & eval

After disk-layerwise assembly, pack linear weights to uint8 int4 shards (~4× smaller than fake-quant BF16). Group-wise quantizers keep one `scale` / `zero` per column group (`[out, n_groups]`, plus a `g_idx` column map for dynamic act-order groups) in memory, in `quantizers.pt` / `layer_*.pt`, and in the int4 pack; symmetric packs store no zero points. A present `g_idx` always defines the column groups, including `group_size=1`, where the compact layout is as wide as the weight:

```bash
python scripts/pack_int4_checkpoint.py \
  --fake-quant-dir outputs/qwen35-35b-rtn-rq-norotate

python scripts/eval_int4_model.py \
  --model-dir outputs/qwen35-35b-rtn-rq-norotate \
  --int4-dir outputs/qwen35-35b-rtn-rq-norotate/int4 \
  --max-batches 16
```

Packing verifies that each quantizer's scale / zero reproduces the fake-quant weight and raises otherwise. Group-wise GPTQ / GPTAQ checkpoints written before quantizers kept every group's parameters fail this check; re-quantize them. Older per-element group metadata still loads: it is compacted when its groups are contiguous and stored per element otherwise; older int4 packs dequantize unchanged. Asymmetric zero points are stored as `uint8` when they fit `[0, 255]`, otherwise as `float32` (group-wise fits can produce zero points outside the code range).

After packing, evaluate with the in-tree eval package:

```bash
python -m eval \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --dataset-root /home/mayongge/dataset \
  --eval-mode ppl \
  --eval-datasets wikitext2 \
  --max-batches 16 \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

FP vs quant (PPL + top-20 KL + lm-eval QA):

```bash
python -m eval \
  --fp-model /home/mayongge/models/Qwen3.5-35B-A3B \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --dataset-root /home/mayongge/dataset \
  --eval-mode both \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

PPL, accuracy and inference speed in one run (the speed phase starts after the
metric models are freed; here two replicas, one per GPU):

```bash
python -m eval \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --dataset-root /home/mayongge/dataset \
  --eval-mode all --speed-gpus 0,1 --speed-batch-size 8 --speed-num-batches 16 \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

The speed report states the timed runtime format: fake-quant checkpoints run
dense bf16 GEMMs; the int4 pack is not used by any inference kernel here.

Accuracy through lm-eval's official vLLM adapter: the same tasks and
`acc_avg`, with the engine loaded straight from the checkpoint after the PPL /
KL models are freed, by default tensor-parallel over every visible GPU in
bfloat16 (`--qa-tp-size 1` makes one replica per GPU instead). The workers run
the eval interpreter if it imports vLLM, else the python of the conda env named
`vllm` (or `--qa-vllm-python`); that interpreter needs lm-eval as well.
Checkpoints that need online rotation or activation quantization are refused
for this backend; keep the default `--qa-backend hf` for them:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m eval \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --eval-mode qa --qa-backend vllm \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

See ``eval/README.md`` for details (replicas vs tensor parallelism vs layer
split, benchmark boundaries, report fields).
---

## Disk-layerwise output layout

```
outputs/my-run/
  config.yaml              # resolved run config
  run_summary.json         # timing, layer count, optional PPL subset
  layers/
    layer_0000.pt          # quantized block state + quantizers
    layer_0001.pt
    ...
  checkpoint_manifest.json # committed resume generations (rank 0)
  activations/             # per-rank shards (for resume)
    layer_0000_acts_rank0.bin
    ...
  model.safetensors        # assembled after all blocks finish
  model.safetensors.index.json
  quantizers.pt
  int4/                    # optional packed shards
    int4_0000.pt
    ...
  tokenizer files (copied)
```

Each `layer_XXXX.pt` holds `state_dict`, `quantizers`, and `layer_index`. After the last block, `assemble_hf_checkpoint` streams layers into a standard HF layout (MoE experts re-fused). It first requires a completed run: the newest committed generation is the final one, covers every decoder layer of the source (`num_hidden_layers`) and each layer file is the committed one (size, index, attempt token). Otherwise it fails before writing anything: there is no partial export (resume the run first), and missing blocks are never filled with FP source weights. Only tensors outside the quantized blocks (embeddings, norm, `lm_head`, vision / MTP towers) or that the in-memory blocks never held come from the source. Directories from before manifests export only with the complete contiguous layer set, with a warning.

---

## Key CLI flags

| Flag | Default | Description |
| --- | --- | --- |
| `--pretrained-model` | (required*) | HF model directory |
| `--quantized-model-dir` | (required*) | Output directory |
| `--config` | — | YAML preset under `configs/` |
| `--algorithm` | `gptq` | `rtn`, `gptq`, `gptaq` |
| `--requant` | off | Enable ReQuant phase-2 |
| `--requant-strategy` | `cyclic` | `cyclic` (column sweeps) or `parallel_greedy` (every output channel applies its best move per step until none improves; YAML: `quant.requant.strategy`) |
| `--requant-qk-mode` | `independent` | `independent`: q/k get ordinary ReQuant like every linear. `alternating`: joint Q/K refinement replaces it for q/k (GPTQ/GPTAQ + `--requant`; YAML: `quant.requant.qk.mode`) |
| `--requant-qk-rounds` / `--requant-qk-radius` / `--requant-qk-block` | `4` / `2` / `64` | Joint solver only (`alternating`): max Q-then-K rounds, integer search radius, columns per statistics block |
| `--requant-qk-objective` | `attention_kl` | `attention_kl`: full KL; `attention_prob_mse`: post-softmax MSE; legacy, only when named: `teacher_topk_kl_surrogate` (top-k quadratic surrogate), `logit` (raw logit MSE). `softmax` is rejected as ambiguous |
| `--requant-qk-acceptance` | `scalar` | Full objectives: `scalar` commits one verified code at a time (strict descent at every committed code); `block` commits a proposed block on one endpoint check |
| `--requant-qk-min-gain-eps` / `--requant-qk-accept-atol` | `0` / `1e-12` | Full objectives: accept an update only if it lowers the loss by more than `max(accept_atol, min_gain_eps * L_A / (head_dim * in_features))`, `L_A` the current mean loss of the affected heads |
| `--requant-qk-scoring` | `cached` | Scalar `attention_kl`: `cached` (exact K steps from cached pair probabilities/directions, Q moment brackets) or `direct` (recompute every candidate's logits); same decisions in FP64, near-threshold ones can differ in FP32. `direct` for the other full-objective modes |
| `--requant-qk-q-moment-order` / `--requant-qk-cache-mb` | `4` / `2048` | Cached scoring: order of the Q moment bracket (4 or 6); largest FP64 pair cache of one channel (MiB) before falling back to direct scoring |
| `--requant-qk-topk` / `--requant-qk-temperature` | `32` / `1.0` | `teacher_topk_kl_surrogate` only (an error with other objectives): teacher keys per query; flattening of their weights (`inf`: uniform) |
| `--requant-qk-proj-weight` | `0.0` | Legacy objectives: projection-preserving term, relative to the attention term's curvature |
| `--requant-qk-guard` / `--no-requant-qk-guard` | per objective | Roll back sweeps that raise the block's attention-output error (default: on for legacy objectives, off for full ones) |
| `--clip-scale-search` / `--no-clip-scale-search` | on | Clip-based per-channel scale search (phase-1; YAML: `quant.clip_scale_search`) |
| `--bits` | 4 | Weight bit width |
| `--group-size` | `-1` | `-1` = per-output-channel; `128` = group-wise |
| `--n-samples` | 128 | Calibration windows (wikitext-2) |
| `--seq-len` | 2048 | Tokens per calibration window |
| `--device-map` | `0` | `0`, `0,1,2,3`, or `auto` |
| `--disk-layerwise` | off | Stream blocks from disk |
| `--resume-from` | — | Resume directory (disk-layerwise) |
| `--eval-ppl` | off | Wikitext-2 PPL subset after quant |
| `--rotate` | off | Hadamard rotation (works with disk-layerwise via streaming) |

\*Not required when `--config` provides `pretrained_model` and `output_dir`.

**Environment variables**

| Variable | Default | Description |
| --- | --- | --- |
| `AUTOQUANT_ACT_KEEP` | `2` | Committed activation generations kept (>= 1; at least 2 under data parallelism) |
| `AUTOQUANT_ACT_EVERY` | `1` | Commit a resume boundary after every N-th block (and the last); resume falls back to the latest committed one |
| `AUTOQUANT_ACT_STAGE_BYTES` | `64 MiB` | Host staging buffer for writing / restoring activation banks (at least one calibration window) |
| `AUTOQUANT_CKPT_FSYNC` | `1` | Flush committed layer / activation files and the manifest to stable storage (`0`: faster, a power loss may lose the newest boundary) |
| `AUTOQUANT_REQUANT_CHUNK_BYTES` | unset | Cap on one shape-batched ReQuant chunk's estimated peak device bytes: stacked inputs, distinct Hessians and solve workspaces (does not change results) |
| `AUTOQUANT_GPTQ_SHARE_HESSIAN` | `1` | Plain GPTQ: one Hessian per sequential group (q/k/v, gate/up; members must read one input, checked at run time). `0`: one Hessian per linear (same result, more work) |
| `AUTOQUANT_STATS_EARLY_STOP` | `1` | GPTQ family: statistics-only block forwards stop once their hooked linears have fired (not for routed-expert stages; same result). `0`: always run the whole block |
| `AUTOQUANT_STAGE_TIMING_SYNC` | `0` | `1`: synchronize the GPU at every calibration stage boundary so the per-layer stage times are exact (slower) |
| `AUTOQUANT_DATASET_REVISIONS` | unset | Hub revision per corpus, e.g. `wikitext2=<commit>,ultrachat_2k=<tag>` (calibration and eval loads) |
| `AUTOQUANT_RANK_LOG_DIR` | `/tmp` | Per-rank log files under torchrun |
| `AUTOQUANT_DATA_ROOT` | `~/dataset` | Offline dataset mirrors root (default: `/home/mayongge/dataset` when present) |
| `AUTOQUANT_CACHE_DIR` | `<data_root>/cache` | Token cache directory |

---

## Config presets

```
configs/
  qwen3/          # Qwen3-0.6B (GPTQ + ReQuant + rotation)
  qwen3.5/        # Qwen3.5-35B-A3B (RTN+ReQuant, with/without rotation)
  w4a16/          # generic W4 ablations
```

Example — Qwen3.5-35B, W4A16, per-channel, RTN + ReQuant, no rotation:

```yaml
pretrained_model: /path/to/Qwen3.5-35B-A3B
output_dir: outputs/qwen35-35b-rtn-rq-norotate
disk_layerwise: true
device_map: "0,1,2,3,4,5,6,7"
acts_device: auto          # auto|cpu|cuda — where inps/fp_inps (+ FP cache) live
hessian_device: auto       # auto|cpu|cuda — where H/dXXT + Cholesky/P live
expert_parallel_solve: auto  # false|true|auto — shard quantization solve by expert under torchrun
solve_intra_parallel: 0     # 1=serial, N>1=width; 0=auto — ReQuant / per-channel GPTQ experts: all same-shape linears on rank (shape-batched); grouped / act-order GPTQ: min(16, n_groups) threads
eval_ppl: true

quant:
  algorithm: requant      # YAML alias → RTN + use_requant
  bits: 4
  group_size: -1          # per-output-channel (not g128)
  use_requant: true
  requant:
    num_sweeps: 2
    num_candidates: 2
    # strategy: parallel_greedy   # optional; default cyclic
    # qk:                         # optional, GPTQ/GPTAQ only; default mode: independent
    #   mode: alternating         # joint Q/K Phase-2 for q_proj / k_proj
    #   objective: attention_kl   # default; or attention_prob_mse, teacher_topk_kl_surrogate, logit
    #   acceptance: scalar        # full objectives; or block
    #   scoring: null             # null: cached for attention_kl + scalar, else direct
    #   q_moment_order: null      # cached scoring: 4 (null) or 6
    #   min_gain_eps: null        # relative minimum decrease (null: 0, accept_atol alone)
    #   guard: null               # null: off for full objectives, on for legacy ones
    #   rounds: 4
    #   radius: 2
    #   block: 64
  rotation:
    enabled: false

calibration:
  nsamples: 256
  seqlen: 1024
```

---

## What gets quantized (Qwen3.5-MoE)

**Quantized (W4):** all decoder `nn.Linear` modules — attention, MLP, linear-attention projections, per-expert gate/up/down (after unfuse).

**Kept in full precision:**

- `lm_head`
- MoE routers: `mlp.gate`, `mlp.shared_expert_gate`
- Norms, embeddings, SSM `conv1d`, vision / MTP modules
  (`Qwen3_5ForConditionalGeneration` keeps `mtp.*` and `mtp_logits`; MoE MTP tensors are copied through on export)
- Anything matching `quant.ignore_layers`

**MoE / ReQuant specifics**

- Fused Qwen3.5 expert tensors are unfused in memory for per-expert quant, then re-fused on export.
- Gate/up linears that share activations are grouped for Hessian collection.
- **Routed experts:** ReQuant uses **H-only** (no `dXXT`) because FP and quant passes see different token subsets; shared expert can use `dXXT`.

---

## Project layout

```
auto_quant/
  algorithms/
    quantization/   # rtn / gptq / gptaq / requant configs + quantizers
    transforms/
      rotation/     # QuaRot Hadamard rotation
  calibration/      # block-wise driver (run_rtn, run_gptq, …)
  kernels/          # quant primitives, hessian, gptq, gptaq, requant
  modeling/
    analyzer.py     # block / linear discovery, MoE grouping
    disk_layerwise.py
    fused_moe/      # Qwen3.5 MoE unfuse / refuse
  export/           # HF export, int4 pack / runtime
scripts/
  run_quantization.py
  pack_int4_checkpoint.py
  eval_int4_model.py
eval/                   # PPL / KL / lm-eval QA (python -m eval)
configs/
tests/
```

---

## Tests

```bash
# hybrid decoder ReQuant
PYTHONPATH=$PWD python tests/test_hybrid_requant.py

# QuaRot / Qwen3.5 rotation
PYTHONPATH=$PWD python tests/test_qwen35_rotation.py
# Dense + MoE SpinQuant
PYTHONPATH=$PWD python tests/test_spinquant_dense.py
PYTHONPATH=$PWD python tests/test_spinquant_moe.py

# RMSNorm fuse
PYTHONPATH=$PWD python tests/test_rmsnorm_fuse.py
```

---

## Limitations

- SpinQuant dense + MoE full-attention is wired (``mode=spinquant``); hybrid / disk-layerwise SpinQuant still unsupported
- A16W4 fake-quant for accuracy; int4 pack is a separate export step
- lm-eval QA requires optional ``pip install 'auto-quant-moe[eval]'`` (``[eval-vllm]`` for the vLLM backend)
- vLLM accuracy cannot evaluate checkpoints that need online rotation / activation-quantization wrappers
- Resume: requires identical DP world size and calibration settings
- Assembly still gathers every layer's (compact) quantizers into one `quantizers.pt` in host memory

---

## Citation

### ReQuant (this work)

If you use **ReQuant**, please cite our work (paper link TBD) and optionally this codebase:

```bibtex
@misc{requant2025,
  title  = {ReQuant: Discrete Grid Refinement for Post-Training Quantization},
  author = {PKU-MYG},
  year   = {2025},
  url    = {https://github.com/PKU-MYG/AutoQuant}
}
```

### AutoRound

AutoQuant follows the **project layout and pipeline design** of [Intel AutoRound](https://github.com/intel/auto-round) (`AutoQuant` entry point, algorithm configs + registry, calibration driver, export hooks). If you use that stack or compare against SignRound-style rounding, please also cite AutoRound:

```bibtex
@inproceedings{cheng2024signround,
  title     = {Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs},
  author    = {Cheng, Wenhua and Cai, Yiyang and Lv, Kaokao and Shen, Haihao and others},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2024},
  year      = {2024},
  url       = {https://arxiv.org/abs/2309.05516}
}
```

Code: [https://github.com/intel/auto-round](https://github.com/intel/auto-round)

### Related prior work

[GPTQ](https://arxiv.org/abs/2210.17323), [GPTAQ](https://github.com/GPTAQ), [QuaRot](https://arxiv.org/abs/2404.00456) (weight MSE clip), [AWQ](https://arxiv.org/abs/2306.00978).
