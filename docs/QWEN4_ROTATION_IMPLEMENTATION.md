# Architecture-aware rotation for Qwen4: implementation

Theory and notation: `QWEN4_ROTATION_THEORY.md`. Quality: `QWEN4_ROTATION_ABLATION.md`.

## 1. What is transformed, and where

For a quantized linear `W` with input `x` the library stores `W S⁻¹` (quantized) and computes `S(x - m)` online, with `S = H diag(d)` and the constant `W m` added to the output.

| Site (`rotation.local_sites`) | Vector | Readers | Size | Online work per token |
|---|---|---|---:|---|
| `branch_input` | `z` of the attention branch | `q/k/v_proj`, or `in_proj_{qkv,z,a,b}` | 2048 | 1 transform |
| `attention_output` | input of `o_proj` / `out_proj`, after the last gate | that projection | 4096 | 1 transform |
| `branch_input` | `z` of the MLP branch | `gate_proj`, `up_proj` of the shared and all 256 routed experts | 2048 | 1 transform |
| `down_input` | `u` of the shared expert | its `down_proj` | 512 | 1 transform; `diag(d)` is folded into `up_proj` |
| `down_input` | `u` of the routed experts | their `down_proj` | 512 | 8 rows, one batch for all experts; no `m` |
| `branch_output` (off) | output of both branches | the stream | 2048 | only for comparison: with `branch_input` it equals a rotated stream (R1) |

These read the original `z`, bit for bit: the router, the shared expert's gate, the sparse-attention indexer, every hyper-connection layer, the n-gram layer. They are neither rotated nor quantized.

## 2. Code

| File | Content |
|---|---|
| `auto_quant/algorithms/transforms/rotation/local.py` | `LocalRotation`: measures and stores `d` and `m`, rotates the weights of a block, wraps its linears, saves and loads the state |
| `.../rotation/online_hadamard.py`, `hadamard.py` | `HadamardInput` (one transform shared by all readers of a vector), `OnlineHadamardLinear`, the fast transform |
| `auto_quant/kernels/activation_triton.py` | one GPU launch for shift, scale, Walsh–Hadamard transform and 4-bit quantization of an activation |
| `auto_quant/modeling/analyzer.py` | which linears read a branch input, write to the stream, or are control paths |
| `auto_quant/modeling/fused_moe/qwen3_5_moe.py` | routed experts: gathers the rows of all experts, one launch for all of them |
| `auto_quant/calibration/driver.py` | chooses the scheme, measures or loads the state, applies it block by block, records it in the run identity |
| `auto_quant/modeling/disk_layerwise.py`, `export/exporter.py`, `eval/model_loader.py` | the state in checkpoints, reload, resume |
| `scripts/run_quantization.py`, `config.py` | options below |

**Choice of the scheme.** `rotation.scheme=auto`: models with hyper-connections get the local scheme, all others keep the global QuaRot rotation they had. A global rotation of Qwen4 is refused with an explanation. An architecture without a supported rotation is quantized unrotated *with a warning* under the default, and refused if `--rotate` was given: neither is an invalid rotation applied silently nor a requested one dropped silently.

**Check before a run.** Before anything is changed, one block of every kind is copied, rotated and run next to the original on 32 random tokens (float32, CPU). What the block adds to the stream may differ by a relative error of 1e-3; otherwise the rotation is refused or, under the default, left out with a warning. For Qwen4 there are three kinds of block (linear attention, full attention, the one with the n-gram layer): 3.9e-7, 9.6e-7 and 9.6e-7. The same check protects the global rotation of all other models.

**Measuring `d` and `m`.** On the first 32 calibration windows, with the original model, block by block: mean and variance of the four kinds of site, column norms of the readers, routing frequencies for the experts. The result depends neither on the method nor on the bit widths, so all runs of the benchmark share one file. For Qwen4: 743 s once, 49 MB. `d` is limited to a factor of 16 around its geometric mean, and an expert that saw few tokens is averaged with a flat spectrum (64 rows).

**Statistics.** Calibration hooks sit on the innermost linear, behind the transform, so Hessians, paired mismatches and cross terms are formed in the new coordinates for teacher and student alike; no formula of GPTQ, GPTAQ, CDQuant-style refinement or ReQuant changes.

**Checkpoints.** `online_rotation.safetensors` holds scales, means, constant offsets, sites, seed and origin. `config.json` names it as `quantization_config.quant_method = "auto_quant_local_rotation"`, and `quant_config.json` holds the settings. The reload path restores the transforms and the activation quantizers. Engines that do not know the transforms cannot run these weights: vLLM stops at the unknown method, the vLLM paths of this repository refuse such a checkpoint before they start, and transformers loads it with a warning but without the transforms, so use the loader of this repository (`eval.model_loader.load_eval_model`).

**Resume.** The digest of the state is part of the run identity. A run continues only with the same transforms.

## 3. Options

| Option | Default | Meaning |
|---|---|---|
| `--rotate / --no-rotate` | on | rotation at all |
| `--rotation-scheme auto,global,local` | auto | see above |
| `--rotation-sites` | `branch_input,attention_output,down_input` | which vectors |
| `--rotation-equalize / --no-rotation-equalize` | on | `d` from the closed form; off: random signs |
| `--rotation-center / --no-rotation-center` | on | `m` = mean; off: 0 |
| `--rotation-windows` | 32 | windows for the measurement |
| `--rotation-state FILE` | – | reuse a measured state |

| Ablation | Options |
|---|---|
| R0 | `--no-rotate` |
| R1 | `--rotation-sites branch_input,branch_output` + `N` |
| R2 | `--rotation-sites branch_input` + `N` |
| R3 | `--rotation-sites attention_output` + `N` |
| R4 | `--rotation-sites down_input` + `N` |
| R5 | `--rotation-sites branch_input,down_input` + `N` |
| R6 | `N` |
| R7 | the default |

`N` = `--no-rotation-equalize --no-rotation-center`.

A complete run with the selected rotation:

```bash
python scripts/run_quantization.py --pretrained-model Qwen4-35B-A3B --quantized-model-dir OUT \
  --algorithm rtn --bits 4 --a-bits 4 --a-asym --a-clip-ratio 0.9 --group-size 128 \
  --dataset wikitext2 --n-samples 512 --seq-len 2048 --batch-size 4 --seed 0 \
  --disk-layerwise --resume-from OUT --device cuda:0 --acts-device cpu --hessian-device cuda \
  --requant --requant-strategy parallel_greedy --requant-threshold exact --requant-min-gain-eps 0.2
```

## 4. The GPU kernel

A quantized activation needs up to four steps: subtract `m`, multiply with `d`, transform, quantize per token. As tensor operations these are 20 to 40 launches with intermediate copies of the activation. `activation_triton.py` does them in one launch per activation: a program holds a tile of rows in registers, runs the `log₂ n` butterfly stages on it, finds the range of each row and writes the quantized row once. No dense matrix is built at any point.

*Same bits.* Fused multiply–add is switched off, rounding is to even, division is IEEE. The first call of each kind is compared with the tensor operations on 64 rows and falls back to them, with a warning, if one value differs. Rows with a NaN or an infinity come out as NaN, as with the tensor operations.

| Rows × features | tensor operations: `H s(x−m)` / with 4 bits | kernel: `H s(x−m)` / with 4 bits |
|---|---:|---:|
| 32,768 × 512 (routed experts) | 3.95 / 5.44 ms | 0.085 / 0.117 ms |
| 4,096 × 2,048 (branch input) | 1.20 / 1.78 ms | 0.062 / 0.068 ms |
| 4,096 × 4,096 (attention output) | 4.74 / 6.22 ms | 0.071 / 0.087 ms |
| 1 × 2,048 (one decoded token) | 0.98 / 1.49 ms | 0.058 / 0.064 ms |

Medians on an RTX 4090 with little other load, equal bits in every case (`bench_kernel.py`).

## 5. Cost

**Inference.** `perf_rotation.py` runs an original and a rotated copy of a block in turns on the same hidden states of real text, on an RTX 4090 without other GPU load but on a host with a load average of 150 on 128 cores. Times are for all 40 blocks (30 × the linear-attention block + 10 × the full-attention block), best / median of 8 turns for prefill and 3 for decoding:

| | original | rotated | change |
|---|---:|---:|---:|
| Prefill 1 × 2,048, A16 | 1,054 / 1,076 ms | 1,216 / 1,275 ms | +15 / +19 % |
| Prefill 4 × 2,048, A16 | 1,932 / 2,194 ms | 2,202 / 2,574 ms | +14 / +17 % |
| Prefill 1 × 2,048, A4 | 1,276 / 1,689 ms | 1,162 / 1,819 ms | −9 / +8 % |
| Prefill 4 × 2,048, A4 | 2,236 / 2,714 ms | 2,314 / 2,725 ms | +3 / +0 % |
| Decoding 1 sequence, A16 | 187 / 212 ms per token | 216 / 228 ms | +15 / +8 % |
| Decoding 4 sequences, A16 | 260 / 262 ms per step | 303 / 315 ms | +16 / +20 % |
| Decoding 1 sequence, A4 | 243 / 255 ms per token | 272 / 300 ms | +12 / +17 % |
| Decoding 4 sequences, A4 | 383 / 438 ms per step | 353 / 371 ms | −8 / −15 % |

At 16-bit activations the transforms cost 14–16 % (best times). At 4 bits the activation quantizer needs a launch anyway and the transform rides along, so the difference is within the noise of these measurements, which is about ±15 %. These are times of the eager block-by-block implementation, which spends most of them launching the loop over experts; they say nothing about an engine with fused experts.

**Memory.** Peak GPU memory of a forward: 312.7 → 321.1 MB (1 × 2,048) and 947 → 981 MB (4 × 2,048). The state is 49 MB in the checkpoint and in host memory.

**Quantization.** Measuring `d` and `m`: 743 s once, 4.0 GiB of GPU memory. Rewriting the weights: 0.27–0.30 s per block, about 11 s per model (3.4–3.9 s per block before weights of one shape were transformed together, with the same bits).

## 6. Checks

### Functional equivalence without quantization

The real model, 4 validation windows of 512 tokens, all 40 blocks. The error is ‖a − b‖/‖b‖, the largest over blocks and layers. The first column is the mathematical statement: in double precision the rotated model is the original one. The others show that the rotated model is as far from the exact result as the original is in the same precision.

| Level | rotated FP64 : original FP64 | original FP32 : FP64 | rotated FP32 : FP64 | original BF16 : FP64 | rotated BF16 : FP64 |
|---|---:|---:|---:|---:|---:|
| 1 quantized linears (670) | 4.7e-15 | 8.2e-7 | 5.0e-7 | 5.7e-3 | 6.8e-3 |
| 2 attention and MoE modules (80) | 7.8e-15 | 1.3e-6 | 1.1e-6 | 0.11 | 0.11 |
| 3 routed and shared experts (80) | 4.0e-15 | 5.1e-7 | 5.4e-7 | 0.11 | 0.11 |
| 4 hyper-connection reads and writes (160) | 0 | 8.3e-7 | 8.3e-7 | 5.8e-3 | 5.8e-3 |
| 5 blocks (40) | 3.0e-15 | 3.1e-4 ¹ | 5.5e-7 | 0.043 | 0.041 |
| 6 stream after n blocks (40) | 1.1e-14 | 1.3e-6 | 1.3e-6 | 0.17 | 0.17 |
| 7 logits | 1.0e-14 | 1.1e-6 | 1.1e-6 | 0.132 | 0.134 |

¹ One token of block 1 in the *original* model, whose 8th and 9th expert differ by 4e-7: the tie is broken differently in float32.

| | original | rotated |
|---|---:|---:|
| Perplexity FP64 | 8.070734 | 8.070734 |
| Perplexity FP32 | 8.070733 | 8.070733 |
| Perplexity BF16 | 8.1400 | 8.1463 |
| KL of the BF16 logits to FP64 | 0.0330 | 0.0341 |
| Same top-1 token as FP64, BF16 | 92.5 % | 92.1 % |
| Same top-8 experts as FP64, BF16, median over blocks | 94.4 % | 94.4 % |
| Decoding with a cache against the full pass, FP32 logits | 1.1e-6 | 1.1e-6 |
| Decoding with a cache against the full pass, BF16 logits | 0.104 | 0.105 |

So the differences in bfloat16 are rounding, the same for both models: two bfloat16 evaluations of this model differ by 0.13 in their logits whatever the reason. Over 16 validation windows of 2,048 tokens the unquantized rotated model is compared with two controls that change nothing but the rounding of the original in `QWEN4_ROTATION_ABLATION.md`.

Levels 9 and 10, export with reload and interrupted runs, are bit-exact and part of the test suite (`tests/test_local_rotation.py`), for RTN, GPTQ, GPTQ + ReQuant and GPTAQ + ReQuant.

### Objective

`tests/test_residual_compensation.py` compares the statistics of every solved writer (`o_proj`, `out_proj`, `down_proj`) with an independent double-precision reference, which replays both finished models and forms the residuals of the four streams from their definition: 72 combinations of initialiser (RTN, GPTQ, GPTAQ), model (dense, MoE, Qwen4), shares α and β, mismatch weights and 4-bit activations. With the local rotation 27 more: Hessian, cross term, energy and token weights are those of the unrotated problem in the coordinates `S(x - m)`, for `q/k/v_proj`, `in_proj_*`, `gate_proj` and `up_proj` also the paired term `dXXT`. No gate is applied twice and no target changes.

### Tests

| File | What it checks |
|---|---|
| `test_local_rotation.py`, `test_local_rotation_distributed.py` | cancellation in FP64/FP32/BF16, sharing of transforms, decoding, all methods with export and reload, resume, refusals, two ranks |
| `test_rotation_exactness.py` | the check before a run on small models of 16 architectures; checkpoints, loaders and settings around it |
| `test_rotated_towers.py` | vision towers and MTP heads of other models under the global rotation |
| `test_residual_compensation.py`, `test_calibration_order_distributed.py` | targets and statistics of RTN, GPTQ and GPTAQ + ReQuant |
| `test_activation_kernel.py` | the GPU kernel against the tensor operations, bit for bit |
