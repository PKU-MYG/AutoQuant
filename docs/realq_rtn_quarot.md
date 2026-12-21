# REAL-Q-Aligned RTN, QuaRot (R1/R2/R4), Exact Symmetric Clip-Scale Search, and Evaluation Metrics

This document summarizes the RTN, QuaRot, exact clip-scale search, optional activation/KV quantization, and evaluation-metric updates introduced for Qwen3 (`Qwen3-8B` / `Qwen3-0.6B`) while preserving all existing AutoQuant defaults, checkpoints, ReQuant, GPTQ, GPTAQ, MoE, and distributed paths.

## Attribution and Runtime Independence

The clip-scale endpoint-union search optimization, QuaRot R4 + opt-in symmetric A4KV4 conventions, and FP32 full-vocabulary KL evaluation contract are informed by:

- **QuaRot**: Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (2024).
- **REAL-Q**: Reference implementation at commit `dbf35ae27b5a2a35d6823cf234b7959fc747c02d` ([QianerPKU/REAL-Q](https://github.com/QianerPKU/REAL-Q/tree/dbf35ae27b5a2a35d6823cf234b7959fc747c02d)) and accompanying paper Tables 2–3 ([arXiv:2609.00049v2](https://arxiv.org/html/2609.00049v2#S6)).

AutoQuant implements all primitives natively and has **no runtime dependency** on REAL-Q.

---

## Key Capabilities Added (Opt-In; Existing Defaults Preserved)

1. **Matched RTN + QuaRot pipeline**:
   - Separate `--rotation-seed` and `--calib-seed` (pure RTN with ReQuant disabled skips unused calibration dataset loading and is invariant to calibration samples).
   - Full R4 (`--rotate --rotation-mode quarot --no-tie-gating --online-compensation`): rotates `W_down @ H` from floating-point weights before quantization and installs online Hadamard (`xH`) before input activation quantization across all decoder `down_proj` layers; configurable online Hadamard compute precision via `--online-hadamard-fp32` / `--no-online-hadamard-fp32` (default: `True`).
   - Explicit RTN clip-search hyperparameters (`--clip-norm`, `--clip-grid`, `--clip-maxshrink`, `--clip-search-impl`) and fitting precision (`--fit-dtype native|float32`), plus per-projection and aggregate RTN diagnostics (`floor_hit_groups`, code histograms, zero fraction, lowest-code fraction, FP64-accumulated NMSE, actual clip-search backend) persisted in `run_summary.json` and `quant_config.json`.
2. **Bounded-memory exact symmetric endpoint-union clip-scale search**:
   - Implemented in `auto_quant/kernels/quant_primitives.py` (`--clip-search-impl auto|symmetric_union_exact|cartesian`).
   - Scores only reachable `(candidate, lane)` pairs packed by descending active-lane count and ascending `first_key`, preserving exact earliest Cartesian tie-breaking.
   - Verified bit-exact (scales, zero points, integer codes, and dequantized weights) against the chunked Cartesian oracle across W2/W3/W4, BF16/FP32/FP16, ties, zeros, one-sided rows, outliers, and chunk sizes. Keeps the original chunked Cartesian implementation as oracle and fallback for asymmetric/non-finite inputs.
3. **Opt-in symmetric A4KV4 inference wrappers** (disabled by default: `a_bits=16, k_bits=16, v_bits=16`):
   - Per-token symmetric clipping (`0.9` default) with A4 on linear inputs (after online R4 Hadamard on `down_proj`), V4 on `v_proj` output, and K4 after RoPE + paired head-wise Q/K normalized Hadamard with one K range across all KV heads per token (`k_groupsize=-1`), preserving Q precision and GQA shapes.
   - Idempotent wrapper install/uninstall, zero persistent `state_dict` side effects, full reload restoration from `config.yaml` or `quant_config.json`, and explicit rejection in unsupported backends (vLLM QA/speed, HF tensor-parallel, SpinQuant R3).
4. **Comparable FP32 PPL and dual KL evaluation**:
   - `eval/layerwise.py`, `eval/kl.py`, `eval/runner.py`, `eval/__main__.py`: computes NLL and KL in FP32 with exact FP64 token-weighted reduction (partial-chunk invariant).
   - Always reports full-vocabulary `KL(teacher || student)` (`KL-full-wikitext2`, primary `KL-wikitext2` when `--kl-top-k 0`) **and** separately renormalized teacher top-20 KL (`KL-top20-wikitext2`), without switching metrics to chase a target.
   - Persists full provenance in `summary.json` (`kl_details` and `runtime_settings`): `eval_tokens_sha256`, `tokenizer_fingerprint`, window count, `nll_tokens`, `kl_tokens`, `kl_position_mask` (`next_token` or `all_tokens`), teacher checkpoint, cache identity, LM head hashes, `matching_head`, `online_hadamard_fp32`, and actual A/K/V settings/site counts.

---

## Opt-In Presets and One-Command Ablation Matrix

Portable presets (supply `--pretrained-model`, `--quantized-model-dir`, and optional `--dataset-root` on the CLI):

- `configs/qwen3/qwen3-8b-rtn-quarot-w2a16.yaml`
- `configs/qwen3/qwen3-8b-rtn-quarot-w2a16-maxshrink08.yaml`
- `configs/qwen3/qwen3-8b-rtn-quarot-w3a16.yaml`
- `configs/qwen3/qwen3-8b-rtn-quarot-w3a4kv4.yaml`
- `configs/qwen3/qwen3-8b-rtn-quarot-w2a4kv4.yaml`

Run the complete matched Qwen3 ablation matrix (Priority 1–3) with one command:

```bash
MODEL=/path/to/Qwen3-8B DATASET_ROOT=/path/to/dataset OUT_ROOT=./outputs/qwen3_rtn_ablation \
  GPUS=0,1,2,3,4,5,6,7 bash scripts/run_qwen3_rtn_quarot_ablation.sh
```

---

## Validation Summary (Qwen3-8B, RTX 4090, PyTorch 2.9.1+cu128)

### 1. Operation Parity & Export Integrity

- **AutoQuant vs REAL-Q (`dbf35ae`) quantizer parity** on 2,016 sampled groups (258,048 weights) of Qwen3-8B: **100% bit-exact** at matched BF16 and matched FP32 for both W2 and W3 (`symmetric_union_exact` vs `cartesian` also 100% bit-exact).
- **Full-model export parity** (all 36 decoder layers, 252 quantized linears, **6,945,767,424 weights / 54,263,808 groups**): **0 mismatches** between in-memory quantized weights and exported safetensors for W2 BF16-fit, W2 FP32-fit, and W3 BF16-fit, with unquantized rotated `lm_head` verified bit-exact and all 36 `down_proj` layers rotated.
- **Pure RTN calibration independence**: verified bit-exact weights across distinct calibration seeds on `Qwen3-0.6B` and synthetic tiny Qwen3 GQA models.

### 2. Clip-Scale Search Microbenchmark (`Qwen3-8B` Layer-0 `down_proj`, `[4096, 12288]`, RTX 4090)

Warm-up + `torch.cuda.synchronize()`, bit-exact verified on every row:

| Dtype | Bits | `maxshrink` | `cartesian` (chunk=4) | `symmetric_union_exact` (chunk=16) | Speedup | Peak VRAM Reduction |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | W2 | 0.5 | 1.490 s / 2241 MiB | 0.673 s / 820 MiB | **2.21x** | **2.73x** |
| BF16 | W2 | 0.8 | 3.779 s / 2529 MiB | 0.854 s / 820 MiB | **4.43x** | **3.09x** |
| BF16 | W3 | 0.5 | 1.482 s / 2529 MiB | 0.684 s / 820 MiB | **2.17x** | **3.09x** |
| BF16 | W3 | 0.8 | 3.696 s / 2529 MiB | 0.832 s / 820 MiB | **4.44x** | **3.09x** |
| FP32 | W2 | 0.5 | 2.862 s / 4758 MiB | 1.368 s / 1496 MiB | **2.09x** | **3.18x** |
| FP32 | W2 | 0.8 | 7.325 s / 5046 MiB | 1.630 s / 1496 MiB | **4.49x** | **3.37x** |
| FP32 | W3 | 0.5 | 2.875 s / 5046 MiB | 1.387 s / 1496 MiB | **2.07x** | **3.37x** |

### 3. Qwen3-8B Full WikiText-2 Raw Test Results (146 x 2,048 windows = 298,862 next-token targets)

FP BF16 baseline: **PPL = 9.7257** (`eval_tokens_sha256 = 37646f6f...`).

| Run | R4 | `maxshrink` | Fit / Had32 / Seed / Mask | PPL | Full-Vocab KL (nats) | Top-20 KL (nats) | Floor-Hit % | Weight NMSE |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **W2A16** `r4off_ms05` | off | 0.5 | BF16 / T / 0 / next | 52,762,111 | 16.3508 | 5.2623 | 96.93% | 0.199085 |
| **W2A16** `r4on_ms05` | on (36) | 0.5 | BF16 / T / 0 / next | 87,473,577 | 16.9857 | 4.9703 | 97.17% | 0.197244 |
| **W2A16** `r4on_ms05_hadbf16` | on (36) | 0.5 | BF16 / F / 0 / next | 87,481,700 | 16.9865 | 4.9702 | 97.17% | 0.197244 |
| **W2A16** `r4on_ms05_alltok` | on (36) | 0.5 | BF16 / T / 0 / all (299,008) | 87,473,577 | 16.9859 | 4.9705 | 97.17% | 0.197244 |
| **W2A16** `r4on_ms05_fp32fit` | on (36) | 0.5 | FP32 / T / 0 / next | 88,822,256 | 16.9970 | 4.9646 | 98.75% | 0.197225 |
| **W2A16** `r4on_ms05_fp32_hadbf16` | on (36) | 0.5 | FP32 / F / 0 / next | 88,729,970 | 16.9962 | 4.9645 | 98.75% | 0.197225 |
| **W2A16** `r4on_ms05_rotseed1` | on (36) | 0.5 | BF16 / T / 1 / next | 131,114,053 | 17.4512 | 5.3896 | 97.17% | 0.197250 |
| **W2A16** `r4off_ms08` | off | 0.8 | BF16 / T / 0 / next | 70,955,203 | 16.8086 | 5.0665 | 0.0006% | 0.149275 |
| **W2A16** `r4on_ms08` | on (36) | 0.8 | BF16 / T / 0 / next | 77,329,377 | 16.8686 | 5.1118 | 0.0002% | 0.148333 |
| **W3A16** `r4off_ms05` | off | 0.5 | BF16 / T / 0 / next | 19.6552 | 0.8150 | 0.7097 | 0.20% | 0.039321 |
| **W3A16** `r4on_ms05` | on (36) | 0.5 | BF16 / T / 0 / next | 19.5042 | 0.8611 | 0.7387 | 0.19% | 0.038837 |
| **W3A16** `r4on_ms05_hadbf16` | on (36) | 0.5 | BF16 / F / 0 / next | 19.5059 | 0.8611 | 0.7387 | 0.19% | 0.038837 |
| **W3A16** `r4on_ms05_alltok` | on (36) | 0.5 | BF16 / T / 0 / all (299,008) | 19.5042 | 0.8610 | 0.7386 | 0.19% | 0.038837 |
| **W3A16** `r4on_ms05_fp32fit` | on (36) | 0.5 | FP32 / T / 0 / next | 19.7297 | 0.8704 | 0.7468 | -- | 0.038699 |
| **W3A16** `r4on_ms05_rotseed1` | on (36) | 0.5 | BF16 / T / 1 / next | 19.0278 | 0.8655 | 0.7176 | 0.19% | 0.038837 |
| **W3A4** `r4off_asym_kv16` | off | 0.5 | asym A4, KV16 | 98.2244 | 2.7698 | 1.8107 | 0.20% | 0.039321 |
| **W3A4** `r4on_asym_kv16` | on (36) | 0.5 | asym A4, KV16 | 25.2331 | 1.1734 | 0.9729 | 0.19% | 0.038837 |
| **W3A4** `r4on_sym_kv16` | on (36) | 0.5 | sym A4, KV16 | 26.7963 | 1.2349 | 1.0191 | 0.19% | 0.038837 |
| **W3A4** `r4on_sym_kv4` | on (36) | 0.5 | sym A4/K4/V4 (clip 0.9) | 29.9203 | 1.3745 | 1.1154 | 0.19% | 0.038837 |
| **W2A4** `r4off_asym_kv16` | off | 0.5 | asym A4, KV16 | 80,934,891 | 16.8458 | 5.3098 | 96.93% | 0.199085 |
| **W2A4** `r4on_asym_kv16` | on (36) | 0.5 | asym A4, KV16 | 87,477,597 | 16.9682 | 5.1835 | 97.17% | 0.197244 |
| **W2A4** `r4on_sym_kv16` | on (36) | 0.5 | sym A4, KV16 | 68,085,116 | 16.6858 | 5.0865 | 97.17% | 0.197244 |
| **W2A4** `r4on_sym_kv4` | on (36) | 0.5 | sym A4/K4/V4 (clip 0.9) | 69,521,272 | 16.6957 | 5.1300 | 97.17% | 0.197244 |

*Context only — REAL-Q paper Tables 2–3 RTN numbers: W2A16 PPL 109M / KL 5.41; W3A16 PPL 19.58 / KL 0.741; W3A4KV4 PPL 35.16 / KL 1.21; W2A4KV4 PPL 145M / KL 5.49.*

### 4. Held-Out WikiText-2 Validation (128 x 2,048 = 262,016 targets; FP PPL = 10.2393) & `maxshrink` Decision

| W2A16 Variant | Validation PPL | Validation Full KL | Validation Top-20 KL | Weight NMSE |
|---|---:|---:|---:|---:|
| `r4off_ms05` | 49,140,746 | 16.2414 | 5.2065 | 0.199085 |
| `r4on_ms05` | 90,383,195 | 16.9968 | 4.9716 | 0.197244 |
| `r4off_ms08` | 71,589,008 | 16.7905 | 5.0556 | 0.149275 |
| `r4on_ms08` | 78,626,223 | 16.8536 | 5.1014 | 0.148333 |

Although `clip_maxshrink=0.8` removes W2 floor-hit saturation (`96.93%–97.17%` → `0.0002%–0.0006%`) and reduces weight NMSE by ~25%, it does **not** consistently improve held-out validation PPL or full-vocabulary KL on pure W2 RTN (worsens R4-off `49.14M -> 71.59M`; remains collapsed `78.63M` on R4-on). **Default `clip_maxshrink` therefore stays `0.5`**; `0.8` is provided only as an opt-in preset/CLI option.

### 5. Two-Window Smoke Subset (`windows [0, 73]`, 4,094 targets; FP PPL = 10.2012)

Reported separately from full 146-window results:
- `w2a16_r4off_ms05`: PPL `82.03M`, Full KL `16.8642`, Top-20 KL `5.3374`
- `w2a16_r4on_ms05`: PPL `126.45M`, Full KL `17.3693`, Top-20 KL `5.1712`
- `w2a16_r4off_ms08`: PPL `98.34M`, Full KL `17.1115`, Top-20 KL `5.4196`
- `w2a16_r4on_ms08`: PPL `79.52M`, Full KL `16.8245`, Top-20 KL `5.2842`
- `w3a16_r4off_ms05`: PPL `22.4252`, Full KL `0.8277`, Top-20 KL `0.7106`
- `w3a16_r4on_ms05`: PPL `22.2164`, Full KL `0.8942`, Top-20 KL `0.7537`

---

## Explaining the Measured Discrepancies

1. **Same RTN math**: Under matched precision and inputs, AutoQuant and REAL-Q (`dbf35ae`) produce bit-exact scales, integer codes, and weights.
2. **R4 (`down_proj` Hadamard) + rotation-seed variance**: Enabling R4 moves W2A16 full-window PPL from `52.76M -> 87.47M` (seed 0) and `131.11M` (seed 1), bracketing the paper's `109M` collapsed regime; W3A16 PPL (`19.03–19.73` across BF16/FP32 fit and seeds 0/1) closely matches the paper's `19.58`. For W3A4, enabling R4 accounts for the bulk of the gain (`98.22 -> 25.23`), followed by symmetric A4 (`26.80`) and symmetric KV4 (`29.92`).
3. **Full-vocab KL vs teacher top-20 KL**: On collapsed W2 models (mean NLL ~`18.3`), full-vocabulary KL over 151,936 tokens is `16.35–17.45 nats`, whereas renormalized teacher top-20 KL is `4.96–5.39 nats` (and on W3A16, full KL is `0.815–0.870` while top-20 KL is `0.710–0.747`, straddling the paper's `0.741`). AutoQuant keeps full-vocabulary FP32 KL as the primary metric and reports top-20 KL separately.
4. **Ruled out as major drivers**: `online_hadamard_fp32` (`True` vs `False`: `<0.1%` PPL delta), `kl_position_mask` (`next_token` vs `all_tokens`: `<0.0003` nats), and BF16 vs FP32 weight fitting (`W2A16: 87.47M vs 88.82M`; `W3A16: 19.50 vs 19.73`).
