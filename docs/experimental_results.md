# Experimental results: beta-free ReQuant (December 2026)

Supplement to the README's [Experimental Results](../README.md#experimental-results). It lists every run of the study, the complete tables behind the README's summaries, the historical and causal controls, the efficiency measurements, the correctness evidence with the test-suite results, and how to reproduce each number.

**Update (17 December 2026): compensation 0.5 by default.** The release now compensates 0.5 of the mismatch, the β = 0.5 setting of [section 4](#4-beta-sweep), unless `requant.compensation` says otherwise (default `auto_quant.config.REQUANT_COMPENSATION`). The tables are unchanged records of the study: "release" and "beta-free" in them denote the coefficient-free build that was measured (commit `62391ea`; the later commits up to `203ebe7` change tests and documentation only), and the β = 0.5 rows are measured runs of the current objective, made with the research patch. The large models were not re-run with that code. [Section 8](#8-numerical-correctness) records its parity with the research build, [section 9](#9-test-suite) its test suite.

All tables in sections 3 to 7 are the output of

```bash
python scripts/experiments/beta_free_analysis.py
```

which reads [`assets/experiments/beta_free_results.json`](assets/experiments/beta_free_results.json) (per-window NLL sums, solver totals, run times, peak memory, checkpoint sizes and hashes of every run) and uses only the Python standard library; `--section <name>` prints one table. The figures come from `python scripts/experiments/plot_beta_free_results.py` (needs matplotlib) and are written to [`assets/experiments/`](assets/experiments/).

Contents: [1. Questions and verdicts](#1-questions-and-verdicts) · [2. Setup](#2-setup) · [3. Runs](#3-runs) · [4. Beta sweep](#4-beta-sweep) · [5. Acceptance margin](#5-acceptance-margin) · [6. Historical and causal controls](#6-historical-and-causal-controls) · [7. Computational efficiency](#7-computational-efficiency) · [8. Numerical correctness](#8-numerical-correctness) · [9. Test suite](#9-test-suite) · [10. Reproduction](#10-reproduction) · [11. Earlier results in this repository](#11-earlier-results-in-this-repository)

## 1. Questions and verdicts

| Question | Answer on these runs |
| --- | --- |
| Can the compensation coefficient β be removed? | Yes, at a small cost. At the default margin 0.2 the beta-free build is 0.0099 (Qwen3.5-35B-A3B) and 0.0086 PPL (Llama-3.1-8B-Instruct) above the best of β ∈ {0, 0.25, 0.5, 1}; simultaneous 95% intervals against β = 0.25 and 0.5 include zero. It is clearly better than β = 0. Equivalence to a tuned β is not established. |
| Is beta-free the same as β = 1? | For the research family on the release code, yes by construction (the patch is inactive at β = 1) and in fact (bit-identical checkpoints in all four model × margin cells). The historical β = 1 is a different objective (paired targets at residual writers, and block-wide statistics unless the staged schedule was chosen). |
| Can the acceptance margin be removed as well (0.0 instead of 0.2)? | Not without a cost. Strict descent accepted more updates and took longer in every case, lowered the calibration objective in every case, and did not lower test perplexity measurably in any case; for the beta-free build on Llama-3.1-8B-Instruct it raised test NLL (+0.00396 [+0.00236, +0.00556]). |
| Which coefficient does the release use now? | 0.5 by default since 17 December 2026 (`requant.compensation`): the lowest tested β in three of the four rows of section 4 and below the beta-free build in all four (beta-free − β = 0.5: +0.0049 and +0.0086 PPL at margin 0.2, intervals including zero; +0.0182 and +0.0342 at margin 0.0, intervals excluding zero). A shared setting with competitive measured perplexity, not an optimum: β = 0.25 was 0.0050 PPL lower on Qwen3.5-35B-A3B at margin 0.2, the validation split chose 0.25 in two of the four model and margin settings, and on the debugging model Qwen3-0.6B at margin 0.0 the beta-free build was 0.0439 PPL lower. |
| Does the mismatch correction itself help? | Yes on the release: the beta-free objective beats β = 0 (no correction) on both models at both margins; in the historical controls, full correction on block-wide statistics (`B`) was far worse than RTN (Qwen3.5-35B-A3B 105.75 against RTN 7.67; Llama-3.1-8B-Instruct 30.91 against RTN 8.91); the earlier linear-attention collection order (`G`) raised Qwen3.5-35B-A3B to 27.10; with staged statistics, paired targets at every non-routed linear (`D`) were worse than no correction (`C`) on Qwen3.5-35B-A3B and better on Llama-3.1-8B-Instruct (section 6). |

## 2. Setup

### 2.1 Models, data and evaluation

| Item | Setting |
| --- | --- |
| Models | Qwen3.5-35B-A3B (40 blocks of linear or full attention, sparse MoE with a shared expert) and Llama-3.1-8B-Instruct (32 dense blocks): the original BF16 weights of `Qwen/Qwen3.5-35B-A3B` and `meta-llama/Llama-3.1-8B-Instruct`, read from local copies (the Hub revision was not recorded). Qwen3-0.6B served for debugging only and is reported separately |
| Precision and storage | W4A16: 4-bit symmetric weights with group size 128 (`--bits 4 --group-size 128`, `sym: true`) and 16-bit activations (`--a-bits 16`). Weights are stored as BF16 fake-quant values, and Phase 2 scores the stored BF16 values |
| What is quantized | Every decoder linear. Kept in BF16: `lm_head`, embeddings, norms, the MoE routers (`mlp.gate`, `mlp.shared_expert_gate`), the linear-attention `conv1d` and the MTP modules |
| Initializer | RTN without clip-scale search (`--no-clip-scale-search`) and without rotation. GPTQ and GPTAQ were not run. The GPTQ fields saved in every `config.yaml` (block size 128, damping 0.01, `act_order: true`, `static_groups: false`) and GPTAQ's `alpha: 0.25` are not read by RTN + ReQuant |
| Calibration | WikiText-2 raw train: 512 windows of 1,024 tokens at random offsets, seed 20261215, batch size 8. One token cache per model is shared by all of that model's runs. Calibration activations are not quantized (`a_bits` 16) |
| Phase 2 | `--requant-strategy parallel_greedy`, radius 2 (`--requant-candidates 2`: moves of ±1 or ±2 integer steps), 4 sweeps (at most `4 × in_features` steps per row), `--requant-threshold exact`, `--requant-mismatch paired`, `--requant-lambda-anchor 0`. Acceptance margin `--requant-min-gain-eps` 0.2 (default) or 0.0 |
| Statistics schedule | Release and β sweep: staged, dependency-aware collection (four stages per dense block, five per sparse-MoE block). Historical controls: block-wide collection (`a879a1b`) or staged collection (`ead2e6b`, four stages per block on both models), see [3.3](../README.md#33-effect-of-mismatch-correction) |
| Evaluation | WikiText-2 raw test, every complete non-overlapping 2,048-token window (Qwen3.5: 145 windows, 296,815 predicted tokens; Llama: 141, 288,627), PPL = exp(Σ window NLL / Σ predicted tokens), scored with this repository's layer-wise evaluator. The validation split, windowed the same way, is used only to choose a tuned β. Historical controls: the same test tokens in 1,024-token windows |
| Statistics | Paired per-window differences of mean NLL, Student-t intervals, Bonferroni-adjusted within a family of comparisons, Holm-adjusted p-values, and a percentile bootstrap (20,000 resamples) as a check. The analysis plan was written before the first run of either model |
| Hardware and software | One RTX 4090 (24 GB) per run, up to four runs at a time on one host (2 × AMD EPYC 7543, 1,007 GiB RAM) whose other four GPUs ran other users' jobs; calibration activations on the CPU (`--acts-device cpu`). Driver 550.54.14, Python 3.10.20, PyTorch 2.9.1 (CUDA 12.8 build), Transformers 5.8.1, Datasets 3.6.0 |
| Code | Release (beta-free): commit `62391ea`; the later commits of the beta-free branch (up to `64fb53f`, and the documentation of these results) change tests and documentation only. β sweep: the same commit plus a research-only patch, [`research_beta_sweep.patch`](assets/experiments/research_beta_sweep.patch), selected by `AQ_RESEARCH_BETA`. Historical controls: `a879a1b` (block-wide collection) and `ead2e6b` (optional staged collection), both with the coefficient `requant.beta` |

### 2.2 Command

Every run used the repository's command line with these flags; only the margin, the code state and, for the β sweep, `AQ_RESEARCH_BETA` changed between runs. `$MODEL`, `$OUT`, `$DATASET_ROOT` and `$CALIB_CACHE` stand for local paths.

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
PYTORCH_ALLOC_CONF=expandable_segments:True AUTOQUANT_RTN_REFERENCE=stream \
python -u scripts/run_quantization.py --pretrained-model $MODEL --quantized-model-dir $OUT \
  --algorithm rtn --bits 4 --a-bits 16 --group-size 128 --no-clip-scale-search \
  --n-samples 512 --seq-len 1024 --batch-size 8 --seed 20261215 \
  --dataset wikitext2 --dataset-root $DATASET_ROOT --tokens-cache $CALIB_CACHE \
  --solve-intra-parallel 1 --device cuda:0 --device-map 0,cpu --acts-device cpu --hessian-device cuda \
  --requant --requant-strategy parallel_greedy --requant-threshold exact --requant-mismatch paired \
  --requant-sweeps 4 --requant-candidates 2 --requant-lambda-anchor 0 --requant-min-gain-eps 0.2
```

- RTN only: the same command without the `--requant*` flags.
- Margin 0.0: `--requant-min-gain-eps 0.0`.
- β sweep: the release commit with [`research_beta_sweep.patch`](assets/experiments/research_beta_sweep.patch) applied and `AQ_RESEARCH_BETA` set to 0, 0.25, 0.5 or 1 in the environment. The patch also adds `tests/test_research_beta.py`, which checks the scaled objective against a direct float64 loss for β ∈ {0, 0.25, 0.5, 1} and that β = 1 leaves the cross statistic untouched.
- `AUTOQUANT_RTN_REFERENCE=stream` is what the default `auto` resolves to without expert-parallel solve.
- The historical controls ran earlier commits with options that no longer exist (`--requant-beta 0`, `0.25` or `1`, and `--requant-rtn-calibration-schedule dependency_aware` for the staged ones), otherwise with the flags above; each run's flags are recorded in the measurement file (`cli_flags`).

### 2.3 Code states

| Label | Commit | What it is |
| --- | --- | --- |
| Release | `62391ea` | Beta-free objective, staged collection (four stages per dense block, five per sparse-MoE block), residual-sum targets. The later commits of the branch change tests and documentation only |
| Research β build | `62391ea` + [`research_beta_sweep.patch`](assets/experiments/research_beta_sweep.patch) (SHA-256 `28c109f7…`) | The release with the compensation scaled by `AQ_RESEARCH_BETA`; never shipped |
| Historical, block-wide | `a879a1b` | Phase-2 correctness fixes, coefficient `requant.beta`, block-wide RTN collection |
| Historical, staged | `ead2e6b` | As above with the dependency-aware collection option (four stages per block on both models, as logged); paired targets at every non-routed linear |
| Order control | `ead2e6b` + [`linear_attention_order_control.patch`](assets/experiments/linear_attention_order_control.patch) | Restores the earlier linear-attention collection order (`out_proj` stage before `in_proj_*`); a control, never shipped |
| Debugging model only | `bd9d0f5` | Qwen3-0.6B release runs; `bd9d0f5` and `62391ea` differ only in resume guards, messages, the recorded target description and config comments, not in the computation |

### 2.4 Statistical plan

Written before the first run of Qwen3.5-35B-A3B or Llama-3.1-8B-Instruct (Qwen3-0.6B was used for debugging only):

- Primary score: WikiText-2 raw test, all complete non-overlapping 2,048-token windows; mean NLL = sum of window NLL sums / sum of predicted tokens; PPL = exp(mean NLL).
- Beta-free against β ∈ {0, 0.25, 0.5}: paired over windows, Student-t intervals with Bonferroni adjustment over the three (each at level 1 − 0.05/3), Holm-adjusted p-values, and a percentile bootstrap over windows (20,000 resamples) at the same level; β = 1 against beta-free is a consistency check, not a comparison.
- Tuned β: the β with the lowest validation NLL, chosen per model and margin without looking at test scores, then compared once on test (95%).
- Margin: 0.0 against 0.2 at a fixed target, five targets per model, Bonferroni over five; also on the calibration windows. Different β values are never compared across margins.
- No non-inferiority tolerance was defined: an interval that contains zero is reported as inconclusive, not as equivalence.

The bootstrap of `beta_free_analysis.py` is seeded per comparison (seed 20261216 and the two run names), so its intervals are reproducible; in all 38 comparisons where both are computed, the bootstrap interval excludes zero exactly when the t interval does.

## 3. Runs

| Model | Run | Code | What it is | Test PPL (2,048) | Test PPL (1,024) | Validation PPL |
|---|---|---|---|---:|---:|---:|
| Qwen3.5-35B-A3B | `rtn` | `a879a1b` | RTN only (no refinement) | 6.9800 | 7.6713 | 7.3587 |
| Qwen3.5-35B-A3B | `rtn-prod` | `62391ea` | RTN only (no refinement), release build | 6.9800 | 7.6713 | 7.3587 |
| Qwen3.5-35B-A3B | `bf16` | — | BF16 original checkpoint | 6.5894 | 7.1753 | 6.9490 |
| Qwen3.5-35B-A3B | `B` | `a879a1b` | block-wide collection, beta = 1 (paired target W X) | — | 105.7550 | — |
| Qwen3.5-35B-A3B | `hist025` | `a879a1b` | block-wide collection, beta = 0.25 (earlier default) | 6.7895 | 7.4048 | 7.1320 |
| Qwen3.5-35B-A3B | `C` | `ead2e6b` | staged collection, beta = 0 (shared input) | — | 7.3772 | — |
| Qwen3.5-35B-A3B | `D` | `ead2e6b` | staged collection, beta = 1 (paired target W X at every linear) | — | 7.4096 | — |
| Qwen3.5-35B-A3B | `G` | `ead2e6b` + order control | staged collection, earlier linear-attention order, beta = 1 (control) | — | 27.1017 | — |
| Qwen3.5-35B-A3B | `free-m02` | `62391ea` | beta-free (release), margin 0.2 | 6.7597 | 7.3582 | 7.1095 |
| Qwen3.5-35B-A3B | `free-m00` | `62391ea` | beta-free (release), margin 0.0 | 6.7655 | 7.3608 | 7.1044 |
| Qwen3.5-35B-A3B | `beta0-m02` | `62391ea` + β patch | research beta = 0, margin 0.2 | 6.7786 | 7.3859 | 7.1197 |
| Qwen3.5-35B-A3B | `beta025-m02` | `62391ea` + β patch | research beta = 0.25, margin 0.2 | 6.7498 | 7.3549 | 7.1012 |
| Qwen3.5-35B-A3B | `beta05-m02` | `62391ea` + β patch | research beta = 0.5, margin 0.2 | 6.7548 | 7.3525 | 7.1024 |
| Qwen3.5-35B-A3B | `beta1-m02` | `62391ea` + β patch | research beta = 1, margin 0.2 | 6.7597 | 7.3582 | 7.1095 |
| Qwen3.5-35B-A3B | `beta0-m00` | `62391ea` + β patch | research beta = 0, margin 0.0 | 6.7854 | 7.3952 | 7.1282 |
| Qwen3.5-35B-A3B | `beta025-m00` | `62391ea` + β patch | research beta = 0.25, margin 0.0 | 6.7538 | 7.3584 | 7.0943 |
| Qwen3.5-35B-A3B | `beta05-m00` | `62391ea` + β patch | research beta = 0.5, margin 0.0 | 6.7473 | 7.3498 | 7.0920 |
| Qwen3.5-35B-A3B | `beta1-m00` | `62391ea` + β patch | research beta = 1, margin 0.0 | 6.7655 | 7.3608 | 7.1044 |
| Llama-3.1-8B-Instruct | `rtn` | `a879a1b` | RTN only (no refinement) | 7.9731 | 8.9140 | 8.2118 |
| Llama-3.1-8B-Instruct | `rtn-prod` | `62391ea` | RTN only (no refinement), release build | 7.9731 | 8.9140 | 8.2118 |
| Llama-3.1-8B-Instruct | `bf16` | — | BF16 original checkpoint | 7.2167 | 8.0524 | 7.4634 |
| Llama-3.1-8B-Instruct | `A` | `a879a1b` | block-wide collection, beta = 0 (shared input) | 7.5249 | 8.4028 | 7.7837 |
| Llama-3.1-8B-Instruct | `B` | `a879a1b` | block-wide collection, beta = 1 (paired target W X) | 28.0992 | 30.9059 | 29.2081 |
| Llama-3.1-8B-Instruct | `hist025` | `a879a1b` | block-wide collection, beta = 0.25 (earlier default) | 7.5075 | 8.3756 | 7.7587 |
| Llama-3.1-8B-Instruct | `C` | `ead2e6b` | staged collection, beta = 0 (shared input) | 7.5200 | 8.4004 | 7.7616 |
| Llama-3.1-8B-Instruct | `D` | `ead2e6b` | staged collection, beta = 1 (paired target W X at every linear) | 7.4901 | 8.3649 | 7.7428 |
| Llama-3.1-8B-Instruct | `free-m02` | `62391ea` | beta-free (release), margin 0.2 | 7.4694 | 8.3440 | 7.7193 |
| Llama-3.1-8B-Instruct | `free-m00` | `62391ea` | beta-free (release), margin 0.0 | 7.4990 | 8.3774 | 7.7410 |
| Llama-3.1-8B-Instruct | `beta0-m02` | `62391ea` + β patch | research beta = 0, margin 0.2 | 7.5200 | 8.4004 | 7.7616 |
| Llama-3.1-8B-Instruct | `beta025-m02` | `62391ea` + β patch | research beta = 0.25, margin 0.2 | 7.4611 | 8.3251 | 7.7068 |
| Llama-3.1-8B-Instruct | `beta05-m02` | `62391ea` + β patch | research beta = 0.5, margin 0.2 | 7.4608 | 8.3281 | 7.7058 |
| Llama-3.1-8B-Instruct | `beta1-m02` | `62391ea` + β patch | research beta = 1, margin 0.2 | 7.4694 | 8.3440 | 7.7193 |
| Llama-3.1-8B-Instruct | `beta0-m00` | `62391ea` + β patch | research beta = 0, margin 0.0 | 7.5288 | 8.4132 | 7.7788 |
| Llama-3.1-8B-Instruct | `beta025-m00` | `62391ea` + β patch | research beta = 0.25, margin 0.0 | 7.4651 | 8.3270 | 7.7017 |
| Llama-3.1-8B-Instruct | `beta05-m00` | `62391ea` + β patch | research beta = 0.5, margin 0.0 | 7.4649 | 8.3361 | 7.7077 |
| Llama-3.1-8B-Instruct | `beta1-m00` | `62391ea` + β patch | research beta = 1, margin 0.0 | 7.4990 | 8.3774 | 7.7410 |
| Qwen3-0.6B (debugging only) | `rtn` | `a879a1b` | RTN only (no refinement) | 29.7562 | 33.8836 | 31.9249 |
| Qwen3-0.6B (debugging only) | `A` | `a879a1b` | block-wide collection, beta = 0 (shared input) | 27.4247 | 31.2715 | 28.9138 |
| Qwen3-0.6B (debugging only) | `B` | `a879a1b` | block-wide collection, beta = 1 (paired target W X) | 51.7341 | 58.7657 | 54.6708 |
| Qwen3-0.6B (debugging only) | `hist025` | `a879a1b` | block-wide collection, beta = 0.25 (earlier default) | 25.8880 | 29.2129 | 27.1381 |
| Qwen3-0.6B (debugging only) | `C` | `ead2e6b` | staged collection, beta = 0 (shared input) | 27.7693 | 31.6955 | 29.3451 |
| Qwen3-0.6B (debugging only) | `D` | `ead2e6b` | staged collection, beta = 1 (paired target W X at every linear) | 22.9210 | 26.0963 | 24.2047 |
| Qwen3-0.6B (debugging only) | `free-m02` | `bd9d0f5` | beta-free (release), margin 0.2 | 22.8357 | 25.9453 | — |
| Qwen3-0.6B (debugging only) | `free-m00` | `bd9d0f5` | beta-free (release), margin 0.0 | 22.6830 | 25.7348 | 23.9867 |
| Qwen3-0.6B (debugging only) | `beta0-m02` | `62391ea` + β patch | research beta = 0, margin 0.2 | 27.7693 | 31.6955 | 29.3451 |
| Qwen3-0.6B (debugging only) | `beta025-m02` | `62391ea` + β patch | research beta = 0.25, margin 0.2 | 23.2366 | 26.4628 | 24.5436 |
| Qwen3-0.6B (debugging only) | `beta05-m02` | `62391ea` + β patch | research beta = 0.5, margin 0.2 | 22.8282 | 25.9869 | 24.0970 |
| Qwen3-0.6B (debugging only) | `beta1-m02` | `bd9d0f5` + β patch | research beta = 1, margin 0.2 | 22.8357 | 25.9453 | — |
| Qwen3-0.6B (debugging only) | `beta0-m00` | `62391ea` + β patch | research beta = 0, margin 0.0 | 28.1018 | 31.9416 | 29.6269 |
| Qwen3-0.6B (debugging only) | `beta025-m00` | `62391ea` + β patch | research beta = 0.25, margin 0.0 | 23.1338 | 26.3069 | 24.4023 |
| Qwen3-0.6B (debugging only) | `beta05-m00` | `62391ea` + β patch | research beta = 0.5, margin 0.0 | 22.7269 | 25.8122 | 24.0327 |
| Qwen3-0.6B (debugging only) | `beta1-m00` | `bd9d0f5` + β patch | research beta = 1, margin 0.0 | 22.6830 | 25.7348 | 23.9867 |

## 4. Beta sweep

### Test perplexity at each β (2,048-token windows)

| Model | Margin | β = 0 | β = 0.25 | β = 0.5 | β = 1 | Beta-free | Beta-free − best β |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | 0.2 | 6.7786 | **6.7498** | 6.7548 | 6.7597 | 6.7597 | +0.0099 (β = 0.25) |
| Qwen3.5-35B-A3B | 0.0 | 6.7854 | 6.7538 | **6.7473** | 6.7655 | 6.7655 | +0.0182 (β = 0.5) |
| Llama-3.1-8B-Instruct | 0.2 | 7.5200 | 7.4611 | **7.4608** | 7.4694 | 7.4694 | +0.0086 (β = 0.5) |
| Llama-3.1-8B-Instruct | 0.0 | 7.5288 | 7.4651 | **7.4649** | 7.4990 | 7.4990 | +0.0342 (β = 0.5) |
| Qwen3-0.6B (debugging only) | 0.2 | 27.7693 | 23.2366 | **22.8282** | 22.8357 | 22.8357 | +0.0075 (β = 0.5) |
| Qwen3-0.6B (debugging only) | 0.0 | 28.1018 | 23.1338 | 22.7269 | **22.6830** | 22.6830 | +0.0000 (β = 1) |

### Beta-free minus β at a fixed margin (paired over test windows, family of three)

| Model | Margin | Against β | PPL diff | NLL diff | Simultaneous 95% t interval | Bootstrap interval | Holm p | Windows where beta-free is worse |
|---|---:|---:|---:|---:|---|---|---:|---:|
| Qwen3.5-35B-A3B | 0.2 | 0 | -0.0188 | -0.00278 | [-0.00533, -0.00024] | [-0.00540, -0.00039] | 0.027 | 41% |
| Qwen3.5-35B-A3B | 0.2 | 0.25 | +0.0099 | +0.00147 | [-0.00064, +0.00357] | [-0.00063, +0.00349] | 0.187 | 57% |
| Qwen3.5-35B-A3B | 0.2 | 0.5 | +0.0049 | +0.00073 | [-0.00128, +0.00274] | [-0.00125, +0.00267] | 0.381 | 57% |
| Qwen3.5-35B-A3B | 0.0 | 0 | -0.0199 | -0.00293 | [-0.00519, -0.00068] | [-0.00521, -0.00070] | 0.004 | 33% |
| Qwen3.5-35B-A3B | 0.0 | 0.25 | +0.0117 | +0.00173 | [-0.00024, +0.00370] | [-0.00022, +0.00365] | 0.035 | 57% |
| Qwen3.5-35B-A3B | 0.0 | 0.5 | +0.0182 | +0.00269 | [+0.00081, +0.00457] | [+0.00088, +0.00455] | 0.002 | 59% |
| Llama-3.1-8B-Instruct | 0.2 | 0 | -0.0505 | -0.00674 | [-0.00830, -0.00518] | [-0.00831, -0.00523] | 8.2e-19 | 18% |
| Llama-3.1-8B-Instruct | 0.2 | 0.25 | +0.0083 | +0.00111 | [-0.00029, +0.00252] | [-0.00029, +0.00247] | 0.075 | 60% |
| Llama-3.1-8B-Instruct | 0.2 | 0.5 | +0.0086 | +0.00116 | [-0.00018, +0.00249] | [-0.00018, +0.00246] | 0.075 | 58% |
| Llama-3.1-8B-Instruct | 0.0 | 0 | -0.0297 | -0.00396 | [-0.00580, -0.00211] | [-0.00577, -0.00213] | 7.2e-07 | 33% |
| Llama-3.1-8B-Instruct | 0.0 | 0.25 | +0.0340 | +0.00454 | [+0.00280, +0.00628] | [+0.00282, +0.00630] | 6.9e-09 | 71% |
| Llama-3.1-8B-Instruct | 0.0 | 0.5 | +0.0342 | +0.00457 | [+0.00303, +0.00611] | [+0.00307, +0.00609] | 9.9e-11 | 73% |
| Qwen3-0.6B (debugging only) | 0.2 | 0 | -4.9336 | -0.19561 | [-0.20252, -0.18869] | [-0.20237, -0.18884] | 7e-112 | 0% |
| Qwen3-0.6B (debugging only) | 0.2 | 0.25 | -0.4010 | -0.01741 | [-0.02063, -0.01418] | [-0.02058, -0.01422] | 5.5e-26 | 13% |
| Qwen3-0.6B (debugging only) | 0.2 | 0.5 | +0.0075 | +0.00033 | [-0.00253, +0.00318] | [-0.00246, +0.00313] | 0.780 | 51% |
| Qwen3-0.6B (debugging only) | 0.0 | 0 | -5.4188 | -0.21422 | [-0.22145, -0.20699] | [-0.22135, -0.20707] | 1e-114 | 0% |
| Qwen3-0.6B (debugging only) | 0.0 | 0.25 | -0.4508 | -0.01968 | [-0.02311, -0.01625] | [-0.02302, -0.01622] | 4e-28 | 12% |
| Qwen3-0.6B (debugging only) | 0.0 | 0.5 | -0.0439 | -0.00194 | [-0.00487, +0.00100] | [-0.00478, +0.00104] | 0.112 | 43% |

### β chosen on the validation split, compared once on test

| Model | Margin | Validation PPL at β = 0 / 0.25 / 0.5 / 1 | Beta-free validation PPL | Chosen β | Test PPL diff (beta-free − chosen) | NLL diff, 95% t interval | Bootstrap interval |
|---|---:|---|---:|---:|---:|---|---|
| Qwen3.5-35B-A3B | 0.2 | 7.1197 / 7.1012 / 7.1024 / 7.1095 | 7.1095 | 0.25 | +0.0099 | +0.00147 [-0.00025, +0.00318] | [-0.00024, +0.00315] |
| Qwen3.5-35B-A3B | 0.0 | 7.1282 / 7.0943 / 7.0920 / 7.1044 | 7.1044 | 0.5 | +0.0182 | +0.00269 [+0.00116, +0.00423] | [+0.00118, +0.00421] |
| Llama-3.1-8B-Instruct | 0.2 | 7.7616 / 7.7068 / 7.7058 / 7.7193 | 7.7193 | 0.5 | +0.0086 | +0.00116 [+0.00007, +0.00225] | [+0.00006, +0.00222] |
| Llama-3.1-8B-Instruct | 0.0 | 7.7788 / 7.7017 / 7.7077 / 7.7410 | 7.7410 | 0.25 | +0.0340 | +0.00454 [+0.00312, +0.00596] | [+0.00314, +0.00596] |
| Qwen3-0.6B (debugging only) | 0.0 | 29.6269 / 24.4023 / 24.0327 / 23.9867 | 23.9867 | 1 | +0.0000 | +0.00000 [+0.00000, +0.00000] | [+0.00000, +0.00000] |

### β = 1 of the research build against the release build

| Model | Margin | Checkpoints identical (SHA-256 over every tensor) | Largest window NLL-sum difference | β = 1 minus β = 0: PPL, NLL [95%] |
|---|---:|---|---:|---|
| Qwen3.5-35B-A3B | 0.2 | yes | 0 | -0.0188, -0.00278 [-0.00486, -0.00071] |
| Qwen3.5-35B-A3B | 0.0 | yes | 0 | -0.0199, -0.00293 [-0.00478, -0.00109] |
| Llama-3.1-8B-Instruct | 0.2 | yes | 0 | -0.0505, -0.00674 [-0.00802, -0.00547] |
| Llama-3.1-8B-Instruct | 0.0 | yes | 0 | -0.0297, -0.00396 [-0.00546, -0.00245] |
| Qwen3-0.6B (debugging only) | 0.2 | yes | 0 | -4.9336, -0.19561 [-0.20125, -0.18996] |
| Qwen3-0.6B (debugging only) | 0.0 | yes | 0 | -5.4188, -0.21422 [-0.22012, -0.20832] |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/experiments/beta_free_vs_beta-dark.svg">
  <img alt="Forest plot: beta-free minus each tested beta, test NLL per token with simultaneous 95% intervals, for both models and both margins. Against beta 0 every interval lies left of zero (beta-free better). Against 0.25 and 0.5 the margin-0.2 intervals include zero; at margin 0.0 most lie right of zero." src="assets/experiments/beta_free_vs_beta.svg" width="100%">
</picture>

## 5. Acceptance margin

| Model | Target | Test PPL 0.2 → 0.0 | Test NLL diff, t interval | Bootstrap interval | Calibration NLL diff, t interval | Summed row loss after refinement 0.2 → 0.0 | Accepted updates 0.2 → 0.0 | Steps 0.2 → 0.0 | Solver s 0.2 → 0.0 | Quantization s 0.2 → 0.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | beta-free (release) | 6.7597 → 6.7655 | +0.00085 [-0.00115, +0.00285] | [-0.00111, +0.00277] | -0.00430 [-0.00528, -0.00331] | 45,364.9 → 43,599.6 | 2,693,298,521 → 2,968,494,680 | 5,728,766 → 6,373,648 | 6,256 → 7,088 | 9,187 → 9,709 |
| Qwen3.5-35B-A3B | β = 0 | 6.7786 → 6.7854 | +0.00100 [-0.00100, +0.00301] | [-0.00101, +0.00301] | +0.00133 [+0.00021, +0.00246] | 31,045.1 → 30,859.2 | 2,702,899,656 → 2,872,043,574 | 5,750,584 → 6,179,333 | 6,310 → 6,585 | 8,930 → 9,352 |
| Qwen3.5-35B-A3B | β = 0.25 | 6.7498 → 6.7538 | +0.00058 [-0.00119, +0.00236] | [-0.00109, +0.00233] | -0.00135 [-0.00233, -0.00038] | 31,762.3 → 31,512.7 | 2,696,621,316 → 2,883,099,386 | 5,737,655 → 6,234,042 | 6,297 → 6,851 | 9,117 → 9,691 |
| Qwen3.5-35B-A3B | β = 0.5 | 6.7548 → 6.7473 | -0.00111 [-0.00306, +0.00083] | [-0.00304, +0.00076] | -0.00227 [-0.00319, -0.00135] | 34,396.8 → 33,918.2 | 2,692,764,331 → 2,905,602,104 | 5,729,725 → 6,286,682 | 6,173 → 6,970 | 8,815 → 9,859 |
| Qwen3.5-35B-A3B | β = 1 (research build) | 6.7597 → 6.7655 | +0.00085 [-0.00115, +0.00285] | [-0.00113, +0.00283] | -0.00430 [-0.00528, -0.00331] | 45,364.9 → 43,599.6 | 2,693,298,521 → 2,968,494,680 | 5,728,766 → 6,373,648 | 6,279 → 7,025 | 8,874 → 9,664 |
| Llama-3.1-8B-Instruct | beta-free (release) | 7.4694 → 7.4990 | +0.00396 [+0.00236, +0.00556] | [+0.00239, +0.00552] | -0.00392 [-0.00467, -0.00317] | 8,683.49 → 8,002.47 | 672,942,032 → 1,062,652,698 | 210,942 → 796,515 | 2,116 → 4,037 | 3,622 → 5,409 |
| Llama-3.1-8B-Instruct | β = 0 | 7.5200 → 7.5288 | +0.00117 [-0.00029, +0.00263] | [-0.00029, +0.00258] | +0.00060 [-0.00042, +0.00161] | 1,937.63 → 1,927.47 | 591,969,729 → 669,125,276 | 218,678 → 276,305 | 1,835 → 1,977 | 3,223 → 3,434 † |
| Llama-3.1-8B-Instruct | β = 0.25 | 7.4611 → 7.4651 | +0.00053 [-0.00077, +0.00182] | [-0.00072, +0.00183] | -0.00057 [-0.00129, +0.00015] | 2,447.03 → 2,422.7 | 605,672,854 → 719,686,945 | 225,516 → 600,926 | 1,807 → 2,500 | 3,385 → 3,875 |
| Llama-3.1-8B-Instruct | β = 0.5 | 7.4608 → 7.4649 | +0.00054 [-0.00069, +0.00178] | [-0.00065, +0.00174] | -0.00148 [-0.00218, -0.00077] | 3,760.81 → 3,663.23 | 627,892,755 → 813,240,711 | 209,914 → 694,002 | 1,906 → 2,972 | 3,256 → 4,380 |
| Llama-3.1-8B-Instruct | β = 1 (research build) | 7.4694 → 7.4990 | +0.00396 [+0.00236, +0.00556] | [+0.00238, +0.00554] | -0.00392 [-0.00467, -0.00317] | 8,683.49 → 8,002.47 | 672,942,032 → 1,062,652,698 | 210,942 → 796,515 | 2,121 → 4,035 | 3,558 → 5,483 |
| Qwen3-0.6B (debugging only) | beta-free (release) | 22.8357 → 22.6830 | -0.00671 [-0.00932, -0.00410] | [-0.00917, -0.00418] | — | 303,941 → 253,348 | 44,603,470 → 87,179,655 | 67,671 → 179,323 | 81 → 230 | 213 → 367 |
| Qwen3-0.6B (debugging only) | β = 0 | 27.7693 → 28.1018 | +0.01190 [+0.00844, +0.01537] | [+0.00845, +0.01529] | — | 34,758.7 → 34,585.3 | 46,102,808 → 51,854,919 | 81,638 → 108,509 | 99 → 138 | 232 → 277 |
| Qwen3-0.6B (debugging only) | β = 0.25 | 23.2366 → 23.1338 | -0.00444 [-0.00672, -0.00216] | [-0.00665, -0.00219] | — | 54,788.6 → 53,551.6 | 46,669,545 → 58,264,573 | 76,693 → 140,368 | 100 → 168 | 239 → 300 |
| Qwen3-0.6B (debugging only) | β = 0.5 | 22.8282 → 22.7269 | -0.00445 [-0.00704, -0.00185] | [-0.00698, -0.00190] | — | 106,027 → 99,406.6 | 46,325,049 → 67,280,304 | 73,577 → 178,193 | 92 → 232 | 226 → 376 |
| Qwen3-0.6B (debugging only) | β = 1 (research build) | 22.8357 → 22.6830 | -0.00671 [-0.00932, -0.00410] | [-0.00922, -0.00415] | — | 303,941 → 253,348 | 44,603,470 → 87,179,655 | 67,671 → 179,323 | 81 → 230 | 212 → 372 |

Intervals: simultaneous 95% over the five targets of a model. † The margin-0.2 run shared its GPU with another job; its wall time is not comparable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/experiments/acceptance_threshold-dark.svg">
  <img alt="Two forest plots of margin 0.0 minus margin 0.2 at a fixed target, simultaneous 95% intervals. Left, calibration windows: most intervals lie left of zero, so strict descent fits the calibration text better; beta 0 on Qwen3.5 lies right of zero. Right, test windows: every interval includes zero except Llama beta-free, which lies right of zero." src="assets/experiments/acceptance_threshold.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/experiments/updates_vs_time-dark.svg">
  <img alt="Two panels: accepted coordinate updates against quantization wall time, with an arrow from margin 0.2 to margin 0.0 for each target. Every arrow points up and to the right: more updates and more time under strict descent; the beta-free build on Llama moves furthest." src="assets/experiments/updates_vs_time.svg" width="100%">
</picture>

## 6. Historical and causal controls

### Historical controls (test tokens in 1,024-token windows)

| Model | Run | Code | Statistics collection | Target | β | Test PPL, 1,024-token windows ↓ | Δ vs RTN |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | `rtn` | `a879a1b` | — | — (RTN only) | — | 7.6713 | — |
| Qwen3.5-35B-A3B | `hist025` | `a879a1b` | block-wide | `W[U + β(X − U)]` at every non-routed linear | 0.25 | 7.4048 | -0.2665 |
| Qwen3.5-35B-A3B | `B` | `a879a1b` | block-wide | paired `W X` at every non-routed linear | 1 | 105.7550 | +98.0836 (regression) |
| Qwen3.5-35B-A3B | `C` | `ead2e6b` | staged | shared input `W U` at every linear | 0 | 7.3772 | -0.2941 |
| Qwen3.5-35B-A3B | `D` | `ead2e6b` | staged | paired `W X` at every non-routed linear | 1 | 7.4096 | -0.2618 |
| Qwen3.5-35B-A3B | `G` | `ead2e6b` + order control | staged, earlier linear-attention order | paired `W X` at every non-routed linear | 1 | 27.1017 | +19.4303 (regression) |
| Qwen3.5-35B-A3B | `free-m02` | `62391ea` | staged | `W X` inside branches, residual sum at residual writers | — | **7.3582** | -0.3132 |
| Llama-3.1-8B-Instruct | `rtn` | `a879a1b` | — | — (RTN only) | — | 8.9140 | — |
| Llama-3.1-8B-Instruct | `A` | `a879a1b` | block-wide | shared input `W U` at every linear | 0 | 8.4028 | -0.5112 |
| Llama-3.1-8B-Instruct | `hist025` | `a879a1b` | block-wide | `W[U + β(X − U)]` at every non-routed linear | 0.25 | 8.3756 | -0.5384 |
| Llama-3.1-8B-Instruct | `B` | `a879a1b` | block-wide | paired `W X` at every non-routed linear | 1 | 30.9059 | +21.9919 (regression) |
| Llama-3.1-8B-Instruct | `C` | `ead2e6b` | staged | shared input `W U` at every linear | 0 | 8.4004 | -0.5136 |
| Llama-3.1-8B-Instruct | `D` | `ead2e6b` | staged | paired `W X` at every non-routed linear | 1 | 8.3649 | -0.5490 |
| Llama-3.1-8B-Instruct | `free-m02` | `62391ea` | staged | `W X` inside branches, residual sum at residual writers | — | **8.3440** | -0.5700 |
| Qwen3-0.6B (debugging only) | `rtn` | `a879a1b` | — | — (RTN only) | — | 33.8836 | — |
| Qwen3-0.6B (debugging only) | `A` | `a879a1b` | block-wide | shared input `W U` at every linear | 0 | 31.2715 | -2.6121 |
| Qwen3-0.6B (debugging only) | `hist025` | `a879a1b` | block-wide | `W[U + β(X − U)]` at every non-routed linear | 0.25 | 29.2129 | -4.6707 |
| Qwen3-0.6B (debugging only) | `B` | `a879a1b` | block-wide | paired `W X` at every non-routed linear | 1 | 58.7657 | +24.8821 (regression) |
| Qwen3-0.6B (debugging only) | `C` | `ead2e6b` | staged | shared input `W U` at every linear | 0 | 31.6955 | -2.1881 |
| Qwen3-0.6B (debugging only) | `D` | `ead2e6b` | staged | paired `W X` at every non-routed linear | 1 | 26.0963 | -7.7873 |
| Qwen3-0.6B (debugging only) | `free-m02` | `bd9d0f5` | staged | `W X` inside branches, residual sum at residual writers | — | **25.9453** | -7.9383 |

### Paired comparisons

| Model | Comparison | NLL diff [95%] | PPL diff |
|---|---|---|---:|
| Qwen3.5-35B-A3B | staged collection: beta 1 minus beta 0 (paired targets) (`D` − `C`) | +0.00437 [+0.00298, +0.00577] | +0.0323 |
| Qwen3.5-35B-A3B | beta 1: block-wide minus staged collection (`B` − `D`) | +2.65835 [+2.61610, +2.70061] | +98.3454 |
| Qwen3.5-35B-A3B | earlier linear-attention order minus corrected order (staged, beta 1) (`G` − `D`) | +1.29682 [+1.25906, +1.33459] | +19.6921 |
| Qwen3.5-35B-A3B | residual-sum targets (beta-free) minus paired targets (staged, beta 1) (`free-m02` − `D`) | -0.00696 [-0.00834, -0.00557] | -0.0514 |
| Qwen3.5-35B-A3B | beta-free minus shared input (staged, beta 0) (`free-m02` − `C`) | -0.00258 [-0.00396, -0.00120] | -0.0190 |
| Qwen3.5-35B-A3B | beta-free minus the earlier default (block-wide, beta 0.25) (`free-m02` − `hist025`) | -0.00632 [-0.00784, -0.00480] | -0.0466 |
| Qwen3.5-35B-A3B | beta-free minus RTN only (`free-m02` − `rtn`) | -0.04168 [-0.04421, -0.03914] | -0.3132 |
| Llama-3.1-8B-Instruct | staged collection: beta 1 minus beta 0 (paired targets) (`D` − `C`) | -0.00423 [-0.00559, -0.00286] | -0.0354 |
| Llama-3.1-8B-Instruct | block-wide collection: beta 1 minus beta 0 (`B` − `A`) | +1.30238 [+1.27493, +1.32983] | +22.5031 |
| Llama-3.1-8B-Instruct | block-wide collection: beta 0.25 minus beta 0 (`hist025` − `A`) | -0.00324 [-0.00436, -0.00212] | -0.0272 |
| Llama-3.1-8B-Instruct | beta 1: block-wide minus staged collection (`B` − `D`) | +1.30690 [+1.27951, +1.33429] | +22.5409 |
| Llama-3.1-8B-Instruct | beta 0: block-wide minus staged collection (`A` − `C`) | +0.00029 [-0.00073, +0.00131] | +0.0024 |
| Llama-3.1-8B-Instruct | residual-sum targets (beta-free) minus paired targets (staged, beta 1) (`free-m02` − `D`) | -0.00251 [-0.00368, -0.00133] | -0.0209 |
| Llama-3.1-8B-Instruct | beta-free minus shared input (staged, beta 0) (`free-m02` − `C`) | -0.00673 [-0.00818, -0.00528] | -0.0564 |
| Llama-3.1-8B-Instruct | beta-free minus shared input (block-wide, beta 0) (`free-m02` − `A`) | -0.00702 [-0.00844, -0.00561] | -0.0588 |
| Llama-3.1-8B-Instruct | beta-free minus the earlier default (block-wide, beta 0.25) (`free-m02` − `hist025`) | -0.00378 [-0.00505, -0.00252] | -0.0316 |
| Llama-3.1-8B-Instruct | beta-free minus RTN only (`free-m02` − `rtn`) | -0.06608 [-0.06851, -0.06365] | -0.5700 |
| Qwen3-0.6B (debugging only) | staged collection: beta 1 minus beta 0 (paired targets) (`D` − `C`) | -0.19438 [-0.19917, -0.18959] | -5.5992 |
| Qwen3-0.6B (debugging only) | block-wide collection: beta 1 minus beta 0 (`B` − `A`) | +0.63085 [+0.61800, +0.64370] | +27.4943 |
| Qwen3-0.6B (debugging only) | block-wide collection: beta 0.25 minus beta 0 (`hist025` − `A`) | -0.06810 [-0.07171, -0.06448] | -2.0586 |
| Qwen3-0.6B (debugging only) | beta 1: block-wide minus staged collection (`B` − `D`) | +0.81177 [+0.79891, +0.82462] | +32.6694 |
| Qwen3-0.6B (debugging only) | beta 0: block-wide minus staged collection (`A` − `C`) | -0.01347 [-0.01643, -0.01051] | -0.4240 |
| Qwen3-0.6B (debugging only) | residual-sum targets (beta-free) minus paired targets (staged, beta 1) (`free-m02` − `D`) | -0.00580 [-0.00806, -0.00355] | -0.1510 |
| Qwen3-0.6B (debugging only) | beta-free minus shared input (staged, beta 0) (`free-m02` − `C`) | -0.20019 [-0.20513, -0.19524] | -5.7502 |
| Qwen3-0.6B (debugging only) | beta-free minus shared input (block-wide, beta 0) (`free-m02` − `A`) | -0.18672 [-0.19127, -0.18216] | -5.3262 |
| Qwen3-0.6B (debugging only) | beta-free minus the earlier default (block-wide, beta 0.25) (`free-m02` − `hist025`) | -0.11862 [-0.12228, -0.11497] | -3.2676 |
| Qwen3-0.6B (debugging only) | beta-free minus RTN only (`free-m02` − `rtn`) | -0.26694 [-0.27342, -0.26046] | -7.9383 |

## 7. Computational efficiency

### Run time, solver totals and memory

| Model | Run | Quantization s | Solver s | Accepted updates | Steps | Largest step-budget fraction | Rows at budget | Summed row loss before → after | Peak torch allocated / reserved (MiB) | GPU memory polled / before the run (MiB) | Weights SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3.5-35B-A3B | `rtn` | 929 | — | — | — | — | — | — | 2,722 / 2,798 | 3,261 / 11 | `e130f390d6bb` |
| Qwen3.5-35B-A3B | `rtn-prod` | 370 | — | — | — | — | — | — | 2,722 / 2,798 | 3,261 / 11 | `e130f390d6bb` |
| Qwen3.5-35B-A3B | `bf16` | — | — | — | — | — | — | — | — | — | — |
| Qwen3.5-35B-A3B | `B` | 6,892 | — | — | — | — | — | — | — | 12,071 / 11 | `5ac3c93eba13` |
| Qwen3.5-35B-A3B | `hist025` | 8,405 | — | — | — | — | — | — | 10,619 / 11,590 | 12,071 / 11 | `fc047b07d7e8` |
| Qwen3.5-35B-A3B | `C` | 8,615 | — | — | — | — | — | — | — | 23,439 / 11 | `2ae209de145b` |
| Qwen3.5-35B-A3B | `D` | 8,156 | — | — | — | — | — | — | — | 19,851 / 11 | `a42dd5caf910` |
| Qwen3.5-35B-A3B | `G` | 9,846 | — | — | — | — | — | — | — | 17,440 / 11 | `90dc95998f12` |
| Qwen3.5-35B-A3B | `free-m02` | 9,187 | 6,255.5 | 2,693,298,521 | 5,728,766 | 0.171 | 0 | 105,095 → 45,364.9 | 10,017 / 11,174 | 11,655 / 11 | `deb3721ad27e` |
| Qwen3.5-35B-A3B | `free-m00` | 9,709 | 7,088.2 | 2,968,494,680 | 6,373,648 | 0.785 | 0 | 103,534 → 43,599.6 | 10,017 / 11,174 | 11,655 / 11 | `d6effe9cf7b5` |
| Qwen3.5-35B-A3B | `beta0-m02` | 8,930 | 6,309.7 | 2,702,899,656 | 5,750,584 | 0.167 | 0 | 89,774.9 → 31,045.1 | 10,017 / 11,174 | 11,655 / 11 | `840ac3d068dc` |
| Qwen3.5-35B-A3B | `beta025-m02` | 9,117 | 6,297.4 | 2,696,621,316 | 5,737,655 | 0.197 | 0 | 90,580.9 → 31,762.3 | 10,017 / 11,174 | 11,655 / 11 | `4c8260f10206` |
| Qwen3.5-35B-A3B | `beta05-m02` | 8,815 | 6,173.2 | 2,692,764,331 | 5,729,725 | 0.202 | 0 | 93,408 → 34,396.8 | 10,017 / 11,174 | 11,655 / 11 | `05e066af2046` |
| Qwen3.5-35B-A3B | `beta1-m02` | 8,874 | 6,278.7 | 2,693,298,521 | 5,728,766 | 0.171 | 0 | 105,095 → 45,364.9 | 10,017 / 11,174 | 11,655 / 11 | `deb3721ad27e` |
| Qwen3.5-35B-A3B | `beta0-m00` | 9,352 | 6,585.2 | 2,872,043,574 | 6,179,333 | 0.19 | 0 | 89,731.9 → 30,859.2 | 10,017 / 11,174 | 11,655 / 11 | `2f49b210b345` |
| Qwen3.5-35B-A3B | `beta025-m00` | 9,691 | 6,851.0 | 2,883,099,386 | 6,234,042 | 0.71 | 0 | 90,521.2 → 31,512.7 | 10,017 / 11,174 | 11,655 / 11 | `e2c6aef1983c` |
| Qwen3.5-35B-A3B | `beta05-m00` | 9,859 | 6,969.8 | 2,905,602,104 | 6,286,682 | 0.728 | 0 | 93,148.6 → 33,918.2 | 10,017 / 11,174 | 11,655 / 11 | `8e39e2ce35fa` |
| Qwen3.5-35B-A3B | `beta1-m00` | 9,664 | 7,025.1 | 2,968,494,680 | 6,373,648 | 0.785 | 0 | 103,534 → 43,599.6 | 10,017 / 11,174 | 11,655 / 11 | `d6effe9cf7b5` |
| Llama-3.1-8B-Instruct | `rtn` | 107 | — | — | — | — | — | — | 1,985 / 2,184 | 2,647 / 11 | `9a7b47ee8359` |
| Llama-3.1-8B-Instruct | `rtn-prod` | 119 | — | — | — | — | — | — | 1,985 / 2,184 | 2,647 / 11 | `9a7b47ee8359` |
| Llama-3.1-8B-Instruct | `bf16` | — | — | — | — | — | — | — | — | — | — |
| Llama-3.1-8B-Instruct | `A` | 2,307 | — | — | — | — | — | — | 5,242 / 6,318 | 6,797 / 11 | `c26cd89425ea` |
| Llama-3.1-8B-Instruct | `B` | 7,433 | — | — | — | — | — | — | 6,857 / 9,358 | 9,839 / 11 | `a2114348d1c5` |
| Llama-3.1-8B-Instruct | `hist025` | 3,124 | — | — | — | — | — | — | 6,857 / 9,358 | 9,839 / 11 | `025857ed7fa7` |
| Llama-3.1-8B-Instruct | `C` | 2,606 | — | — | — | — | — | — | 5,177 / 7,246 | 7,725 / 11 | `13c8f375c98d` |
| Llama-3.1-8B-Instruct | `D` | 3,884 | — | — | — | — | — | — | 6,473 / 9,646 | 10,127 / 11 | `d22062c25fa7` |
| Llama-3.1-8B-Instruct | `free-m02` | 3,622 | 2,115.5 | 672,942,032 | 210,942 | 0.12 | 0 | 11,352.4 → 8,683.49 | 5,401 / 7,726 | 8,207 / 1,641 | `044534b2472f` |
| Llama-3.1-8B-Instruct | `free-m00` | 5,409 | 4,037.2 | 1,062,652,698 | 796,515 | 0.715 | 0 | 10,686.1 → 8,002.47 | 5,401 / 7,726 | 8,207 / 11 | `d4b2585234d0` |
| Llama-3.1-8B-Instruct | `beta0-m02` | 3,223 † | 1,835.1 | 591,969,729 | 218,678 | 0.115 | 0 | 4,358.01 → 1,937.63 | 5,401 / 7,726 | 24,051 / 11 † | `13c8f375c98d` |
| Llama-3.1-8B-Instruct | `beta025-m02` | 3,385 | 1,807.4 | 605,672,854 | 225,516 | 0.121 | 0 | 4,909.46 → 2,447.03 | 5,401 / 7,726 | 8,207 / 11 | `b3d89b20d532` |
| Llama-3.1-8B-Instruct | `beta05-m02` | 3,256 | 1,905.9 | 627,892,755 | 209,914 | 0.12 | 0 | 6,278.64 → 3,760.81 | 5,401 / 7,726 | 8,207 / 11 | `b98d9bdec9f3` |
| Llama-3.1-8B-Instruct | `beta1-m02` | 3,558 | 2,121.1 | 672,942,032 | 210,942 | 0.12 | 0 | 11,352.4 → 8,683.49 | 5,401 / 7,726 | 8,207 / 11 | `044534b2472f` |
| Llama-3.1-8B-Instruct | `beta0-m00` | 3,434 | 1,976.8 | 669,125,276 | 276,305 | 0.392 | 0 | 4,361.12 → 1,927.47 | 5,401 / 7,726 | 8,207 / 11 | `6ecb0df91ae4` |
| Llama-3.1-8B-Instruct | `beta025-m00` | 3,875 | 2,499.7 | 719,686,945 | 600,926 | 0.495 | 0 | 4,899.72 → 2,422.7 | 5,401 / 7,726 | 8,207 / 11 | `ac52df59f701` |
| Llama-3.1-8B-Instruct | `beta05-m00` | 4,380 | 2,971.5 | 813,240,711 | 694,002 | 0.646 | 0 | 6,203.32 → 3,663.23 | 5,401 / 7,726 | 8,207 / 11 | `58dd034c7827` |
| Llama-3.1-8B-Instruct | `beta1-m00` | 5,483 | 4,035.3 | 1,062,652,698 | 796,515 | 0.715 | 0 | 10,686.1 → 8,002.47 | 5,401 / 7,726 | 8,207 / 11 | `d4b2585234d0` |
| Qwen3-0.6B (debugging only) | `rtn` | 10 | — | — | — | — | — | — | — | 2,517 / 11 | — |
| Qwen3-0.6B (debugging only) | `A` | 121 | — | — | — | — | — | — | — | 3,385 / 11 | — |
| Qwen3-0.6B (debugging only) | `B` | 207 | — | — | — | — | — | — | — | 4,823 / 11 | — |
| Qwen3-0.6B (debugging only) | `hist025` | 187 | — | — | — | — | — | — | 3,913 / 4,318 | 16,411 / 11,641 | `935b40a412d3` |
| Qwen3-0.6B (debugging only) | `C` | 141 | — | — | — | — | — | — | — | 3,321 / 11 | — |
| Qwen3-0.6B (debugging only) | `D` | 192 | — | — | — | — | — | — | — | 4,687 / 11 | — |
| Qwen3-0.6B (debugging only) | `free-m02` | 213 | 81.0 | 44,603,470 | 67,671 | 0.135 | 0 | 418,195 → 303,941 | 3,813 / 4,062 | 16,183 / 11,399 | `00c9aa905497` |
| Qwen3-0.6B (debugging only) | `free-m00` | 367 | 230.4 | 87,179,655 | 179,323 | 0.557 | 0 | 368,071 → 253,348 | 3,813 / 4,190 | 16,311 / 7,621 | `ad0e0bfbce31` |
| Qwen3-0.6B (debugging only) | `beta0-m02` | 232 | 98.8 | 46,102,808 | 81,638 | 0.16 | 0 | 131,723 → 34,758.7 | 3,813 / 4,126 | 16,187 / 11,657 | `77e8de057c97` |
| Qwen3-0.6B (debugging only) | `beta025-m02` | 239 | 99.9 | 46,669,545 | 76,693 | 0.161 | 0 | 153,358 → 54,788.6 | 3,813 / 4,190 | 16,315 / 11,399 | `071979137e52` |
| Qwen3-0.6B (debugging only) | `beta05-m02` | 226 | 92.4 | 46,325,049 | 73,577 | 0.145 | 0 | 208,291 → 106,027 | 3,813 / 4,190 | 16,315 / 11,399 | `905eb8db8d85` |
| Qwen3-0.6B (debugging only) | `beta1-m02` | 212 | 81.1 | 44,603,470 | 67,671 | 0.135 | 0 | 418,195 → 303,941 | 3,813 / 4,170 | 14,131 / 9,383 | `00c9aa905497` |
| Qwen3-0.6B (debugging only) | `beta0-m00` | 277 | 138.2 | 51,854,919 | 108,509 | 0.243 | 0 | 132,780 → 34,585.3 | 3,813 / 4,190 | 16,227 / 7,621 | `d9f068b324b4` |
| Qwen3-0.6B (debugging only) | `beta025-m00` | 300 | 168.4 | 58,264,573 | 140,368 | 0.387 | 0 | 152,689 → 53,551.6 | 3,813 / 4,170 | 16,295 / 7,621 | `0f0878a32391` |
| Qwen3-0.6B (debugging only) | `beta05-m00` | 376 | 232.0 | 67,280,304 | 178,193 | 0.512 | 0 | 202,313 → 99,406.6 | 3,813 / 4,190 | 16,163 / 9,383 | `809b3bdf7717` |
| Qwen3-0.6B (debugging only) | `beta1-m00` | 372 | 229.8 | 87,179,655 | 179,323 | 0.557 | 0 | 368,071 → 253,348 | 3,813 / 4,190 | 17,440 / 12,911 | `ad0e0bfbce31` |

† shared its GPU with another job: its wall time and polled GPU memory are inflated. Summed row loss: the calibration objective summed over every refined row of the run (it depends on β, so compare it only within a β).

Peak memory: `torch.cuda.max_memory_allocated` / `max_memory_reserved` of the quantization process (recorded at exit), and the device memory polled during the run next to the device memory in use before it started. The polled value includes other processes on the same GPU.

## 8. Numerical correctness

The claims of the README's [3.7](../README.md#37-numerical-correctness-and-reproducibility) and the tests that check them are listed there. All of those tests ran on the CPU at the head `64fb53f`: 581 passed and 10 were skipped. The skipped ones are the NCCL variants, which need two CUDA devices: `test_calibration_order_distributed.py` (6) and `test_checkpoint_generations.py` (4); their gloo (CPU) counterparts ran and passed.

**Bit-identical reruns and cross-revision checks.**

| What | Result |
| --- | --- |
| β = 1 research build against the release build, four model × margin cells | identical SHA-256 over every tensor, identical solver totals, window NLL sums equal to the last digit (section 4) |
| Llama-3.1-8B-Instruct, beta-free, margin 0.2, run twice | identical SHA-256 (`044534b2472f…`); wall time 3,547 s and 3,622 s |
| Qwen3.5-35B-A3B, RTN only, `a879a1b` (`rtn`) against the release build (`rtn-prod`) | identical SHA-256 (`e130f390d6bb…`); wall time 929 s and 370 s |
| Llama-3.1-8B-Instruct, RTN only, `a879a1b` (`rtn`) against the release build (`rtn-prod`) | identical SHA-256 (`9a7b47ee8359…`); wall time 107 s and 119 s |
| Qwen3.5-35B-A3B, staged β = 0: `ead2e6b` (`C`) against `62391ea` + β patch (`beta0-m02`) | different checkpoints (held-out PPL 7.3772 and 7.3859); `ead2e6b` stages a sparse-MoE block in four steps, `62391ea` in five; the cause was not isolated |
| Llama-3.1-8B-Instruct, staged β = 0: `ead2e6b` (`C`) against `62391ea` + β patch (`beta0-m02`) | identical SHA-256 (`13c8f375c98d…`) |
| Command-line resume smoke test (Qwen3-0.6B, 64 calibration windows, `--disk-layerwise`) | a run killed after block 10 and continued with `--resume-from` wrote the uninterrupted run's checkpoint (same SHA-256 over all tensors, `1c98e557c5b9…`); a resume with margin 0.0 into the margin-0.2 directory was refused as a different run and changed nothing; the exported checkpoint reloads with `transformers` and gives finite logits |

**Fixed compensation 0.5 against the research build (17 December 2026).** 32 deterministic toy runs (RTN / GPTQ / GPTAQ + ReQuant; dense, sparse-MoE and reversed Qwen3.5-style registration; margins 0.2 and 0.0; `paired` and `none`; float32 and bfloat16; several group sizes; all with `--requant-strategy parallel_greedy`), each in its own process on the CPU: `203ebe7` with `research_beta_sweep.patch` applied and `AQ_RESEARCH_BETA=0.5`, against the fixed-compensation code with the variable unset.

- Integer codes, stored weights, grids, logits and per-solve decisions (768 greedy solves, 74,627 accepted moves, 70,067 changed weights; steps, start and end loss of every solve) identical in all 32 runs. Only the run records differ: the 24 paired runs now report `compensation: 0.5`, and their description says `compensation=0.5 (fixed)`; the 8 `mismatch: none` runs record `compensation: null` and an unchanged description. The refusals of the removed options are identical.
- Against the coefficient-free code (`203ebe7`): the 8 `mismatch: none` runs compute bit-identical results (192 solves, 18,080 accepted moves), the 24 paired runs differ in codes, stored weights, logits and decisions, as the changed objective requires.
- `tests/test_requant_fixed_compensation.py` checks, for residual-sum and paired targets, `cyclic` and `parallel_greedy`, single and shape-batched solves and margins 0.2 and 0.0, that the solver's loss is `(2/n) ||W D + 0.5 (T − W D) − Q D||^2` recomputed from the samples; that the coefficient enters exactly once (a solve at 0.5 equals a solve at 1 fed statistics scaled by hand, bit for bit); that H-only solves do not read it; and that a paired solve refuses to run while `AQ_RESEARCH_BETA` is set.


## 9. Test suite

Full suite on the CPU (`CUDA_VISIBLE_DEVICES` empty) at the head `64fb53f`, Python 3.10.20, PyTorch 2.9.1, Transformers 5.8.1: **1,365 passed, 35 skipped, 16 failed**. The same 16 tests fail on the base `ead2e6b` in the same environment; none of them runs ReQuant's Phase 2.

The fixed-compensation code (17 December 2026), same environment: **1,398 passed, 35 skipped, 16 failed**, the same 16 tests as in the table below (the Q/K-refinement test again with teacher mass `1.0000000298023224`).

| Failing test | Cause |
| --- | --- |
| `test_eval_qa_harness.py`: `test_hf_and_vllm_adapter_agree`, `test_two_replicas_match_one_and_split_every_request`, `test_failures_skips_and_unknown_names_are_covered`, `test_engine_arguments_and_environment_reach_the_engine`, `test_cli_accuracy_only_with_vllm_loads_no_hf_model` | vLLM is not installed; lm-eval's vLLM adapter then fails with `NameError: name 'LLM' is not defined` |
| `test_eval_runner_phases.py::test_cli_speed_uses_the_checkpoints_transforms`; `test_eval_speed_workers.py`: `test_tensor_parallel_replica_matches_the_unsharded_model`, `test_two_tensor_parallel_replicas`, `test_an_explicit_rotate_override_applies_to_every_mode[tensor-parallel]` | Transformers 5.8.1: `DistributedConfig.__init__() got an unexpected keyword argument 'tp_plan'` (tensor-parallel loading) |
| `test_qwen35_mtp_rotation.py`: `test_mtp_alignment_positions_and_cache`, `test_chained_draft_step_and_cache_rollback`, `test_regular_export_reload_keeps_rotated_mtp` | tolerances: largest absolute differences 1.07e-6, 6.6e-7 and 5.7e-6 against 1e-10 / 1e-12 |
| `test_qwen35_mtp_rotation.py`: `test_streaming_rotation_keeps_main_and_mtp_logits`, `test_disk_layerwise_assemble_reload_keeps_rotated_mtp` | main-logit drift 1.07e-5 and 1.91e-5 against 1e-5 |
| `test_qwen35_mtp_rotation.py::test_run_quantization_cli_regular_and_disk_layerwise` | the regular and the disk-layerwise GPTQ + rotation exports of a toy Qwen3.5 model with an MTP head give main logits with relative difference 1.40 (tolerance 1e-3). A real discrepancy in that path, not a tolerance; not fixed here |
| `test_qk_refinement_runner.py::test_refined_checkpoint_changes_only_qk_codes_on_the_grid[alternating-surrogate-guard]` | reported teacher mass `1.0000000298023224 <= 1` fails from float32 rounding (on `ead2e6b` as well). The earlier `main` clamped the reported value (commit `1578444`); this version does not include that commit |


## 10. Reproduction

1. Quantize with the command of [2.2](#22-command) on the coefficient-free code (`62391ea`; the later commits up to `203ebe7` change tests and documentation only), with the research patch and `AQ_RESEARCH_BETA` for the β sweep. The current code computes the β = 0.5 runs directly and refuses to run a paired solve while `AQ_RESEARCH_BETA` is set; apply the patch to `203ebe7` or earlier, not to it.
2. Score each checkpoint window by window with the repository's evaluator functions (`eval.data.get_test_encoding`, `eval.layerwise.get_hidden_states`, `eval.ppl.ppl_from_hidden`): every complete non-overlapping 2,048-token window of the WikiText-2 raw test split, next-token cross-entropy of float32 logits summed in float64 per window. For each split the measurement file also records the evaluator's own perplexity of the same windows (`evaluator_ppl`); it agrees with the window sums to within 6.1e-05 relative (188 split scores).
3. Recompute every table and draw the figures from the measurement file:

   ```bash
   python scripts/experiments/beta_free_analysis.py
   pip install matplotlib && python scripts/experiments/plot_beta_free_results.py
   ```

Checkpoints are not distributed; the measurement file records each checkpoint's SHA-256 over all tensors (`weights_sha256`), so a rerun can be compared with the published one.

## 11. Earlier results in this repository

Results archived in this repository before this study were produced by earlier code (a compensation coefficient, the `surrogate` acceptance rule, block-wide RTN statistics and, for several of them, the `cyclic` strategy), with other calibration sets, rotations and evaluation protocols. They are records, not comparisons with the release, and they are not re-verified here beyond reading the values below from their records.

- [docs/quantization_results.md](quantization_results.md) (2026-11-03): Qwen3.5-35B-A3B and Qwen3.8-27B, GPTQ (+ QuaRot, ClipSearch) with and without ReQuant, full WikiText-2 perplexity and ten-task accuracy, with [source records](results/2026-11-03/README.md).
- `docs/evaluation_results_2026-12-01.md` and `docs/results/2026-12-01/`, archived on the earlier `main` on 2026-12-01 (commit `4b0e02b`): GLA Q/K refinement studies, earlier Llama and Qwen runs and timing notes. They are not part of this version; the commit is kept on the branch `backup/main-before-beta-free-20261217T075537Z`.
- Phase-2 strategy and Q/K refinement studies are described in [qk_attention_objectives.md](qk_attention_objectives.md) and in `scripts/bench_requant_strategies.py`.

**Archived GPTQ + ReQuant pairs.** (All GPTQ / GPTAQ + ReQuant results up to 23 December 2026 were made without the residual sums, today `--requant-reference-scope paired`.) Runs whose configuration files differ only in whether ReQuant ran (ReQuant with β = 0.25, 4 sweeps, 2 candidates, margin 0.2). Smoke tests on tiny settings are left out; apart from them, GPTAQ appears in the archives only with ReQuant, without its own baseline. The commit of each run is not recorded; the evaluation windows differ between archives, so rows are comparable only within themselves.

| Model | Precision | Initializer and settings | Baseline PPL ↓ | ReQuant PPL ↓ | ΔPPL ↓ | Relative Improvement | Evaluation | Records |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3.8-27B | W4A16, per channel, symmetric | GPTQ (act_order off) + QuaRot + ClipSearch; 256 × 1,024 calibration | 7.3071 | 7.2603 | -0.0468 | +0.64% | full WikiText-2 test, 2,048-token windows | [GPTQ](results/2026-11-03/qwen38-27b-gptq-rotate-clip-w4a16-n256-s1024/eval_ppl_20261031T125657Z/quant_results.json), [+ ReQuant](results/2026-11-03/qwen38-27b-gptq-requant-rotate-clip-w4a16-n256-s1024/eval_ppl_20261102T093723Z/quant_results.json) |
| Meta-Llama-3-8B | W4A4, per channel, asymmetric | GPTQ (act_order) + QuaRot + ClipSearch; 512 × 2,048 calibration; ReQuant with `qk_coupled: true` | 7.8587 | 7.3646 | -0.4940 | +6.29% | `wikitext2_ppl_subset` of the run summary | `docs/results/2026-12-01/records/moe-worktree/Meta-Llama-3-8B/w4a4-quarot-gptq-{base,rq}-wikitext2-n512/` |
| Meta-Llama-3-8B | W4A4, per channel, asymmetric | as above, ReQuant with `qk_coupled: false` | 7.8587 | 7.5931 | -0.2656 | +3.38% | `wikitext2_ppl_subset` of the run summary | `…/w4a4-quarot-gptq-{base,rq_noqk}-wikitext2-n512/` |
| Qwen3-8B | W4A16, per channel, asymmetric | GPTQ (act_order) + QuaRot + ClipSearch; 512 × 2,048 calibration | 10.1045 | 10.1363 | +0.0317 (regression) | -0.31% | full WikiText-2 test, 2,048-token windows (`eval/quant_results.json`) | `docs/results/2026-12-01/records/moe-worktree/Qwen3-8B/w4a16-quarot-gptq{,-requant}/` |

The records of the Meta-Llama-3-8B and Qwen3-8B rows are in commit `4b0e02b` (above), not in this version; the Qwen3.8-27B records are linked.

On Qwen3-8B, the earlier ReQuant (β = 0.25) raised perplexity by 0.0317.
