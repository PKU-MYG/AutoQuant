# ReQuant paper reruns on GPU server 124 · Results

**Results snapshot** · 2026-12-17 10:13 UTC (server time) · [Blank workbook](ReQuant_124_Experiment_Tables.md) · [Main tables](#main) · [Verified reference PPL](#quality) · [W4A16 study](#beta)

This is a partial report. Llama-3-8B BF16 has verified corpus metrics. Only six of ten accuracy tasks completed, so the full ACC remains blocked. Unfinished quantized runs have no reported scores.

**Code version.** This protocol uses [`203ebe79`](https://github.com/PKU-MYG/AutoQuant/commit/203ebe79d49a755e8a5166aaaccda647dfd47e6c). The branch subsequently fixed paired Phase 2 compensation at [0.5](https://github.com/PKU-MYG/AutoQuant/blob/61824173abe24ed8c83aefc90d76f8c4fb7a91df/auto_quant/config.py#L130). Keep results from that revision separate. The full-target UR formulas and beta-free rows below describe the pinned study.

**Research question.** How much does revisiting integer codes on a fixed grid improve the quantized model? Measure the contributions of upstream input correction and residual-path correction separately and together. Then measure the effect of refreshing student inputs after each group of upstream updates.

**Study scope.** Use [AutoQuant](https://github.com/PKU-MYG/AutoQuant) at [commit `203ebe79`](https://github.com/PKU-MYG/AutoQuant/commit/203ebe79d49a755e8a5166aaaccda647dfd47e6c) and record any research patches. The production method is **beta-free ReQuant** with `min_gain_eps=0.2`. The tables below use the pinned study protocol. Enter only verified results from fresh runs using the original source weights.

**Calibration for every main comparison, including W4A16.** Use **512 windows × 2,048 tokens = 1,048,576 input tokens per run**. For each model and paired seed, reuse the exact baseline calibration windows in the same order across all matched arms. Record the window and token hashes. Use separate evaluation data and specify the evaluation context length independently.

## How to fill in the tables

| Step | Tables | What to record |
|---|---|---|
| 1 | [Coverage](#coverage) · [Models and revisions](#inventory) | Paths, checksums and availability for 10 source models across 44 model–precision combinations |
| 2 | [Target verification](#targets) · [Run ledger](#runs) | Actual objectives, dependency order, grid, data, code, GPUs, job IDs and logs |
| 3 | [Main results](#main) · [External baselines](#external) | Each initializer alone, shared-input refinement, full ReQuant, independent CDQuant and other baselines |
| 4 | [W3 ablations](#ablations) · [Local diagnostics](#local) | Eight seven-arm comparisons, fixed-input writer tests, gain reversals and error at both residual additions |
| 5 | [Corpus metrics](#quality) · [Ten-task accuracy](#accuracy) · [Time and memory](#cost) | Raw evidence for each run ID before computing summaries |
| 6 | [Paired W3 comparisons](#paired) · [20 W4A16 conditions](#beta) | Paired effects, confidence intervals and agreement between research and production builds |
| 7 | [Paper inventory](#paper) · [Final checks](#handoff) | Links from each original table and figure to the new run IDs, missing results and reproducible exports |

**First entry.** For [Llama-3-8B at W3A16](#m01-w3a16), verify model M01 and register the seeds and run IDs for [all seven arms of A01](#a01). After evaluation, copy the summaries for I, 0 and UR into the three RTN rows of the main table. Keep the other four arms in the ablation table.

**Cell conventions.** Fill every `□` with a measurement, a verified fact or a value calculated from raw data. Use `—` for fields that do not apply. In metric columns, enter `0` only for a measured zero or the KL divergence of a distribution from itself.

**Run status.** Use `PENDING` for queued work, `RUNNING` for active jobs, `VERIFIED` for accepted results, `BLOCKED` for missing prerequisites, `FAILED` for execution errors and `INVALID` for protocol violations. Keep every missing row, record the reason in the [gap log](#gaps) and exclude missing values from averages.

**Assign one run ID to each independent run with one seed.** Several tables may reference the same verified run. In summary rows, list all contributing run IDs or link to the manifest. Use separate tables for each rotation, quantization granularity, evaluation length, KV precision and calibration protocol. Record paired seeds individually before computing means and uncertainty from unrounded values.

<a id="coverage"></a>

## 1. Model and precision coverage

Select a cell to open its main results table. Start with **W3A16 and W3A4 on M01 and M03**, then cover M02, M04, M05 and M06 before completing the remaining combinations. Verify offloading or layer streaming before scheduling large models.

| Model ID | Source model | W3A16 | W3A4 | W4A16 | W4A4 | W2A4 | Total |
|---|---|---|---|---|---|---|---|
| M01 | Llama-3-8B | [M01-W3A16](#m01-w3a16) | [M01-W3A4](#m01-w3a4) | [M01-W4A16](#m01-w4a16) | [M01-W4A4](#m01-w4a4) | [M01-W2A4](#m01-w2a4) | 5 |
| M02 | Llama-3.1-8B-Instruct | [M02-W3A16](#m02-w3a16) | [M02-W3A4](#m02-w3a4) | [M02-W4A16](#m02-w4a16) | [M02-W4A4](#m02-w4a4) | [M02-W2A4](#m02-w2a4) | 5 |
| M03 | Qwen3-8B | [M03-W3A16](#m03-w3a16) | [M03-W3A4](#m03-w3a4) | [M03-W4A16](#m03-w4a16) | [M03-W4A4](#m03-w4a4) | [M03-W2A4](#m03-w2a4) | 5 |
| M04 | Qwen3-14B | [M04-W3A16](#m04-w3a16) | [M04-W3A4](#m04-w3a4) | [M04-W4A16](#m04-w4a16) | [M04-W4A4](#m04-w4a4) | [M04-W2A4](#m04-w2a4) | 5 |
| M05 | Qwen3.5-35B-A3B | [M05-W3A16](#m05-w3a16) | [M05-W3A4](#m05-w3a4) | [M05-W4A16](#m05-w4a16) | [M05-W4A4](#m05-w4a4) | [M05-W2A4](#m05-w2a4) | 5 |
| M06 | Qwen4-35B-A3B | [M06-W3A16](#m06-w3a16) | [M06-W3A4](#m06-w3a4) | [M06-W4A16](#m06-w4a16) | [M06-W4A4](#m06-w4a4) | [M06-W2A4](#m06-w2a4) | 5 |
| M07 | Qwen3.8-27B | [M07-W3A16](#m07-w3a16) | [M07-W3A4](#m07-w3a4) | [M07-W4A16](#m07-w4a16) | [M07-W4A4](#m07-w4a4) | — | 4 |
| M08 | Llama-2-7B | [M08-W3A16](#m08-w3a16) | [M08-W3A4](#m08-w3a4) | [M08-W4A16](#m08-w4a16) | [M08-W4A4](#m08-w4a4) | — | 4 |
| M09 | Llama-3-70B | [M09-W3A16](#m09-w3a16) | [M09-W3A4](#m09-w3a4) | [M09-W4A16](#m09-w4a16) | [M09-W4A4](#m09-w4a4) | — | 4 |
| M10 | Qwen3-235B-A22B | [M10-W3A16](#m10-w3a16) | — | [M10-W4A16](#m10-w4a16) | — | — | 2 |
| Total | 10 models | 10 | 9 | 10 | 9 | 6 | **44** |

**Counting runs.** Each of the 44 model–precision combinations has 14 rows. These cover one full-precision reference, three conditions for each of four initializers and one independent CDQuant run. Reuse a BF16 reference only when the evaluation settings match exactly. The number of GPU jobs depends on rotations, granularity, seeds, additional baselines and diagnostics.

For each fixed rotation, granularity and KV configuration, the main W3 ablation requires **at least 168 results** across 2 models × 2 precisions × 2 initializers × 7 arms × at least 3 paired seeds. Run identical conditions once and reuse their IDs. The separate W4A16 study has 20 conditions.

<a id="inventory"></a>

## 2. Source checkpoints and environment

### 2.1 Model inventory · `model_inventory.csv`

Search the study host’s model directories and local Hugging Face snapshots. Use read-only discovery. Check `config.json`, tokenizer files, the weight index and every shard. Inspect `text_config` for multimodal models. Record the source, original dtype, base or instruct variant, architecture and model size.

For missing models, list the paths searched, mark the affected rows as blocked and continue with available models. Do not download weights, substitute variants, move shared files or reuse quantized exports. Verify [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and Qwen3.5-35B-A3B separately. The names below identify requested checkpoints. Availability remains unverified until the inventory is complete.

| ID | Requested model | Checkpoint directory | Revision or SHA-256 | Architecture, size, variant | Source dtype | Tokenizer and shards found / expected | Status | Paths checked or blocker |
|---|---|---|---|---|---|---|---|---|
| M01 | Llama-3-8B | `Meta-Llama-3-8B` | `cfg:2430cee764b6` · `idx:146776fce3f6` · `tok:e134af98b985` | LlamaForCausalLM (llama, L=32, H=4096, Base) | cfg=bfloat16, tensor=BF16 | 3 tok (tokenizer.json,tokenizer_config.json,special_tokens_map.json); 4/4 shards (14.96 GiB) | **VERIFIED** | Verified unquantized source (quantization_config=None) |
| M02 | Llama-3.1-8B-Instruct | `Meta-Llama-3.1-8B-Instruct` | `cfg:29e4c210b0d6` · `idx:146776fce3f6` · `tok:79e3e522635f` | LlamaForCausalLM (llama, L=32, H=4096, Instruct) | cfg=bfloat16, tensor=BF16 | 3 tok (tokenizer.json,tokenizer_config.json,special_tokens_map.json); 4/4 shards (14.96 GiB) | **VERIFIED** | Verified unquantized source (quantization_config=None) |
| M03 | Qwen3-8B | `Qwen3-8B` | `cfg:f7c4eadfbbf5` · `idx:f9fdbcb91c23` · `tok:aeb13307a71a` | Qwen3ForCausalLM (qwen3, L=36, H=4096, Base/Thinking) | cfg=bfloat16, tensor=BF16 | 4 tok (tokenizer.json,tokenizer_config.json,vocab.json,merges.txt); 5/5 shards (15.26 GiB) | **VERIFIED** | Verified unquantized source (quantization_config=None) |
| M04 | Qwen3-14B | `Qwen3-14B` | `cfg:e73c3664ca09` · `idx:62d7ad35757b` · `tok:aeb13307a71a` | Qwen3ForCausalLM (qwen3, L=40, H=5120, Base/Thinking) | cfg=bfloat16, tensor=BF16 | 4 tok (tokenizer.json,tokenizer_config.json,vocab.json,merges.txt); 8/8 shards (27.51 GiB) | **VERIFIED** | Verified unquantized source (quantization_config=None) |
| M05 | Qwen3.5-35B-A3B | `Qwen3.5-35B-A3B` | `cfg:5e4d7f74fec2` · `idx:d8d0b7ca4e61` · `tok:5f9e4d4901a9` | Qwen3_5MoeForConditionalGeneration (qwen3_5_moe_text, L=40, H=2048, 256E top-8, Multimodal MoE (text_config)) | cfg=bfloat16, tensor=BF16 | 4 tok (tokenizer.json,tokenizer_config.json,vocab.json,merges.txt); 14/14 shards (66.97 GiB) | **VERIFIED** | Verified unquantized source (quantization_config=None) |
| M06 | Qwen4-35B-A3B | `—` | — | — | — | 0 / expected | **BLOCKED** | Checkpoint unavailable in the local model directories and snapshot caches. |
| M07 | Qwen3.8-27B | `Qwen3.8-27B` | `cfg:191e0af23210` · `idx:770420940766` · `tok:0997f410c57a` | Qwen3_5ForConditionalGeneration (qwen3_5_text, L=64, H=5120, Multimodal Dense (text_config)) | cfg=bfloat16, tensor=BF16 | 4 tok (tokenizer.json,tokenizer_config.json,vocab.json,merges.txt); 18/18 shards (51.75 GiB) | **VERIFIED** | Verified unquantized source (quantization_config=None) |
| M08 | Llama-2-7B | `llama-2-7b-hf` | `cfg:57fd56e168ab` · `idx:a3597c838ba2` · `tok:bcd04f0eadf9` | LlamaForCausalLM (llama, L=32, H=4096, Base) | cfg=bfloat16, tensor=torch.bfloat16 | 4 tok (tokenizer.json,tokenizer_config.json,tokenizer.model,special_tokens_map.json); 3/3 shards (12.55 GiB) | **VERIFIED** | Verified unquantized source (quantization_config=None) |
| M09 | Llama-3-70B | `Meta-Llama-3-70B` | `cfg:c3e3c787cf77` · `idx:2abe0910e237` · `tok:e134af98b985` | LlamaForCausalLM (llama, L=80, H=8192, Base) | cfg=bfloat16, tensor=BF16 | 3 tok (tokenizer.json,tokenizer_config.json,special_tokens_map.json); 30/30 shards (131.42 GiB) | **VERIFIED** | Verified unquantized source (quantization_config=None) |
| M10 | Qwen3-235B-A22B | `—` | — | — | — | 0 / expected | **BLOCKED** | Checkpoint unavailable in the local model directories and snapshot caches. |

### 2.2 Code, data and compute resources

| Item | Required setup | Observed value or evidence path |
|---|---|---|
| Repository | `origin/main` of `https://github.com/PKU-MYG/AutoQuant.git` | Remote URL `https://github.com/PKU-MYG/AutoQuant.git` · Current tip `203ebe79d49a755e8a5166aaaccda647dfd47e6c` |
| Pinned revision | `203ebe79d49a755e8a5166aaaccda647dfd47e6c` | In main history `true` (`HEAD == origin/main`) · Runtime HEAD `203ebe79d49a755e8a5166aaaccda647dfd47e6c` · Tree `d48d2c7552313a5020a2ae2c8cada9bfca368d3f` |
| Isolated checkout | Use a clean tree and verify `auto_quant.__file__` in the running process | Checkout `AutoQuant-prod` · Git status `clean` · Import path `AutoQuant-prod/auto_quant/__init__.py` |
| Research patches | Keep the original build as a control. Test and freeze each added path | (1) `AutoQuant-203ebe79-ablation` (7-arm W3 ablations `U,R,S-U,S-UR` + GPTQ/GPTAQ `UR`): parent `203ebe79` · Diff SHA-256 `ed17380aab530107cecc2a528ca14118a9ea247116942d07537d190dd8a5e4c8` · 16/16 CPU arm/parity checks passed. (2) `AutoQuant-beta-patch` (`docs/assets/experiments/research_beta_sweep.patch` for Section 10): parent `203ebe79` · Diff SHA-256 `db60c90f7d6f8bfb7a6863496c6d7aa1ec8293c7c8ca0b124be4b5af6d2a4d44` · 18/18 float64 checks passed. |
| Environment | Record Python, PyTorch, Transformers, vLLM, CUDA and driver versions | Quant env: Python `3.10.20`, PyTorch `2.9.1+cu128` (CUDA `12.8`), Transformers `5.8.1`, Safetensors `0.7.0`, Datasets `3.6.0`, Triton `3.5.1`. vLLM env: Python `3.12.15`, PyTorch `2.13.0+cu129`, vLLM `0.31.0`, lm-eval `0.4.13`, Transformers `5.17.0`. Driver `550.54.14`. Manifest `manifests/env_manifest.json` (SHA-256 `0de402d494ce5fca`). |
| Host and resources | Use at most four verified idle GPUs across the study. | 8 × RTX 4090, 24 GiB each · 1 TiB host RAM · Four-GPU study limit |
| Data | Record revisions, splits and window hashes for calibration, validation and independent evaluation | Canonical `512 × 2,048 = 1,048,576` WikiText-2 `train` caches (14 caches) in `manifests/data_manifest.json`; disjoint `validation` & `test` splits (`wikitext2`, `ultrachat_2k`, `numinamath`) + 10 local HF lm-eval datasets. |
| Output protection | Use fresh directories and preserve the source models, checkpoints and reports | Run root `study root`, checkpoints `checkpoints`, ledger `run_ledger.csv`, resumable dispatcher `scripts/study_dispatcher.py`. |

Keep the pinned revision fixed if main advances. Record incompatible history and isolate affected results. Exclude `65ee3a0`, older main revisions, backup branches and stale server checkouts from the primary study. Do not modify remote branches, push changes or close pull requests during these reruns.

<a id="targets"></a>

## 3. Verify the objective at each projection

Let $W$ denote the original weight and $Q$ the decoded weight on the fixed grid. $X_f$ is the original teacher input. $X_q$ is the live student input after committing the upstream updates. The pair $S_f,S_q$ denotes the teacher and student skip tensors, respectively. $Y_f$ is the teacher output after residual addition. With tokens as columns, define

$$
B=WX_q,\qquad U=W(X_f-X_q),\qquad R=S_f-S_q.
$$

The student projection produces $QX_q$. For a bias-free projection that writes directly into a residual addition, the full target is $Y_f-S_q=B+U+R$. Internal projections have no skip term. Keep the scales, zero points, group indices and integer code bounds fixed during refinement.

| ID | Method | Input correction U | Skip correction R | Fixed-grid refinement | Internal target | Verified writer target |
|---|---|:---:|:---:|:---:|---|---|
| I | Initializer only | — | — | No | — | — |
| 0 | Shared-input control, matched β=0, CDQuant-style | Off | Off | Yes | B | B |
| U | Paired branch refinement | On | Off | Yes | B+U | B+U |
| R | Skip-only correction, research control | Off | On | Yes | B | B+R |
| UR | **Full ReQuant, beta-free** | On | On | Yes | B+U | B+U+R |

For target $T$, the reconstruction loss is $\|T-QX_q\|_F^2$. The shared-input control minimizes $\|(W-Q)X_q\|_F^2$. Paired internal projections minimize $\|WX_f-QX_q\|_F^2$. Verified direct writers minimize $\|Y_f-S_q-QX_q\|_F^2$. Record the normalization used by the implementation and apply it consistently before and after each update.

**When to use UR.** Verify all three conditions before labeling a run as full ReQuant. The grid must stay fixed, eligible internal projections must use paired inputs, and verified residual writers must target the output after addition. Observing the live student input alone does not establish an explicit $U$ correction. Use U for paired branch targets without skip correction. Arm 0 still optimizes integer codes. Give independent CDQuant its own row using its native settings.

### 3.1 Check the implementation by model family and initializer

Inspect `auto_quant/config.py`, `auto_quant/calibration/driver.py`, `auto_quant/calibration/residual_targets.py` and `auto_quant/kernels/requant.py`. Copy this table for each model family. Count projection sites and save per-layer details so that every fallback can be traced.

| Initializer | What to check | Model and build ID | Paired internal sites observed / expected | Residual writers observed / expected | Routed H-only sites | Zero-hit / skipped / unexpected fallback | Actual arm and log |
|---|---|---|---:|---:|---:|---|---|
| RTN | Staged capture, original teacher stream and writes after each group | M01 (`Llama-3-8B`, 32L) & M03 (`Qwen3-8B`, 36L) · `prod-203ebe79` | M01: `160 / 160`; M03: `180 / 180` | M01: `64 / 64`; M03: `72 / 72` (`o_proj`, `down_proj` probed & verified) | `0` (dense) | `0 / 0 / 0` (4 dependency stages/block verified) | **`UR`** (native beta-free ReQuant) · `manifests/target_verification_M01_M03.json` |
| AWQ | Confirm that AWQ preprocessing, grid construction and refinement all ran | M01–M10 · `prod-203ebe79` | `0 / expected` | `0 / expected` | `0` | `--awq`, `--awq-duo-scaling`, `--awq-n-grid` exist only as unused argparse flags in `scripts/run_quantization.py:289-301`; no AWQ implementation exists in `auto_quant/` | **`BLOCKED`** in `prod-203ebe79` (no AWQ backend; not substituted) |
| GPTQ | Check whether writers still use only paired branch targets | M01 & M03 · `prod-203ebe79` vs `ablation-203ebe79` (`ed17380a`) | `prod`: M01 `224 / 160` (all paired); `ablation`: `160 / 160` | `prod`: **`0 / 64`** (writers use paired `B+U` only); `ablation`: **`64 / 64`** (M03 `72 / 72`) | `0` (dense) | `0 / 0 / 0`; `prod-203ebe79` labeled Arm **`U`**; true **`UR`** runs via tested `ablation-203ebe79` | `prod`: **`U`**; `ablation`: **`UR`** (`manifests/ablation_patch_203ebe79.diff`) |
| GPTAQ | Preserve the initializer's α and independently verify the Phase 2 writer target | M01 & M03 · `prod-203ebe79` vs `ablation-203ebe79` (`ed17380a`) | Same as GPTQ (Phase-1 preserves `alpha=0.25`) | `prod`: **`0 / 64`**; `ablation`: **`64 / 64`** (M03 `72 / 72`) | `0` (dense) | Phase-1 `alpha=0.25` preserved; `prod` writers are paired-only (`U`), `ablation` adds verified `ResidualTargets` (`UR`) | `prod`: **`U`**; `ablation`: **`UR`** |

- For live capture, commit and synchronize each dependency group before recollecting inputs. For Llama, use Q/K/V → attention output → gate/up → down. Check the execution order of Qwen3.5 linear attention and inspect Qwen4 independently. Pass the final block output to the next block.
- Use the original weights and the same incoming teacher states for every teacher replay. Check tokens, masks, positions, cache state, online rotations and activation quantization. Advance each persistent stream once per block.
- For a gated shared expert, use the student's gated features. Subtract the live routed output sum and any applicable bias from the target. Account for gates, biases and frozen parallel branches exactly once. Keep routed experts H-only. Never pair independently routed tokens by position. Preserve the initializer state for experts with no global hits.
- If a path is missing, label the original build by its actual behavior. Give the tested patch a distinct build ID. Keep UR pending or blocked until all checks pass. Report research β, stale inputs and alternative routing policies separately.

### 3.2 Verify representative layers for each target type

| Run ID / layer / module | Actual target / stage | Valid tokens / pairing hash | Max difference between pre-hook and independent replay | Grid hashes before / after | Predicted gain | Direct gain | Tolerance / pass | Forward difference after export and reload |
|---|---|---|---:|---|---:|---:|---|---:|
| `M01-verify-203ebe79` / L1 / `self_attn.q_proj` | `internal_paired_B+U` | `4096` | `0.0` (exact pre-hook replay) | scale `6cf15abb7cafdcb2`/`6cf15abb7cafdcb2`, zero `3b6a07d0d404fab4`/`3b6a07d0d404fab4` (unchanged=True) | `192.081223` | `192.080735` | rel_diff=`2.54e-06` (<`1e-2`) · **PASS** | Pending full-model export check |
| `M01-verify-203ebe79` / L1 / `self_attn.o_proj` | `attn_writer_residual_B+U+R` | `4096` | `0.0` (exact pre-hook replay) | scale `8697baca349e373b`/`8697baca349e373b`, zero `3b6a07d0d404fab4`/`3b6a07d0d404fab4` (unchanged=True) | `0.389955` | `0.389953` | rel_diff=`4.33e-06` (<`1e-2`) · **PASS** | Pending full-model export check |
| `M01-verify-203ebe79` / L1 / `mlp.down_proj` | `ffn_writer_residual_B+U+R` | `4096` | `0.0` (exact pre-hook replay) | scale `106a606a41d4449e`/`106a606a41d4449e`, zero `bc3404a6147c932d`/`bc3404a6147c932d` (unchanged=True) | `1.781109` | `1.781104` | rel_diff=`2.72e-06` (<`1e-2`) · **PASS** | Pending full-model export check |
| `M03-verify-203ebe79` / L1 / `self_attn.q_proj` | `internal_paired_B+U` | `4096` | `0.0` (exact pre-hook replay) | scale `01b8b5731abf9bbf`/`01b8b5731abf9bbf`, zero `3b6a07d0d404fab4`/`3b6a07d0d404fab4` (unchanged=True) | `1.450052` | `1.450050` | rel_diff=`1.92e-06` (<`1e-2`) · **PASS** | Pending full-model export check |
| `M03-verify-203ebe79` / L1 / `self_attn.o_proj` | `attn_writer_residual_B+U+R` | `4096` | `0.0` (exact pre-hook replay) | scale `79502219717d511f`/`79502219717d511f`, zero `3b6a07d0d404fab4`/`3b6a07d0d404fab4` (unchanged=True) | `7.674360` | `7.674336` | rel_diff=`3.21e-06` (<`1e-2`) · **PASS** | Pending full-model export check |
| `M03-verify-203ebe79` / L1 / `mlp.down_proj` | `ffn_writer_residual_B+U+R` | `4096` | `0.0` (exact pre-hook replay) | scale `108cc7300401c79e`/`108cc7300401c79e`, zero `46b23b74b0d43199`/`46b23b74b0d43199` (unchanged=True) | `19.489164` | `19.489132` | rel_diff=`1.67e-06` (<`1e-2`) · **PASS** | Pending full-model export check |
| M05 (`Qwen3.5-35B-A3B`) / MoE routed expert | Routed H-only (`B`) | Pending M05 run | □ | □ | □ | □ | PENDING | □ |

Recompute gain as loss before the update minus loss afterward, using the same operands, normalization and actual storage dtype. Include the full row-loss constant when the exact margin applies. Record finite-precision differences between the observed teacher sum and its affine expansion separately. Retain raw scores, the rationale for tolerances and the logit comparison for the exported model.

<a id="runs"></a>

## 4. Run ledger and calibration protocol

Record the job ID, GPU assignment and log path after launch. Give each run a unique ID such as `M01-W3A16-RTN-UR-rotID-gridID-sID-r01`. For a retry, assign a new attempt ID and link the original record. Before resuming, verify the code, objective, data, grid and completed layers.

The public ledger omits process IDs, local paths and GPU identifiers. Status reflects the snapshot time. Corpus metrics and ten-task ACC are verified separately.

| Run ID | Group | Seed | Build | Start UTC | End UTC | Phase | Status | Evidence |
|---|---|---|---|---|---|---|---|---|
| `M01-BF16-REF` | M01-REF | 0 | `203ebe79` | 2026-12-17T09:22:08Z | 2026-12-17T09:22:14Z | EVAL_CORPUS | FAILED | No aggregate reported |
| `M01-BF16-REF-r02` | M01-REF | 0 | `203ebe79` | 2026-12-17T09:24:26Z | 2026-12-17T09:25:13Z | EVAL_CORPUS | FAILED | No aggregate reported |
| `M01-W3A16-RTN-UR-norot-symG128-s0-r01` | A01 | 0 | Excluded | 2026-12-17T09:31:15Z | 2026-12-17T09:43:05Z | QUANT | INVALID | Excluded, wrong revision |
| `M03-W3A16-RTN-UR-norot-symG128-s0-r01` | A05 | 0 | Excluded | 2026-12-17T09:31:15Z | 2026-12-17T09:43:05Z | QUANT | INVALID | Excluded, wrong revision |
| `M01-W3A16-RTN-0-norot-symG128-s0-r01` | A01 | 0 | Excluded | 2026-12-17T09:31:17Z | 2026-12-17T09:43:05Z | QUANT | INVALID | Excluded, wrong revision |
| `M01-W3A4-RTN-UR-norot-symG128-s0-r01` | A03 | 0 | Excluded | 2026-12-17T09:31:17Z | 2026-12-17T09:43:05Z | QUANT | INVALID | Excluded, wrong revision |
| `M01-W3A16-RTN-UR-norot-symG128-s0-r02` | A01 | 0 | `203ebe79` | 2026-12-17T09:43:12Z | 2026-12-17T09:55:33Z | QUANT | FAILED | No aggregate reported |
| `M03-W3A16-RTN-UR-norot-symG128-s0-r02` | A05 | 0 | `203ebe79` | 2026-12-17T09:43:14Z | — | QUANT | RUNNING | Pending verification |
| `M01-BF16-REF-r03` | M01-REF | 0 | `203ebe79` | 2026-12-17T09:43:14Z | 2026-12-17T10:00:20Z | DONE | VERIFIED (PPL) · BLOCKED (ACC) | [PPL](#quality) · [Partial QA](#accuracy) |
| `M01-W3A4-RTN-UR-norot-symG128-s0-r02` | A03 | 0 | `203ebe79` | 2026-12-17T09:43:16Z | — | QUANT | RUNNING | Pending verification |
| `M03-BF16-REF-r01` | M03-REF | 0 | `203ebe79` | 2026-12-17T09:55:50Z | 2026-12-17T10:06:35Z | EVAL_VLLM_QA | FAILED | No aggregate reported |
| `M01-W3A16-RTN-I-norot-symG128-s0-r01` | A01 | 0 | `203ebe79` | 2026-12-17T10:00:31Z | — | EVAL_VLLM_QA | RUNNING | Pending verification |

### Configuration for each run ID

| Category | Required fields |
|---|---|
| Identity | Run ID □ · Matched group ID □ · Parent or retry ID □ · Full command and config □ |
| Model | Model ID □ · Source weight and tokenizer hashes □ · Compute and storage dtypes □ · Output checkpoint hash □ |
| Calibration | Corpus and split □ · Planned 512 × 2,048 · Actual windows / window length □ · Input tokens / valid tokens □ · Ordered token hash □ |
| Quantization | W/A/K/V bits □ · Symmetry □ · Weight and activation scale granularity □ · Zero points □ · Outlier policy □ · Exempt layers □ |
| Transforms | Rotation or none □ · Rotation seed and hash □ · Clipping or search □ · Online operators □ |
| Initializer | RTN/AWQ/GPTQ/GPTAQ □ · Act-order □ · Block size □ · Damping □ · α if applicable □ |
| Grid provenance | Frozen checkpoint or per-layer recalibration □ · Initial code, scale, zero and g_idx hashes □ · Later grid differences □ |
| Refinement | Actual arm □ · Capture stages and order □ · Solver □ · Candidate radius □ · Maximum steps per row □ · Margin formula and eps □ |
| Evaluation | Dataset, split and token hash □ · Context / stride □ · Evaluator and version □ · Reference run ID □ · vLLM import check □ |
| Evidence | Per-window NLL and KL □ · Per-item predictions □ · Layer statistics □ · Timeline □ · Device peaks □ · Acceptance or blocker □ |

### Common calibration budget

| Protocol | Calibration data per run | Other settings to record |
|---|---|---|
| P · Paper reruns and matched baselines | 512 × 2,048 | Record the original seeds, rotations, granularity and evaluation lengths for each table |
| A · W3 ablations | 512 × 2,048, identical tokens within each paired comparison | s1=`0`, s2=`42`, s3=`20261215` (frozen prior to inspecting outcomes, with canonical `512 × 2,048` caches in `manifests/data_manifest.json`). Match activation and KV precision, rotation and search budget within each precision |
| B · W4A16 study | 512 × 2,048, seed 20261215 | RTN, symmetric G128, radius 2, at most 4d steps per row. See Section 10 |

Verify **512 complete calibration windows of 2,048 tokens each** before accepting a matched run. Compare the ordered token hash against the baseline for the same model and seed. Record any protocol deviations separately, including native settings used for independent external baselines and the dedicated calibration-size ablation. The evaluation target count depends on the evaluation split, context length and masking.

Use the beta-free build, the original step budget and `min_gain_eps=0.2` for the primary study. Verify `parallel_greedy` explicitly and log the actual solver. Track coordinate-order replications, coefficient sweeps and margin changes as separate research conditions. Match the starting model, quantization rules, rotation, calibration, candidate radius, budget and margin. If propagating each arm's own state changes a later initializer, record where the first difference appears and its magnitude.

<a id="main"></a>

## 5. Main results for 44 model–precision combinations

Expand and copy the relevant table for each **model × precision × rotation × granularity**. Separate KV settings and evaluation context lengths. Report WikiText-2 PPL and KL here and use Section 8 for other corpora. Lower PPL and KL are better. Higher ACC is better. Record end-to-end quantization time in seconds, excluding evaluation. Give the mean across seeds with uncertainty or link to the detailed results. For a single run, report its value and n=1.

- `I` is the initializer alone. `0` is its matched CDQuant-style shared-input control. `UR` is the production method verified in Section 3. Use a separate row for native CDQuant.
- The reference KL values of zero apply only to the BF16 reference compared with itself. Evaluate BF16 accuracy through vLLM as well. Document any conversion from the original source dtype.
- Append applicable [external baselines](#external) under the same protocol. Explain every unsupported or inapplicable combination.

### M01 · Llama-3-8B

[BF16 reference](#quality) · WikiText-2 test PPL **6.138197** at 2,048 tokens · Ten-task ACC **BLOCKED**. Reuse this baseline only for matching evaluation protocols.

<a id="m01-w3a16"></a>

<details>
<summary>M01-W3A16 · Llama-3-8B · W3A16 · Expand 14 result rows</summary>

**Llama-3-8B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m01-w3a4"></a>

<details>
<summary>M01-W3A4 · Llama-3-8B · W3A4 · Expand 14 result rows</summary>

**Llama-3-8B · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m01-w4a16"></a>

<details>
<summary>M01-W4A16 · Llama-3-8B · W4A16 · Expand 14 result rows</summary>

**Llama-3-8B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m01-w4a4"></a>

<details>
<summary>M01-W4A4 · Llama-3-8B · W4A4 · Expand 14 result rows</summary>

**Llama-3-8B · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m01-w2a4"></a>

<details>
<summary>M01-W2A4 · Llama-3-8B · W2A4 · Expand 14 result rows</summary>

**Llama-3-8B · W2A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M02 · Llama-3.1-8B-Instruct

<a id="m02-w3a16"></a>

<details>
<summary>M02-W3A16 · Llama-3.1-8B-Instruct · W3A16 · Expand 14 result rows</summary>

**Llama-3.1-8B-Instruct · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m02-w3a4"></a>

<details>
<summary>M02-W3A4 · Llama-3.1-8B-Instruct · W3A4 · Expand 14 result rows</summary>

**Llama-3.1-8B-Instruct · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m02-w4a16"></a>

<details>
<summary>M02-W4A16 · Llama-3.1-8B-Instruct · W4A16 · Expand 14 result rows</summary>

**Llama-3.1-8B-Instruct · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m02-w4a4"></a>

<details>
<summary>M02-W4A4 · Llama-3.1-8B-Instruct · W4A4 · Expand 14 result rows</summary>

**Llama-3.1-8B-Instruct · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m02-w2a4"></a>

<details>
<summary>M02-W2A4 · Llama-3.1-8B-Instruct · W2A4 · Expand 14 result rows</summary>

**Llama-3.1-8B-Instruct · W2A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M03 · Qwen3-8B

<a id="m03-w3a16"></a>

<details>
<summary>M03-W3A16 · Qwen3-8B · W3A16 · Expand 14 result rows</summary>

**Qwen3-8B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m03-w3a4"></a>

<details>
<summary>M03-W3A4 · Qwen3-8B · W3A4 · Expand 14 result rows</summary>

**Qwen3-8B · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m03-w4a16"></a>

<details>
<summary>M03-W4A16 · Qwen3-8B · W4A16 · Expand 14 result rows</summary>

**Qwen3-8B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m03-w4a4"></a>

<details>
<summary>M03-W4A4 · Qwen3-8B · W4A4 · Expand 14 result rows</summary>

**Qwen3-8B · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m03-w2a4"></a>

<details>
<summary>M03-W2A4 · Qwen3-8B · W2A4 · Expand 14 result rows</summary>

**Qwen3-8B · W2A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M04 · Qwen3-14B

<a id="m04-w3a16"></a>

<details>
<summary>M04-W3A16 · Qwen3-14B · W3A16 · Expand 14 result rows</summary>

**Qwen3-14B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m04-w3a4"></a>

<details>
<summary>M04-W3A4 · Qwen3-14B · W3A4 · Expand 14 result rows</summary>

**Qwen3-14B · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m04-w4a16"></a>

<details>
<summary>M04-W4A16 · Qwen3-14B · W4A16 · Expand 14 result rows</summary>

**Qwen3-14B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m04-w4a4"></a>

<details>
<summary>M04-W4A4 · Qwen3-14B · W4A4 · Expand 14 result rows</summary>

**Qwen3-14B · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m04-w2a4"></a>

<details>
<summary>M04-W2A4 · Qwen3-14B · W2A4 · Expand 14 result rows</summary>

**Qwen3-14B · W2A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M05 · Qwen3.5-35B-A3B

<a id="m05-w3a16"></a>

<details>
<summary>M05-W3A16 · Qwen3.5-35B-A3B · W3A16 · Expand 14 result rows</summary>

**Qwen3.5-35B-A3B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m05-w3a4"></a>

<details>
<summary>M05-W3A4 · Qwen3.5-35B-A3B · W3A4 · Expand 14 result rows</summary>

**Qwen3.5-35B-A3B · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m05-w4a16"></a>

<details>
<summary>M05-W4A16 · Qwen3.5-35B-A3B · W4A16 · Expand 14 result rows</summary>

**Qwen3.5-35B-A3B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m05-w4a4"></a>

<details>
<summary>M05-W4A4 · Qwen3.5-35B-A3B · W4A4 · Expand 14 result rows</summary>

**Qwen3.5-35B-A3B · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m05-w2a4"></a>

<details>
<summary>M05-W2A4 · Qwen3.5-35B-A3B · W2A4 · Expand 14 result rows</summary>

**Qwen3.5-35B-A3B · W2A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M06 · Qwen4-35B-A3B

<a id="m06-w3a16"></a>

<details>
<summary>M06-W3A16 · Qwen4-35B-A3B · W3A16 · Expand 14 result rows</summary>

**Qwen4-35B-A3B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m06-w3a4"></a>

<details>
<summary>M06-W3A4 · Qwen4-35B-A3B · W3A4 · Expand 14 result rows</summary>

**Qwen4-35B-A3B · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m06-w4a16"></a>

<details>
<summary>M06-W4A16 · Qwen4-35B-A3B · W4A16 · Expand 14 result rows</summary>

**Qwen4-35B-A3B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m06-w4a4"></a>

<details>
<summary>M06-W4A4 · Qwen4-35B-A3B · W4A4 · Expand 14 result rows</summary>

**Qwen4-35B-A3B · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m06-w2a4"></a>

<details>
<summary>M06-W2A4 · Qwen4-35B-A3B · W2A4 · Expand 14 result rows</summary>

**Qwen4-35B-A3B · W2A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M07 · Qwen3.8-27B

<a id="m07-w3a16"></a>

<details>
<summary>M07-W3A16 · Qwen3.8-27B · W3A16 · Expand 14 result rows</summary>

**Qwen3.8-27B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m07-w3a4"></a>

<details>
<summary>M07-W3A4 · Qwen3.8-27B · W3A4 · Expand 14 result rows</summary>

**Qwen3.8-27B · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m07-w4a16"></a>

<details>
<summary>M07-W4A16 · Qwen3.8-27B · W4A16 · Expand 14 result rows</summary>

**Qwen3.8-27B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m07-w4a4"></a>

<details>
<summary>M07-W4A4 · Qwen3.8-27B · W4A4 · Expand 14 result rows</summary>

**Qwen3.8-27B · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M08 · Llama-2-7B

<a id="m08-w3a16"></a>

<details>
<summary>M08-W3A16 · Llama-2-7B · W3A16 · Expand 14 result rows</summary>

**Llama-2-7B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m08-w3a4"></a>

<details>
<summary>M08-W3A4 · Llama-2-7B · W3A4 · Expand 14 result rows</summary>

**Llama-2-7B · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m08-w4a16"></a>

<details>
<summary>M08-W4A16 · Llama-2-7B · W4A16 · Expand 14 result rows</summary>

**Llama-2-7B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m08-w4a4"></a>

<details>
<summary>M08-W4A4 · Llama-2-7B · W4A4 · Expand 14 result rows</summary>

**Llama-2-7B · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M09 · Llama-3-70B

<a id="m09-w3a16"></a>

<details>
<summary>M09-W3A16 · Llama-3-70B · W3A16 · Expand 14 result rows</summary>

**Llama-3-70B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m09-w3a4"></a>

<details>
<summary>M09-W3A4 · Llama-3-70B · W3A4 · Expand 14 result rows</summary>

**Llama-3-70B · W3A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m09-w4a16"></a>

<details>
<summary>M09-W4A16 · Llama-3-70B · W4A16 · Expand 14 result rows</summary>

**Llama-3-70B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m09-w4a4"></a>

<details>
<summary>M09-W4A4 · Llama-3-70B · W4A4 · Expand 14 result rows</summary>

**Llama-3-70B · W4A4** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

### M10 · Qwen3-235B-A22B

<a id="m10-w3a16"></a>

<details>
<summary>M10-W3A16 · Qwen3-235B-A22B · W3A16 · Expand 14 result rows</summary>

**Qwen3-235B-A22B · W3A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="m10-w4a16"></a>

<details>
<summary>M10-W4A16 · Qwen3-235B-A22B · W4A16 · Expand 14 result rows</summary>

**Qwen3-235B-A22B · W4A16** · Protocol □ · Calibration 512 × 2,048 · Rotation / seed □ · Granularity / symmetry □ · Actual A / KV precision □ · Outliers / exemptions □ · Evaluation context □ · Sample count □ · Seeds □

| Initializer | Refinement / method | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | ACC % ↑ | Total quant. (s) ↓ | Refinement (s) ↓ | Run IDs / status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BF16 | Reference | □ | 0 | 0 | □ | — | — | □ |
| RTN | I · None | □ | □ | □ | □ | □ | — | □ |
| RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| RTN | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| AWQ | I · None | □ | □ | □ | □ | □ | — | □ |
| AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| AWQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | I · None | □ | □ | □ | □ | □ | — | □ |
| GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ | □ |
| GPTAQ | UR · ReQuant | □ | □ | □ | □ | □ | □ | □ |
| Native settings | Independent CDQuant | □ | □ | □ | □ | □ | □ | □ |

</details>

[Back to the coverage matrix](#coverage)

<a id="external"></a>

## 5.1 Independent CDQuant and external baselines

Copy this table for each model, precision, rotation and granularity. Use separate rows for native settings and adaptations to the matched protocol. Record the implementation source, commit, compute resources, grid refitting, learned transformations and additional training data. Copy the native CDQuant result into Section 5 with the same run ID.

Before claiming that the shared-input control reproduces CDQuant, verify that initialization, coordinate search, clipping, budget and stopping rules match. Keep the independent implementation and its results traceable.

| Method | Priority | Native or adapted / revision | Grid, transforms, extra training | PPL ↓ | Full-vocab KL ↓ | ACC % ↑ | Total (s) ↓ | Run ID or blocker |
|---|---|---|---|---:|---:|---:|---:|---|
| [CDQuant](https://arxiv.org/abs/2406.17542) | Independent reproduction with native settings | □ | □ | □ | □ | □ | □ | □ |
| [LoaQ](https://arxiv.org/abs/2509.06297) | Both 8B anchor models | □ | □ | □ | □ | □ | □ | □ |
| [DRQ](https://arxiv.org/abs/2610.11226) | Both 8B anchor models | □ | □ | □ | □ | □ | □ | □ |
| [CoreQ](https://arxiv.org/abs/2602.05902) | Both 8B anchor models | □ | □ | □ | □ | □ | □ | □ |
| [Qronos](https://arxiv.org/abs/2505.11695) | Both 8B anchor models | □ | □ | □ | □ | □ | □ | □ |
| [QEP](https://arxiv.org/abs/2504.09629) | Both 8B anchor models | □ | □ | □ | □ | □ | □ | □ |
| [MoEQuant](https://arxiv.org/abs/2505.03804) | MoE | □ | □ | □ | □ | □ | □ | □ |
| AutoRound | Supported configurations | □ | □ | □ | □ | □ | □ | □ |
| JARQ | Supported configurations | □ | □ | □ | □ | □ | □ | □ |
| FlatQuant | Supported configurations | □ | □ | □ | □ | □ | □ | □ |
| SpinQuant | Supported configurations | □ | □ | □ | □ | □ | □ | □ |
| FlexRound | Fresh runs under archived settings | □ | □ | □ | □ | □ | □ | □ |

<a id="ablations"></a>

## 6. W3 ablations on the two 8B anchor models

**Run all seven arms with at least three paired seeds per group.** Use the same s1, s2 and s3 across the seven rows. For each model and seed, use the baseline's 512 × 2,048 calibration tokens in the same order. Report means across seeds and retain individual measurements and intervals. When I, 0 and UR match the main table exactly, reuse those run IDs.

- **Live** capture refreshes the inputs after each upstream group has been updated and synchronized. **Stale** capture collects features and skips once from the unrefined block with the same incoming state. In end-to-end runs, each arm propagates its own final state.
- Use S-U and S-UR only to study capture timing. Give any separate historical implementation its own build and run ID. For each arm, record the denominator, layers and token range for post-addition sum of squared errors (SSE). Break out the attention and FFN contributions.
- Use paired mean negative log-likelihood (NLL) as the primary comparison, full-vocabulary KL and ten-task accuracy in percent. Total quantization time includes input recollection.

<a id="a01"></a>

### A01 · Llama-3-8B · W3A16 · RTN

Group □ · Rotation □ · Granularity □ · KV □ · Calibration hash □ · Evaluation window manifest □ · [Main results](#m01-w3a16)

| Arm | Capture | Writer target | NLL ↓ | PPL ↓ | KL ↓ | ACC % ↑ | Total (s) ↓ | Post-add SSE ↓ | s1 ID | s2 ID | s3 ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| I | Initializer only | — | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| 0 | Live | B | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| U | Live | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| R | Live | B+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UR | Live | **B+U+R** | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-U | Stale | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-UR | Stale | B+U+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |

<a id="a02"></a>

<details>
<summary>A02 · Llama-3-8B · W3A16 · GPTQ</summary>

Group □ · Rotation □ · Granularity □ · KV □ · Calibration hash □ · Evaluation window manifest □ · [Main results](#m01-w3a16)

| Arm | Capture | Writer target | NLL ↓ | PPL ↓ | KL ↓ | ACC % ↑ | Total (s) ↓ | Post-add SSE ↓ | s1 ID | s2 ID | s3 ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| I | Initializer only | — | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| 0 | Live | B | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| U | Live | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| R | Live | B+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UR | Live | **B+U+R** | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-U | Stale | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-UR | Stale | B+U+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="a03"></a>

<details>
<summary>A03 · Llama-3-8B · W3A4 · RTN</summary>

Group □ · Rotation □ · Granularity □ · KV □ · Calibration hash □ · Evaluation window manifest □ · [Main results](#m01-w3a4)

| Arm | Capture | Writer target | NLL ↓ | PPL ↓ | KL ↓ | ACC % ↑ | Total (s) ↓ | Post-add SSE ↓ | s1 ID | s2 ID | s3 ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| I | Initializer only | — | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| 0 | Live | B | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| U | Live | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| R | Live | B+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UR | Live | **B+U+R** | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-U | Stale | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-UR | Stale | B+U+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="a04"></a>

<details>
<summary>A04 · Llama-3-8B · W3A4 · GPTQ</summary>

Group □ · Rotation □ · Granularity □ · KV □ · Calibration hash □ · Evaluation window manifest □ · [Main results](#m01-w3a4)

| Arm | Capture | Writer target | NLL ↓ | PPL ↓ | KL ↓ | ACC % ↑ | Total (s) ↓ | Post-add SSE ↓ | s1 ID | s2 ID | s3 ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| I | Initializer only | — | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| 0 | Live | B | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| U | Live | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| R | Live | B+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UR | Live | **B+U+R** | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-U | Stale | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-UR | Stale | B+U+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="a05"></a>

<details>
<summary>A05 · Qwen3-8B · W3A16 · RTN</summary>

Group □ · Rotation □ · Granularity □ · KV □ · Calibration hash □ · Evaluation window manifest □ · [Main results](#m03-w3a16)

| Arm | Capture | Writer target | NLL ↓ | PPL ↓ | KL ↓ | ACC % ↑ | Total (s) ↓ | Post-add SSE ↓ | s1 ID | s2 ID | s3 ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| I | Initializer only | — | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| 0 | Live | B | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| U | Live | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| R | Live | B+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UR | Live | **B+U+R** | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-U | Stale | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-UR | Stale | B+U+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="a06"></a>

<details>
<summary>A06 · Qwen3-8B · W3A16 · GPTQ</summary>

Group □ · Rotation □ · Granularity □ · KV □ · Calibration hash □ · Evaluation window manifest □ · [Main results](#m03-w3a16)

| Arm | Capture | Writer target | NLL ↓ | PPL ↓ | KL ↓ | ACC % ↑ | Total (s) ↓ | Post-add SSE ↓ | s1 ID | s2 ID | s3 ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| I | Initializer only | — | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| 0 | Live | B | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| U | Live | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| R | Live | B+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UR | Live | **B+U+R** | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-U | Stale | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-UR | Stale | B+U+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="a07"></a>

<details>
<summary>A07 · Qwen3-8B · W3A4 · RTN</summary>

Group □ · Rotation □ · Granularity □ · KV □ · Calibration hash □ · Evaluation window manifest □ · [Main results](#m03-w3a4)

| Arm | Capture | Writer target | NLL ↓ | PPL ↓ | KL ↓ | ACC % ↑ | Total (s) ↓ | Post-add SSE ↓ | s1 ID | s2 ID | s3 ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| I | Initializer only | — | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| 0 | Live | B | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| U | Live | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| R | Live | B+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UR | Live | **B+U+R** | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-U | Stale | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-UR | Stale | B+U+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |

</details>

<a id="a08"></a>

<details>
<summary>A08 · Qwen3-8B · W3A4 · GPTQ</summary>

Group □ · Rotation □ · Granularity □ · KV □ · Calibration hash □ · Evaluation window manifest □ · [Main results](#m03-w3a4)

| Arm | Capture | Writer target | NLL ↓ | PPL ↓ | KL ↓ | ACC % ↑ | Total (s) ↓ | Post-add SSE ↓ | s1 ID | s2 ID | s3 ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| I | Initializer only | — | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| 0 | Live | B | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| U | Live | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| R | Live | B+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UR | Live | **B+U+R** | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-U | Stale | B+U | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| S-UR | Stale | B+U+R | □ | □ | □ | □ | □ | □ | □ | □ | □ |

</details>

### 6.1 Compute effects and interactions

Use the same evaluation sample for each comparison. Compute the following contrasts separately for mean NLL, KL and post-addition SSE, denoted by $M$. Calculate each contrast within a paired seed before aggregating across seeds. A negative difference indicates a reduction in error. A negative interaction indicates an additional reduction beyond the sum of the two individual effects on that scale.

| Quantity | Calculation within each paired seed |
|---|---|
| Fixed-grid refinement alone | $M_0-M_I$ |
| Input correction alone | $M_U-M_0$ |
| Skip correction alone | $M_R-M_0$ |
| Adding skip correction with input correction enabled | $M_{UR}-M_U$ |
| Adding input correction with skip correction enabled | $M_{UR}-M_R$ |
| Interaction between the corrections | $M_{UR}-M_U-M_R+M_0$ |
| Refreshing the inputs | Branch target $M_U-M_{S-U}$, post-addition target $M_{UR}-M_{S-UR}$ |
| Interaction between input refresh and target choice | $(M_{UR}-M_U)-(M_{S-UR}-M_{S-U})$ |

Fill this table for mean NLL, then copy it for KL and post-addition SSE. Enter each estimate and its paired 95% confidence interval or link to the underlying analysis.

| Group | 0−I | U−0 | R−0 | UR−U | UR−R | Correction interaction | U−S-U | UR−S-UR | Refresh interaction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [A01](#a01) | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| [A02](#a02) | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| [A03](#a03) | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| [A04](#a04) | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| [A05](#a05) | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| [A06](#a06) | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| [A07](#a07) | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| [A08](#a08) | □ | □ | □ | □ | □ | □ | □ | □ | □ |

<a id="local"></a>

## 7. Local diagnostics for input changes and target changes

### 7.1 Fixed-input comparison at one residual writer

For all four rows, hold the upstream codes, $X_f,X_q,S_f,S_q$, starting codes, grid, candidates, budget and tokens fixed. Change only the target. Replay the calibration and held-out data separately. Internal projections have no skip term. Compare arms on common teacher-branch and post-addition errors. Each arm's own objective has a different target, so use that column only for before-and-after comparisons within the arm.

Group □ · Run ID □ · Model / precision □ · Layer / writer □ · Split □ · Initial code and grid hashes □ · Fixed feature hash □ · Token count □

| Target | Own loss before → after | Teacher-branch SSE before → after | Post-add SSE before → after | Accepted moves | Changed codes | Evidence |
|---|---:|---:|---:|---:|---:|---|
| B | □ | □ | □ | □ | □ | □ |
| B+U | □ | □ | □ | □ | □ | □ |
| B+R | □ | □ | □ | □ | □ | □ |
| B+U+R | □ | □ | □ | □ | □ | □ |

### 7.2 Error decomposition at both residual additions

For a bias-free direct writer, let $L=(W-Q)X_q$. The post-addition error, teacher minus student, is $L+U+R$. Verify the following identity.

$$
\|L+U+R\|_F^2 = \|L\|_F^2+\|U\|_F^2+\|R\|_F^2+
2\langle L,U\rangle+2\langle L,R\rangle+2\langle U,R\rangle.
$$

Fill all four rows for each run and layer, once before refinement and once after it. Preserve the signs of all three cross terms. Compute direct SSE from the observed outputs after addition. For gates, biases or parallel branches, document how the operands were aligned and record any remainder.

| Split | Addition | L energy | U energy | R energy | 2⟨L,U⟩ | 2⟨L,R⟩ | 2⟨U,R⟩ | Sum of six terms | Direct SSE | Direct − sum |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Calibration | Attention | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| Calibration | FFN / MoE | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| Held-out | Attention | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| Held-out | FFN / MoE | □ | □ | □ | □ | □ | □ | □ | □ | □ |

### 7.3 Activation quantization in W3A4

Keep W3 codes, scales and all other operators fixed. Denote inputs and skips from the A16 replay by $X_w,S_w$ and those from the A4 replay by $X_q,S_q$. Record $U_w=W(X_f-X_w)$, $U_a=W(X_w-X_q)$, $R_w=S_f-S_w$ and $R_a=S_w-S_q$. Check $U_w+U_a=U$ and $R_w+R_a=R$. This estimates the activation contribution conditional on the chosen W3 weights.

| Run ID / layer / split | W3 grid and code hashes | U_w² | U_a² | 2⟨U_w,U_a⟩ | R_w² | R_a² | 2⟨R_w,R_a⟩ | Residuals of both identities | ΔNLL, A4−A16 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| □ | □ | □ | □ | □ | □ | □ | □ | □ | □ |

### 7.4 Gain reversals and residual addition

Keep the same pair of weights from before and after each update. Recompute the gain on the original captured features, then on the final features after upstream updates. Use the same target definition and the corresponding skip in each replay. Gain equals the loss before minus the loss after. Set the numerical tolerance □ in advance. Report near-zero gains separately. Count individual code updates and give a separate breakdown by projection.

| Run ID / layer type / split | Gain at capture | Gain on final inputs | Positive to negative / initially positive | Reversal % | Branch improves but sum worsens / branch improves | Rate % | Near-zero / untracked |
|---|---:|---:|---|---:|---|---:|---:|
| □ | □ | □ | □ / □ | □ | □ / □ | □ | □ |

Let $e$ denote the student-minus-teacher block input and $d$ the corresponding difference between block increments, where an increment is output minus input. Hold the incoming states fixed. With $\Delta$ denoting after minus before, verify $\Delta\|e+d\|^2=\Delta\|d\|^2+2\langle e,d_{\mathrm{after}}-d_{\mathrm{before}}\rangle$. Use `—` for rates with a zero denominator.

| Run ID / block | Δ increment SSE | Δ cross term | Δ output SSE | Identity residual | Increment improves but output worsens |
|---|---:|---:|---:|---:|---|
| □ | □ | □ | □ | □ | □ |

<a id="quality"></a>

## 8. Measurements for each run

### 8.1 Perplexity and KL divergence by corpus

**Llama-3-8B · BF16 reference · `M01-BF16-REF-r03`.** PPL was recomputed from each corpus NLL sum and its valid target count. Evidence filenames refer to the study archive.

Use one table per run ID. **The context lengths below apply only to evaluation.** Keep results for 1,024 and 2,048 tokens separate. Mark unused evaluation lengths as inapplicable. The baseline and matched runs, including W4A16, use 512 × 2,048 for calibration regardless of evaluation context.

Record tokenizer revision, BOS/EOS handling, window construction, stride, final partial window policy, padding, masks and label shifts. Save each window ID, token hash, valid prediction target count, NLL sum, KL sum and raw file path.

- Mean NLL = total NLL / total valid prediction targets. Compute PPL = exp(mean NLL) after pooling target counts. Avoid averaging per-window perplexities.
- Report teacher-to-student KL over the full vocabulary, averaged over valid tokens. For Top-20 KL, record candidate selection, normalization and tail handling. Link the historical implementation of that metric. Keep the KL definition fixed within the main comparison.
- Match evaluation windows and reference predictions across paired runs. Evaluate on independent held-out data and tune only on validation data. Report calibration and test PPL separately.

| Corpus | Eval context | Split / version | Windows | Valid targets | NLL sum | Mean NLL | PPL ↓ | Full-vocab KL ↓ | KL@20 ↓ | Per-window evidence |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| WikiText-2 | 1,024 | test | 282 | 288486 | 553969.789419 | 1.920265765 | 6.822771 | 0 | 0 | `eval_wikitext2_test_L1024.json` |
| WikiText-2 | 2,048 | test | 141 | 288627 | 523722.670549 | 1.814531110 | 6.138197 | 0 | 0 | `eval_wikitext2_test_L2048.json` |
| UltraChat-2k | 1,024 | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| UltraChat-2k | 2,048 | test | 145 | 296815 | 369444.398236 | 1.244695848 | 3.471879 | 0 | 0 | `eval_ultrachat_2k_test_L2048.json` |
| NuminaMath | 1,024 | □ | □ | □ | □ | □ | □ | □ | □ | □ |
| NuminaMath | 2,048 | test | 41 | 83927 | 83790.016806 | 0.998367829 | 2.713849 | 0 | 0 | `eval_numinamath_test_L2048.json` |

<a id="accuracy"></a>

### 8.2 Zero-shot accuracy by task

**Llama-3-8B · BF16 reference · `M01-BF16-REF-r03`.** The vLLM coverage record in `qa_results.json` reports six completed tasks and four missing datasets. Request counts remain unverified. No ten-task average is available.

Use vLLM for every ACC result, including the BF16 reference. Copy this table for each run ID. Record vLLM version □ · Task harness commit □ · Task config hash □ · Prompt template □ · Zero-shot settings □ · Prediction path □. On server 124, verify that `--qa-vllm-env TQDM_DISABLE=` reaches the evaluator. Save request counts and exit status.

| Import check | Required evidence |
|---|---|
| Weights | Checkpoint hash □ · Model format or adapter revision □ · Loading log □ |
| Precision and operators | Effective W/A/K/V precision □ · W3A4 check □ · Online rotations □ · Multimodal text path □ |
| Agreement | Reference implementation □ · Sample hash □ · Max logit difference and tolerance □ · Prediction agreement □ |

If the format is unsupported and no adapter passes validation, mark the affected ACC cell as blocked. Do not substitute a higher-precision result. Enter task scores as percentages. Check both sample and request counts for each task because they can differ.

| Zero-shot task | Version / split | Metric | Samples actual / expected | Requests actual / expected | Score % ↑ | Predictions / status |
|---|---|---|---|---|---:|---|
| ARC-Challenge | 1 | acc_norm,none | 1172 / 1172 | □ | 53.9249 | Completed |
| ARC-Easy | 1 | acc_norm,none | 2376 / 2376 | □ | 77.5253 | Completed |
| BoolQ | □ | □ | □ | □ | □ | BLOCKED · Dataset unavailable |
| C-Eval | 2.0 | acc_norm,none | 1346 / 1346 | □ | 49.1828 | Completed |
| HellaSwag | 1 | acc_norm,none | 10042 / 10042 | □ | 79.1575 | Completed |
| LAMBADA | 1 | acc,none | 5153 / 5153 | □ | 76.8096 | Completed |
| OpenBookQA | 1 | acc_norm,none | 500 / 500 | □ | 44.8000 | Completed |
| PIQA | □ | □ | □ | □ | □ | BLOCKED · Dataset unavailable |
| SocialIQA | □ | □ | □ | □ | □ | BLOCKED · Dataset unavailable |
| WinoGrande | □ | □ | □ | □ | □ | BLOCKED · Dataset unavailable |
| **Ten-task macro average** | — | Equal weights | 6/10 tasks | — | □ | BLOCKED |

Aggregate all C-Eval subjects under the pinned protocol and count C-Eval once. Compute ACC as the sum of the ten unrounded percentages divided by ten. If any task is missing, retain the available scores and mark the overall ACC as blocked.

<a id="cost"></a>

### 8.3 Runtime, memory and solver cost

Measure wall time from the start of quantization until the artifact is ready. Include preprocessing, initialization, calibration, recollection, refinement, synchronization and export. Exclude evaluation. Preserve component times and avoid double-counting overlapping asynchronous work. Report concurrent workloads and timing variability across repetitions.

| Run ID | Preprocess (s) | Initialize (s) | Initial calibration (s) | Recollect (s) | Solve and refine (s) | Sync / export (s) | Total wall time (s) ↓ | Evaluation (s), separate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| □ | □ | □ | □ | □ | □ | □ | □ | □ |

| Run ID | GPU model / IDs / count | Peak allocated GiB per GPU | Peak reserved GiB per GPU | Accepted updates | Rows at cap / total | Capture passes | Offloading / interference |
|---|---|---|---|---:|---|---:|---|
| □ | □ | □ | □ | □ | □ | □ | □ |

<a id="paired"></a>

## 9. Paired W3A16 and W3A4 comparisons

Compare UR with each named baseline within the same model, precision, initializer, rotation, granularity, data and seed. Document any initialization differences for native CDQuant. Such differences limit attribution to the objective alone. Compute the contrasts separately for W3A16 and W3A4.

- Compute $\Delta$PPL, $\Delta$KL, $\Delta$ACC and $\Delta$NLL as ReQuant minus baseline. Report ACC differences in percentage points. Time ratio = total ReQuant quantization time / total baseline quantization time.
- For each seed, compute the difference in token-weighted mean NLL on the same evaluation windows. Aggregate the paired differences across seeds. Report the interval method, independent sampling unit, number of pairs and any multiplicity correction. A paired t interval across seed differences is one option. List the individual differences. With only one seed, omit the across-seed interval. Label any supplementary paired document bootstrap interval with its conditioning assumptions and resampling unit.
- Group ID □ · Protocol □ · Rotation □ · Granularity □ · Evaluation context □ · Paired seeds □ · 95% interval method □ · Raw pair manifest □

<details>
<summary>M01 · Llama-3-8B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M02 · Llama-3.1-8B-Instruct · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M03 · Qwen3-8B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M04 · Qwen3-14B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M05 · Qwen3.5-35B-A3B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M06 · Qwen4-35B-A3B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M07 · Qwen3.8-27B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M08 · Llama-2-7B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M09 · Llama-3-70B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A4 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<details>
<summary>M10 · Qwen3-235B-A22B · Paired W3 comparisons</summary>

| Precision | Initializer | Baseline | ΔPPL ↓ | ΔKL ↓ | ΔACC (pp) ↑ | Time ratio ↓ | ΔNLL [95% CI] | Pairs / IDs |
|---|---|---|---:|---:|---:|---:|---:|---|
| W3A16 | RTN | I | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | RTN | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | AWQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | I | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | 0 · CDQuant-style | □ | □ | □ | □ | □ | □ |
| W3A16 | GPTAQ | Independent CDQuant | □ | □ | □ | □ | □ | □ |

</details>

<a id="beta"></a>

## 10. W4A16 study across 20 conditions

Use **Llama-3.1-8B-Instruct** and **Qwen3.5-35B-A3B**. For each model, cross two acceptance margins with five build conditions. All 20 conditions use **512 calibration windows × 2,048 tokens per window** with seed **20261215**, matching the baseline calibration budget of **1,048,576 input tokens per run**.

Use RTN W4A16, symmetric group size 128, candidate radius 2 and at most 4d steps per output row, where d is the input width. Record the actual margin formula, rotation, KV precision and evaluation context. For each model, verify that the ordered calibration token hash matches its RTN-only baseline across all ten conditions.

Use an isolated research patch for β ∈ {0, 0.25, 0.5, 1}. Record the exact formula and patch hash. Pass no β argument to the production build. Start the research β=1 and production runs independently from the source weights and hash both outputs, even if their targets appear identical. Use β=0.5 only in the research rows. Reference the initializer-only and BF16 runs in the main tables.

### M02 · Llama-3.1-8B-Instruct

Calibration 512 × 2,048 · RTN baseline run ID □ · Ordered calibration token hash □ · Evaluation context □

| Condition ID | eps | Build | Research β | PPL ↓ | KL ↓ | NLL ↓ | ACC % ↑ | Total (s) ↓ | Accepted moves | Checkpoint hash | Run ID / status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| B01 | 0.2 | Research patch | 0 | □ | □ | □ | □ | □ | □ | □ | □ |
| B02 | 0.2 | Research patch | 0.25 | □ | □ | □ | □ | □ | □ | □ | □ |
| B03 | 0.2 | Research patch | 0.5 | □ | □ | □ | □ | □ | □ | □ | □ |
| B04 | 0.2 | Research patch | 1 | □ | □ | □ | □ | □ | □ | □ | □ |
| B05 | 0.2 | **beta-free** | — | □ | □ | □ | □ | □ | □ | □ | □ |
| B06 | 0.0 | Research patch | 0 | □ | □ | □ | □ | □ | □ | □ | □ |
| B07 | 0.0 | Research patch | 0.25 | □ | □ | □ | □ | □ | □ | □ | □ |
| B08 | 0.0 | Research patch | 0.5 | □ | □ | □ | □ | □ | □ | □ | □ |
| B09 | 0.0 | Research patch | 1 | □ | □ | □ | □ | □ | □ | □ | □ |
| B10 | 0.0 | **beta-free** | — | □ | □ | □ | □ | □ | □ | □ | □ |

### M05 · Qwen3.5-35B-A3B

Calibration 512 × 2,048 · RTN baseline run ID □ · Ordered calibration token hash □ · Evaluation context □

| Condition ID | eps | Build | Research β | PPL ↓ | KL ↓ | NLL ↓ | ACC % ↑ | Total (s) ↓ | Accepted moves | Checkpoint hash | Run ID / status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| B11 | 0.2 | Research patch | 0 | □ | □ | □ | □ | □ | □ | □ | □ |
| B12 | 0.2 | Research patch | 0.25 | □ | □ | □ | □ | □ | □ | □ | □ |
| B13 | 0.2 | Research patch | 0.5 | □ | □ | □ | □ | □ | □ | □ | □ |
| B14 | 0.2 | Research patch | 1 | □ | □ | □ | □ | □ | □ | □ | □ |
| B15 | 0.2 | **beta-free** | — | □ | □ | □ | □ | □ | □ | □ | □ |
| B16 | 0.0 | Research patch | 0 | □ | □ | □ | □ | □ | □ | □ | □ |
| B17 | 0.0 | Research patch | 0.25 | □ | □ | □ | □ | □ | □ | □ | □ |
| B18 | 0.0 | Research patch | 0.5 | □ | □ | □ | □ | □ | □ | □ | □ |
| B19 | 0.0 | Research patch | 1 | □ | □ | □ | □ | □ | □ | □ | □ |
| B20 | 0.0 | **beta-free** | — | □ | □ | □ | □ | □ | □ | □ | □ |

### Independent verification of β=1 and beta-free runs

| Model | eps | β=1 ID | Production ID | Research weight hash | Production weight hash | Tensors differing | Evaluation differences and explanation |
|---|---|---|---|---|---|---|---|
| M02 | 0.2 | B04 | B05 | □ | □ | □ | □ |
| M02 | 0.0 | B09 | B10 | □ | □ | □ | □ |
| M05 | 0.2 | B14 | B15 | □ | □ | □ | □ |
| M05 | 0.0 | B19 | B20 | □ | □ | □ | □ |

Record the SHA-256 of each export and a weight digest computed from tensor names, shapes, dtypes and contents in a consistent order. If hashes differ, locate the first layer that differs, then check export format, stage order and target definitions. Retain both run records even when the digests match.

<a id="paper"></a>

## 11. Map paper and appendix results to fresh runs

Map each original condition to fresh run IDs using the original table, figure and panel numbers. Use the manuscript, repository documentation and archived records to recover settings and identify gaps. Record all factor levels before scheduling. Leave unverified conditions pending and exclude historical scores from the new tables.

| Original table / figure / panel and page | Original method and source | Model / W/A/KV | Rotation / granularity | Calibration and evaluation protocols | Original seeds and factor levels | New run IDs | New table or figure path / status |
|---|---|---|---|---|---|---|---|
| □ | □ | □ | □ | □ | □ | □ | □ |

| Experiment | Settings to recover | Original ID | Actual levels and fixed factors | Planned / verified | Run IDs / gaps |
|---|---|---|---|---|---|
| Main results and external baselines | Method, model, precision, native and adapted settings | □ | □ | □ | □ |
| Calibration size | Windows, length, corpus and measured tokens. Label intentional size changes separately | □ | □ | □ | □ |
| Candidate radius | Maximum integer displacement per move | □ | □ | □ | □ |
| Sweeps and budget | Step limit, actual steps and stopping rates | □ | □ | □ | □ |
| Coordinate order | Original order, implemented order and patch revision | □ | □ | □ | □ |
| Rotation and seeds | Unrotated case, original rotations, seeds and hashes | □ | □ | □ | □ |
| Acceptance margin | Formula, eps and treatment of the row-loss constant | □ | □ | □ | □ |
| Fixed grid and matched controls | Grid hashes, initializer and per-layer recalibration | □ | □ | □ | □ |
| Activations and KV | A16/A4, KV precision, rotation and outlier handling | □ | □ | □ | □ |
| Performance and scale | Total and component times, memory, offloading and device count | □ | □ | □ | □ |
| Pairing and residual diagnostics | Fixed writer, end-to-end runs, stale capture and error decomposition | □ | □ | □ | □ |
| Appendix, FlexRound and remaining exhibits | Expand every original entry and retain plotting data and scripts | □ | □ | □ | □ |

<a id="handoff"></a>

## 12. Deliverables and acceptance checks

<a id="gaps"></a>

### Gap and exception log

| Combination / row | Run ID | Status | Exact cause and log | Affected metrics | Attempts made | Requirements to resume |
|---|---|---|---|---|---|---|
| M06 (`Qwen4-35B-A3B`, all 5 precisions) | — | **BLOCKED** | Source weights unavailable in the local model directories and snapshot caches. | All PPL, KL, ACC, runtime | 0 (inventory check) | Provide verified unquantized `Qwen4-35B-A3B` checkpoint on server 124 |
| M10 (`Qwen3-235B-A22B`, W3A16 & W4A16) | — | **BLOCKED** | Source weights unavailable in the local model directories and snapshot caches. | All PPL, KL, ACC, runtime | 0 (inventory check) | Provide verified unquantized `Qwen3-235B-A22B` checkpoint on server 124 |
| AWQ initializer (all models/precisions) | — | **BLOCKED** | Pinned `AutoQuant@203ebe79` contains only unused `--awq*` CLI flags in `scripts/run_quantization.py:289-301` and no AWQ implementation in `auto_quant/` | AWQ I, 0, UR rows | 0 (code audit) | Implement & unit-test isolated AWQ research patch or provide AWQ backend |
| vLLM ACC for W3A4 / W4A4 / W2A4 & QuaRot online Hadamard | — | **BLOCKED** | `eval/qa_vllm.py:check_vllm_qa_support` refuses checkpoints requiring `ActQuant` (`a_bits < 16`) or online Hadamard wrappers; rule prohibits substituting A16 vLLM results | vLLM ACC % for WxA4 / rotated runs | 0 (code audit) | Validated vLLM WxA4 / online-rotation adapter passing logit agreement |
| Runs on an unapproved revision | `M01/M03-*-r01` (4 runs) | **INVALID** | These launches used a different source revision. | Excluded from all results | Relaunched | See the `-r02` attempts on `203ebe79`. |

### Export checklist

Use the suggested names below or enter the actual paths and checksums when the files are available.

| Content | Suggested files | Acceptance criteria | Actual path / checksum |
|---|---|---|---|
| Model inventory and ledger | `model_inventory.csv`, `run_ledger.csv` | Traceable paths, sources, job IDs, statuses and resume points | □ |
| Reproduction records | `manifests/<run_id>.json`, `commands/`, `logs/` | Full commands, versions, patches, input hashes, hardware and output hashes | □ |
| Raw measurements | `raw/<run_id>/` | Per-window NLL/KL, item predictions and counts, layer statistics, timing and memory | □ |
| Summaries | `results.csv`, `results.json` | Run IDs, unrounded values and reasons for missing entries | □ |
| Paper tables | `tables/*.md`, `tables/*.tex` | Main results, seven arms, paired intervals, W4 study, external baselines and negative results | □ |
| Paper figures | `figures/`, `plot_data/` | Vector graphics, source data, plotting scripts, captions and original figure IDs | □ |
| Verification | `checks.json`, `missing.csv` | Data completeness, metric definitions, failures and blockers | □ |

### Final checks

- [ ] All 44 model–precision combinations have a status. Every original table, figure, appendix entry and seed has new run IDs or a documented gap.
- [ ] Each baseline and matched run used 512 × 2,048 calibration tokens. Verify window counts, length, total input tokens and paired token hashes independently of evaluation context.
- [ ] All eight W3 groups have seven arms and at least three paired seeds. Verify windows, initialization, grid provenance and hardware conditions.
- [ ] All 20 W4A16 conditions used 512 × 2,048 calibration tokens and seed 20261215. Record the four independent comparisons of β=1 and production builds.
- [ ] Every UR row has layer-level evidence for paired internal projections and residual writers. Independent CDQuant and the shared-input control have separate records.
- [ ] All ten zero-shot scores passed vLLM checks. Corpora, context lengths, KL definitions and valid sample counts are explicit.
- [ ] Retain negative quality and performance results. Flag anomalies, nonfinite values and missing observations. Recompute intervals from the raw pairs.
- [ ] Report the contributions of fixed-grid refinement, input correction, skip correction and input refresh separately. Identify conclusions supported only by fixed-input diagnostics.

[Back to the coverage matrix](#coverage)
