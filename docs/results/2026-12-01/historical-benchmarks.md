# Historical AutoQuant Benchmarks

These English tables transcribe the retained October 26–27 Qwen reports and the November 24 ReQuant timing note. Values follow each source's own calibration, precision, and evaluation settings.

## Qwen3.5 quantization and accuracy

The October quality comparison uses 16 WikiText-2 windows of 2,048 tokens. The BF16 subset baseline was 6.4519 PPL. The separate W4A4 RTN + QuaRot + ReQuant result was 13.5513 PPL. The ten-task table is for the non-rotated RTN + ReQuant checkpoint. The wclip run has a saved PPL measurement and pending checkpoint-specific accuracy and serving results. [W4A4 evaluation](records/shared-results/qwen35-35b-w4a4-rtn-rot-rq/eval_ppl/quant_results.json)

| Run directory | PPL | Quantization time (min) | Quantized modules |
| --- | --- | --- | --- |
| `qwen35-35b-gptq-rq-norotate` | 7.1047 | 26.99 | 19393 |
| `qwen35-35b-gptq-rq-norotate-gptq` | 7.1047 | 26.99 | 19393 |
| `qwen35-35b-rtn-rot-rq` | 6.9545 | 449.29 | 24824 |
| `qwen35-35b-rtn-rot-rq-sweep2` | 6.7866 | 35.84 | 31030 |
| `qwen35-35b-rtn-rot-rq-sweep2-clipfix` | 6.7232 | 134.45 | 31030 |
| `qwen35-35b-rtn-rot-rq-sweep2-clipfix-w4a16` | 6.7232 | 134.45 | 31030 |
| `qwen35-35b-rtn-rot-rq-sweep2-ep-serial` | 6.7866 | 219.54 | 31030 |
| `qwen35-35b-rtn-rot-rq-sweep8` | 6.7756 | 66.10 | 31030 |
| `qwen35-35b-rtn-rot-rq-wclip` | 6.7232 | 66.47 | 3103 |
| `qwen35-35b-rtn-rq-norotate` | 7.0217 | 52.87 | 31030 |
| `qwen35-35b-rtn-rq-norotate-rerun` | 7.1482 | 682.48 | 31030 |

The -clipfix-w4a16 and -norotate-gptq directories are copies of their source runs. Quantized module counts refer to individual modules.

| Task | BF16 (%) | W4A16 (%) | Change (percentage points) |
| --- | --- | --- | --- |
| arc_challenge | 61.77 | 61.77 | +0.00 |
| arc_easy | 79.04 | 79.76 | +0.72 |
| boolq | 88.04 | 88.99 | +0.95 |
| ceval-valid | 83.14 | 81.13 | -2.01 |
| hellaswag | 82.55 | 80.91 | -1.64 |
| lambada_openai | 72.70 | 70.87 | -1.83 |
| openbookqa | 43.40 | 42.80 | -0.60 |
| piqa | 83.03 | 82.54 | -0.49 |
| social_iqa | 51.69 | 52.92 | +1.23 |
| winogrande | 74.11 | 73.88 | -0.23 |
| acc_avg | 71.95 | 71.56 | -0.39 |

## Qwen3.5 vLLM generation

The historical serving runs used the packed INT4 export of non-rotated GPTQ + ReQuant. Each request generated 64 tokens. Decode tokens/s excludes the first-token phase and measures throughput across the whole batch. Output tokens/s includes the first-token phase. TTFT is time to first token.

### Four-GPU batch latency

| Model | Batch | Prompt tokens | TTFT (ms) | Batch latency (ms) | Output tokens/s | Decode tokens/s |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 TP4 | 1 | 128 | 85.53 | 380.64 | 168.14 | 213.48 |
| BF16 TP4 | 1 | 1024 | 84.16 | 378.62 | 169.03 | 213.95 |
| BF16 TP4 | 4 | 128 | 188.25 | 631.00 | 405.71 | 569.17 |
| BF16 TP4 | 4 | 1024 | 252.03 | 704.26 | 363.50 | 557.23 |
| INT4 TP4 | 1 | 128 | 80.24 | 364.50 | 175.58 | 221.62 |
| INT4 TP4 | 1 | 1024 | 82.00 | 362.27 | 176.66 | 224.79 |
| INT4 TP4 | 4 | 128 | 175.03 | 556.69 | 459.86 | 660.26 |
| INT4 TP4 | 4 | 1024 | 237.18 | 587.00 | 436.12 | 720.37 |
| BF16 TP4 | 16 | 128 | 263.25 | 959.38 | 1067.36 | 1448.00 |
| BF16 TP4 | 16 | 1024 | 817.66 | 1598.46 | 640.62 | 1290.98 |
| BF16 TP4 | 32 | 128 | 292.20 | 1385.93 | 1477.71 | 1843.24 |
| BF16 TP4 | 32 | 1024 | 1579.21 | 2676.48 | 765.18 | 1837.28 |
| INT4 TP4 | 16 | 128 | 198.72 | 656.09 | 1560.77 | 2203.90 |
| INT4 TP4 | 16 | 1024 | 807.98 | 1306.44 | 783.81 | 2022.22 |
| INT4 TP4 | 32 | 128 | 298.84 | 943.88 | 2169.76 | 3125.39 |
| INT4 TP4 | 32 | 1024 | 1550.12 | 2254.53 | 908.39 | 2861.95 |

### Four-GPU decode throughput and TTFT

These TP4 observations use four RTX 4090 cards. The batch 1 and 4 rows use the matching GPU 0–3 runs. The batch 16 and 32 rows use separate historical matching-placement runs.

| Model | Batch | Prompt tokens/request | Decode tokens/s | Output tokens/s | TTFT (ms) |
| --- | --- | --- | --- | --- | --- |
| BF16 | 1 | 128 | 213.48 | 168.14 | 85.53 |
| INT4 | 1 | 128 | 221.62 | 175.58 | 80.24 |
| BF16 | 1 | 1024 | 213.95 | 169.03 | 84.16 |
| INT4 | 1 | 1024 | 224.79 | 176.66 | 82.00 |
| BF16 | 4 | 128 | 569.17 | 405.71 | 188.25 |
| INT4 | 4 | 128 | 660.26 | 459.86 | 175.03 |
| BF16 | 4 | 1024 | 557.23 | 363.50 | 252.03 |
| INT4 | 4 | 1024 | 720.37 | 436.12 | 237.18 |
| BF16 | 16 | 128 | 1448.00 | 1067.36 | 263.25 |
| INT4 | 16 | 128 | 2203.90 | 1560.77 | 198.72 |
| BF16 | 16 | 1024 | 1290.98 | 640.62 | 817.66 |
| INT4 | 16 | 1024 | 2022.22 | 783.81 | 807.98 |
| BF16 | 32 | 128 | 1843.24 | 1477.71 | 292.20 |
| INT4 | 32 | 128 | 3125.39 | 2169.76 | 298.84 |
| BF16 | 32 | 1024 | 1837.28 | 765.18 | 1579.21 |
| INT4 | 32 | 1024 | 2861.95 | 908.39 | 1550.12 |

### TTFT across parallelism settings

| GPU count | Batch | Prompt tokens | BF16 TTFT (ms) | INT4 TTFT (ms) | Reported TTFT ratio |
| --- | --- | --- | --- | --- | --- |
| 4 vs 4 | 1 | 128 | 85.53 | 80.24 | 1.07× |
| 4 vs 4 | 1 | 1024 | 84.16 | 82.00 | 1.03× |
| 4 vs 4 | 4 | 128 | 188.25 | 175.03 | 1.08× |
| 4 vs 4 | 4 | 1024 | 252.03 | 237.18 | 1.06× |
| 4 vs 4 | 16 | 128 | 263.25 | 198.72 | 1.32× |
| 4 vs 4 | 16 | 1024 | 817.66 | 807.98 | 1.01× |
| 4 vs 4 | 32 | 128 | 292.20 | 298.84 | 0.98× |
| 4 vs 4 | 32 | 1024 | 1579.21 | 1550.12 | 1.02× |

### Additional historical INT4 measurements

| Batch | Prompt tokens | TTFT (ms) | Batch latency (ms) | Output tokens/s | Decode tokens/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 128 | 75.93 | 387.49 | 165.17 | 202.21 |
| 1 | 1024 | 76.22 | 384.45 | 166.47 | 204.39 |
| 4 | 128 | 149.04 | 574.80 | 445.37 | 591.88 |
| 4 | 1024 | 241.01 | 675.48 | 378.99 | 580.01 |
| 16 | 128 | 199.00 | 955.53 | 1071.66 | 1332.40 |
| 16 | 1024 | 851.25 | 1663.09 | 615.72 | 1241.64 |
| 32 | 128 | 356.18 | 1877.91 | 1090.57 | 1324.81 |
| 32 | 1024 | 1669.39 | 3516.62 | 582.38 | 1091.36 |

### Model load and weight memory

The weight-memory measurement covers model weights per GPU.

| Result file | TP | Load time (s) | Weight memory per GPU (GiB) |
| --- | --- | --- | --- |
| `bf16_tp4.json` | 4 | 273.67 | 16.30 |
| `bf16_tp4_b16_32.json` | 4 | 173.22 | 16.30 |
| `bf16_tp4_gpu0123.json` | 4 | 200.53 | 16.30 |
| `int4_gptq_tp4.json` | 4 | 197.72 | 4.61 |
| `int4_tp1.json` | 1 | 191.91 | 17.79 |
| `int4_tp1_b1_32.json` | 1 | 63.91 | 17.79 |
| `int4_tp4_b16_32.json` | 4 | 98.47 | 4.61 |
| `int4_tp4_gpu0123.json` | 4 | 98.23 | 4.61 |

## Qwen3.5 prefill

The October 27 prefill benchmark used vLLM 0.31.0 on four RTX 4090 cards with TP4 and fixed-length input token IDs. Each request generated one token. Prefix caching and speculative decoding were disabled. The reported latency is the median of three timed runs after one warmup. Chunked prefill used a per-batch token limit of 8,192.

| Model | Batch | Input tokens/request | Prefill (ms) | Prefill tokens/s | INT4 / BF16 |
| --- | --- | --- | --- | --- | --- |
| BF16 | 1 | 128 | 93.19 | 1373.50 |  |
| INT4 | 1 | 128 | 82.35 | 1554.30 | 1.13× |
| BF16 | 4 | 128 | 184.70 | 2772.07 |  |
| INT4 | 4 | 128 | 163.37 | 3133.93 | 1.13× |
| BF16 | 16 | 128 | 234.24 | 8742.99 |  |
| INT4 | 16 | 128 | 186.19 | 10999.62 | 1.26× |
| BF16 | 32 | 128 | 353.00 | 11603.24 |  |
| INT4 | 32 | 128 | 280.46 | 14604.64 | 1.26× |
| BF16 | 1 | 1024 | 95.83 | 10685.17 |  |
| INT4 | 1 | 1024 | 81.68 | 12536.91 | 1.17× |
| BF16 | 4 | 1024 | 298.97 | 13700.49 |  |
| INT4 | 4 | 1024 | 235.58 | 17387.14 | 1.27× |
| BF16 | 16 | 1024 | 1074.85 | 15243.05 |  |
| INT4 | 16 | 1024 | 799.42 | 20494.97 | 1.34× |
| BF16 | 32 | 1024 | 2091.98 | 15663.59 |  |
| INT4 | 32 | 1024 | 1551.23 | 21123.82 | 1.35× |

## Llama 3 ReQuant Phase 2

The November 24 timing note records these sums for 32 Transformer blocks. The main report uses the quantization stage time from the saved run summaries for the overall comparison.

| Precision | Timing boundary | Cyclic | Parallel greedy | Time saved | Speedup |
| --- | --- | --- | --- | --- | --- |
| W4A16 | Quantization phase | 98.31 min | **36.02 min** | 62.28 min | **2.73×** |
| W4A16 | ReQuant Phase 2 | 64.14 min | **3.20 min** | 60.94 min | **20.03×** |
| W4A4 | Quantization phase | 97.65 min | **41.10 min** | 56.56 min | **2.38×** |
| W4A4 | ReQuant Phase 2 | 64.16 min | **7.30 min** | 56.86 min | **8.79×** |

## Earlier Llama and Qwen quantization runs

These saved summaries include older complete runs, resume checks, and smoke runs. The individual records identify the configuration and evaluation window choices.

| Source | Run | WikiText-2 subset PPL | Quantization time (min) | Record |
| --- | --- | --- | --- | --- |
| moe-worktree | Meta-Llama-3-8B/w3a16-quarot-gptq-rq-wikitext2-n512 | 7.554739 | 85.31 | [Run summary](records/moe-worktree/Meta-Llama-3-8B/w3a16-quarot-gptq-rq-wikitext2-n512/run_summary.json) |
| moe-worktree | Meta-Llama-3-8B/w4a4-quarot-gptq-base-wikitext2-n512 | 7.858670 | 21.63 | [Run summary](records/moe-worktree/Meta-Llama-3-8B/w4a4-quarot-gptq-base-wikitext2-n512/run_summary.json) |
| moe-worktree | Meta-Llama-3-8B/w4a4-quarot-gptq-rq-wikitext2-n512 | 7.364642 | 128.85 | [Run summary](records/moe-worktree/Meta-Llama-3-8B/w4a4-quarot-gptq-rq-wikitext2-n512/run_summary.json) |
| moe-worktree | Meta-Llama-3-8B/w4a4-quarot-gptq-rq_noqk-wikitext2-n512 | 7.593070 | 94.32 | [Run summary](records/moe-worktree/Meta-Llama-3-8B/w4a4-quarot-gptq-rq_noqk-wikitext2-n512/run_summary.json) |
| moe-worktree | Qwen3-0.6B/gptq_rot_requant_dp_verify | 22.659178 | 22.94 | [Run summary](records/moe-worktree/Qwen3-0.6B/gptq_rot_requant_dp_verify/run_summary.json) |
| moe-worktree | Qwen3-8B/w4a16-quarot-gptaq-requant | 10.187993 | 52.95 | [Run summary](records/moe-worktree/Qwen3-8B/w4a16-quarot-gptaq-requant/run_summary.json) |
| moe-worktree | Qwen3-8B/w4a16-quarot-gptq-requant-beta0 | 10.067819 | 56.44 | [Run summary](records/moe-worktree/Qwen3-8B/w4a16-quarot-gptq-requant-beta0/run_summary.json) |
| moe-worktree | Qwen3-8B/w4a16-quarot-gptq-requant | 10.136348 | 91.17 | [Run summary](records/moe-worktree/Qwen3-8B/w4a16-quarot-gptq-requant/run_summary.json) |
| moe-worktree | Qwen3-8B/w4a16-quarot-gptq | 10.104809 | 21.23 | [Run summary](records/moe-worktree/Qwen3-8B/w4a16-quarot-gptq/run_summary.json) |
| moe-worktree | _resume_test/run | — | 7.14 | [Run summary](records/moe-worktree/_resume_test/run/run_summary.json) |
| moe-worktree | _resume_test_gpu/run | — | 3.88 | [Run summary](records/moe-worktree/_resume_test_gpu/run/run_summary.json) |
| moe-worktree | smoke/e2e_multi | 28.332806 | 2.11 | [Run summary](records/moe-worktree/smoke/e2e_multi/run_summary.json) |
| moe-worktree | smoke/e2e_single | 28.332806 | 1.97 | [Run summary](records/moe-worktree/smoke/e2e_single/run_summary.json) |
| moe-worktree | smoke/main_gptaq | 23.887552 | 2.60 | [Run summary](records/moe-worktree/smoke/main_gptaq/run_summary.json) |
| moe-worktree | smoke/main_gptaq_rq | 24.055603 | 8.92 | [Run summary](records/moe-worktree/smoke/main_gptaq_rq/run_summary.json) |
| moe-worktree | smoke/main_gptq | 28.781591 | 2.39 | [Run summary](records/moe-worktree/smoke/main_gptq/run_summary.json) |
| moe-worktree | smoke/main_gptq_rq | 24.771935 | 8.82 | [Run summary](records/moe-worktree/smoke/main_gptq_rq/run_summary.json) |
| moe-worktree | smoke/moe_gptaq | 24.390060 | 2.70 | [Run summary](records/moe-worktree/smoke/moe_gptaq/run_summary.json) |
| moe-worktree | smoke/moe_gptaq_rq | 23.993982 | 9.32 | [Run summary](records/moe-worktree/smoke/moe_gptaq_rq/run_summary.json) |
| moe-worktree | smoke/moe_gptq | 27.874348 | 2.42 | [Run summary](records/moe-worktree/smoke/moe_gptq/run_summary.json) |
| moe-worktree | smoke/moe_gptq_rq | 24.638363 | 8.86 | [Run summary](records/moe-worktree/smoke/moe_gptq_rq/run_summary.json) |
| moe-worktree | smoke/seed_main_gptq | 27.702528 | 2.39 | [Run summary](records/moe-worktree/smoke/seed_main_gptq/run_summary.json) |
| moe-worktree | smoke/seed_moe_gptq | 27.702528 | 2.42 | [Run summary](records/moe-worktree/smoke/seed_moe_gptq/run_summary.json) |
| workspace | Qwen3-8B/w4a16-quarot-gptq-requant | 10.123396 | 78.16 | [Run summary](records/workspace/Qwen3-8B/w4a16-quarot-gptq-requant/run_summary.json) |
