# AutoQuant Evaluation Results

Updated December 1, 2026 (UTC) from saved evaluation JSON, run summaries, and test logs. Lower perplexity (PPL) is better. Each reported change uses the baseline from the same comparison. The November 3 archive covers PPL and ten-task accuracy for Qwen3.5 and Qwen3.8. [November 3 quantization results](quantization_results.md)

## GLA-340M W3 g128

### Results from `feature/gla-greedy-only`

Both refinements at `a86208a` used the same GPTQ checkpoint and 16 calibration windows of 1,024 tokens. Each ran for four rounds with two-GPU data parallelism. PPL covers every 2,048-token WikiText-2 test window. Held-out errors use the first eight windows. [Branch implementation notes](https://github.com/PKU-MYG/AutoQuant/blob/a86208a2922f40685b6b756c407d9097648f845c/docs/gla_readout_qk.md)

| Method | PPL | PPL change vs. GPTQ | Post-norm readout relative error | Attention output relative error |
| --- | ---: | ---: | ---: | ---: |
| GPTQ | 17.238461 | — | 3.8140% | 4.5576% |
| GPTQ + independent Q/K ReQuant | **17.234453** | −0.004007 | 3.7278% | 4.4986% |
| GPTQ + GLA state surrogate (λ = 0.01) | 17.330807 | +0.092346 | 4.4498% | 4.9507% |

The state surrogate reduced pre-normalization head-output MSE from 3.199 million to 1.432 million. PPL and both held-out relative errors increased. The recorded pytest run finished with **144 passed and 3 warnings**.

### Comparison with 512 calibration windows

The runs at `7a1d8ba` used 512 WikiText-2 training windows of 2,048 tokens with seed 0 and the same test protocol as above. Quantization wall time includes the starting quantization run and any offline refinement through checkpoint save. Evaluation was timed separately.

| Method | PPL | PPL change vs. GPTQ | Attention output relative error | Quantization wall time (min) |
| --- | ---: | ---: | ---: | ---: |
| GPTQ | 17.193966 | — | 4.4930% | 13.37 |
| GPTQ + Q/K-only ReQuant | 17.169006 | −0.024960 | 4.4183% | 28.65 |
| GPTQ + GLA Q/K readout refinement | 17.168318 | −0.025648 | 4.2870% | 63.79 |
| GPTQ + full-model ReQuant | **17.023077** | **−0.170889** | 3.8623% | 18.70 |
| GPTQ + full-model ReQuant + GLA Q/K readout refinement | 17.071314 | −0.122652 | 3.8438% | 68.80 |

Adding GLA readout refinement after full-model ReQuant took another 50.10 minutes. Attention output relative error fell by 0.0185 percentage points and PPL rose by 0.048237.

The shared-curvature runs reused the calibration and starting checkpoints above. The timing comparison covers refinement and propagation from the same starting checkpoint.

| Starting checkpoint | PPL after shared-curvature refinement | PPL change vs. starting checkpoint | Earlier GLA readout → shared curvature (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| GPTQ | 17.194401 | +0.000435 | 2,600.65 → 303.17 | 8.58× |
| GPTQ + full-model ReQuant | 17.023008 | −0.000069 | 2,595.39 → 292.26 | 8.88× |

Each shared-curvature run accepted updates on one of 48 layer/projection pairs and changed 5,768 integer codes.

### Additional GLA checks

- At `7a1d8ba`, four-GPU runs with 128 calibration windows of 2,048 tokens recorded PPL of **17.238461** for GPTQ, **17.227407** for independent Q/K ReQuant, and **17.218695** for the state surrogate. Each refined run produced matching codes across its ranks.
- In the first-two-layer verification comparison at the same commit, switching from `block` to `none` reduced end-to-end refinement time from 42.44 s to 23.40 s. PPL moved from 17.290834 to 17.289190, and 11.84% of the codes in the refined layers differed.
- The post-norm experiment at `7e2af15` completed a one-layer smoke run. The resulting checkpoint scored 17.535013 PPL. The associated pytest run recorded 316 passed and 1 failed. The failing test was `test_channel_statistics_reach_the_solver_in_float64_on_the_device`.

The earlier fixed-order experiments used their own GPTQ starting checkpoints. At `b77ab25`, the common start scored 17.238461 PPL. Independent Q/K ReQuant reached 17.229420, the pre-norm GLA readout objective reached 17.345064, and the state surrogate reached 17.321682. The diagnosis archive includes window-level bootstrap comparisons, objective weighting, update-budget matching, and layer/projection reverts. [GLA readout diagnosis](results/2026-12-01/gla-readout-diagnosis.md)

A two-layer GLA-340M test with 16 calibration windows recorded end-to-end times of 205.16 s for NumPy, 42.19 s for one-GPU Triton, and 28.32 s for two-GPU Triton. The two single-GPU outputs had identical hashes. The two-GPU hash differed. The corresponding test log recorded 237 passed and 1 failed. [GLA backend validation](results/2026-12-01/records/workspace/gla_perf_check/validation_summary.json)

The `1cbd367` branch supplies a protocol for K → V → Q sweeps and exact post-norm code selection. The saved experiment records in this snapshot cover Q/K refinements and the post-norm smoke run. [K → V → Q protocol](https://github.com/PKU-MYG/AutoQuant/blob/1cbd367cfdc654e17d55d99bd8ea900fc3b4384f/docs/gla_readout_qk.md)

## Qwen2.5-1.5B W4 g128 Q/K cached scoring

The single-GPU comparison at `24da33a` used an RTX 4090 and a common GPTQ checkpoint with ClipSearch disabled. Both runs refined all 28 layers in FP32 with `attention_kl` and per-code acceptance, eight calibration windows of 512 tokens, a proposal budget of 2, and one round. PPL covers all 2,048-token WikiText-2 test windows. Held-out attention KL uses 8,192 tokens. [Validation protocol](https://github.com/PKU-MYG/AutoQuant/blob/24da33a3b468642ad68adc5e925e9589903a71a3/docs/qk_cached_scoring_validation.md)

| Method | PPL | Held-out attention KL | Solver time (s) | Refinement launch to saved checkpoint (s) | Peak CUDA allocation (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting GPTQ | 9.718161 | 0.02058447 | — | — | — |
| `direct` | 9.717913 | 0.02056418 | 2,413.38 | 2,554.38 | 3,896.94 |
| `cached` | 9.717915 | 0.02056428 | 169.51 | 309.59 | 1,822.05 |

The first cached run delivered a **14.24× solver speedup** and an **8.25× speedup from launch to saved checkpoint**. Its PPL was about 0.0000019 higher than direct scoring. The 30 differing codes were within the checker threshold. A cached repeat took 489.16 s and reproduced all codes from the first cached run.

| Additional check | Recorded result |
| --- | --- |
| Proposal budget sweep at 2, 8, and 32 | Direct and cached differed by 17, 125, and 621 codes. All three exceeded their respective checker limits of 3.92, 15.14, and 56.02. |
| Two-GPU direct vs. cached | PPL rose from 10.005827 to 10.028850, a relative increase of 0.2301% against a 0.1% threshold. |
| One-GPU vs. two-GPU cached | PPL rose from 10.012246 to 10.028850, a relative increase of 0.1658% within the 0.5% threshold. |
| Single layer with 262,144 calibration tokens | Refinement took 3,886.33 s with direct scoring and 3,353.54 s with cached scoring. |
| Single-layer exhaustive refinement (proposal budget 0) | Cached scoring completed refinement in 13,592.13 s. |

The branch's earlier CPU microbenchmarks recorded 1.80× to 13.20× solver speedups over the pre-cache implementation across tested dtypes and block sizes. Its Apple MPS experiment measured 3,721 s → 371 s from launch to checkpoint save, with PPL 9.71199 → 9.71198. A Qwen3-0.6B RMSNorm fallback check recorded zero differing codes. [CPU and MPS validation record](https://github.com/PKU-MYG/AutoQuant/blob/24da33a3b468642ad68adc5e925e9589903a71a3/docs/qk_cached_scoring_validation.md)

## Llama 3 8B ReQuant strategies

The November 9 pairs used GPTQ + QuaRot + ReQuant with ClipSearch and four GPUs. All runs used 128 calibration windows of 2,048 tokens. The W4A4 configurations requested 512 windows and received 128 from cache. PPL was measured on a WikiText-2 subset with 2,048-token windows. Quantization times come from `run_summary.json.elapsed_min`.

| Precision | `cyclic` → `parallel_greedy` quantization time (min) | Speedup | WikiText-2 subset PPL | PPL change |
| --- | ---: | ---: | ---: | ---: |
| W4A16 | 98.31 → 36.02 | **2.73×** | 6.452325 → 6.448464 | −0.003861 |
| W4A4 | 97.65 → 41.10 | **2.38×** | 7.424788 → 7.398067 | −0.026721 |

A separate W4A16 attempt with attention-KL refinement stopped with a CUDA out-of-memory error before completing PPL evaluation.

Two other completed W4A16 variants recorded PPL **6.5403** for the GPTQ baseline and **6.4432** for the separate greedy run with `min_gain_eps=0.1`. The matched rows above use `min_gain_eps=0.2` for W4A16 and `0.1` for W4A4. The November 24 note also reports Phase 2 speedups of 20.03× and 8.79×, respectively. [Full timing table](results/2026-12-01/historical-benchmarks.md#llama-3-requant-phase-2)

## Historical quantization and serving

The November 3 full WikiText-2 and ten-task accuracy archive records Qwen3.8-27B PPL of 7.0499 for BF16 and 7.2603 for W4A16 GPTQ + QuaRot + ReQuant. Their ten-task averages were 70.68% and 70.26%. The Qwen3.5-35B-A3B W4A16 GPTQ + QuaRot run recorded 6.7511 PPL and 72.04% on the ten-task vLLM suite. [November 3 evaluation protocol and scores](quantization_results.md)

The earlier Qwen3.5-35B-A3B notes use a 16-window WikiText-2 subset. They record PPL of 6.4519 for BF16, 6.7232 for W4 RTN + QuaRot + ReQuant with ClipSearch, and 13.5513 for the separately evaluated W4A4 checkpoint. An earlier ten-task comparison records 71.95% for BF16 and 71.56% for non-rotated W4A16 RTN + ReQuant. These runs have their own evaluation settings. [Historical quality tables](results/2026-12-01/historical-benchmarks.md#qwen35-quantization-and-accuracy)

In the historical four-GPU vLLM results, the packed INT4 GPTQ + ReQuant export reached 3,125.39 decode tokens/s at batch 32, with 128 prompt tokens and 64 generated tokens per request. BF16 reached 1,843.24 tokens/s. A separate prefill benchmark at batch 32 and 1,024 input tokens recorded 21,123.82 tokens/s for the same INT4 export and 15,663.59 for BF16. [Serving and prefill tables](results/2026-12-01/historical-benchmarks.md#qwen35-vllm-generation)

The earlier Llama 3, Qwen3-8B, Qwen3-0.6B, packed INT4, and GPTQ/GPTAQ smoke results are available with their configurations and run summaries. [Run inventory](results/2026-12-01/README.md#run-inventory)

## Source records

The December snapshot contains per-run results, configurations, timings, test outcomes, and a provenance manifest. The run inventory links to both detailed records and a tab-separated metric index. [December 1 archive](results/2026-12-01/README.md)
