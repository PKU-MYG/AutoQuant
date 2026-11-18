# Cached Q/K scoring: validation record and plan

This page records what has been measured for cached attention-KL scoring
(`--scoring cached`, see [Cached scoring](qk_attention_objectives.md)) and
specifies the experiments that are still pending, with commands, matched
configurations, metrics and pass criteria.

**Status.** Correctness, applicability, CPU kernel timings and the Q/K RMSNorm
fallback have been validated, and so have a local Apple-silicon (MPS)
real-model run and a captured real layer. **No CUDA measurement exists yet.**
No CUDA speedup, CUDA memory figure, or multi-GPU result is claimed until the
pending experiments below have run.

| # | experiment | status |
|---|---|---|
| C1 | unit tests | completed |
| C2 | decision audit, FP64 and FP32 | completed |
| C3 | CPU kernel benchmark (three arms, blocks 4/16/64, FP64/FP32, memory) | completed |
| C4 | Q/K RMSNorm fallback on a real Qwen3 model | completed |
| C5 | applicability: unaffected paths bitwise identical to the pre-cache revision | completed |
| C6 | local MPS: captured-layer timing, Qwen2.5-1.5B end-to-end, held-out PPL, checkpoint consistency | completed (Apple MPS only) |
| P1 | CUDA kernel and end-to-end timing, peak GPU memory (no Q/K RMSNorm) | **pending** |
| P2 | multi-GPU correctness and cross-rank agreement | **pending** (CPU `gloo` unit test only) |
| P3 | exhaustive refinement and 128 x 2048 calibration scalability | **pending** |
| P4 | held-out PPL and checkpoint consistency on CUDA | **pending** |

## Completed

Hardware and software for C1-C6:
- Apple M5 Max, macOS 27.0.1, Python 3.11.17, torch 2.14.1, transformers 5.20.1.
- No CUDA device.
- Baseline revision: `0c83915` (full KL with scalar acceptance, before cached scoring).

### C1. Unit tests

```bash
for f in tests/test_qk_kl_cache.py tests/test_qk_default_objective_and_acceptance.py \
         tests/test_qk_full_attention.py tests/test_qk_joint_pipeline.py tests/test_qk_refinement_runner.py \
         tests/test_check_qk_checkpoints.py; do python -m pytest -q -p no:cacheprovider "$f"; done
```

`tests/test_qk_kl_cache.py` compares cached and direct scoring in FP64 and checks that they take identical decisions and end with identical codes. It covers:
- GQA, padding, windows, additive masks, attention scaling, bf16 storage, moment orders 4 and 6, and `min_gain_eps`;
- Q brackets holding the exact step;
- packed K steps, including large tilts;
- threshold equality and straddling brackets;
- the memory, RMSNorm and rollback fallbacks;
- staged projections;
- a 2-process `gloo` run equal to the single-process run;
- MPS caches on the CPU;
- option resolution and the pipeline log line.

### C2. Decision audit

`scripts/benchmark_qk_scoring.py --audit` scores every proposal of a cached
run three ways: with the cached scorer, with the direct scorer in the run
dtype, and with an FP64 recomputation (the "oracle"). It then runs both
trajectories to the end.

- **FP64.** Cached, direct and oracle agree on every proposal of every problem tested: synthetic, 1749 proposals over 4 rounds; captured Qwen2.5-1.5B layers 0 and 13, 419 proposals. The runs end with identical codes, and every bracket holds the oracle step.
- **FP32 (the production solver dtype).** The two scorers are not bitwise equivalent near the threshold.
  - On layer 0, 142 of 192 steps lie within the direct scorer's FP32 error (up to 1.8e-8) of the threshold. Direct scoring rejected 2 true decreases; cached scoring took every oracle decision.
  - The runs end with 8 different codes.
  - FP32 brackets certify the step of the FP32-rounded anchor, so 73 of 100 excluded the FP64 step without changing a decision.
  - Layer 13 and the synthetic problems showed no disagreement.

### C3. CPU kernel benchmark

```bash
python scripts/benchmark_qk_scoring.py --baseline-rev 0c83915 --device cpu --threads 6 \
  --dtypes float64 float32 --blocks 4 16 64 --repeats 7 --warmup 1 --samples 4 --tokens 256 \
  --proposal-budget 4 --rounds 1 --tile 32 --seed 11 --with-fallback --memory --audit \
  --audit-blocks 16 --audit-storage none bfloat16 --output benchmark.json
```

Matched across arms: inputs, start codes, dtype, threads, seed, rounds,
block and budget.
- Arms: the solver at `0c83915`, `--scoring direct` and `--scoring cached`.
- One warm-up, then alternating order. The median of 7 repetitions is reported.
- Synthetic layer with Qwen2.5-1.5B attention shapes, 4 x 256 tokens.

| dtype | block | baseline s | direct s | cached s | baseline / cached (range) | no pair cache s |
|---|---|---|---|---|---|---|
| FP64 | 4 | 1.339 | 1.325 | 0.737 | 1.82x (1.77-1.85) | 1.197 |
| FP64 | 16 | 4.618 | 4.562 | 0.850 | 5.43x (5.02-5.94) | 4.034 |
| FP64 | 64 | 16.749 | 16.668 | 1.636 | 10.24x (9.94-10.54) | 14.023 |
| FP32 | 4 | 1.190 | 1.197 | 0.659 | 1.80x (1.78-1.88) | 1.099 |
| FP32 | 16 | 4.131 | 4.148 | 0.759 | 5.44x (5.34-5.54) | 3.628 |
| FP32 | 64 | 14.938 | 14.945 | 1.132 | 13.20x (12.30-13.71) | 12.528 |

- Every arm's codes and decision sequence equal the baseline's.
- Direct costs what the baseline did; the saving comes from the cache.
- One direct verification is 88-99% logits and softmax, and the projection is 1-12%.
- Peak RSS was within noise across arms; the K pair cache is 13.5 MiB.

### C4. Q/K RMSNorm fallback (Qwen3)

Setup:
- Qwen3-0.6B (`Qwen/Qwen3-0.6B` @ `c1899de`), GPTQ W4 g128 asym act-order.
- Two refinements of the first 8 layers from the same checkpoint and tokens: default scoring and `--scoring direct`.
- Settings: budget 2, block 64, 8 x 512 tokens, MPS.

Results:
- The default run resolves to `cached`, and all 32 channel anchors fall back on `rmsnorm`.
- No cache was built; all 1742 proposals were scored directly in both runs.
- Both runs accepted 1719 proposals and rejected 23.
- Output checkpoint sha256 `7f208834` in both runs; `check_qk_checkpoints.py --max-differing-fraction 0` passes, with 0 codes different.
- All 255 non-q/k tensors are unchanged.
- Solver time: 417 s against 428 s.

### C5. Applicability

Same start checkpoint, tokens and settings at `0c83915` and on this
revision. Each pair below produced a bitwise-identical output checkpoint:
- independent ReQuant;
- `attention_prob_mse` (scalar);
- `attention_kl` with block acceptance;
- `logit`;
- `attention_kl` with scalar acceptance and `--scoring direct`.

### C6. Local MPS measurements (not CUDA)

**Captured layer.** Layer 0 of a Qwen2.5-1.5B W4 checkpoint (`--problem`), FP32, 2 blocks per side:

| block | baseline / cached |
|---|---|
| 4 | 1.6x |
| 16 | 5.3x |
| 64 | 15.2x |

At block 64 the runs diverge at proposal 40 for the FP32 reason in C2, and end with 8 codes different.

**Qwen2.5-1.5B end to end.** All 28 layers, `--proposal-budget 2`, block 64, 8 x 512 tokens:

| | direct | cached |
|---|---|---|
| solver phase | 3540 s | 193 s |
| refinement wall time | 3627 s | 279 s |
| launch to saved checkpoint | 3721 s | 371 s |

- **Held-out WikiText-2 test PPL:** start 9.7122, direct 9.71199, cached 9.71198.
- **Mean attention KL:** start 2.0689e-2, direct 2.0668e-2, cached 2.0668e-2.
- **Checkpoint consistency:** `check_qk_checkpoints.py` passes.
  - All 282 non-q/k tensors are unchanged.
  - 35 of about 6340 changed codes differ between direct and cached; a repeat of the cached run is identical.
- **Memory fallback** (`--cache-mb 1`, 4 layers): about 1.1x.

## Pending

Shared environment for the commands below (bash, one CUDA device unless stated):

```bash
export FP=/path/to/Qwen2.5-1.5B        # no Q/K RMSNorm; Qwen2.5-7B or Llama-3-8B for scale
export DATA=/path/to/wikitext-2-raw-v1  # --dataset-root
export OUT=/path/to/qk_cache_cuda
export REV=0c83915                      # pre-cache baseline revision
mkdir -p $OUT
# Start checkpoint (persists quantizers.pt):
python scripts/run_quantization.py --pretrained-model $FP --quantized-model-dir $OUT/gptq_w4g128 \
  --algorithm gptq --bits 4 --group-size 128 --w-asym --act-order --no-clip-scale-search \
  --n-samples 32 --seq-len 1024 --seed 0 --dataset wikitext2 --dataset-root $DATA --device cuda --disk-layerwise
# Shared refinement settings: every arm differs only in --scoring / --cache-mb / budget.
COMMON="--mode alternating --fp-model $FP --checkpoint $OUT/gptq_w4g128 --device cuda --objective attention_kl
  --acceptance scalar --rounds 1 --radius 2 --block 64 --tile 32 --n-samples 8 --seq-len 512 --seed 0
  --dataset wikitext2 --dataset-root $DATA"
```

Record GPU model, driver, CUDA, torch and `nvidia-smi` idle state with each
run, and run timed jobs alone on the device. Metrics come from each run's
`qk_refinement.json`:
- `phase_s.refine` (solver phase);
- `refinement_wall_s`;
- `per_layer[].kernel_time` (`prepare`, `solve_and_verify`, `cache_build`, `cache_score`);
- `per_layer[].counts`;
- `per_layer[].cache` (`builds`, `fallbacks`, `max_pair_cache_mb`);
- `peak_allocated_bytes` (`torch.cuda.max_memory_allocated`).

Process wall time and RSS come from `/usr/bin/time -v`.

### P1. CUDA kernel and end-to-end timing, peak GPU memory

**P1a, kernel.** Same matched configuration as C3, on CUDA (synchronized around every timed call):

```bash
python scripts/benchmark_qk_scoring.py --baseline-rev $REV --device cuda --dtypes float64 float32 \
  --blocks 4 16 64 --repeats 7 --warmup 1 --samples 4 --tokens 256 --proposal-budget 4 --rounds 1 \
  --tile 32 --seed 11 --with-fallback --memory --audit --audit-blocks 16 --output $OUT/kernel_cuda.json
```

**P1b, end to end.** Run the arms one at a time:

```bash
for arm in direct cached cached_repeat; do
  s=direct; [[ $arm == cached* ]] && s=cached
  /usr/bin/time -v python scripts/refine_qk_checkpoint.py $COMMON --proposal-budget 2 --scoring $s \
    --output-dir $OUT/$arm 2> $OUT/$arm.time
done
/usr/bin/time -v python scripts/refine_qk_checkpoint.py $COMMON --proposal-budget 2 --scoring cached \
  --cache-mb 1 --max-layers 4 --output-dir $OUT/cached_fallback 2> $OUT/cached_fallback.time
```

Metrics:
- Kernel: median, range and IQR per arm; per-repetition speedup; cache build and score time; proposals, accepted, fallbacks; `max_memory_allocated` per arm (`--memory`).
- End to end: solver phase, refinement wall, process wall; speedups computed from these at matched budget; GPU peak per arm; `max_pair_cache_mb`.

Pass criteria:
1. **FP64 kernel:** cached and direct codes and decisions equal the baseline's in every case (`same_codes_and_decisions_as_baseline`).
2. **FP32 kernel:** any divergence is reported with its first proposal. The audit shows 0 cached-vs-oracle disagreements.
3. **End-to-end route:** the cached arm has `scoring == "cached"`, `builds` > 0 in every layer, and no `rmsnorm` fallback. The fallback arm shows `memory` for every K anchor and `memory_q_pairs` for every Q anchor.
4. **Memory:** cached peak GPU memory minus direct peak is at most `1.5 * max_pair_cache_mb + 64` MiB, because one channel cache is live at a time.
5. **Speed:** cached solver phase < direct solver phase. Speedups are reported only as these measured ratios, with this configuration and hardware.

### P2. Multi-GPU correctness and cross-rank agreement

Under `torchrun`, the pipeline's joint Q/K solver all-reduces token sums and
takes one cache/fallback route per anchor across ranks (one reduction). It
also checks after every layer that all ranks hold identical codes:
`assert_ranks_agree` raises "ranks finished joint Q/K refinement with
different codes". The per-layer log line reports the scorer and the cache
route. On CUDA, run:

```bash
PIPE="scripts/run_quantization.py --pretrained-model $FP --algorithm gptq --bits 4 --group-size 128 --w-asym
  --act-order --no-clip-scale-search --seq-len 512 --seed 0 --dataset wikitext2 --dataset-root $DATA
  --disk-layerwise --requant --requant-qk-mode alternating --requant-qk-rounds 1 --requant-qk-block 64
  --requant-qk-proposal-budget 2"
# (a) cached vs direct at world sizes 1 and 2 (and 4 if available), 8 samples
python $PIPE --device cuda --n-samples 8 --quantized-model-dir $OUT/mg_w1_cached
torchrun --standalone --nproc_per_node=2 $PIPE --n-samples 8 --quantized-model-dir $OUT/mg_w2_cached
torchrun --standalone --nproc_per_node=2 $PIPE --n-samples 8 --requant-qk-scoring direct \
  --quantized-model-dir $OUT/mg_w2_direct
# (b) route agreement under uneven shards: 9 samples -> 5 / 4 windows per rank; a Qwen2.5-1.5B K channel needs
#     13.5 MiB per 512-token window, so 60 MiB fits rank 1 (54 MiB) but not rank 0 (67.5 MiB)
torchrun --standalone --nproc_per_node=2 $PIPE --n-samples 9 --requant-qk-cache-mb 60 \
  --quantized-model-dir $OUT/mg_w2_uneven 2>&1 | tee $OUT/mg_w2_uneven.log
torchrun --standalone --nproc_per_node=2 $PIPE --n-samples 9 --requant-qk-cache-mb 80 \
  --quantized-model-dir $OUT/mg_w2_uneven_fits 2>&1 | tee $OUT/mg_w2_uneven_fits.log
for d in mg_w1_cached mg_w2_cached mg_w2_direct mg_w2_uneven mg_w2_uneven_fits; do
  python scripts/eval_qk_checkpoint.py --checkpoint $OUT/$d --fp-model $FP --dataset-root $DATA --device cuda \
    --seq-len 2048 --max-batches 0 --logit-windows 4 --split test --output $OUT/eval_$d.json
done
```

Pass criteria:
1. **Agreement:** every run exits 0, so the codes checksum agreed on every layer, and no rank times out.
2. **Route in (a):** the cached runs log `cached scoring (cache builds q…/k…, fallbacks none)` on every layer.
3. **Route in (b), `--requant-qk-cache-mb 60`:** every layer logs `memory=` K fallbacks, i.e. both ranks took the fallback route, and Q keeps its pairs. With 80 MiB, every layer logs `fallbacks none`.
4. **Same world size:** cached vs direct test PPL within 0.1% relative.
5. **Across world sizes 1 and 2:** test PPL within 0.5% relative. GPTQ's Hessian all-reduce changes summation order, so checkpoints are not expected to be bitwise equal across world sizes.

### P3. Exhaustive refinement and 128 x 2048 calibration scalability

**P3a, budget scaling to exhaustive.** Run budgets 2, 8 and 32 (and 0, exhaustive) on the first layer(s), at matched settings:

```bash
for b in 2 8 32; do for s in direct cached; do
  python scripts/refine_qk_checkpoint.py $COMMON --max-layers 2 --proposal-budget $b --scoring $s \
    --output-dir $OUT/budget${b}_$s
done; done
# exhaustive (budget 0): cached on one layer; direct only if the budget-32 scaling projects under 24 h
python scripts/refine_qk_checkpoint.py $COMMON --max-layers 1 --proposal-budget 0 --scoring cached \
  --output-dir $OUT/exhaustive_cached
```

Metrics: solver phase and proposals per run; solver seconds per proposal; objective after; strict descent; cached-vs-direct differing codes at each budget.

Pass criteria:
1. Every run has `strict_descent_every_code`, and module verification keeps every layer.
2. Cached solver seconds per proposal at budgets 8, 32 and 0 are at most 1.5x the budget-2 value, i.e. the cost per proposal does not grow with the budget.
3. At each matched budget, `check_qk_checkpoints.py --max-differing-fraction 0.01` passes for direct vs cached.
4. The exhaustive objective after is no worse than budget 32's.

**P3b, 128 x 2048 calibration** (the default refinement calibration). A Qwen2.5-1.5B pair cache then needs about 27 GiB per K channel and 4.5 GiB per Q channel:

```bash
BIG="$COMMON --n-samples 128 --seq-len 2048 --max-layers 1 --proposal-budget 2"  # later flags override COMMON's
python scripts/refine_qk_checkpoint.py $BIG --scoring direct --output-dir $OUT/big_direct
python scripts/refine_qk_checkpoint.py $BIG --scoring cached --output-dir $OUT/big_cached_default
python scripts/refine_qk_checkpoint.py $BIG --scoring cached --cache-mb 32768 --output-dir $OUT/big_cached_32g  # >= 40 GB GPU
```

Metrics: fallback counts per side, `max_pair_cache_mb`, peak GPU memory, solver phase, differing codes.

Pass criteria:
1. **Default `--cache-mb 2048`:** every K anchor falls back with `memory` and every Q anchor with `memory_q_pairs`, matching `qk_kl_cache.pair_bytes`. No out-of-memory.
2. **`--cache-mb 32768`:** no K fallback, and peak GPU memory satisfies the bound in P1, criterion 4.
3. `check_qk_checkpoints.py --max-differing-fraction 0.01` passes for each cached arm against direct.
4. Solver phases are reported per arm. The default-limit arm is expected near the 1.1-1.2x of the C6 fallback; this is not a claim.

### P4. Held-out PPL and checkpoint consistency on CUDA

These use the P1b checkpoints:

```bash
for d in gptq_w4g128 direct cached; do
  python scripts/eval_qk_checkpoint.py --checkpoint $OUT/$d --fp-model $FP --dataset-root $DATA --device cuda \
    --seq-len 2048 --max-batches 0 --logit-windows 4 --split test --output $OUT/eval_$d.json
done
python scripts/check_qk_checkpoints.py $OUT/gptq_w4g128 $OUT/direct $OUT/cached $OUT/cached_repeat \
  --max-differing-fraction 0.01 --output $OUT/check.json
python scripts/check_qk_checkpoints.py $OUT/gptq_w4g128 $OUT/cached $OUT/cached_repeat --max-differing-fraction 0
```

Metrics: test PPL, held-out q/k logit MSE, mean and max attention KL, and mean attention-output error, for the start, direct and cached checkpoints; the checker report.

Pass criteria:
1. Both checker commands exit 0. That means non-q/k tensors and `quantizers.pt` are unchanged, every q/k weight is on its grid, and direct vs cached differ in at most 1% of changed codes (MPS: 0.55%). It also means a repeated cached run is identical.
2. Cached vs direct test PPL within 0.1% relative (MPS: 1e-6).
3. Mean attention KL and mean attention-output error within 1% relative.
