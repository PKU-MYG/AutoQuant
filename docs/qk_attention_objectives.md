# Full attention objectives for saved GPTQ checkpoints

`scripts/refine_qk_checkpoint.py --mode alternating` runs `attention_kl` by
default; `--objective attention_prob_mse` selects the other full-distribution
loss. The same default applies to `--requant-qk-mode alternating` in the
pipeline and to `QKRefineSettings`, `JointQKSettings`, `QKRefineHParams` and
`alternating_qk_refine`. The result JSON records the resolved objective
options (`objective_options`) at the run level and the objective and
acceptance mode at the layer level.

The legacy teacher-top-k quadratic surrogate (`teacher_topk_kl_surrogate`) and
the raw logit MSE (`logit`) run only when named. The old alias `softmax` is
rejected as ambiguous. `--topk` / `--temperature` with a full objective, or
`--proj-weight > 0`, are errors: they neither switch to the surrogate nor pass
silently.

## Objective and update contract

For each valid query/head row, with teacher and student on their own layer
inputs, the losses are

\[
L_{KL}=\sum_u p_u^*(\log p_u^*-\log p_u),\qquad
L_{MSE}=\tfrac12\sum_u(p_u-p_u^*)^2.
\]

All reported objective values are averages over valid query/head rows across
all calibration windows. Padding, causal visibility, sliding windows, finite
additive attention biases, the module's scaling, projection bias, rotate-half
RoPE and per-head Q/K RMSNorm are included. Unsupported attention geometry is
detected by comparing reconstructed attention with the actual module. The
saved-checkpoint runner uses the existing per-layer mask context for mixed
full/sliding attention stacks.

The full-precision stream and student stream propagate separately. Each uses
its own embeddings, normalization, V and output projection. Quantization scales
and zero points are fixed. Only Q/K weight codes change.

For one output row and active input columns, let `f` be the Jacobian of the
scaled logits with respect to the active weights. Define

\[
\bar f=\sum_u p_u f_u,\qquad j_u=p_u(f_u-\bar f).
\]

The block uses the current student's distributions:

\[
g_{KL}=\sum_u(p_u-p_u^*)f_u,\quad
H_{KL}=\sum_u p_u(f_u-\bar f)(f_u-\bar f)^T,
\]

\[
g_{MSE}=\sum_u(p_u-p_u^*)j_u,\quad
H_{GN}=\sum_u j_u j_u^T.
\]

These quantities are summed over calibration rows and divided by the global
valid-row count. K blocks include every query head sharing the active K head.
Q blocks use query-token input features; K blocks use key-token features. For
RMSNorm, with `rms = sqrt(mean(raw**2) + eps)`, the derivative before RoPE is

\[
\partial_i \operatorname{RMSNorm}(r)
=\gamma\odot\left(e_i/\mathrm{rms}
-r\,r_i/(h\,\mathrm{rms}^3)\right).
\]

Legal integer moves include zero, respect the code bounds and `--radius`, and
remain within `--max-displacement` of the starting codes. For a move `m` and
scale `s`, the proposal uses `a=m*s`:

\[
\widehat{\Delta L}=a g_j+\tfrac12a^2 H_{jj},\qquad
g_{work}\leftarrow g_{work}+aH_{:,j}.
\]

The block's g/H is reused during the CPU code scan. Q statistics exploit the
rank-one feature structure to avoid a query-by-key-by-block Jacobian tensor.
K statistics use a query tile, including all visible keys, and sum the GQA
contributions. There is one statistics transfer per proposed block, rather
than accelerator scalar reads for each coordinate.

A staged head is recomputed from its candidate weights, including the changed
RMSNorm denominator and the checkpoint's storage-dtype rounding. With actual
`eta = z_new - z_current`, exact scoring uses

\[
\Delta L_{KL}=\log\sum_u p_u e^{\eta_u}-\sum_u p_u^*\eta_u,
\]

\[
\Delta L_{MSE}=(p-p^*)^T\Delta p+\tfrac12\|\Delta p\|^2.
\]

The implementation centers eta before stable log-sum-exp and uses `expm1`
for small probability differences. Verification probabilities and sums use
FP64. On MPS, those tiled calculations run on CPU because MPS does not support
FP64; projections and proposal statistics remain FP32 on MPS. CPU transfers
and verification are included in refinement time.

Only a finite decrease larger than the threshold

```text
tau = max(accept_atol, min_gain_eps * L_A / D_A)
```

is committed (`loss_before - loss_after > tau`; equality rejects), and a
rejected candidate never modifies the codes or cached projections. This is
ReQuant's `min_gain_eps * L_row / d_in` rule on the attention loss: `L_A` is
the current mean loss (over all `N` valid query/head rows) of the affected
rows, one query head for a Q channel and every query head sharing the KV head
for a K channel, and `D_A = head_dim * in_features` allocates that head loss
per weight. `--qk-min-gain-eps` (pipeline: `--requant-qk-min-gain-eps`,
`quant.requant.qk.min_gain_eps`) sets the coefficient; the default 0 keeps the
absolute `--accept-atol` (default `1e-12`) alone and skips the `L_A`
bookkeeping. ReQuant's own default of 0.2 is calibrated for reconstruction
loss and has not been recalibrated for mean KL. `--block` sets the
statistics granularity (columns sharing one g/H); `--acceptance` sets what one
exact check commits:

* `scalar` (default; the strict-descent mode): the block's g/H proposes each
  column's move in turn, with `g_work` updated only by moves already
  committed. Every proposed code is scored exactly as a one-code change of the
  latest committed state (current codes and projection caches) and committed
  alone if the loss strictly decreases. Columns whose model predicts no
  decrease are not evaluated. A budget that runs out mid-block keeps the
  commits made so far, since each was verified on its own. Every committed
  update is therefore one code with an exact decrease.
* `block`: the whole proposed block is scored once and committed if its
  endpoint loss decreases. Codes inside an accepted block can individually
  raise the loss; `tests/test_qk_default_objective_and_acceptance.py` contains
  such a case. A rejected block is split, with fresh statistics after any
  successful smaller block. Single-column blocks enumerate all legal nonzero
  moves and compare with zero; an enumeration that does not fit the remaining
  exact-evaluation budget is discarded.

## Cached scoring (scalar acceptance of `attention_kl`)

`--scoring cached` (the default for `attention_kl` with scalar acceptance)
scores proposals without recomputing logits; `--scoring direct` recomputes
the candidate projection and every logit it touches, as before. In FP64 both
take the same decisions (the tests and `scripts/benchmark_qk_scoring.py`
compare codes and the proposal decision sequence). With FP32 projections, the
solver dtype of the pipeline and of checkpoint refinement, they measure the
step differently and can decide near-threshold moves differently (see
below). Without Q/K RMSNorm a stored-weight change moves the logits affinely.
With `y` the raw output-channel shift since the
anchor, `beta` the RoPE-aware logit direction and `p0` the anchor student
probabilities, the exact change of the mean KL is

```text
Phi(y) = (1/N) sum_r [ log sum_u p0_ru exp(beta_ru y) - sum_u pi_ru beta_ru y ]
```

(`y = y_t` per query for Q, `y = y_u` per key for K), and a move's exact step
is `Phi(y + a x_j) - Phi(y)`, with `a` the stored-weight displacement after
storage-dtype rounding. Each statistics block anchors its channel at the
latest committed state:

* **K**: `p0` and `beta` of every visible pair of the query heads sharing the
  KV head are cached in FP64, packed per query chunk (each chunk keeps only
  its causal/window key range). Every proposal is scored exactly from them
  (`log1p(sum p0 expm1(eta) / mass)` for tilts up to 1, log-sum-exp beyond),
  with no QK matrix product.
* **Q**: one shift per query row, so the row potential `g y + log Z(y)` with
  `Z(y) = E_p0 exp(y b)`, `b = beta - mu`, `g = mu - E_pi beta`, is bracketed
  by central moments `c_k = E_p0 b^k / k!` and `C = max |b|`:
  `log A <= log Z <= log A + log1p(E / A)`, `A = max(1, 1 + sum_{k<n} c_k y^k)`,
  `E = exp(|y| C) c_n |y|^n`. `--q-moment-order` sets `n`: 4 (default) or 6.
  The step bracket subtracts the incumbent's bracket, so it covers every code
  accepted since the anchor. A move is accepted if the upper bound is below
  `-tau`, rejected if the lower bound is at least `-tau`, and otherwise
  scored exactly from the cached pairs. With `min_gain_eps > 0` the bracket
  on `L_A` gives `[tau_low, tau_high]`: accept against `tau_high`, reject
  against `tau_low`.

Brackets are widened by an FP64 rounding allowance. In an FP64 solver the
cached steps and brackets are those of the stored weights, and both scorers
take the same decisions. With FP32 projections (the solver dtype of the
pipeline and of checkpoint refinement) both start from FP32-rounded
projections: the cache measures the step of that rounded anchor in FP64, the
direct scorer the difference of two FP32-rounded sets of logits. Neither is
then the exact step of the FP64 loss, and a bracket certifies the step of the
rounded anchor only. On layer 0 of a Qwen2.5-1.5B W4 checkpoint (8 x 512
tokens, 192 proposals) the cached steps were within 2.2e-9 of an FP64
recomputation (median 3e-11) and took every FP64 decision, the direct FP32
steps were off by up to 1.8e-8 (median 2e-10) and rejected 2 true decreases,
and 73 of 100 brackets excluded the FP64 step without changing a decision.
FP32 runs of the two scorers therefore end with slightly different codes.
Channels with Q/K RMSNorm
(nonlinear in `y`), `attention_prob_mse`, block acceptance, a visible pair
whose FP64 probability underflows, and a K pair cache above `--cache-mb`
(default 2048 MiB per channel) use the direct scorer. A Q channel above the
limit keeps the moment bracket and scores inconclusive moves directly.
Data-parallel runs reduce every sum and take every fallback decision on all
ranks together. Committed codes are written immediately; their head
projection is recomputed once, when it is next read (statistics, metrics,
direct scoring, guard or callbacks), instead of after every commit.

**When it applies.** Only the alternating Q/K solver with `attention_kl`
and scalar acceptance uses the cache (`requant.qk.mode: alternating`, the
saved-checkpoint `--mode alternating`). Independent ReQuant of q/k, every
other linear, the other objectives and block acceptance are unchanged, so
installing this does not speed up runs that do not use that solver. Within
it, the pair cache of one channel holds `16 * heads * S * sum_c rows_c *
keys_c` bytes (`qk_kl_cache.pair_bytes`): for full causal attention with 8
query chunks per window, about `9 * heads * S * T^2` bytes, with `heads = 1`
for a Q channel and `heads = n_heads / n_kv_heads` for a K channel, and `S`
the local windows (per rank under data parallelism). At `T = 2048` that is
36 MiB per window and head: with 6 query heads per KV head (Qwen2.5-1.5B) a
K channel needs 216 MiB per window, so the default 2048 MiB limit covers 9
local windows, and the default calibration of 128 windows (27 GiB per K
channel, 4.5 GiB per Q channel) runs K with the direct scorer and Q with the
bracket plus direct scoring of inconclusive moves. Raise `--cache-mb` (it is
FP64 memory on the scoring device: the GPU, or the CPU under MPS) or shard
the windows to keep the exact cached K path.

The layer record's `cache` reports builds, fallbacks with reasons, bracket
accepts/rejects, exact cached evaluations (and those of an incumbent last
accepted by bracket), log-sum-exp evaluations, direct evaluations, the
largest pair cache, bracket widths and build/score time. Each proposal in
`proposal_diagnostics` carries `decided_by` (`interval`, `cached_exact` or
`direct`), `tau`, the bracket `interval` and `exact` (NaN for a bracket-only
decision). `--exact-budget` counts every verified proposal however it was
scored, so a budgeted run visits the same proposals with either scorer.

Each layer record reports `committed_updates`: the number of committed
updates and codes, the largest number of codes in one update, the largest
(least negative) exact delta, `max_certified_delta` (exact, or the bracket's
upper bound for bracket-only commits), the bracket sums of bracket-only
commits, and `accounting_error`, the end-to-end loss change minus the
committed deltas (bracket midpoints for bracket-only commits;
`accounting_tolerance` is their summed half-width). It also reports
`strict_descent_every_code`, which is true when every committed update was a
single code and no sweep was rolled back. A final module-level check scores the
actual serialized weights and rolls the layer back if their selected loss did
not decrease. The legacy attention-output guard is off by default for the full
objectives; `--guard` re-enables it, and its sweep rollbacks then clear
`strict_descent_every_code`.

### Scorer benchmark

`scripts/benchmark_qk_scoring.py` times `refine_attention` alone (no model
loading, propagation, I/O or evaluation) for three arms with identical
inputs, start codes, dtype, threads, seed, rounds, block and budgets: the
solver at `--baseline-rev` (default `0c83915`, before cached scoring),
`--scoring direct` and `--scoring cached`; `--with-fallback` adds cached
scoring with a ~0 MiB pair limit (the memory fallback). Arms alternate
order every repetition after a warm-up; accelerator work is synchronized
around each timed call. It reports median, range and IQR, per-repetition
speedups, cache build/score time, proposal, accepted-update and fallback
counts, and whether codes and the proposal decision sequence equal the
baseline's. `--memory` measures each arm's peak memory in a fresh process,
`--audit` scores every proposal of a cached run with the cached scorer, the
direct scorer in the run dtype and an FP64 recomputation, and `--problem`
replaces the synthetic layer with one captured from a real refinement run.

```bash
python scripts/benchmark_qk_scoring.py --baseline-rev 0c83915 --device cpu --threads 6 \
  --dtypes float64 float32 --blocks 4 16 64 --repeats 7 --warmup 1 --samples 4 --tokens 256 \
  --proposal-budget 4 --rounds 1 --tile 32 --seed 11 --with-fallback --memory --audit \
  --audit-blocks 16 --audit-storage none bfloat16 --output benchmark.json
```

Apple M5 Max CPU, 6 threads, torch 2.14.1; synthetic layer with
Qwen2.5-1.5B attention shapes (1536 inputs, 12 query / 2 KV heads, head
dim 128, W4 g128 RTN start), 4 x 256 tokens, 4 statistics blocks per side,
one round; median of 7 repetitions (range of the per-repetition speedup):

| dtype | block | baseline s | direct s | cached s | baseline / cached | no pair cache s |
|---|---|---|---|---|---|---|
| FP64 | 4 | 1.339 | 1.325 | 0.737 | 1.82x (1.77-1.85) | 1.197 |
| FP64 | 16 | 4.618 | 4.562 | 0.850 | 5.43x (5.02-5.94) | 4.034 |
| FP64 | 64 | 16.749 | 16.668 | 1.636 | 10.24x (9.94-10.54) | 14.023 |
| FP32 | 4 | 1.190 | 1.197 | 0.659 | 1.80x (1.78-1.88) | 1.099 |
| FP32 | 16 | 4.131 | 4.148 | 0.759 | 5.44x (5.34-5.54) | 3.628 |
| FP32 | 64 | 14.938 | 14.945 | 1.132 | 13.20x (12.30-13.71) | 12.528 |

All arms took the baseline's decisions and final codes in every case. The
direct scorer costs what the baseline did; the saving is the cache. One
direct evaluation is mostly logits and softmax (88-99%: the candidate
logits plus the current and teacher logits of every affected head), the
projection only 1-12%; a cached K step costs about 1/35 of a direct one, a
cached exact Q step 1/20, a Q bracket 1/400, and a cache build 0.7-0.9
direct evaluations, so a block pays off from its second proposal. Larger blocks reuse one anchor for
more proposals, hence the growing speedup. Without the pair cache (K direct,
Q bracket only) the gain is 1.1-1.2x. Peak process memory did not change
measurably at this size (the K pair cache is 13.5 MiB).

These are CPU kernel measurements on a synthetic layer. On layer 0 of a
Qwen2.5-1.5B GPTQ W4 checkpoint (`--problem`, 8 x 512 tokens, FP32 on Apple
MPS, 2 blocks per side) the same comparison gave 1.6x, 5.3x and 15.2x at
blocks 4, 16 and 64. At block 64 the runs diverge at proposal 40, a
near-threshold decrease that the FP32 direct scorer rejects and the cached
one accepts (see the FP32 note above), and end with 8 codes different.

A whole refinement also includes loading, propagation, the exact module
verification, diagnostics and saving, which caching does not change. On that
checkpoint (all 28 layers, `--proposal-budget 2`, block 64, 8 x 512 tokens,
MPS, FP32), the solver phase took 3540 s direct and 193 s cached, and the run
from launch to the saved checkpoint 3721 s and 371 s. Held-out PPL (9.7120 for
both) and attention metrics matched to four digits, and 35 of 6340 changed
codes differ. With the default 128 x 2048 calibration the K caches exceed
`--cache-mb` and the gain falls to the 1.1-1.2x of the fallback. On Qwen3
(Q/K RMSNorm) every channel falls back to the direct scorer: a default and a
`--scoring direct` refinement of Qwen3-0.6B produced identical checkpoints,
with no speedup.

CUDA timings have not been measured. [Cached scoring validation](qk_cached_scoring_validation.md)
records everything measured so far. It also gives the commands, matched
configurations and pass criteria of the pending CUDA, multi-GPU,
exhaustive-budget and 128 x 2048 experiments. `scripts/check_qk_checkpoints.py`
checks refined checkpoints against their start: unchanged non-q/k tensors and
quantizers, q/k on the grid, and the codes differing between runs.

## Budgets and diagnostics

`--proposal-budget` is the number of root (statistics) blocks per side per
round; zero means an exhaustive sweep. A deterministic seeded schedule is
shared between KL and probability MSE. `--exact-budget` caps candidate checks
per side per round, including rejected proposals, fallback and diagnostic
probes; zero is unlimited. With scalar acceptance one root block costs at
most `block` exact checks; with block acceptance a rejected block can cost
up to about `block * (2 * radius + 1)` through splitting and enumeration.
Both methods use the same displacement cap, rounds, radius, block size and
budget limits. Actual evaluation counts can differ because their proposals
and rejection rates differ.

`--diagnostic-limit` adds one-code probes from block proposals (block
acceptance only: under scalar acceptance every proposal is already an exact
one-code observation, recorded with source `scalar_commit`). JSON retains
their predicted and exact changes, code offsets, whether a move was accepted,
and whether the observation came from a block, a probe or scalar enumeration.
`proxy_accuracy` includes absolute/relative error p50/p90/p99/max, nonfinite
counts and sign disagreements. Sign comparisons exclude observations where
either delta has magnitude at most `--near-zero`; relative errors exclude
near-zero exact deltas. The default threshold is `1e-10` in **mean objective
units**. Rejected-block and no-op-block counts are separate.

The independent arm invokes the original ReQuant solver. It shares the source,
data, seed, radius and sweep count. It still visits the original full set of
coordinates; attention-block budgets are not work units of independent
ReQuant. This distinction must accompany comparisons of its cost with a
budgeted attention run.

## Reproduce the matched experiment

Use a fake-quant GPTQ W4 checkpoint containing `quantizers.pt`. Profiling and
the full experiment use fresh child processes and preserve exact argument
lists in `commands.jsonl`. The driver checks source and calibration hashes and
verifies non-Q/K tensor contents have not changed.

```bash
python scripts/benchmark_qk_objectives.py \
  --fp-model /path/to/full-precision-model \
  --checkpoint /path/to/gptq-w4 \
  --dataset-root /path/to/datasets \
  --output outputs/qk_attention \
  --device cuda:0 --stage all \
  --n-samples 4 --seq-len 256 --eval-seq-len 2048 \
  --metric-windows 4 --seed 0 --rounds 2 --radius 2 \
  --max-displacement 4 --tile 64 --acceptance scalar \
  --profile-blocks 4,16 --profile-proposals 4 \
  --profile-exact-budget 96 --profile-probes 8 \
  --seconds-per-layer 30
```

Alternatively, run `--stage profile`, inspect `plan.json`, then run `--stage
run` with the same arguments. `--acceptance` (default `scalar`) is passed
explicitly to every profile and refinement child and checked in each child's
JSON. The plan records it, and a run with a different value is refused, so
block sizes are never profiled under a silently selected block acceptance.
The profile chooses a common block size using
the slower objective's seconds per scheduled coordinate and estimates a
common proposal budget from the requested seconds per layer. That estimate is
not a hard wall-time limit. Explicit proposal/exact budgets can be supplied
before profiling. This experiment's four 256-token calibration windows are a
bounded comparison, not a replication of the older 128-by-2048 refinement.

Training, validation and test use separate WikiText-2 splits. Frozen token
files can also be supplied using `--calibration-file`, `--validation-file` and
`--test-file`; their tokenizer/split provenance is the caller's responsibility.
The driver retains the starting checkpoint as a candidate for **both** full
objectives. It selects by validation PPL, then output error, then KL; exact
ties retain the start. Independent ReQuant remains the unselected control.
`selection.json` is written before any test inference. Test PPL uses all
complete, nonoverlapping evaluation windows; attention metrics use the first
`--metric-windows` windows of that split. Selected checkpoints shared by arms
are evaluated once and their result reused.

The final table uses:

* Test PPL: exponentiated total shifted-token NLL / target-token count, with
  FP32 model execution and logits, identical evaluator and tokens for all arms.
* Attention KL: total teacher-to-student KL / valid query-head rows, pooled
  over layers and held-out windows.
* Relative **squared** attention-output error after WO: total squared error /
  total squared teacher output, pooled over layers/windows/tokens/channels.
  Teacher and student each use their own V and WO. This is an energy-weighted
  aggregate, not the mean of layerwise ratios or a square root.
* Refinement wall time: synchronized statistics preparation, teacher/student
  propagation, proposals, exact checks and module verification. Loading/saving,
  raw-logit diagnostics, profiling and held-out evaluation are separate.
* Peak accelerator allocation: CUDA `max_memory_allocated` after resetting its
  peak counter, or MPS `current_allocated_memory` polled every 2 ms plus explicit
  probes. MPS is a sampled peak and excludes CPU verification allocations.
  CPU runs report N/A, not zero accelerator usage.

## Correctness checks

```bash
python -m pytest -q tests/test_qk_full_attention.py tests/test_qk_refinement_runner.py \
  tests/test_qk_refine.py tests/test_qk_softmax_objective.py tests/test_qk_joint_pipeline.py \
  tests/test_qk_default_objective_and_acceptance.py tests/test_qk_kl_cache.py
```

The new FP64 oracle checks Q and K, GQA, unequal teacher/student inputs, bias,
RoPE, RMSNorm, padding, sliding windows, additive masks, custom scaling,
row-constant perturbations, gradients, curvature, legal scalar winners,
committed projection caches, rejection/rollback, storage rounding and budgets.
`test_qk_default_objective_and_acceptance.py` replays every scalar-mode
proposal against an FP64 oracle of the latest committed codes, shows a block
acceptance that commits a loss-raising code, and checks that the default
route (kernel, pipeline, CLI) never reaches the top-k or logit machinery and
that conflicting options fail before any model is loaded.
`test_qk_kl_cache.py` checks in FP64 that cached scoring makes the same decisions as
direct scoring. It covers GQA, padding, windows, additive masks, scaling,
bf16 storage, both moment orders and `min_gain_eps`, under rollback, memory
fallback and data parallelism. It also checks that every Q bracket holds the
oracle step through bracket and exact commits and on zero-range rows. Packed
K steps must equal the direct scorer, including the log-sum-exp branch.
Equality at `-tau` must reject. Every `tau` must equal
`max(accept_atol, min_gain_eps * L_A / D_A)` with `L_A` from an oracle of the
latest committed codes.
Checkpoint tests execute both public CLI objectives and compare output metrics
against separate full-model forward passes. Existing raw-logit, surrogate,
independent and distributed tests remain regression controls.

For a complete **synthetic smoke test only**, `scripts/make_qk_smoke_fixture.py`
creates an untrained tiny Llama, an actual GPTQ W4 checkpoint, and independent
synthetic token sets. Its PPL is not evidence about pretrained-model quality.

Measured real-model results and the exact source hash will be recorded in the
benchmark output's `results.json` and `results.md` after the run completes.
