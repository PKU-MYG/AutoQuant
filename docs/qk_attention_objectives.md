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

Only a finite decrease exceeding `--accept-atol` is committed, and a rejected
candidate never modifies the codes or cached projections. `--block` sets the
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

Each layer record reports `committed_updates`: the number of committed
updates and codes, the largest number of codes in one update, the largest
(least negative) exact delta, and `accounting_error`, the end-to-end loss
change minus the sum of committed exact deltas. It also reports
`strict_descent_every_code`, which is true when every committed update was a
single code and no sweep was rolled back. A final module-level check scores the
actual serialized weights and rolls the layer back if their selected loss did
not decrease. The legacy attention-output guard is off by default for the full
objectives; `--guard` re-enables it, and its sweep rollbacks then clear
`strict_descent_every_code`.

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
  tests/test_qk_default_objective_and_acceptance.py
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
Checkpoint tests execute both public CLI objectives and compare output metrics
against separate full-model forward passes. Existing raw-logit, surrogate,
independent and distributed tests remain regression controls.

For a complete **synthetic smoke test only**, `scripts/make_qk_smoke_fixture.py`
creates an untrained tiny Llama, an actual GPTQ W4 checkpoint, and independent
synthetic token sets. Its PPL is not evidence about pretrained-model quality.

Measured real-model results and the exact source hash will be recorded in the
benchmark output's `results.json` and `results.md` after the run completes.
