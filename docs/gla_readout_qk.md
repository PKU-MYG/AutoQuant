# Exact Q/K code refinement for Gated Linear Attention (`gla_readout_mse`)

`gla_readout_mse` refines the integer codes of `q_proj` / `k_proj` in Gated
Linear Attention (GLA) layers with affine Q/K projections. A code moves only
when it lowers the teacher–student **pre-normalization head-output MSE**, and
each move is scored exactly. The kernel is `auto_quant/kernels/gla_readout.py`.
It runs in two places: as ReQuant Phase 2 of `q_proj` / `k_proj` inside the
GPTQ pipeline (`--requant-qk-mode alternating --requant-qk-objective
gla_readout_mse`), and on a saved checkpoint (`scripts/refine_gla_checkpoint.py`).

## Model support

`auto_quant/modeling/gla.py` is a plain-PyTorch implementation of
flash-linear-attention's `GatedLinearAttention` / `GLAForCausalLM`. It needs
neither `fla` nor Triton. It loads `fla-hub` checkpoints (`model_type: gla`)
with the same parameter names, and is registered with the `transformers` auto
classes on `import auto_quant`. Supported layers:

- affine Q/K/V projections (no short convolution, no feature map, no value gate);
- the low-rank forget gate `log α = logsigmoid(gk_proj(x)) / 16`;
- per-head RMSNorm × swish output gate, then `o_proj`.

Unsupported options raise `NotImplementedError` instead of silently computing
something else: short convolution, feature maps, `use_gv`, hybrid softmax
layers and recurrent caching.

The readout `o_t = ρ S_tᵀ q_t` with `S_t = diag(α_t) S_{t−1} + k_t v_tᵀ`,
`S_0 = 0` is `gla_chunk_readout` (float32, or float64 when any input is
float64). It is checked against the explicit causal pair sum
(`reference_readout`) in the tests and on a 48-token prefix of each refined
layer.

## Objective and solver

With the student's layer inputs `X`, values `v` and gates `α` frozen, the
readout is affine in any single Q or K weight. A legal integer move with
stored-weight displacement `a` therefore changes

```
L = (1/C) Σ_{window, head, t} μ_t ‖o*_t − o_t‖²,   C = Σ μ_t · H · d_v
```

by exactly `ΔL = a² H_jj − 2a G_j` (Eq. 4). One sweep visits every code of the
active side once, in the configured side order (`qk`, the default: all of Q
with the current K, then all of K with the updated Q; or `kq`). Visits go block
by block: one output channel and `block` consecutive input columns at a time.

- **Q side** (Eq. 8). `y_t = ρ z_{t,c}`, where `z` is channel `c` of the state
  written by the *current* student K, V and gates. Then
  `G = (1/C) Σ μ (y·r) ξ` and `H = (1/C) Σ μ ‖y‖² ξξᵀ`.
- **K side** (Eqs. 9–10). `U_t = α_{t,c} U_{t−1} + v_t ξ_tᵀ` with
  `P_t = U_tᵀU_t` by the rank-one recurrence. `λ = ρ q_{t,c}` comes from the
  *current* student Q, summed over the query heads that share the KV head.
  `gram="recurrent"` runs Eqs. 9–10 token by token. `gram="chunked"` (default)
  accumulates the same sums chunk by chunk with matrix products (equal in exact
  arithmetic; the tests check both against direct sums).
- **Code choice** (Eq. 5). Every legal code within `±radius` is scored by Eq. 4
  using the displacement between the two **stored** weights (dequantized, then
  rounded to the checkpoint dtype, as Section 7 requires). The minimum wins,
  with ReQuant's tie rule (candidate order `−R..−1, 1..R`, first minimum). The
  move is committed only if `ΔL < −τ` (`--requant-qk-tau`, mean-MSE units;
  equality keeps the code; `H_jj = 0` keeps the code). Scales, zero points and
  the code range never change.
- **Updates** (Eqs. 6–7). A commit applies `G ← G − a H[:, j]`, so later visits
  in the block score against the latest committed state. At block exit the
  residual is refreshed once: `r −= δ y` on the Q side, or the `η` replay
  `η_t = α η_{t−1} + δ_t v_t`, `r −= λ η` on the K side. Under
  `verify="block"`, the deployed forward of the block check becomes the new
  residual instead (see below).

**Loss weights.** `GLAReadoutData.mu` is either per token, `[S, T]`, or per
token and query head, `[S, T, H]`. Per-head weights enter Eq. 8 per query head,
and enter Eqs. 9–10 inside the sum over the query heads that share a KV head.
`C = Σ μ · d_v` either way. Per-token weights take the original path
bit for bit. One use is `μ ∝ 1/‖o*_{t,h}‖²`, which approximates the error after
the per-head RMSNorm to first order (see the diagnosis below).

Row blocks do not interact (query heads on the Q side, KV heads on the K side),
so each one's visits are processed separately. Runs of columns whose best move
is certainly rejected are settled in one vectorized step. Data parallelism
works by passing a `reduce` that sums `C`, `L`, `G`, `H` and deployed loss
changes over ranks, so every rank takes identical decisions.

## Numerical verification (Section 7)

The deployed forward computation is `gla_chunk_readout` on the stored weights
in the working dtype, the same function the model runs.

- `verify="block"` (default) certifies descent at block granularity. At the
  exit of a block with commits, one deployed forward of all the layer's heads
  (the computation the model runs) scores every row block on its own heads,
  since row blocks do not interact. A row block's moves are kept only if its
  deployed loss falls by more than `τ × (number of moves)`; otherwise that row
  block is rolled back. The same forward then becomes the kept heads' readout
  and residual, so the residual cannot drift from the deployed one. The
  before-readout is the cached result of earlier checks (the full forward at
  side start), so a check costs one forward per (channel, block) with commits.
- `verify="code"` certifies every visit. If the interval `ΔL ± ε` does not
  settle a visit's choice or acceptance, the visit is re-scored by the deployed
  forward at the current committed state, with
  `ε = bound_factor · u · (a²H_jj + 2|a|√(H_jj Λ) + 2√(Λ L)·h/H)`, where `u`
  is the unit roundoff, `Λ` the readout energy and `L` the current loss.
  `ε` is a first-order estimate, not a worst-case bound. Its first two terms
  cover the rounding of Eq. 4's statistics, the last the deployed forward's own
  rounding.
- `verify="none"` trusts Eq. 4.

**Why `block` is the default.** On layer 0 of GLA-340M (RTN W3 start, 8×512
tokens, float32 on MPS), 200 audited visits were also scored exactly in
float64 on the same stored weights:

| | median | max |
|---|---|---|
| fp32 model ΔL (Eq. 4) − exact | 1.6e-5 | 4.1e-2 (at ΔL ≈ 277) |
| fp32 deployed-forward ΔL − exact | 1.2e-3 | 4.2e-2 |
| \|ΔL\| of the audited visits | 2.0e-2 | — |

The model's error stayed within 1.0 × `u(a²H + 2|a|√(HΛ))`. The fp32 deployed
loss, however, changes by about 1e-3 from rounding alone whenever any code
moves. That is comparable to typical single-code gains, so certifying single
codes against it is infeasible on real layers: almost every visit would need a
forward. Block checks compare gains summed over a block, far above that noise.
`verify="code"` remains correct and cheap in float64; the tests use it to check
re-scoring against exhaustive scoring.

## Usage

Pipeline (Phase 2 of `q_proj` / `k_proj`; the other linears keep ordinary ReQuant). The solve
waits until the layer's gate projections (`g_proj`, `gk_proj.*`, whose inputs do not depend on
the readout) are quantized, so it scores against the deployed forget gates and the final
`v_proj`, and it finishes before the `o_proj` statistics:

```bash
python scripts/run_quantization.py --pretrained-model /path/to/gla --quantized-model-dir out \
    --algorithm gptq --bits 3 --group-size 128 --w-asym --requant \
    --requant-qk-mode alternating --requant-qk-objective gla_readout_mse \
    [--requant-qk-order qk|kq] [--requant-qk-tau 0] [--requant-qk-verify block|code|none] \
    [--requant-qk-block 64] [--requant-qk-radius 2] [--requant-qk-diagnostic-limit N]
```

Saved checkpoint (needs `--disk-layerwise` output, whose `quantizers.pt` holds
the grids). Only q/k codes move; every other tensor is copied:

```bash
python scripts/refine_gla_checkpoint.py --mode gla_readout_mse|independent \
    --fp-model /path/to/gla --checkpoint ckpt --output-dir out --device mps \
    --dataset wikitext2 --dataset-root /path/to/datasets --n-samples 16 --seq-len 1024 --seed 0 \
    [--block 256] [--verify block] [--audit 50] [--compare]
python scripts/eval_gla_checkpoint.py --checkpoint out --fp-model /path/to/gla \
    --dataset-root /path/to/datasets --device mps --output out/eval.json
```

Options for the regression diagnosis (all with `refine_gla_checkpoint.py`):

- `--weighting rmsnorm` (`gla_readout_mse`): weights every (token, head) by
  `μ = d_v / (‖o*‖² + d_v·eps)`, normalized to mean 1 per layer, where `eps` is
  the output RMSNorm's. To first order this is the weight of a readout error
  after the per-head RMSNorm.
- `--mode requant_sweep`: ReQuant's per-projection objective
  `eᵀHe + 2β eᵀ(W* dXXT)`, run as one sweep in `gla_readout_mse`'s coordinate
  order with the same candidates and stored-weight displacements. It is the
  matched-budget reference.
- `--budget PATH` (`gla_readout_mse` / `requant_sweep`): targets the per-layer,
  per-side code-change counts of another refinement JSON. Each side runs single-side
  sweeps (`order="q"` / `"k"` in the kernel). The threshold `τ` is searched until
  the count matches within `--budget-rtol` (default 3%, at least 10 codes), for at
  most `--budget-max-trials` sweeps. The search time counts as refinement time.

`eval_gla_checkpoint.py` writes:

- `wikitext2_ppl`.
- Held-out readout error before the RMSNorm: `heldout_head_output_mse`,
  `heldout_head_output_relative_error` (pooled over layers, so dominated by the
  layers with the largest readouts), `heldout_head_output_relative_error_mean_over_layers`
  and `per_layer_head_output_relative_error`.
- Held-out readout error after the per-head RMSNorm (affine weight included,
  output gate excluded): `heldout_postnorm_readout_relative_error`,
  `heldout_postnorm_readout_relative_error_mean_over_layers` and
  `per_layer_postnorm_readout_relative_error`.
- The attention block's output error (after gate and `o_proj`):
  `heldout_attention_output_relative_error`.

`--compare` additionally scores ReQuant's own per-projection objective at every
visit, from the readout solver's state (strict descent, same candidates and
displacements), and records how often the two objectives choose different codes.
Its time is excluded from the refinement timers.

The refinement JSON (`gla_qk_refinement.json`) records:

- the source and output checkpoint SHA-256 and the calibration-token SHA-256;
- the refinement time (construction, then per-side Gram construction, visits,
  residual refresh and verification, then write-back), with the shared stream
  capture / propagation reported separately;
- the peak device memory;
- per layer: calibration readout MSE before and after, kernel statistics
  (accepted moves, rollbacks, drift) and audits.

## Matched experiment: GLA-340M W3A16

**Setup.**

- Model: `fla-hub/gla-340M-15B`, float32 on MPS.
- Start: GPTQ W3, group 128, asymmetric, act order (128 × 2048 WikiText-2 train tokens).
- Both arms refine only q/k codes on the same 16 × 1024 train tokens, seed 0, radius 2.
- `gla_readout_mse`: one `qk` sweep, τ = 0, `verify=block`, block 512.
- Held-out metrics: first 8 WikiText-2 test windows of 2048 tokens. Teacher and student are each propagated through their own weights.

Run `gla_readout_qk_20261111_v1`; its README has the full record and the reproduction commands.

| checkpoint | test PPL | held-out head-output MSE (pre-norm) | attention-output rel. error (post-norm) | refinement s | peak memory |
|---|---|---|---|---|---|
| GPTQ start | 17.198 | 3.20e6 | 4.57e-2 | — | — |
| independent Q/K ReQuant | 17.190 | 3.21e6 | 4.53e-2 | 32 | 0.59 GiB |
| `gla_readout_mse` | 17.305 | 1.62e6 | 4.97e-2 | 1426 | 1.86 GiB |

`gla_readout_mse` halves its own objective on held-out tokens, but PPL gets worse. Layer 0 shows the cause cleanly because its input is identical in every arm:

- Teacher readout norms per (token, head) span three orders of magnitude, and the pre-norm MSE weights each pair by its squared norm.
- The per-head RMSNorm that follows removes that scale.
- After refinement, 91% of layer 0's post-norm error energy sits in the lowest teacher-norm decile. Post-norm error grew 10×, while pre-norm error halved.

At layer 0, pre-normalization MSE is a poor proxy for GLA's deployed output because readout norms vary so much. That layer explains only part of the PPL loss, though. The [regression diagnosis](#regression-diagnosis-why-gla_readout_mse-loses-ppl) below locates the rest.

Refinement time, in seconds:

| side | statistics (Gram) construction | visits | block verification | residual refresh | side total |
|---|---|---|---|---|---|
| Q | 52 | 60 | 398 | 1 | 511 |
| K | 466 | 43 | 398 | 1 | 909 |

Construction and kernel setup add another 6.5 s. Verification costs one all-head deployed forward per (channel, block) with commits.

## Regression diagnosis: why `gla_readout_mse` loses PPL

The experiment above has `gla_readout_mse` halving held-out pre-norm error while PPL gets worse
(17.305 vs 17.190 for independent ReQuant). The diagnosis measured four things on the same
start checkpoint, the same calibration windows and the same seed: whether the kernel takes the
right decisions, where the gain disappears, a matched-budget control, and causal reverts. The
numbers are from MPS (float32), one model and one seed. Paired ΔNLL uses all 163 test windows,
with a window-level bootstrap 95% CI. "Share" is the fraction of `gla_readout_mse`'s ΔNLL vs the
GPTQ start (+0.00621) that remains.

**Ranked explanation:**

1. **No implementation error.** A float64 replay of sampled visits at layers 0, 6, 12 and 18 was
   checked against direct-forward scoring of every legal code. The kernel's choice matched the
   optimum at all 2,560 sampled visits, and model and direct `ΔL` agreed to 2e-9 or better. In the float32 `verify=block` trace, near-ties flip some choices (31 of 320 Q visits at
   layer 0), with negligible excess.
2. **Over-editing in deep layers.** `gla_readout_mse` changes 12.1 M q/k codes: 8.6× independent
   ReQuant's 1.40 M, with about half of them 2-step moves. Its calibration pre-norm error falls
   by 30–33% in layers 12–23, but held-out error rises by 4–7% there. Reverting layers 12–17 to
   the start's codes leaves 29% of the PPL loss, reverting 12–23 leaves 18%, and reverting Q
   leaves 31%. Constrained to the code counts of the projection sweep (`readout_at_proj`, 0.92 M
   codes), the readout objective gives ΔNLL +0.00013 [−0.00055, +0.00082] vs the start, instead
   of +0.00621.
3. **A residual objective effect at matched counts.** `readout_at_proj` − `projection_tau0` is
   +0.00097 [+0.00034, +0.00158]. It sits in Q of layers 12–23: taking Q from the projection arm
   leaves 7% of it, and taking layers 12–23 leaves −15%. At the same count, the readout objective
   displaces the weights about twice as far: ‖ΔW‖/‖W‖ is 0.225 vs 0.116, and the 2-step share is
   0.74 / 0.63 for Q / K vs 0.00.
4. **RMSNorm / low-norm pairs at layers 0–1.** At layer 0, 99% of the post-norm error increase
   sits in the lowest teacher-norm decile, and readout sign flips grow from 1 to 17. Layer 0
   alone (`gla_only_L0`) accounts for about 20% of the loss. `--weighting rmsnorm` fixes the
   post-norm error there and improves NLL at matched counts by −0.00060 [−0.00108, −0.00013].
   However, reverting the weighted arm's layer 0 changes nothing (37% vs 38% of the matched gap),
   so that gain does not come from layer 0.

**Not measured yet:** 4× calibration tokens (`readout_tau0_n64`), the readout objective at
independent ReQuant's counts (`readout_at_indep`) and the weighted objective without a budget
(`weighted_tau0`). These runs are in `run_all.sh` below.

**Reproduction on CUDA** (one job per GPU; each step skips outputs that already exist):

```bash
FP=/path/to/gla-340M-15B RUN=/path/to/run [DATA=/path/to/datasets] [GPUS="0 1 2 3 4 5 6 7"] \
    bash scripts/gla_diagnosis/run_all.sh
```

The steps are:

1. GPTQ start.
2. Refinements from that start: independent, `gla_readout_mse`, `projection_tau0`, and the τ = 0 arms.
3. Matched budgets.
4. Evaluation: `eval_gla_checkpoint.py` per checkpoint, plus paired per-token NLL and q/k hybrids
   (`scripts/gla_diagnosis/evaluate.py`).
5. Diagnostics: `replay.py`, `stages.py`, `generalization.py` and `edits.py`.
6. `summarize.py`, which writes `$RUN/diagnosis/summary.md`.

The summary's provenance table checks that every refined arm read the same start checkpoint and
the same calibration windows (by their SHA-256).

## Correctness checks

`tests/test_gla_readout.py` (CPU, float64 unless stated):

- The chunked readout, decayed scan and K Gram statistics (recurrent and
  chunked) match explicit sums.
- **Exhaustive W3 scoring.** The kernel's visit sequence is replayed, and
  every legal code of every visit is scored by a direct causal pair-sum forward
  of the stored weights. Codes, acceptance decisions and `ΔL` all match (to
  1e-12 or better).
  - Problems: Section 7's synthetic configuration (lengths 7 and 5, D=4, dk=2,
    dv=3, seed 314159, a zero-weight readout whose write still updates the
    state; 16 visits, all 8 W3 codes each), block sizes, the `kq` order, GQA,
    float16 stored weights and biases.
  - Both Gram paths and all three verification modes.
- Threshold equality keeps the code, and zero curvature keeps the code.
- The traced and fast visit paths take identical decisions, and doubling the
  rank reduction changes nothing.
- `verify="code"` with every visit re-scored matches exhaustive scoring.
  `verify="block"` rolls back every block when the model's gradient is
  corrupted.
- The matched-trace comparison counts match a brute-force replay.
- Model level: the GLA model (pair sum, save/load, unsupported options), the
  Phase-2 pipeline (codes stay on their grids, the readout MSE falls), the CLI /
  YAML round trip, and checkpoint refinement (only q/k codes change, on their
  grids; held-out metrics are zero for the FP model).
- Diagnosis tools:
  - a single-side order equals the first phase of the two-side order;
  - `requant_sweep` equals a direct coordinate descent of ReQuant's objective;
  - the τ search converges on a monotone count;
  - the RMSNorm weights are correct;
  - a budgeted run matches the reference counts;
  - the post-norm metric equals a direct layer-0 computation.

The synthetic check uses torch's generator, not the spec's Python
standard-library draws, so its accepted-move counts (Q 4, K 7) differ from the
spec's (Q 4, K 6). What is checked is agreement with direct scoring.
