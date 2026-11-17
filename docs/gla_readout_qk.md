# Exact Q/K code refinement for Gated Linear Attention (`gla_readout_mse`, `gla_state_surrogate`)

These methods refine the integer codes of `q_proj` / `k_proj` in Gated Linear Attention (GLA) layers
with affine Q/K projections. Each move is scored exactly, and a move is accepted only when it lowers
one of two objectives:

- `gla_readout_mse`: the teacher–student **pre-normalization head-output MSE**;
- `gla_state_surrogate`: a readout term plus a **recurrent-state** term.

The readout term can measure the error before the per-head RMSNorm (`readout_metric="prenorm"`, Eq. 1)
or, to first order, after it (`"postnorm"`; see [Post-norm readout metric](#post-norm-readout-metric)).
On saved checkpoints the state surrogate defaults to `postnorm` and `gla_readout_mse` to `prenorm`
(`--readout-metric`). In the pipeline, `gla_readout_mse` takes `--requant-qk-readout-metric`
(`requant.qk.readout_metric`, default `prenorm`).

The kernel is `auto_quant/kernels/gla_readout.py`. It runs in two places:

- as ReQuant Phase 2 of `q_proj` / `k_proj` inside the GPTQ pipeline (`--requant-qk-mode alternating
  --requant-qk-objective gla_readout_mse`, either readout metric);
- on a saved checkpoint (`scripts/refine_gla_checkpoint.py`), which also offers the
  `gla_state_surrogate` objective and the `independent` ReQuant baseline.

All these modes, including the baseline, use one update strategy: ReQuant's **parallel greedy** descent
(`strategy="parallel_greedy"` in `auto_quant/kernels/requant.py`).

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

## Objectives

The student's layer inputs `X`, values `v` and gates `α` are frozen, so the readout is affine in any
single Q or K weight. A legal integer move with stored-weight displacement `a` therefore changes

```
L = (1/C) Σ_{window, head, t} μ_t ‖o*_t − o_t‖²,   C = Σ μ_t · H · d_v
```

by exactly `ΔL = a² H_jj − 2a G_j` (Eq. 4). The statistics depend on the side being refined:

- **Q side** (Eq. 8). `y_t = ρ z_{t,c}`, where `z` is channel `c` of the state written by the
  *current* student K, V and gates. Then `G = (1/C) Σ μ (y·r) ξ` and `H = (1/C) Σ μ ‖y‖² ξξᵀ`.
- **K side** (Eqs. 9–10). `U_t = α_{t,c} U_{t−1} + v_t ξ_tᵀ`, and `P_t = U_tᵀU_t` follows by the
  rank-one recurrence. `λ = ρ q_{t,c}` comes from the *current* student Q, summed over the query
  heads that share the KV head. `gram="recurrent"` runs Eqs. 9–10 token by token. `gram="chunked"`
  (the default) accumulates the same sums chunk by chunk with matrix products; the two are equal in
  exact arithmetic, and the tests check both against direct sums.

**`gla_state_surrogate`** minimizes

```
J_λ = (1/C) Σ μ_t [ Σ_h ‖o*_{t,h} − o_{t,h}‖² + Σ_p λ_p ‖S*_{t,p} − S_{t,p}‖_F² ]
```

The teacher state `S*` is streamed from the teacher's own keys, values and gates.

- The state does not depend on Q, so a Q move is scored by the readout term alone.
- A K move of channel `c` also changes the state row it writes. That row's error
  `ε_t = z*_{t,c} − z_{t,c}` enters Eq. 11: `G^K = ⟨Uᵀ(λ ε + ρ q_c r)⟩` and
  `H^K = ⟨(λ + ρ² q_c²) UᵀU⟩`.

`λ = 0` reproduces the readout objective. `--state-lambda` sets `λ` directly. `--state-eta` sets
`λ_p = η ρ² ⟨‖q*‖²⟩ / d_k` per layer and KV head instead.

**Loss weights.** `GLAReadoutData.mu` is either per token, `[S, T]`, or per
token and query head, `[S, T, H]`. Per-head weights enter Eq. 8 per query head,
and enter Eqs. 9–10 inside the sum over the query heads that share a KV head.
`C = Σ μ · d_v` either way. `--weighting rmsnorm` (`gla_readout_mse`) uses
`μ = d_v / (‖o*‖² + d_v·eps)` per (token, head), normalized to mean 1 per layer.
To first order, this weights a readout error by its size after the per-head RMSNorm, but it keeps the
radial part of the error and ignores the affine weight; the post-norm metric below does neither.
The state surrogate needs per-token weights.

## Post-norm readout metric

`readout_metric="postnorm"` (`--readout-metric postnorm`, the default of `--mode gla_state_surrogate`;
in the pipeline, `--requant-qk-readout-metric postnorm` with `gla_readout_mse`).

### Why the pre-norm state surrogate went wrong on layer 0

The user's 4-GPU GLA-340M W3 run (`λ = 0.01`, 128 × 2048 calibration tokens, seed 0) reported the
following on layer 0. These numbers were measured by the user before this change; nothing in this
change was run.

- The pre-norm readout term fell from 74.76 M to 18.03 M, but the error **after** the per-head
  RMSNorm grew about 109×.
- The Q pass gave 96% of the readout improvement. The K pass added little and nearly doubled the
  state MSE.
- The run changed about 69× as many codes as independent ReQuant.

Three properties of the objective explain this:

1. **λ cannot reach the Q pass.** The state does not depend on Q, so a Q move is scored by the
   readout term alone. The state weight only acts on K moves. Raising `λ` would make K more
   conservative and leave untouched the Q edits that did most of the damage.
2. **The pre-norm readout MSE is not the error the model sees.** The layer applies
   `n(o) = w ⊙ o / σ(o)` with `σ(o)² = ‖o‖²/d_v + eps` before the output gate and `o_proj`. To first
   order, `n(o) − n(o*) = σ*⁻¹ diag(w) P* (o − o*)`, where `P* = I − β* o* o*ᵀ` and
   `β* = 1/(‖o*‖² + d_v·eps)`. The norm therefore
   - divides each (token, head) error by the readout's RMS. The pre-norm MSE instead weights it by
     `‖o*‖²`, which spans three orders of magnitude on layers 0–1. A few high-norm tokens then
     dominate the objective.
   - deletes the component along `o*`. That component only rescales the head, and the norm removes
     it. The pre-norm MSE pays full price for it, so a Q move that shrinks a radial error on
     high-norm tokens can score as a large gain while the angular (post-norm) error on the other
     tokens grows. This mechanism is consistent with the reported numbers; it has not been isolated
     by an experiment.
3. **The absolute state term is dominated by large states.** `‖S*_t − S_t‖²` weights each token by
   the state's energy, which grows along each window. In the run it was 0.2–1.7% of `J` on layer 0
   (0.163 M → 0.316 M against a readout term of 74.76 M → 18.03 M).

The fix changes what the objective measures, not how hard one term is weighted.

### The metric

The readout term becomes the first-order post-norm error, linearized at the teacher readout:

```
L = (1/C) Σ_{window,t,h} μ_t r_{t,h}ᵀ M*_{t,h} r_{t,h},   r = o* − o,
M* = μ* P* diag(w²) P*,   μ* = d_v β* = 1/σ*²
```

`L` is the mean squared post-norm error per readout entry, to first order (affine weight included,
output gate and `o_proj` excluded). `M*` depends on the teacher only, so every finite move is still
scored **exactly** by `ΔL = a² H_jj − 2a G_j`. The greedy rule, the step choice, the acceptance test,
block verification and the Triton / torch solvers are unchanged. Only the construction of `G` and `H`
changes:

- **Q side.** Per query head, `G = (1/C) Σ μ (yᵀ M* r) ξ` and `H = (1/C) Σ μ (yᵀ M* y) ξξᵀ`. `M*` is
  per head, so each query row gets its own Gram even with per-token `μ`.
- **K side.** `rr = μ Σ_h λ_h M*_h r_h`. The curvature `Σ Uᵀ(Σ_h μ λ_h² M*_h) U` uses
  `P* D P* = D − β*(o* aᵀ + a o*ᵀ)` with `D = diag(w²)` and `a = D o* − (β*/2)(o*ᵀ D o*) o*`. It is
  the `w²`-weighted Gram of Eqs. 9–10 (weight `μ λ² μ*`) minus a rank-two term per token and head,
  `μ λ² μ* β* (F_o F_aᵀ + F_a F_oᵀ)` with `F_o = Uᵀo*`, `F_a = Uᵀa`. The chunked path forms `F`
  chunk by chunk, as `E_t U_inᵀ A_t + Ξᵀ(W_t· ∘ (V A_t))` (`KChannelChunks._radial`).

**The normalized state term.** With this metric the state term is normalized in the same way:

```
(1/C) Σ μ_t Σ_p λ_p ν_{t,p} ‖(S*_{t,p} − S_{t,p}) diag(w)‖_F²,
ν_{t,p} = d_v / (‖S*_{t,p}‖_F² + d_v·eps/u_p),   u_p = ρ² ⟨‖q*‖²⟩ / d_k.
```

Read the state with a random probe query of the teacher's mean energy (covariance
`⟨‖q*‖²⟩/d_k · I`). The probe readout's post-norm error is then about
`d_v ‖E diag(w)‖_F² / ‖S*‖_F²`: the ratio of the expectations, with the probe's own radial projection
dropped. `λ` is therefore **dimensionless**: at `λ = 1`, one probe readout per KV head counts as much
as one query head's readout, on every layer. `u_p` and `eps` only floor `ν` for a near-empty state.
`--state-eta` (which compensated the pre-norm term's scale per layer) has no role here and is refused.

### Diagnostics

Each kernel result now records:

- `readout_metric`;
- `postnorm_mse_before` / `_after`: the **exact** post-norm MSE of the calibration readout, using the
  RMSNorm with its affine weight and no output gate. It is reported for either metric, whenever the
  data carry the norm's `eps`;
- `state_mse_*`: still the unweighted per-entry state MSE;
- `state_probe_unit`: `u_p`, for the post-norm state term.

Each entry of the kernel's `sides` list also records `postnorm_after`, the exact post-norm MSE after
that side's solve (the last entry equals `postnorm_mse_after`). This splits the post-norm effect
between the Q and K passes, next to the per-side `code_changes` in `stats`.

Every layer of every mode records `calib_postnorm_relative_error_before` / `_after`, the calibration
counterpart of the held-out `heldout_postnorm_readout_relative_error`. In the pipeline, each layer's
Phase-2 log line shows the metric and the exact calibration post-norm MSE before and after.

### Limits

- `M*` is a linearization at the teacher readout. A student far from the teacher has larger
  higher-order terms; the exact diagnostics above show how far the metric and the real error diverge.
- The output gate `swish(g)` and `o_proj` are not in the metric.
- The metric adds no code-change penalty. Removing the scale-weighted and radial errors should
  remove the gains that drove the over-editing, but this has not been measured; `--budget` still
  matches another run's code counts.
- **float32.** In columns whose readout change is nearly radial, the K-side curvature subtracts two
  close numbers and loses digits. Block verification judges every row on the deployed metric, so
  such a column cannot raise the deployed objective. `verify="code"`, whose rounding estimate
  assumes Eq. 1, is refused with this metric (in the pipeline too), and so is `--weighting rmsnorm`
  (it would count the norm twice).

## Solver: parallel greedy

The output channels of one head share its readout, so a side solves its channels `c` one after
another. The sides run in `--order` (`qk`, the default: all of Q with the current K, then all of K
with the updated Q; or `kq`). The rows of one channel are the query heads on the Q side and the KV
heads on the K side. They write different heads, so they do not interact. With the opposite side and
the other channels fixed, the objective is exactly quadratic in a row's displacements over all `D`
input columns. That quadratic is built once per channel (`G` `[rows, D]`, `H` `[rows, D, D]`), and
the channel is then solved with ReQuant's `parallel_greedy` rule:

- **Scoring.** Each step scores, for every active row, every legal move of every column: steps
  `−R..−1, 1..R` (`--radius`) that keep the code on its grid. A move's displacement is the
  difference of the two **stored** weights (dequantized, then rounded to the checkpoint dtype, as
  Section 7 requires). A column with `H_jj = 0` never moves.
- **Choice.** Each row takes its best move: the first minimum over columns, then over the candidate
  order. ReQuant computes a column's step as `clamp(round(num/den))`; on an exact grid this is the
  same step, ties aside.
- **Acceptance.** A move is accepted only if `ΔL < −τ` (`--tau`, in mean-MSE units; equality keeps
  the code). The accepted moves of all rows are applied together. Each applies `G ← G − a H[:, j]`
  (Eq. 7), so the next step scores against the committed state.
- **Retirement.** A row whose best move is rejected is retired. Its statistics no longer change, so
  it would be rejected again.
- **Stop.** The channel stops when no row moves, or after `rounds × D` steps (`--rounds`, ReQuant's
  `num_sweeps`, default 4). A row moves at most once per step, so it moves at most as often as
  `rounds` cyclic sweeps could move it.
- **Refresh.** At channel end the residual is refreshed once: `r −= δ y` on the Q side, or by the `η`
  replay `η_t = α η_{t−1} + δ_t v_t`, `r −= λ η` on the K side (plus `ε −= η` for the state term).
  Under `verify="block"`, the deployed forward of the check becomes the new residual instead.

Scales, zero points and the code range never change. The K statistics are accumulated over groups
of windows, so their temporaries stay below `STAT_MAX_ELEMENTS`.

### Where the solve runs

Each channel's `G` and `H` stay on the GPU. They are converted to float64, summed over ranks and
divided by `C` there (`H` is stored transposed, so a column of `H` is a contiguous row). The greedy
solve runs on the same device (`auto_quant/kernels/gla_greedy.py`). Nothing goes through host
memory or a NumPy loop, apart from small per-channel scalars such as move counts, gains and the block
check's per-head loss changes.

Rows of one channel never interact. Running every row's whole descent on its own therefore takes
exactly the decisions of the step-synchronous loop: row `p` moves at steps `1..m_p`, then retires or
reaches the budget, and the channel takes `max_p m_p` steps. The counters (`steps`, `scored`,
`accepted`, `retired`, `budget_stops`) and the model loss, summed in step order, are rebuilt from each
row's moves and final score.

| `--greedy-backend` / `backend=` | runs |
| --- | --- |
| `auto` (default) | `triton` on CUDA, `torch` elsewhere |
| `triton` | one Triton launch per channel (one program per row); CUDA only |
| `torch` | a PyTorch loop over all rows together, with one host sync per 32 steps; any device with float64 (MPS runs it on the CPU) |

Both backends match the previous NumPy loop bit for bit:

- every product and difference is rounded on its own (the kernel is compiled with
  `enable_fp_fusion=False`);
- ties go to the smallest flat index (column, then candidate);
- the move tables evaluate `a = new − cur`, `a·a·H_jj` and `2a` in the same order;
- `C` divides as a tensor (CUDA turns division by a Python scalar into a multiply by its
  reciprocal).

As a run-time guard, the first channel of each problem shape runs both backends and compares every
output (codes, displacements, `G`, gains, final scores). On a mismatch or a compile error, `auto`
keeps the torch result, warns, and records `greedy_backend_notes`; `triton` raises. The backend used
is recorded as `greedy_backend` in the kernel result, the refinement JSON and the pipeline log.
Traces and `verify="code"` decide every step on the host, so they always use the torch step
functions.

Data parallel: every rank solves the same reduced problem itself. The solve is deterministic, so
ranks agree without a broadcast, and they run concurrently. The per-layer code checksum
(`rank_code_mismatches`) still confirms agreement.

What stays sequential, and why:

- **Layers.** The student inputs of layer `l + 1` come from the refined layer `l`.
- **Sides and channels.** Each channel's `G` depends on the residual after the previous channel (the
  objective's exact coupling).
- **Greedy steps** within a row.

These orders define the method, so they are kept. The calibration windows and all optimization
settings are unchanged.

To check a speed-up on a GPU without trusting the run-time guard, refine a few layers twice and
compare:

```bash
for b in torch triton; do
  python scripts/refine_gla_checkpoint.py --mode gla_readout_mse --fp-model $FP --checkpoint $CKPT \
      --output-dir out_$b --greedy-backend $b --max-layers 2 --device cuda
done
# identical output_sha256; compare refinement_s and kernel_timers_s (q_solve / k_solve)
```

**`independent`** (checkpoint refinement only) is the baseline: ReQuant's per-projection objective
`eᵀHe + 2β eᵀ(W* dXXT)` on `q_proj` and `k_proj` separately. Its `H` and `dXXT` are built as the
pipeline's deferred job builds them. It is solved by `requant_from_config(...,
strategy="parallel_greedy")`. There every output row is independent, so all rows of a projection
descend in parallel. The acceptance threshold is ReQuant's relative
`min_gain_eps · L_row / in_features`. The step budget is again `rounds × in_features`.
With `--order kvq` it also refines `v_proj`, on the same `H` and `dXXT`, since `v_proj` shares the
layer inputs.

## K → V → Q sweep (`--order kvq`)

This sweep is opt-in and available on saved checkpoints only (`scripts/refine_gla_checkpoint.py
--mode gla_readout_mse --order kvq`). The pipeline keeps the `qk` / `kq` orders. The sweep also
refines the integer codes of `v_proj`. The objective is the pre-RMSNorm readout MSE of Eq. 1,

```
L = (1/C) Σ_{t,h} μ ‖r_{t,h}‖²,   r_{t,h} = o*_{t,h} − ρ Ŝ_{t,g(h)}ᵀ q̂_{t,h},
```

The layer inputs, gates, scales and zero points stay frozen throughout.

1. **K stage.** The K side above, scored with the current Q and V (the K scorer already propagates
   each move through the state and reads it with Q). The committed keys go to the V stage.
2. **V stage.** Take a weight `W_V[p, j]` of KV head `g`, which is row `g·d_v + p` of `v_proj`. With
   `D_{t,g}` the diagonal forget gate,

   ```
   u_{0,j} = 0,   u_{t,j} = D_{t,g} u_{t−1,j} + x_{t,j} k̂_{t,g},   d_{t,h,j} = ρ (q̂_{t,h}ᵀ u_{t,j}) e_p
   ```

   for every query head `h` reading `g`. The recurrence restarts with every calibration window, and
   `x_{t,j} = 0` for a token that writes nothing (`GLAReadoutData.write_mask`). The scalar
   `φ_{t,h,j} = ρ q̂ᵀu` is the GLA readout of the values `x_{t,j}` under the current Q, the committed
   K and the gates. It is streamed by `gla_chunk_readout`, one group of windows and one block of
   input columns at a time, and is never stored.

   For each block of `--v-block` input columns (default 128, in column order):

   ```
   G_{g·d_v+p, j} = (1/C) Σ_{t, h∈g} μ φ_{t,h,j} r_{t,h,p}
   H^g_{jl}       = (1/C) Σ_{t, h∈g} μ φ_{t,h,j} φ_{t,h,l}
   ```

   `H` depends only on the KV head, so the `d_v` value rows of a KV head share it. A value row moves
   only its own readout coordinate, so rows never interact. All `Hk·d_v` rows of the block therefore
   descend together with the same parallel greedy rule as a Q/K channel:
   - candidates `−R..R`;
   - stored-weight displacements `a` and `ΔL = a² H_jj − 2a G_j`;
   - the first minimum on ties;
   - `ΔL < −τ`, and `G ← G − a H[:, j]` after each commit;
   - at most `rounds × block` steps (Triton or torch backend).

   **Block check.** Under `--verify block` (the default), one deployed forward with the block's new
   codes checks every row that moved, on its own coordinate of its own heads. A row is rolled back
   unless its deployed loss falls by more than `τ` per move, and that forward becomes the residual
   for the next block. Under `--verify none`, the readout of the value change `X_b uᵀ` is subtracted
   from the residual instead; this is exact because the readout is linear in V. No candidate needs
   a forward.
3. **Q stage.** The values are re-projected from the committed V codes and the state is refreshed
   with the committed K and V. The Q side above then runs with that state fixed.

The V stage needs the pre-norm metric. It does not support the state surrogate, `--verify code` or
the exact post-norm mode. The kernel result records `stats.v` (steps, accepted moves, block checks
and rollbacks), the timers `v_build`, `v_solve`, `v_verify` and `v_refresh`, and `v_block`. The
refinement JSON adds `code_changes.v` per layer and `refinement_breakdown_s.v`.
`scripts/summarize_gla_runs.py` prints several runs of one start side by side: held-out pre- and
post-RMSNorm MSE, refinement time and WikiText-2 PPL. It also checks that the runs share their start,
calibration windows and evaluation data. No result of this sweep has been measured yet.

## Numerical verification (Section 7)

The deployed forward computation is `gla_chunk_readout` on the stored weights
in the working dtype, the same function the model runs.

- **`verify="block"` (default)** certifies descent per channel. After a channel's greedy solve, one
  deployed forward of all the layer's heads scores every row that moved, each on its own heads; rows
  do not interact. A row's moves are kept only if its deployed loss (`J` for the state surrogate)
  falls by more than `τ × (number of accepted moves)`. Otherwise that row's channel is rolled back.
  The same forward then becomes the kept heads' readout and residual, so the residual cannot drift
  from the deployed one. One check costs one forward per channel that has moves. With the post-norm
  metric the check uses `M*` too (`(before − after)ᵀ M* (2o* − before − after)`), and the state change
  uses `ν` and `w²`.
- **`verify="code"`** certifies every greedy step. Sometimes the intervals `ΔL ± ε` over a row's legal
  moves do not settle its choice or acceptance. The deployed forward at the current committed state
  then re-scores every plausible move, with
  `ε = bound_factor · u · (a²H_jj + 2|a|√(H_jj Λ) + 2√(Λ L)·h/H)`. Here `u` is the unit roundoff,
  `Λ` the readout energy and `L` the current loss. `ε` is a first-order estimate, not a worst-case
  bound: its first two terms cover the rounding of Eq. 4's statistics, the last the deployed
  forward's own rounding. In float32 on real layers, the deployed loss moves by rounding noise
  (about 1e-3 of the loss on GLA-340M layer 0) whenever any code moves. Nearly every step then needs
  a forward per plausible move, over all columns. Use `code` in float64 only. The state surrogate
  rejects it, because the re-scoring covers the readout only.
- **`verify="none"`** trusts Eq. 4.

**Data parallelism.** A `reduce` sums `C`, `L`, `G`, `H`, the state sums and the deployed loss
changes over ranks. Every rank therefore takes the same greedy steps. The post-norm metric, `ν` and
the radial vectors are per token and need no reduction. The teacher query energy that sets `u_p` is
reduced by the caller before the kernel runs.

## Usage

**Pipeline** (Phase 2 of `q_proj` / `k_proj`; the other linears keep ordinary ReQuant). The solve
waits until the layer's gate projections are quantized: `g_proj` and `gk_proj.*`, whose inputs do
not depend on the readout. It therefore scores against the deployed forget gates and the final
`v_proj`, and it finishes before the `o_proj` statistics.

```bash
python scripts/run_quantization.py --pretrained-model /path/to/gla --quantized-model-dir out \
    --algorithm gptq --bits 3 --group-size 128 --w-asym --requant \
    --requant-qk-mode alternating --requant-qk-objective gla_readout_mse \
    [--requant-qk-readout-metric prenorm|postnorm] \
    [--requant-qk-order qk|kq] [--requant-qk-tau 0] [--requant-qk-verify block|code|none] \
    [--requant-qk-rounds 4] [--requant-qk-radius 2]
```

`--requant-qk-readout-metric postnorm` (YAML: `quant.requant.qk.readout_metric: postnorm`) scores
moves by the first-order post-norm metric. The step reads the layer's output RMSNorm (not
quantized) for the metric, and with either metric reports the exact calibration post-norm MSE
(`postnorm_mse_before` / `_after`). It needs `--requant-qk-verify block` (default) or `none`. The
pipeline has no state term; `gla_state_surrogate` runs on saved checkpoints.

**Saved checkpoint.** The checkpoint needs `--disk-layerwise` output, whose `quantizers.pt` holds the
grids. Only q/k codes move; every other tensor is copied.

```bash
python scripts/refine_gla_checkpoint.py --mode independent|gla_readout_mse|gla_state_surrogate \
    --fp-model /path/to/gla --checkpoint ckpt --output-dir out --device cuda:0 \
    --dataset wikitext2 --dataset-root /path/to/datasets --n-samples 16 --seq-len 1024 --seed 0 \
    [--rounds 4] [--radius 2] [--verify block] [--readout-metric prenorm|postnorm] \
    [--state-lambda L | --state-eta E]   # --state-eta with --readout-metric prenorm only
torchrun --nproc_per_node 4 scripts/refine_gla_checkpoint.py --device cuda ...   # 4-GPU data parallel
python scripts/eval_gla_checkpoint.py --checkpoint out --fp-model /path/to/gla \
    --dataset-root /path/to/datasets --device cuda:0 --output out/eval.json
python scripts/compare_gla_refinements.py --reference run_a --candidate run_b   # e.g. 1 GPU vs 4 GPUs
```

`--budget PATH` (kernel modes) targets the per-layer, per-side code-change counts of another
refinement JSON, for example an `independent` run's. Each side runs single-side solves (`order="q"` /
`"k"` in the kernel). `τ` is searched until the count matches within `--budget-rtol` (default 3%, at
least 10 codes), for at most `--budget-max-trials` solves. The search time counts as refinement time.

`eval_gla_checkpoint.py` writes:

- `wikitext2_ppl`;
- the held-out readout error before the RMSNorm (`heldout_head_output_mse`,
  `heldout_head_output_relative_error`, per layer);
- the error after the per-head RMSNorm (`heldout_postnorm_readout_mse`, per readout entry, and
  `heldout_postnorm_readout_relative_error`);
- the attention block's output error (`heldout_attention_output_relative_error`);
- the recurrent-state error (`heldout_state_mse`, `heldout_state_relative_error`).

The refinement JSON (`gla_qk_refinement.json`) records:

- the mode, `strategy: parallel_greedy` and the settings;
- the source and output checkpoint SHA-256, and the calibration-token SHA-256;
- the refinement time: construction, then per-side statistics, greedy steps, verification and
  residual refresh, then write-back. The shared stream capture / propagation is reported separately.
- the peak device memory, and per-rank runtime and memory under data parallelism;
- `readout_metric` (kernel modes);
- per layer (kernel records include the per-side `sides` entries, with `postnorm_after`):
  - the calibration readout MSE, post-norm relative error and state MSE before and after;
  - the kernel statistics: `steps`, `accepted`, `retired`, `budget_stops`, `block_rollbacks`,
    `verified`, …;
  - the `independent` move counts.

## Earlier results (fixed-order sweep, removed)

The experiment and the regression diagnosis below were run before the greedy solver. The
`gla_readout_mse` arm then made one fixed-order sweep: every code was visited once, column block by
column block, in `qk` order, and the `independent` arm ran cyclic ReQuant sweeps in act order. That
strategy, its options (`--block`, `--no-act-order`, `--audit`, `--compare`, `--mode requant_sweep`)
and the diagnosis scripts (`scripts/gla_diagnosis/`) were removed. They remain at commit `093bab0`,
which reproduces these numbers. The numbers below describe the sweep, not the greedy solver.

Setup:

- `fla-hub/gla-340M-15B`, float32 on MPS;
- the start: GPTQ W3, group 128, asymmetric;
- calibration: 16 × 1024 WikiText-2 train tokens, seed 0, radius 2;
- held-out metrics: the first 8 test windows of 2048 tokens.

The run is `gla_readout_qk_20261111_v1`.

| checkpoint | test PPL | held-out head-output MSE (pre-norm) | attention-output rel. error | refinement s |
|---|---|---|---|---|
| GPTQ start | 17.198 | 3.20e6 | 4.57e-2 | — |
| independent Q/K ReQuant (cyclic) | 17.190 | 3.21e6 | 4.53e-2 | 32 |
| `gla_readout_mse` (one sweep, block 512) | 17.305 | 1.62e6 | 4.97e-2 | 1426 |

The sweep halved its own objective on held-out tokens, but PPL got worse. The diagnosis (same start,
windows and seed) found four things:

- **No implementation error.** A float64 replay of 2,560 sampled visits against direct-forward
  scoring matched every choice.
- **Over-editing in deep layers.** The sweep changed 12.1 M codes, 8.6× the 1.40 M of independent
  ReQuant. Reverting layers 12–23 left 18% of the PPL loss. Constrained to the code counts of a
  projection-objective sweep, the readout objective gave ΔNLL +0.00013 [−0.00055, +0.00082] instead
  of +0.00621.
- **A residual objective effect at matched counts.** It was +0.00097 [+0.00034, +0.00158], located in
  Q of layers 12–23.
- **Readout norms spanning three orders of magnitude at layers 0–1.** The per-head RMSNorm removes
  them. `--weighting rmsnorm` fixed the post-norm error there.

Verification noise in float32 (layer 0, 200 audited visits re-scored in float64):

- the model `ΔL` error had a median of 1.6e-5;
- the deployed-forward `ΔL` error had a median of 1.2e-3;
- typical gains had a median `|ΔL|` of 2.0e-2.

That is why `verify="block"` is the default.

## Correctness checks

`tests/test_gla_readout.py` runs on the CPU, in float64 unless stated.

- **Primitives.** The chunked readout, decayed scan and K Gram statistics (recurrent and chunked)
  match explicit sums.
- **Exhaustive W3 scoring of the greedy steps.** Each traced step of a row is replayed, and every
  legal move of every column of that row is scored by a direct causal pair-sum forward of the stored
  weights. Best moves, acceptance decisions, `ΔL` (to 1e-10 or better) and final codes all match.
  - Problems: Section 7's synthetic configuration (lengths 7 and 5, D=4, dk=2, dv=3, seed 314159;
    every step scores all 7 other W3 codes of all 4 columns), a one-sweep step budget, the `kq` order,
    GQA, float16 stored weights and biases.
  - Coverage: both Gram paths and all three verification modes. The state surrogate is checked the
    same way against direct `J_λ`, and so are per-head loss weights.
- **Post-norm metric.**
  - The weighted / radial K statistics match explicit sums (recurrent and chunked).
  - Exhaustive W3 scoring matches explicit `μ* P* diag(w²) P*` matrices on every configuration above,
    for both Gram paths and `verify` none / block. So does the normalized state term, against
    explicit `ν` and state recurrences, and so do per-head weights.
  - The metric equals the exact RMSNorm error to first order, and is zero for a rescaled readout when
    `eps = 0`. `λ = 0` gives the readout decisions. The options and settings are validated.
  - Each side records the exact post-norm MSE after it. A single-side run reports the same value as
    the first side of the two-side run.
- **Greedy structure.** Every step moves every active row once. A rejection retires the row. The
  step count stays within `num_sweeps × D`.
- **Edge decisions.** Threshold equality keeps the code, and zero curvature keeps the code.
- **Invariance.** Traced runs (steps decided on the host) and untraced runs (the device solve) take
  identical decisions and report identical counters and model losses. So do doubling the rank
  reduction and one-window statistics groups. `G` and `H` reach the solver as float64 tensors,
  divided by `C` exactly.
- **Verification modes.** `verify="code"` with every step re-scored matches exhaustive scoring.
  `verify="block"` rolls back every channel when the model's gradient is corrupted, and judges each
  row on its own heads.
- **The `independent` arm.** It equals a direct float64 replay of ReQuant's parallel greedy rule,
  including its relative threshold and its step budget.
- **Section 6's two-token example** (K accepts `+1`, the next K step and the Q step stop).
- **Data parallelism** (gloo, 2 and 3 ranks). It takes the single-process decisions, with either
  readout metric.
- **Model level.**
  - the GLA model: pair sum, save/load, unsupported options;
  - the Phase-2 pipeline, with either readout metric: codes stay on their grids, the readout loss
    falls (pre-norm) or does not rise (post-norm), and the exact post-norm MSE is reported;
  - the CLI / YAML round trip, including `--requant-qk-readout-metric` and its rejections
    (`verify code`, non-GLA objectives);
  - checkpoint refinement: only q/k codes change, on their grids, and held-out metrics are zero for
    the FP model;
  - budgets, RMSNorm weights and the held-out post-norm and state metrics.

`tests/test_gla_greedy.py` checks the device solver itself against the NumPy loop it replaced (kept in
the test). Random channels include dead columns, grid-edge codes, colliding stored levels, exact
column ties, shared and slightly asymmetric curvatures, signed code ranges, positive thresholds and
step budgets. Codes, displacements, `G`, gains, counters and the step-order model loss must be
identical. Row groups and step blocks must not change anything. The Triton check's fallback is
exercised with stand-in kernels.

With CUDA and Triton, the same file runs the Triton kernel against the NumPy loop, including rows
that span several tiles (D = 257 and 1100). `test_gla_readout.py` then compares the `triton` and
`torch` backends end to end in float32 and float64, with and without the state term.
