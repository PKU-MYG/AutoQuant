# AutoQuant

Standalone **weight-only post-training quantization (PTQ)** for causal LMs, with first-class support for **MoE** and the **Qwen3.5 / Qwen4 hybrid decoders** (linear attention + full attention).

This repository extends [AutoQuant](https://github.com/PKU-MYG/AutoQuant) with:

- **[ReQuant](https://github.com/PKU-MYG/AutoQuant)** — plug-and-play phase-2 refinement on the discrete quantization grid (orthogonal to RTN / GPTQ / GPTAQ / AWQ)
- **Disk-layerwise streaming** — quantize 35B+ models without a full CPU replica per rank
- **Checkpoint resume** — restart from `layers/layer_*.pt` + per-rank activations
- **Int4 packing** — pack fake-quant weights into compact `uint8` shards for deployment smoke tests
- **Rotation that fits the architecture** — QuaRot by default, with every part of the [published method](https://github.com/spcl/QuaRot); for Qwen4, whose gated hyper-connections leave the residual stream no rotation, exact transforms around the quantized linears ([theory](docs/QWEN4_ROTATION_THEORY.md), [implementation](docs/QWEN4_ROTATION_IMPLEMENTATION.md), [ablation](docs/QWEN4_ROTATION_ABLATION.md))

Clip-based scale search and the complete QuaRot rotation are **on by default** for RTN, GPTQ, GPTAQ, CDQuant-style and ReQuant runs alike, and ReQuant compensates 0.5 of the mismatch: see [Defaults](#defaults) for the switches.

Core numerics (weight quantizer, Hessian Cholesky, GPTQ / GPTAQ error feedback, ReQuant coordinate descent) are ported from the reference implementation and verified bit-identical in `tests/test_kernel_equivalence.py`.

**Quantization results:** [Qwen3.5 / Qwen3.8 results (2026-11-03)](docs/quantization_results.md), including PPL, 10-task accuracy, evaluation settings, and [archived source records](docs/results/2026-11-03/README.md). These results were measured with an earlier release, whose configuration still had the ReQuant compensation coefficient `requant.beta` (the archived `config.yaml` files show it); they are records, not runnable presets, and their ReQuant rows were not produced by the current Phase-2 objective.

**Experimental results of the current objective:** [Experimental Results](#experimental-results) (beta-free ReQuant on Qwen3.5-35B-A3B and Llama-3.1-8B-Instruct, December 2026), with every run and complete tables in [docs/experimental_results.md](docs/experimental_results.md).

---

## Method overview

PTQ in AutoQuant is a **two-stage** pipeline when ReQuant is enabled:

| Stage | What happens | Scale | Weights |
| --- | --- | --- | --- |
| **Phase-1** (RTN / GPTQ / GPTAQ) | Per-channel quant params + initial fake-quant | Clip-based scale search when `--clip-scale-search` / `quant.clip_scale_search` (default on; [QuaRot](https://arxiv.org/abs/2404.00456)-style) | RTN: round-to-nearest; GPTQ-family: greedy column-wise |
| **Phase-2** (**ReQuant**, optional) | Coordinate descent on the **fixed** int grid | **Fixed** from phase-1 | Search integer codes `W_int` with Hessian `H` and, with `mismatch: paired`, a reference target (the paired-input statistic `dXXT`, or the `cross` statistic of a residual-sum target) |

ReQuant reuses phase-1 scales/zero-points and only refines **integer weight codes** — it does not re-search scale. The objective and the acceptance rule are described below.

Two descent orders share that objective (`quant.requant.strategy`): `cyclic` (default) sweeps the columns `num_sweeps` times; `parallel_greedy` evaluates every coordinate's best integer step in closed form, applies the best move of every output channel at once (channels are independent), updates the gradient incrementally, and stops when no channel has an acceptable move (`num_sweeps * in_features` steps at most). `scripts/bench_requant_strategies.py` compares them.

**Phase-2 objective** (`quant.requant.mismatch`, `--requant-mismatch`). Later layers of a quantized model read inputs `U` that differ from the full-precision inputs `X` (upstream weight error and, below 16 activation bits, activation quantization). For one linear with original weight `W` (`[out, in]`), stored quantized weight `Q`, `n` calibration tokens and `k = 2/n`, every refined output row `i` descends

```
L_i(Q) = k * || W_i D + c (T_i - W_i D) - q_i D ||^2,     c = 0.5
```

where `D` (`[in, tokens]`) are the inputs the **quantized** stream gives this linear once every projection that feeds it holds its final (committed, stored) weights, and `T` is the reference target of the table below. **By default Phase 2 compensates half of the mismatch:** `T - W D` is the part of the reference target that the original weight does not reproduce from the quantized stream's inputs, and a paired solve fits `W D + c (T - W D)`. The coefficient `c` is `quant.requant.compensation` (`--requant-compensation`, in [0, 1]). Its default 0.5 (`auto_quant.config.REQUANT_COMPENSATION`) is the same for every model and initializer: a shared setting with competitive measured perplexity ([3.4](#34-beta-free-requant)), not tuned per model and not shown to be optimal. Other values are experimental; `c = 1` is the full reference target. A reference target is used this way (`mismatch: paired`) or not at all (`mismatch: none`: `T = W D`, so the coefficient plays no role).

| Where the linear sits | Features `D` | Reference target `T` |
| --- | --- | --- |
| inside a branch (q/k/v, `in_proj_*`, gate/up, ...) with `mismatch: paired` | fresh quantized-stream input `U` | paired reference output `W X` (`X`: the reference stream's input of the same tokens; fitted as `W U + 0.5 (W X - W U)`) |
| attention output writing the residual stream (`self_attn.o_proj`, `linear_attn.out_proj`) | fresh input of the projection | `r - h_hat`: reference state after the attention addition minus the quantized stream's block input |
| dense MLP output (`mlp.down_proj`) | fresh `act(gate(x)) * up(x)` | `y - r_hat`: reference block output minus the quantized stream's post-attention state |
| shared expert of a sparse-MoE block (`mlp.shared_expert.down_proj`) | `V * g_hat` (its input times the quantized stream's sigmoid gate) | `y - r_hat - Z_hat` (`Z_hat`: the quantized stream's routed-expert sum, copied before the gated shared output is added to it in place); a fixed bias `b` is subtracted once as `g_hat * b` |
| routed experts | shared inputs | `W U` (H-only: the two streams route different tokens to an expert, so its inputs cannot be paired) |
| any linear with `mismatch: none` | shared inputs | `W U` (H-only) |

`hat` marks the quantized (student) stream; un-hatted states are the reference (teacher: original weights, activation quantization off). Stored BF16 states are cast to FP32 before the subtraction. In exact arithmetic `T - q D` at a residual writer is the reference post-addition state minus the quantized one, the error of the residual stream itself, including the error the block inherited; no skip term is subtracted twice. The solve fits half of the mismatch, so its target lies halfway between the reference post-addition state and the state the original weight writes from the quantized stream's inputs.

Residual-sum targets (rows 2 to 4) are used after RTN, GPTQ and GPTAQ alike. A projection is treated as a residual writer only after one forward of the block confirms it (`end = start (+ Z) + gate * output` reproduced within a relative tolerance of 1e-3); otherwise a warning is logged and it keeps the paired target `W X`. Up to 23 December 2026 GPTQ / GPTAQ + ReQuant refined residual writers against their paired output `W X`; `requant.reference_scope: paired` (`--requant-reference-scope paired`) still does, and continues the checkpoints of that time. The run identity records which of the two applies (`residual_writer:residual_sum` or `residual_writer:paired_output`). The derivation, the parts of a writer's mismatch and the relation to CDQuant are in [docs/requant.md](docs/requant.md).

Statistics, all token-normalised with `k = 2/n`:

```
H      = k D D^T                      ([in, in])
cross  = k (T - W D) D^T              ([out, in])   residual writers
dXXT   = k (X - U) U^T                ([in, in])    paired linears (cross = W @ dXXT)
energy = k ||(T - W D)_i||^2 per row  ([out])       c^2 energy: the move-independent part of L_i
```

The statistics describe the reference target `T` and are passed as collected; the solve applies the compensation itself, exactly once. With `e = W - Q` and `c` the compensation (0.5 by default): `L_i = e_i H e_i^T + 2 c e_i . cross_i + c^2 energy_i`, and the half gradient is `G = e H + c cross = k (W D + c (T - W D) - Q D) D^T`. Every integer move is scored against `L_i`.

- **One policy for every initialiser.** `mismatch` means the same after RTN, GPTQ and GPTAQ: `paired` scores eligible linears (dense linears, the shared expert) against the reference stream, `none` is H-only everywhere. GPTAQ's Phase-1 strength `alpha` is unchanged and never enters Phase-2: Phase-2 receives the original weight, the undamped `H` and the raw `dXXT`, so its score depends on the current codes only, not on how Phase-1 reached them.
- **Compensation.** A paired solve fits half of the mismatch unless `requant.compensation` says otherwise, and `mismatch: none` uses no reference target. The older `requant.beta` / `--requant-beta` were removed, and a configuration that still carries the option is refused; see *Migrating from `requant.beta`* below. A residual writer's mismatch has two parts: what its own inputs and gate change, and the error of what its output is added to. `requant.residual_compensation` (`--requant-residual-compensation`, experimental) gives the second part a share of its own; by default both get `compensation`.
- **Arithmetic** (`quant.requant.arithmetic`, `--requant-arithmetic corrected|historical`). The statistics of a reference target are small differences of large values. `corrected` (default) subtracts the recorded operands first and scales the difference; `historical` scales and rounds both operands before it subtracts them, as releases up to 22 December 2026 did. In exact arithmetic the two are equal; in float32 `corrected` is the more accurate one and changes a small share of the codes. H-only solves form no difference and are identical under both.
- **What is guaranteed.** For fixed statistics (`H`, `dXXT` or `cross`, `energy`) and the original weight `W`, each accepted move lowers the row objective that is scored, `L_i` (plus `lambda_anchor · ‖Q − Q_start‖²` when an anchor is set), up to floating-point rounding. With a reference target and no anchor that objective is the linear's reference loss on the calibration tokens: `k ||W X - Q U||^2` for a paired linear and, in exact arithmetic, the error of the residual stream after the addition for a residual writer. With `mismatch: none`, and for routed experts, it is the shared-input loss `k ||W U - Q U||^2`; a move can lower that and raise the reference-output loss. Nothing here is a held-out guarantee or a statement about perplexity.
- **Acceptance margin** (`quant.requant.min_gain_eps`, default 0.2; `quant.requant.threshold`, `--requant-threshold exact|surrogate`). A move changes one coordinate by up to `num_candidates` grid steps within the fixed grid (scales and zero points never change). With stored displacement `delta` on column `j` it changes the row loss by `dL_i = delta^2 H_jj - 2 delta G_ij` and is accepted when `dL_i < - min_gain_eps * max(L_i, 1e-12) / in_features`. Two definitions of `L_i`, with `e = w - q`, `S_i = e H e^T + 2 e . cross_i` (the part of the row loss that depends on the codes) and `K_i = energy_i`:
  - `exact` (default): `L_i = S_i + K_i`, the complete nonnegative row loss `k ||T_i - q_i D||^2`. `K_i` is not a function of `H` and the cross statistic (paired target `W X`: inputs `X = [1.6, 0]` and `X = [1.6, 1]` against `U = [1, 0]` give the same `H` and `dXXT` and row losses 0.36 and 1.36 at `w = q = 1`), so it is accumulated per output row in the statistics pass that already holds the target and the inputs: one `[out]` vector per linear with a reference target, merged across ranks like `H`, no extra forward and no extra `in × in` matrix.
  - `surrogate` (the historical rule): `L_i = S_i`. `S_i` leaves `K_i` out and can be zero or negative on a linear with a reference target; the margin then sits at its floor and every strict decrease is accepted.

  Both rules descend the same objective; they differ only in which decreases count as worth taking. `exact` accepts a subset of what `surrogate` accepts at the same state (unit grid, paired target `W X`, `w = q = 1`, `U = [1, 0]`, `X = [1.51, 0]`, `min_gain_eps = 0.2`: the step to code 2 lowers the row loss from 0.2601 to 0.2401; `surrogate` accepts it, `exact` requires more than 0.05202 and keeps code 1). With an anchor, both rules add `lambda_anchor · ‖q − q_start‖²` to `L_i`, as the scored objective does. With `min_gain_eps: 0`, on H-only linears (routed experts, `mismatch: none`) and for the joint Q/K solver the two are the same rule. `min_gain_eps: 0` is a supported, explicit setting (strict descent): every strict decrease is accepted, ties and increases are rejected, and refinement stays on. `exact` is the default; it was `surrogate` in earlier releases. A run records the rule in effect in `run_summary.json` (`requant_objective.threshold`, `requant_objective.requested_threshold`, `requant_objective.min_gain_eps`).
- **Solver log.** RTN + ReQuant with `strategy: parallel_greedy` logs, per block and in total for the rank: solves, rows, accepted moves, steps, the largest fraction of the step budget (`num_sweeps * in_features`) a solve used, solves and rows that ended at the budget, solver seconds, and the summed row loss before the first and after the last accepted move. A row stops as soon as its best move is not accepted.
- **Weights stored in `bfloat16` / `float16`.** Phase-2 solves in `float32`, but a refined linear is written in the model's weight dtype. When that dtype is coarser than the solve, a code's stored value is `stored((z − zero) · scale)`, not an exact multiple of the scale, and the difference between two codes is not `k · scale`. Phase-2 then keeps `Q` as stored, decodes every candidate the way it will be written, and scores and applies its actual displacement `δ = stored(q_new) − stored(q_old)` (`ΔL = δ² H_jj − 2 δ G_ij`, `G_i ← G_i − δ H_j`). The tracked loss is the loss of the weights that end up in the checkpoint, and accepted moves lower it. Earlier versions scored the ideal step and could accept a move that raised the stored row loss (a full-rank `bfloat16` case went from 0.5703125 to 0.71484375, +2.74% row loss). `float32` (and `float64`) weights use the uniform-step arithmetic unchanged, bit for bit. Checkpoints of a refining `bfloat16` / `float16` run written before this change are refused on resume, see [Resume from checkpoint](#resume-from-checkpoint).
- **`num_sweeps: 0`.** `--requant` with zero sweeps runs no Phase-2. With RTN it is plain RTN (no block forward at all). With GPTQ / GPTAQ at `a_bits < 16` it still calibrates Phase-1 on the activation-quantized stream (`calib_act_quant: auto`), which plain GPTQ / GPTAQ (no `--requant`) does not. To measure what Phase-2 adds at low activation bits, compare `num_sweeps: 0` with `num_sweeps: N` under `--requant` (Phase-1 calibration held fixed), not `--requant` against its absence.
- **Input channels without evidence.** Phase-2 scores against the statistics as collected and the original weight; Phase-1's stabilization (unit diagonal, zeroed weight column and damping for a channel whose quantized-stream input is zero on every token) stays in Phase-1's working buffers. Such a channel `j` has `H[j, ·] = 0` and `dXXT[·, j] = 0` (column `j` of the cross statistic is zero), so no move on it changes the row loss and its Phase-1 codes are kept (RTN: the rounded weight; GPTQ / GPTAQ: the code Phase-1 wrote). Its reference input can still be nonzero (`dXXT[j, ·] ≠ 0`, e.g. an activation that 4-bit quantization rounds to zero), and `W[:, j] · dXXT[j, ·]` then belongs to the target of every other column. Earlier versions cleared `W[:, j]` before Phase-2, which dropped that term and could accept moves that raise the row loss; RTN + ReQuant also zeroed the column's weights.
- **Unobserved routed experts are not refined.** An expert that received no calibration token on any rank (global token count 0 after the cross-rank merge) keeps its Phase-1 weights, scales, zero points and group indices exactly; the block log reports it as `skipped (no calibration token on any rank)`, apart from the H-only solves. A rank without local tokens still takes part when another rank has some, and an empty input batch adds nothing to the statistics. Earlier versions of RTN + ReQuant set such an expert's weights to zero. (GPTQ / GPTAQ already left it at RTN of the original weight; that is unchanged.)
- **Asymmetric grids with `group_size > 0` differ between drivers, on purpose.** RTN fits each column group's own min / max, so a group of one sign gets a range that excludes zero and a zero point outside `[0, 2^bits − 1]`; GPTQ / GPTAQ fit a range that contains zero. Phase-2 keeps whichever grid Phase-1 fitted and only moves codes inside `[0, 2^bits − 1]`. The int4 exporter stores zero points that are integers in 0–255 as `uint8` and any other (a negative one, for instance) as `float32`, and refuses to pack a linear whose codes, scale and zero point do not reproduce its weight, so both conventions export. Neither is changed: doing so would alter the results of existing runs.
- **No regularizer by default.** `lambda_anchor` is 0 in every preset and in the paper experiments. A nonzero value is an optional GPTQ / GPTAQ + ReQuant setting (`quant.requant.lambda_anchor`, `--requant-lambda-anchor`); RTN + ReQuant has no anchor and refuses a nonzero value before touching the model.
- **Calibration order.** A projection's quantized-stream statistics are collected after every projection that feeds it reached its final weights. GPTQ / GPTAQ (with or without ReQuant) solve a block's groups in forward dependency order, not in module registration order: Qwen3.5 registers `linear_attn.out_proj` before the `in_proj_*` it reads. With ReQuant's residual-sum targets a gated shared expert's `down_proj` comes last, behind the routed experts whose sum its target subtracts. RTN + ReQuant fixes the grid and the starting codes of the whole block with RTN, then works one dependency stage at a time: replay the block from its incoming reference state with the original weights (streamed per batch, or cached once per block) to read the reference inputs and residual states the stage needs, replay it from its incoming quantized state with the weights committed so far and collect the statistics of this stage only, solve the stage, write the stored weights back and synchronise ranks. Only after the last stage is the block run once more to advance the quantized activation bank. This order always applies; `requant.rtn_calibration_schedule` was removed. Stages per block type, the mapping to the GPTAQ reference loop, resume rules and cost are in [docs/calibration_order.md](docs/calibration_order.md).
- **Routed experts are H-only** in both phases, in both modes: the reference and quantized streams route different token subsets to an expert, so its inputs cannot be paired (they are never paired by position). The run log counts `paired` / `residual` / `h_only` / `routed_h_only` Phase-2 jobs per block; an eligible linear that loses its statistic raises instead of falling back.
- **Calibration at low activation bits** (`quant.requant.calib_act_quant`, `--requant-calib-act-quant auto|on|off`). With ReQuant and `a_bits < 16` the quantized calibration stream is activation-quantized (default), so `U` is the input the weight sees when deployed; the reference stream never is. `off` calibrates on unquantized activations. At `a_bits: 16` the switch is an exact no-op. Evaluation always uses `a_bits`.
- **Cost.** RTN + ReQuant replays the block once per dependency stage to collect that stage's statistics (4 stages on dense blocks, 5 on sparse-MoE blocks) and once more after the last stage to advance the quantized activation bank. With `paired` it also runs one reference replay per stage that pairs anything (on sparse-MoE blocks the routed `down_proj` stage needs none), one probe forward of one batch per block, and keeps a second activation bank. Reference inputs are streamed, one batch alive at a time; under `expert_parallel_solve` they are captured once per block, before RTN, and cached instead. `AUTOQUANT_RTN_REFERENCE=cache` forces that, with identical results: one reference forward per block instead of one per stage, for host memory that holds what the stages read (on a dense block the `q/k/v` and `gate/up` inputs and the two residual sums, together four activation banks). `dir_comp` and `cross_layer_val` always stream; `dir_comp` runs in one process. `none` runs no reference forward and keeps no reference bank. GPTQ + ReQuant with `paired` captures each block's reference inputs and residual states once; GPTAQ + ReQuant collects `dXXT` for Phase-1 anyway, unless `alpha` is 0: with `alpha = 0`, `mismatch: none` and no joint Q/K refinement nothing reads the reference stream, and it is neither captured nor banked (`alpha ≠ 0` keeps Phase-1's correction whatever `mismatch` is).
- **Paired means aligned.** A reference-input cache that is shorter or longer than the quantized statistics forwards, or whose token count differs for a batch, is rejected before the affected solve (no fallback to H-only, no silent truncation). Activation-quant settings are validated before any wrapper is installed, and a failure while a block is being opened removes the wrappers it installed.

**Migrating from `requant.beta`.** The option `requant.beta` and the RTN collection schedule were removed. The commits from that removal up to `203ebe7` (the coefficient-free release) fitted the full reference targets (`c = 1`). The default is now `c = 0.5`, set by `requant.compensation`.

- **To compute what the coefficient-free release did.** `compensation: 1` with `arithmetic: historical` (`--requant-compensation 1 --requant-arithmetic historical`) gives its results bit for bit after RTN, GPTQ and GPTAQ, and continues its checkpoints. Runs without a reference target (`mismatch: none`, or no ReQuant) compute what they did and need no option.

- **What is refused.** `quant.requant.beta`, `--requant-beta`, `quant.requant.rtn_calibration_schedule` and `--requant-rtn-calibration-schedule`. A config, YAML file, namespace or command line that still carries one of them is refused with a message that says what to do (`requant.beta was removed ... Remove the option`); the option is never ignored. `ReQuantHParams` has no such fields (passing one raises `TypeError`), and `auto_quant.config.DEFAULT_REQUANT_BETA` and the `beta` argument of the kernels no longer exist.
- **What to use instead.** Remove the option. `mismatch: paired` (default) uses the reference targets of the table above with `compensation: 0.5` (on branch linears the target `W[U + 0.5 (X - U)]` that `beta: 0.5` selected; for RTN + ReQuant the residual writers and the collection order have changed since). Another `beta` corresponds to the same `compensation` with the same restriction. `mismatch: none` is the shared-input (H-only) objective that `beta: 0` selected. RTN + ReQuant always collects statistics one dependency stage at a time (what `dependency_aware` selected); the block-wide `single_pass` collection no longer exists.
- **Changed default.** `requant.threshold` / `--requant-threshold` default to `exact` (was `surrogate`). `requant.min_gain_eps` / `--requant-min-gain-eps` keep their default 0.2.
- **Checkpoints.** Run identities are version 8; a paired objective records its `compensation`. A checkpoint directory written before version 7 is refused on resume with an explanation. A version-7 (coefficient-free) one that refined paired linears fitted them to the full reference targets; it is continued by a run with `compensation: 1` and `arithmetic: historical` and refused otherwise. Version-7 runs that never read a reference target (`mismatch: none`, or no ReQuant) still resume. Start from an empty checkpoint directory (see [Resume from checkpoint](#resume-from-checkpoint)). The archived `config.yaml` files under `docs/results/` still show `beta`: they are records, not runnable presets.
- **Unchanged.** GPTAQ's `alpha` (Phase 1, 0.25), `min_gain_eps` (0.2), the GatedDeltaNet gate `beta = sigmoid(b)` inside Qwen3.5 linear attention (the model's own), and runs without ReQuant.

What corresponds to a run from before the coefficient-free release (as a fresh run; its checkpoints are not resumed, and the statistics fixes since then change bits):

| Earlier run | This release |
| --- | --- |
| ReQuant disabled | unchanged |
| GPTQ / GPTAQ + ReQuant with `beta: 0` or `mismatch: none`; GPTAQ + ReQuant before `requant.mismatch` existed (its Phase-2 was H-only) | `mismatch: none` |
| GPTQ / GPTAQ + ReQuant, `mismatch: paired` with `beta: 1` | `mismatch: paired` with `compensation: 1`: the target is `W X`, the one `beta: 1` selected. `threshold: surrogate` selects the margin rule that was the default then |
| GPTQ / GPTAQ + ReQuant, `mismatch: paired` with `0 < beta < 1` (the earlier defaults 0.25 and 0.3 included) | `mismatch: paired` with `compensation: beta`: the same interpolated target `W[U + beta (X − U)]` |
| RTN + ReQuant | no equivalent: its statistics were collected once on the whole RTN block and are now collected per dependency stage, and with `mismatch: paired` residual writers use residual-sum targets. `mismatch: none` with `calib_act_quant: false` is still the H-only objective on unquantized calibration activations of RTN + ReQuant before `requant.mismatch` existed, on per-stage statistics |

**Q/K refinement of a saved checkpoint** (`scripts/refine_qk_checkpoint.py`, `auto_quant/kernels/qk_refine.py`): refines only the `q_proj` / `k_proj` codes of a checkpoint quantized with `--disk-layerwise` (its `quantizers.pt` holds the fixed grid). `--mode independent` runs the original ReQuant Phase-2 on each projection. `--mode alternating` scores every integer move by its effect on the joint attention scores `q̂·k̂` against the teacher's (causal mask, GQA, bias and RoPE). Each round sweeps Q with K fixed, then K with the updated Q. The objective (`--objective`) is one of:
- `attention_kl` (default): full teacher-to-student attention KL over every visible key, with student-based block curvature and exact full-key acceptance.
- `attention_prob_mse`: half squared **post-softmax probability** error, with Gauss–Newton block proposals and exact full-key acceptance. Both full objectives support Q/K RMSNorm, including changes to its denominator.
- `teacher_topk_kl_surrogate` (legacy, only when named): the second-order expansion of the attention KL at the teacher, `Σ_t Σ_{u∈top-k} p*_tu (δ_tu − δ̄_t)²` with `δ = (q̂·k̂ − q*·k*)/√h` and `δ̄_t` its `p*`-weighted mean, over each query's `--topk` largest teacher probabilities. Q moves use the exact curvature. K moves use a majorizer that guarantees a cumulative decrease from each row's start.
- `logit` (legacy, only when named): the original raw squared logit error `Σ (q̂·k̂ − q*·k*)²` over all visible pairs, computed with running sums instead of a `T×T` score matrix.

The old name `softmax` (it meant the top-k surrogate) is rejected as ambiguous, both on the command line and in configs, so a stale setting can neither silently run the surrogate nor silently become full KL. `--topk` / `--temperature` apply only to `teacher_topk_kl_surrogate` and `--proj-weight` only to the legacy objectives; giving them with a full objective is an error, not a no-op.

Full objectives separate the statistics block from the acceptance granularity (`--acceptance`). `--block` sets how many columns share one gradient/curvature estimate. With `scalar` (default), each column's move is proposed from that block's statistics, accounting for the moves already committed in the block. The proposed code is scored exactly as a one-code change of the latest committed state, and committed alone only on a strict decrease, so every committed update lowers the exact loss. With `block`, a whole proposed block is committed on one endpoint check: the block's total loss decreases, but individual codes inside it can raise it. The result JSON records `acceptance`, `commit_granularity`, `committed_updates` (count, codes per update, the largest exact delta and how well the summed deltas account for the end-to-end change) and `strict_descent_every_code`. See [full attention objectives and the matched benchmark](docs/qk_attention_objectives.md) for formulas, budgets, validation selection, metric definitions and reproducible commands.

`--proj-weight` adds a term that keeps the q/k projections near the teacher's (legacy objectives). `--guard` rolls back any sweep that raises the attention block's output error `‖O − O*‖²/‖O*‖²` on the calibration windows. It is on by default for the legacy objectives, and off for the full ones, whose acceptance loss is the objective itself; `--guard` / `--no-guard` override this. `scripts/eval_qk_checkpoint.py` reports wikitext-2 PPL (`--split validation` for selection, `test` for final numbers) and, per layer on held-out windows, the q/k logit MSE, the attention KL and the attention-output error.

Why `logit` is no longer the default: on Qwen2.5-1.5B (GPTQ W4), the `logit` objective cut layer 0's logit MSE but raised test PPL from 13.70 to 16837. Most of that layer's logit error is constant along each query's row (large q/k biases), and the softmax ignores that component. Reducing it moved 72% of q codes and 92% of k codes, and attention KL rose about 14,000×.

**Joint Q/K Phase-2 inside the pipeline** (`quant.requant.qk.mode: alternating`, `--requant-qk-mode alternating`; GPTQ / GPTAQ + ReQuant only, opt-in). `q_proj` / `k_proj` get GPTQ Phase-1 followed by the joint alternating solver above, instead of ordinary ReQuant. The objective defaults to `attention_kl` with scalar acceptance and no guard. Every other linear keeps ordinary ReQuant (`quant.requant.strategy`), all in the same block-wise run. Per block, the update order is:
1. FP-stream forward: teacher inputs, captured before anything in the block is quantized.
2. q/k/v statistics: the student's actual q/k inputs.
3. Phase-1 of q, k and v.
4. Ordinary ReQuant of v.
5. Joint q/k solve. The guard (legacy objectives, or `guard: true`) compares the block's output (student inputs, current q/k, final v, o_proj still FP) with the FP block on the FP stream.
6. o_proj statistics (these see the final q/k).
7. The rest of the block.

The teacher uses the FP weights on the FP stream. Under QuaRot both streams are the rotated model, including its online Hadamard transforms in front of `down_proj` and `o_proj`. The solver's attention formula is checked against the attention module (mask, GQA, bias, RMSNorm, RoPE, scaling); unsupported variants raise.

Under `torchrun` each rank keeps its calibration shard. The solver's token sums are all-reduced, so every rank takes the same decisions, and a checksum confirms identical codes. Per-rank memory grows with the local tokens: the student inputs, fp32 teacher q*/k*, and the solver's fp32 working copy.

Settings:
- `rounds`, `radius`, `block`, `objective`, `acceptance`, `topk`, `temperature`, `proj_weight`, `guard` apply only to the joint solver. Unset (`null`) options take the objective's defaults. Options that do not apply to the selected objective are rejected: `topk` / `temperature` (surrogate only), `proj_weight` (legacy only), `acceptance` (full objectives only). `teacher_topk_kl_surrogate` and `proj_weight > 0` reject per-head q/k RMSNorm (Qwen3); `logit`, `attention_kl` and `attention_prob_mse` support it.
- `num_sweeps`, `num_candidates`, `min_gain_eps`, `lambda_anchor`, `strategy` apply only to the other linears. The joint solver accepts a move only when it strictly decreases its objective.

Not supported (rejected explicitly): A4 activations, a quantized K cache, RTN + ReQuant, SpinQuant, fused QKV and gated attention. Validate PPL before relying on it (see the saved-checkpoint results above).

**Qwen3.5-35B-A3B.** The measured runs below are `RTN + ReQuant` without rotation (`configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml`). GPTQ, GPTAQ and rotation support its hybrid decoder as well (`configs/qwen3.5/qwen3.5-35b-rtn-rotate-requant.yaml`).

---

## Features

| Area | Support |
| --- | --- |
| **Algorithms** | RTN, GPTQ, GPTAQ — each optionally `+ ReQuant` |
| **Rotation** | On by default and checked for exactness before every run: QuaRot (R1 / R2 folded into the weights; Hadamard transforms in front of `down_proj` (R4) and across the attention heads, half of each online; R3 on queries and keys for a quantized K cache), transforms around the quantized linears for Qwen4, SpinQuant; **disk-layerwise uses streaming rotate-on-hydrate** |
| **MoE** | Qwen3.5 / Qwen4 fused-expert unfuse → per-expert quant → re-fuse on export; router stays FP |
| **Hybrid decoders** | Per-layer-type calibration kwargs (Qwen3.5 / Qwen4 mix of linear and full attention) |
| **Hyper-connections** | Qwen4's four gated copies of the residual stream: activation banks of their width, residual-sum targets over all copies ([details](#what-gets-quantized-qwen4-moe)) |
| **K cache** | Fake quantization of the keys behind the position embedding (`--k-bits`), in calibration and evaluation; values are not quantized |
| **Multi-GPU** | Data-parallel calibration via `torchrun` (Hessian all-reduce); optional `expert_parallel_solve` shards solves by expert; `solve_intra_parallel` runs owned experts concurrently per rank |
| **Disk-layerwise** | Meta-model skeleton; hydrate one block at a time; assemble HF checkpoint at end |
| **Resume** | Continue from `layers/layer_*.pt` + `activations/` |
| **Export** | HF safetensors with a record of what they need at inference ([details](#exporting-and-loading)), `quantizers.pt` with `--disk-layerwise`; optional int4 pack |
| **Eval** | Layer-wise PPL / KL, lm-eval accuracy and inference speed (replicas, tensor parallelism) in one `python -m eval --eval-mode all` run |

---

## Supported method matrix

| Config | `use_requant` | Method |
| --- | --- | --- |
| `RTNConfig` | `False` | RTN |
| `RTNConfig` / `ReQuantConfig` | `True` | RTN + ReQuant |
| `GPTQConfig` | `False` | GPTQ |
| `GPTQConfig` | `True` | GPTQ + ReQuant |
| `GPTAQConfig` | `False` | GPTAQ |
| `GPTAQConfig` | `True` | GPTAQ + ReQuant |

### Defaults

The same for RTN, GPTQ, GPTAQ, H-only refinement (CDQuant-style) and ReQuant, in the configuration classes, on the command line and in the presets, so that methods are compared under one rotation and one scale search:

| Setting | Default | Switch |
| --- | --- | --- |
| Clip-based scale search | on | `--no-clip-scale-search`, `quant.clip_scale_search: false` |
| Rotation before quantization | QuaRot, on every model it is exact for (next section) | `--no-rotate`, `quant.rotation.enabled: false` |
| — R1 and R2, in the weights | on; `lm_head` gets a weight of its own where it shares the one of the embeddings | `--tie-gating` (tied embeddings stay tied, without R1), `rotation.rotate_attention: false` (without R2 and the next) |
| — Hadamard transform across the heads in front of `o_proj` | on | `--no-cross-head-hadamard`, `rotation.cross_head_hadamard: false` |
| — R4 in front of `down_proj` | on | `--no-online-compensation`, `rotation.online_compensation: false` |
| — R3 on queries and keys | on; acts when the K cache is quantized (`--k-bits` below 16) | `--no-qk-hadamard`, `rotation.qk_hadamard: false` |
| ReQuant objective | complete: paired inputs and residual sums, after RTN, GPTQ and GPTAQ | `--requant-mismatch none` (H-only), `--requant-reference-scope paired` |
| ReQuant compensation | 0.5 | `--requant-compensation`, `quant.requant.compensation` |

Rotation was off, and GPTQ / GPTAQ + ReQuant left out the residual sums, up to 23 December 2026. On 24 December rotation became the default with R1 and R2 alone; R4, the transform across the heads, R3 and R1 for tied embeddings followed on 25 December. How runs from before are continued: [Resume from checkpoint](#resume-from-checkpoint).

### Rotation

`rotation.mode: quarot` (default) chooses by architecture where it acts (`rotation.scheme: auto`, `--rotation-scheme`):

| Scheme | Models | Rotated | At inference |
| --- | --- | --- | --- |
| `global` | with a plain residual stream | the parts of [QuaRot](https://github.com/spcl/QuaRot) in the next table | Hadamard transforms in front of every `down_proj` and attention output projection |
| `local` | with gated hyper-connections (Qwen4) | inputs of the quantized linears: branch input, attention output, input of `down_proj` | `H diag(d) (x - m)` in front of these linears, with `d` and `m` measured on the original model; stored in `online_rotation.safetensors` |

| Part of `global` | Rotates | In the weights | Online |
| --- | --- | --- | --- |
| R1 | the residual stream | a Hadamard matrix with random signs in everything that reads or writes the stream | — |
| R2 | the attention values, every head alike | a Hadamard matrix with random signs of a head's size, one per block, in `v_proj` and `o_proj` | — |
| across the heads | the input of the attention output projection (`o_proj`; `out_proj` of a GatedDeltaNet) | `W_o (H ⊗ I)ᵀ` | `x -> (H ⊗ I) x` |
| R4 | the input of every `down_proj`, experts included | `W_down Hᵀ` | `u -> H u` |
| R3 | queries and keys behind the position embedding | — | `q -> H q`, `k -> H k`, while the K cache is quantized |

R2 and the transform across the heads together are the full Hadamard matrix that the published code folds into `o_proj`. The input of `down_proj` needs a transform of its own, because `act(gate(x)) * up(x)` works on single coordinates and no other rotation passes through it: without R4 its outliers stay. No part changes the function of the model in full precision. The reference and the quantized stream both run the online transforms, so Phase 1 with its scale search, `H`, `dXXT`, the residual targets and the descent all work in the rotated coordinates; `tests/test_quarot.py` recomputes the statistics in double precision from independent matrices, and `tests/test_quarot_official.py` runs the published code itself next to this one: same weights, same inputs of every linear, same logits, with and without quantized activations and keys.

A model gets the parts it can have, and the run logs which:

- R2 needs a head size that is a power of two and values nothing gates on their way to `o_proj` (Qwen3.5 gates its full attention, a GatedDeltaNet has no values). The transform across the heads stands directly in front of the projection, behind the gate, and is exact there too.
- A Hadamard matrix has to exist for the number of heads (there is none for the 14 of Qwen2.5-0.5B) and for the width of the MLP. Without one the run warns and leaves the transform out; an explicit `--rotate` insists on R4 and refuses.
- R1 cannot act on tied embeddings. `lm_head` gets a weight of its own, which the checkpoint stores; `--tie-gating` keeps the embeddings tied and leaves R1 out.

Differences from the published code:

- R2 has random signs like R1.
- The mean of the embeddings is not subtracted: that would change the function of a model with RMSNorm.
- Of the cache only the keys are quantized, not the values.
- Clip-based scale search has a grid of its own: it shrinks both ends of a range independently, each down to half in steps of 2 %. The published one shrinks them together, down to a fifth in steps of 1 %. The error, `|q - w|^2.4` per channel, is the same.
- With `--a-bits` below 16 the range of the activations is clipped to 0.9 (`--a-clip-ratio`), where the published default is 1.0.

Before a run the rotation is applied to a copy of one block of every kind, and what the copy adds to the stream is compared with what the original adds. A rotation that changes it is not used: an explicit `--rotate` (`rotation.enabled: true`) is refused with the reason, and the default goes on without rotation and warns. Where the comparison is impossible (blocks that do not run on the CPU) the default stays off as well, and `--rotate` goes on with a warning.

**The checkpoint needs its online transforms.** They cost one Hadamard transform per attention and per MLP input at inference, and the stored weights are wrong without them. `quant_config.json` records every part that was applied, and `config.json` names a quantization method of its own (`auto_quant_online_hadamard`), which vLLM runs with AutoQuant's plugin and refuses without it, and which transformers warns about. The loaders of this repository restore the transforms; in an environment with AutoQuant installed, `vllm serve CHECKPOINT` applies them by itself ([Serving with vLLM](eval/README.md#serving-with-vllm)). The tools that cannot apply them refuse the checkpoint, and so does another quantization run. For an engine that knows no online transforms, quantize with `--no-online-compensation --no-cross-head-hadamard`: R1 and R2 are in the weights and need nothing. Checkpoints of earlier releases keep their meaning (what they do not record they do not have). Earlier releases, though, know only R4: evaluate new checkpoints with this one. How the records are read: [Exporting and loading](#exporting-and-loading).

**K cache.** `--k-bits` below 16 fake-quantizes the keys behind the position embedding, where they enter the cache, in the evaluation and, with `--requant`, on the quantized calibration stream (like `--a-bits`). By default the range is symmetric and spans all keys of a token (`--k-asym`, `--k-clip-ratio`, `--k-groupsize`); one bit needs `--k-asym` (weights: `--w-asym`), because the levels of a symmetric grid would be −1 and 0. R3 rotates queries and keys first, which the attention scores do not see. How few bits work depends on the model, so measure it: with nothing but the keys of Qwen3-0.6B quantized (WikiText-2, 8 × 1024 tokens; PPL 28.2 unquantized), 8 bits give 28.3 with R3 and 32.4 without, 6 bits 28.9 with R3 and a broken model without. 4 bits break it either way; one range per head (`--k-groupsize 128`) and R3 leave a PPL of 110.

What stands next to the text model follows the stream: the last linear of the vision tower (Qwen2-VL to Qwen3.5; a tower of another kind speaks against the rotation) and the MTP head of Qwen3.5, dense and MoE, which gets an adapter (`mtp.rotation_adapter.*`). Only this repository applies the adapter: use `--no-rotate` for an engine that drafts with the MTP head. The main model needs nothing.

Up to 23 December 2026 there was no such check: rotation ignored the bias of `v_proj` (Qwen2, Qwen2.5), left image features and the MTP head of Qwen3.5-MoE in the original basis, and SpinQuant did not preserve models with tied embeddings. Checkpoints made that way do not compute what their model computes and should be quantized again.

Another mode has to be asked for (`--rotation-mode`, `rotation.mode`):

- `spinquant`: R1/R2 offline, optional R3/R4 online (off by default; `--online-compensation` adds R4), which the loader restores; dense and homogeneous MoE models with full attention; hybrid models and `--disk-layerwise` unsupported. An online R1 (`spinquant_online_r1`) works for a model that stays in memory: no checkpoint can hold it, and an export is refused.

Train learned R1/R2 (Meta-style Cayley) then quantize:

```bash
python scripts/optimize_spinquant_rotation.py \
  --pretrained-model /path/to/dense-model \
  --output-rotation-path outputs/R.bin --iters 200

python scripts/run_quantization.py \
  --pretrained-model /path/to/dense-model \
  --quantized-model-dir outputs/spinquant-ptq \
  --rotate --rotation-mode spinquant \
  --optimized-rotation-path outputs/R.bin --online-compensation
```

---

## Experimental Results

This section reports a December 2026 study of the beta-free Phase-2 objective (RTN + ReQuant, W4A16) on Qwen3.5-35B-A3B and Llama-3.1-8B-Instruct. Every number is recomputed from the per-window scores in [`docs/assets/experiments/beta_free_results.json`](docs/assets/experiments/beta_free_results.json) by [`scripts/experiments/beta_free_analysis.py`](scripts/experiments/beta_free_analysis.py) (Python standard library only); the figures are drawn from the same file by [`scripts/experiments/plot_beta_free_results.py`](scripts/experiments/plot_beta_free_results.py). Complete tables, every run, the historical controls and the test-failure records are in [docs/experimental_results.md](docs/experimental_results.md). Earlier archived results ([2026-11-03](docs/quantization_results.md)) used earlier code and settings and are not part of these comparisons.

**Update (17 December 2026): compensation 0.5 by default.** The release now compensates 0.5 of the mismatch unless `requant.compensation` says otherwise, the β = 0.5 setting of this study ([3.4](#34-beta-free-requant)). The tables and figures below are unchanged records of the study: in them "beta-free (release)" is the coefficient-free build that was measured (commit `62391ea`; the later commits up to `203ebe7` change tests and documentation only), and the β = 0.5 rows are measured runs of the current objective, made with the research patch. The large models were not re-run with that code; on the toy parity runs of [3.7](#37-numerical-correctness-and-reproducibility) it reproduces the research patch at β = 0.5 bit for bit.

### 3.1 Experimental Setup

| Item | Setting |
| --- | --- |
| Models | Qwen3.5-35B-A3B (40 blocks of linear or full attention, sparse MoE with a shared expert) and Llama-3.1-8B-Instruct (32 dense blocks): the original BF16 weights of `Qwen/Qwen3.5-35B-A3B` and `meta-llama/Llama-3.1-8B-Instruct`, read from local copies (the Hub revision was not recorded). Qwen3-0.6B served for debugging only and is reported separately |
| Precision and storage | W4A16: 4-bit symmetric weights with group size 128 (`--bits 4 --group-size 128`, `sym: true`) and 16-bit activations (`--a-bits 16`). Weights are stored as BF16 fake-quant values, and Phase 2 scores the stored BF16 values |
| What is quantized | Every decoder linear. Kept in BF16: `lm_head`, embeddings, norms, the MoE routers (`mlp.gate`, `mlp.shared_expert_gate`), the linear-attention `conv1d` and the MTP modules |
| Initializer | RTN without clip-scale search (`--no-clip-scale-search`) and without rotation. GPTQ and GPTAQ were not run. The GPTQ fields saved in every `config.yaml` (block size 128, damping 0.01, `act_order: true`, `static_groups: false`) and GPTAQ's `alpha: 0.25` are not read by RTN + ReQuant |
| Calibration | WikiText-2 raw train: 512 windows of 1,024 tokens at random offsets, seed 20261215, batch size 8. One token cache per model is shared by all of that model's runs. Calibration activations are not quantized (`a_bits` 16) |
| Phase 2 | `--requant-strategy parallel_greedy`, radius 2 (`--requant-candidates 2`: moves of ±1 or ±2 integer steps), 4 sweeps (at most `4 × in_features` steps per row), `--requant-threshold exact`, `--requant-mismatch paired`, `--requant-lambda-anchor 0`. Acceptance margin `--requant-min-gain-eps` 0.2 (default) or 0.0 |
| Statistics schedule | Release and β sweep: staged, dependency-aware collection (four stages per dense block, five per sparse-MoE block). Historical controls: block-wide collection (`a879a1b`) or staged collection (`ead2e6b`, four stages per block on both models), see [3.3](#33-effect-of-mismatch-correction) |
| Evaluation | WikiText-2 raw test, every complete non-overlapping 2,048-token window (Qwen3.5: 145 windows, 296,815 predicted tokens; Llama: 141, 288,627), PPL = exp(Σ window NLL / Σ predicted tokens), scored with this repository's layer-wise evaluator. The validation split, windowed the same way, is used only to choose a tuned β. Historical controls: the same test tokens in 1,024-token windows |
| Statistics | Paired per-window differences of mean NLL, Student-t intervals, Bonferroni-adjusted within a family of comparisons, Holm-adjusted p-values, and a percentile bootstrap (20,000 resamples) as a check. The analysis plan was written before the first run of either model |
| Hardware and software | One RTX 4090 (24 GB) per run, up to four runs at a time on one host (2 × AMD EPYC 7543, 1,007 GiB RAM) whose other four GPUs ran other users' jobs; calibration activations on the CPU (`--acts-device cpu`). Driver 550.54.14, Python 3.10.20, PyTorch 2.9.1 (CUDA 12.8 build), Transformers 5.8.1, Datasets 3.6.0 |
| Code | Release (beta-free): commit `62391ea`; the later commits of the beta-free branch (up to `64fb53f`, and the documentation of these results) change tests and documentation only. The fixed-compensation code that followed on 17 December 2026 reproduces the β = 0.5 research build bit for bit on the parity checks of [3.7](#37-numerical-correctness-and-reproducibility). β sweep: the same commit plus a research-only patch, [`research_beta_sweep.patch`](docs/assets/experiments/research_beta_sweep.patch), selected by `AQ_RESEARCH_BETA`. Historical controls: `a879a1b` (block-wide collection) and `ead2e6b` (optional staged collection), both with the coefficient `requant.beta` |

Exact commands, environment variables and every run's code state are in [docs/experimental_results.md](docs/experimental_results.md#2-setup).

### 3.2 Main Quantization Results

Margin 0.2, WikiText-2 test PPL. Baseline: the same model quantized with RTN alone (no calibration), evaluated identically; the release build (`rtn-prod`) and `a879a1b` (`rtn`) wrote the same RTN checkpoint on both models (SHA-256 `e130f390d6bb…` and `9a7b47ee8359…`). ΔPPL = ReQuant − baseline; relative improvement = −ΔPPL / baseline. Bold: the lowest PPL per model. *Statistics*: block-wide = collected once per block on the RTN block; staged = collected per dependency stage, after the stage's inputs are final. "+ β patch" marks the research build of [3.4](#34-beta-free-requant).

| Model | Precision | Initializer | ReQuant objective | Statistics | Code | Baseline PPL ↓ | ReQuant PPL ↓ | ΔPPL ↓ | Relative Improvement |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | W4A16 g128 | RTN | mismatch-weighted, β = 0.25 (earlier default) | block-wide | `a879a1b` | 6.9800 | 6.7895 | -0.1905 | +2.73% |
| Qwen3.5-35B-A3B | W4A16 g128 | RTN | shared input (β = 0) | staged | `62391ea` + β patch | 6.9800 | 6.7786 | -0.2014 | +2.89% |
| Qwen3.5-35B-A3B | W4A16 g128 | RTN | mismatch-weighted, β = 0.25 | staged | `62391ea` + β patch | 6.9800 | **6.7498** | -0.2302 | +3.30% |
| Qwen3.5-35B-A3B | W4A16 g128 | RTN | mismatch-weighted, β = 0.5 | staged | `62391ea` + β patch | 6.9800 | 6.7548 | -0.2252 | +3.23% |
| Qwen3.5-35B-A3B | W4A16 g128 | RTN | beta-free (release) | staged | `62391ea` | 6.9800 | 6.7597 | -0.2203 | +3.16% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | shared input (β = 0) | block-wide | `a879a1b` | 7.9731 | 7.5249 | -0.4482 | +5.62% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | mismatch-weighted, β = 0.25 (earlier default) | block-wide | `a879a1b` | 7.9731 | 7.5075 | -0.4656 | +5.84% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | paired target `W X` (β = 1) | block-wide | `a879a1b` | 7.9731 | 28.0992 | +20.1261 (regression) | -252.42% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | shared input (β = 0) | staged | `ead2e6b` | 7.9731 | 7.5200 | -0.4532 | +5.68% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | paired target `W X` (β = 1) | staged | `ead2e6b` | 7.9731 | 7.4901 | -0.4831 | +6.06% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | shared input (β = 0) | staged | `62391ea` + β patch | 7.9731 | 7.5200 | -0.4532 | +5.68% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | mismatch-weighted, β = 0.25 | staged | `62391ea` + β patch | 7.9731 | 7.4611 | -0.5120 | +6.42% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | mismatch-weighted, β = 0.5 | staged | `62391ea` + β patch | 7.9731 | **7.4608** | -0.5123 | +6.43% |
| Llama-3.1-8B-Instruct | W4A16 g128 | RTN | beta-free (release) | staged | `62391ea` | 7.9731 | 7.4694 | -0.5037 | +6.32% |

- Every refined run improves on RTN except Llama-3.1-8B-Instruct's `B` (block-wide, β = 1, +20.1261 PPL), a regression; the others gain 2.73% to 3.30% on Qwen3.5-35B-A3B and 5.62% to 6.43% on Llama-3.1-8B-Instruct.
- The original BF16 checkpoints score 6.5894 (Qwen3.5-35B-A3B) and 7.2167 (Llama-3.1-8B-Instruct) on the same windows; the beta-free release closes 56% and 67% of the gap between RTN and BF16.
- The two staged β = 0 rows of Llama-3.1-8B-Instruct (`ead2e6b` and `62391ea` + β patch) are the same checkpoint (SHA-256 `13c8f375c98d…`).
- The best tested β (β = 0.25 on Qwen3.5-35B-A3B, β = 0.5 on Llama-3.1-8B-Instruct) is 0.0099 and 0.0086 PPL below the beta-free release ([3.4](#34-beta-free-requant)).
- Qwen3.5-35B-A3B's controls `B`, `C`, `D`, `G` were scored on 1,024-token windows only; they appear in [3.3](#33-effect-of-mismatch-correction), where `B` and `G` are regressions (far worse than RTN).
- Not finished when this section was written: Qwen3.5-35B-A3B: `A` (block-wide, β = 0).

**Archived GPTQ + ReQuant pairs.** GPTQ and GPTAQ were not run in this study. Earlier records of this repository contain GPTQ runs with and without ReQuant whose configuration files differ only in that respect (four comparisons on three baselines); they used the earlier objective (β = 0.25), other calibration sets and evaluation windows, and are not comparable with the table above or with each other. GPTAQ appears in those records only with ReQuant, without a baseline of its own. Values are read from the records, not re-run; the records of three of the four rows are in commit `4b0e02b` of the earlier `main`, not in this version ([provenance](docs/experimental_results.md#11-earlier-results-in-this-repository)).

| Model | Precision | Initializer | Baseline PPL ↓ | ReQuant PPL ↓ | ΔPPL ↓ | Relative Improvement |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | W4A16 per-channel sym | GPTQ + QuaRot + ClipSearch | 7.3071 | 7.2603 | -0.0468 | +0.64% |
| Meta-Llama-3-8B | W4A4 per-channel asym | GPTQ + QuaRot + ClipSearch (ReQuant `qk_coupled: true`) | 7.8587 | 7.3646 | -0.4940 | +6.29% |
| Meta-Llama-3-8B | W4A4 per-channel asym | GPTQ + QuaRot + ClipSearch (ReQuant `qk_coupled: false`) | 7.8587 | 7.5931 | -0.2656 | +3.38% |
| Qwen3-8B | W4A16 per-channel asym | GPTQ + QuaRot + ClipSearch | 10.1045 | 10.1363 | +0.0317 (regression) | -0.31% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/experiments/accuracy_vs_cost-dark.svg">
  <img alt="Two panels, Qwen3.5-35B-A3B and Llama-3.1-8B-Instruct: WikiText-2 test perplexity against quantization wall time for the refined runs at margin 0.2 (beta-free release, the validation-chosen beta, beta 0, and the earlier block-wide runs where measured) and the beta-free release at margin 0.0. RTN only is far above every refined run and is given as a note. The refined runs differ by a few hundredths of a perplexity point; margin 0.0 costs more time without lowering perplexity." src="docs/assets/experiments/accuracy_vs_cost.svg" width="100%">
</picture>

### 3.3 Effect of Mismatch Correction

Mismatch correction fits a refined linear to the reference stream (`W X`, or the reference residual sum) instead of its own quantized-stream inputs (`W U`, shared input).

**On the release code.** Correction (beta-free) against no correction (β = 0, the same staged statistics), test windows, simultaneous 95% intervals: Qwen3.5-35B-A3B -0.0188 PPL, NLL -0.00278 [-0.00533, -0.00024]; Llama-3.1-8B-Instruct -0.0505 PPL, -0.00674 [-0.00830, -0.00518]. At margin 0.0: -0.0199 and -0.0297 PPL, both intervals below zero.

**Historical controls.** Whether the correction helps depends on how statistics are collected and which targets are fitted. The same test tokens in 1,024-token windows, margin 0.2, 95% intervals of paired NLL differences:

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

- **Block-wide statistics.** Collected once per block on the RTN block, a projection's statistics describe inputs it no longer receives once its predecessors in the block are refined. With full correction (β = 1) on such statistics: Qwen3.5-35B-A3B `B` 105.75 against RTN 7.67 (`B` − `D`: NLL +2.65835 [+2.61610, +2.70061]); Llama-3.1-8B-Instruct `B` 30.91 against RTN 8.91 (`B` − `D`: NLL +1.30690 [+1.27951, +1.33429]).
- **Collection order.** Collecting Qwen3.5-35B-A3B's linear-attention projections in the earlier order (`out_proj` before `in_proj_*`, control `G`) leaves `out_proj` with stale inputs: 27.10 PPL (+19.69 against `D`, NLL +1.29682 [+1.25906, +1.33459]).
- **Targets at residual writers** (all runs here collect staged statistics; on Qwen3.5-35B-A3B `ead2e6b` stages a sparse-MoE block in four steps and the release in five, so the release − `D` and release − `C` differences there also include that change). Qwen3.5-35B-A3B: full correction with paired targets everywhere against none (`D` − `C`) is worse, NLL +0.00437 [+0.00298, +0.00577]; release − `D`: NLL -0.00696 [-0.00834, -0.00557] (-0.0514 PPL); release − `C`: NLL -0.00258 [-0.00396, -0.00120] (-0.0190 PPL). Llama-3.1-8B-Instruct: full correction with paired targets everywhere against none (`D` − `C`) is better, NLL -0.00423 [-0.00559, -0.00286]; release − `D`: NLL -0.00251 [-0.00368, -0.00133] (-0.0209 PPL); release − `C`: NLL -0.00673 [-0.00818, -0.00528] (-0.0564 PPL).
- **Against the earlier default.** Qwen3.5-35B-A3B: release − earlier default (`hist025`, block-wide, β = 0.25): NLL -0.00632 [-0.00784, -0.00480] (-0.0466 PPL). Llama-3.1-8B-Instruct: release − earlier default (`hist025`, block-wide, β = 0.25): NLL -0.00378 [-0.00505, -0.00252] (-0.0316 PPL); release − block-wide shared input (`A`): NLL -0.00702 [-0.00844, -0.00561] (-0.0588 PPL); block-wide β = 0.25 − β = 0: NLL -0.00324 [-0.00436, -0.00212] (-0.0272 PPL); block-wide β = 1 − β = 0: NLL +1.30238 [+1.27493, +1.32983] (+22.5031 PPL).
- Not finished when this section was written, so not reported: Qwen3.5-35B-A3B: `A` (block-wide, β = 0).

### 3.4 Beta-Free ReQuant

**Why β was studied.** Earlier releases scaled the mismatch correction by `requant.beta` (default 0.25): a paired linear was fitted to `W[U + β(X − U)]`, between the shared-input target `W U` (β = 0) and the reference output `W X` (β = 1). A coefficient below 1 shrinks a correction estimated from finite or stale statistics, the argument [docs/gptaq_alpha_dXXT_noise.md](docs/gptaq_alpha_dXXT_noise.md) makes for GPTAQ's α. This release collects each stage's statistics after its inputs are final and fits residual writers to the reference residual sum, so the study asks whether β is still needed.

**The objective as implemented.** For one refined row, with `D` the stage's fresh quantized-stream inputs, `W` the original weight, `e = w − q` and `k = 2/n`:

```
L_i = k ||T_i − q_i D||^2 = e_i H e_i^T + 2 e_i · cross_i + energy_i
H = k D D^T,   cross = k (T − W D) D^T,   energy_i = k ||(T − W D)_i||^2
```

- **Coefficient-free release (measured here; superseded on 17 December 2026).** `T` is the reference target of the [Method overview](#method-overview) table: `W X` inside a branch (`cross = W dXXT`), the reference residual sum at residual writers, `W U` for routed experts. It had no coefficient: β = 1 in the notation below.
- **Research family (the β sweep, never shipped).** `cross` is multiplied by β and `energy` by β², which is exactly the loss of the target `T_β = W D + β (T − W D)`. β = 0 gives `T_0 = W D`, the shared-input objective `k ||(w − q) D||^2` at every linear. Each change of the patch is guarded by `β ≠ 1`, so β = 1 runs the release arithmetic: the four β = 1 checkpoints are bit-identical to the release checkpoints (SHA-256 over every tensor). On branch linears `T_β` is the historical target `W[U + β(X − U)]`; at residual writers it interpolates towards the residual sum.
- **Current release: compensation 0.5 by default.** The research family at β = 0.5, built in as `requant.compensation`: every paired solve scales `cross` by `c` and `energy` by `c²` (0.5 and 0.25), exactly once on every path (one linear or shape-batched, `cyclic` or `parallel_greedy`), and descends the loss of `T_c = W D + c (T − W D)`; routed experts and `mismatch: none` stay H-only. `requant.beta` stays refused, and a paired solve refuses to run while the patch's `AQ_RESEARCH_BETA` is set, so the patch cannot scale the statistics a second time.
- **Historical objective (up to `ead2e6b`).** `k ||W[U + β(X − U)] − q U||^2` at every non-routed linear, residual writers included, on block-wide statistics unless the dependency-aware schedule was selected. Historical β = 1 is therefore a different objective from the beta-free release (see [3.3](#33-effect-of-mismatch-correction)).
- **GPTAQ's α is a different parameter in a different phase.** α interpolates GPTAQ's Phase-1 target input (`X_α = (1 − α) U + α X`, the same shrinkage idea) inside the column-wise error feedback. Phase 2 never reads it: it receives the original weight, the undamped `H` and the raw cross statistics whatever α is. α stays because removing it would change the GPTAQ initializer itself, which this study did not run; RTN + ReQuant does not use it.
- **Eliminated options.** `requant.beta` / `--requant-beta` and `requant.rtn_calibration_schedule` / `--requant-rtn-calibration-schedule` are refused with a migration message. Phase 2 keeps its sweeps, radius, margin and threshold rule.

WikiText-2 test PPL; bold: the lowest in each row. Only the listed β values were run.

| Model | Margin | β = 0 | β = 0.25 | β = 0.5 | β = 1 | Beta-free | Beta-free − best β |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | 0.2 | 6.7786 | **6.7498** | 6.7548 | 6.7597 | 6.7597 | +0.0099 (β = 0.25) |
| Qwen3.5-35B-A3B | 0.0 | 6.7854 | 6.7538 | **6.7473** | 6.7655 | 6.7655 | +0.0182 (β = 0.5) |
| Llama-3.1-8B-Instruct | 0.2 | 7.5200 | 7.4611 | **7.4608** | 7.4694 | 7.4694 | +0.0086 (β = 0.5) |
| Llama-3.1-8B-Instruct | 0.0 | 7.5288 | 7.4651 | **7.4649** | 7.4990 | 7.4990 | +0.0342 (β = 0.5) |

- **At the default margin 0.2, removing β costs at most 0.0099 PPL against the best tested β**: +0.0099 on Qwen3.5-35B-A3B (best β = 0.25) and +0.0086 on Llama-3.1-8B-Instruct (best β = 0.5). Scope: these two models, RTN W4A16 g128, this calibration set, WikiText-2 test, the four tested β values, the best β picked after seeing the test scores. Simultaneous 95% intervals of beta-free against β = 0.25 and β = 0.5 include zero on both models.
- **A β chosen on the validation split** (β = 0.25 on Qwen3.5-35B-A3B, 0.5 on Llama-3.1-8B-Instruct) and compared once on test: beta-free − chosen = +0.0099 PPL, NLL +0.00147 [-0.00025, +0.00318] on Qwen3.5-35B-A3B; +0.0086 PPL, +0.00116 [+0.00007, +0.00225] on Llama-3.1-8B-Instruct (this interval just excludes zero).
- **Beta-free is better than β = 0** (shared input) at both margins on both models; every interval lies below zero ([3.3](#33-effect-of-mismatch-correction)).
- **Under strict descent (margin 0.0) the gap grows** to +0.0182 (Qwen3.5-35B-A3B, best β = 0.5) and +0.0342 PPL (Llama-3.1-8B-Instruct, best β = 0.5); against the validation-chosen β (β = 0.5 and 0.25) the NLL differences are +0.00269 [+0.00116, +0.00423] and +0.00454 [+0.00312, +0.00596].
- **Beta-free does not outperform a tuned β** on these runs: β ∈ {0.25, 0.5} was slightly better on test. Removing β removes one hyperparameter and its tuning runs for at most 0.0099 PPL at the default margin on these two models.
- **Why the release now fixes 0.5.** β = 0.5 was the lowest tested value in three of the four rows (on Qwen3.5-35B-A3B at margin 0.2, β = 0.25 was 0.0050 PPL lower) and below the coefficient-free build in all four: beta-free − β = 0.5 on the test windows is +0.0049 and +0.0086 PPL at margin 0.2 (simultaneous 95% NLL intervals [-0.00128, +0.00274] and [-0.00018, +0.00249], both including zero) and +0.0182 and +0.0342 at margin 0.0 (both excluding zero; [docs/experimental_results.md](docs/experimental_results.md#4-beta-sweep)). It is one shared setting with competitive measured perplexity on these two models, not an optimum: the validation split chose β = 0.25 in two of the four model and margin settings, only four β values were run, and on the debugging model Qwen3-0.6B at margin 0.0 the coefficient-free build was 0.0439 PPL lower (interval including zero). Other models, precisions and initializers were not measured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/experiments/beta_sensitivity-dark.svg">
  <img alt="Two panels, Qwen3.5-35B-A3B and Llama-3.1-8B-Instruct: test perplexity at beta 0, 0.25, 0.5 and 1, markers only, for margin 0.2 and margin 0.0. Beta 0 is worst everywhere; 0.25 and 0.5 are lowest; beta 1, which is bit-identical to the beta-free build, lies between them and beta 0." src="docs/assets/experiments/beta_sensitivity.svg" width="100%">
</picture>

### 3.5 Effect of the Acceptance Threshold

A move is accepted when it lowers its row loss by more than `min_gain_eps · max(L_i, 1e-12) / in_features` (`exact` rule). Each target was run at the default margin 0.2 and at 0.0 (strict descent) from the same calibration tokens. Accepted updates: accepted coordinate moves summed over every refined row. Time: wall time of the quantization command. Bold: the better value of each pair. β = 1 is omitted: its checkpoints equal the beta-free ones.

| Model | Objective | Margin | PPL ↓ | Accepted Updates | Time (s) ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | beta-free (release) | 0.2 | **6.7597** | 2,693,298,521 | **9,187** |
| Qwen3.5-35B-A3B | beta-free (release) | 0.0 | 6.7655 | 2,968,494,680 | 9,709 |
| Qwen3.5-35B-A3B | β = 0 (shared input) | 0.2 | **6.7786** | 2,702,899,656 | **8,930** |
| Qwen3.5-35B-A3B | β = 0 (shared input) | 0.0 | 6.7854 | 2,872,043,574 | 9,352 |
| Qwen3.5-35B-A3B | β = 0.25 | 0.2 | **6.7498** | 2,696,621,316 | **9,117** |
| Qwen3.5-35B-A3B | β = 0.25 | 0.0 | 6.7538 | 2,883,099,386 | 9,691 |
| Qwen3.5-35B-A3B | β = 0.5 | 0.2 | 6.7548 | 2,692,764,331 | **8,815** |
| Qwen3.5-35B-A3B | β = 0.5 | 0.0 | **6.7473** | 2,905,602,104 | 9,859 |
| Llama-3.1-8B-Instruct | beta-free (release) | 0.2 | **7.4694** | 672,942,032 | **3,622** |
| Llama-3.1-8B-Instruct | beta-free (release) | 0.0 | 7.4990 | 1,062,652,698 | 5,409 |
| Llama-3.1-8B-Instruct | β = 0 (shared input) | 0.2 | **7.5200** | 591,969,729 | **3,223** † |
| Llama-3.1-8B-Instruct | β = 0 (shared input) | 0.0 | 7.5288 | 669,125,276 | 3,434 |
| Llama-3.1-8B-Instruct | β = 0.25 | 0.2 | **7.4611** | 605,672,854 | **3,385** |
| Llama-3.1-8B-Instruct | β = 0.25 | 0.0 | 7.4651 | 719,686,945 | 3,875 |
| Llama-3.1-8B-Instruct | β = 0.5 | 0.2 | **7.4608** | 627,892,755 | **3,256** |
| Llama-3.1-8B-Instruct | β = 0.5 | 0.0 | 7.4649 | 813,240,711 | 4,380 |

† The margin-0.2 run shared its GPU with another job; its time is inflated.

- **More accepted updates and more time in all eight pairs.** Strict descent accepted 6% to 58% more coordinate updates and took 5% to 49% longer (beta-free: +10.2% updates and +5.7% wall time on Qwen3.5-35B-A3B, +57.9% and +49.3% on Llama-3.1-8B-Instruct; solver time +13.3% and +90.8%).
- **Lower calibration error, not lower test perplexity.** Strict descent ended with a lower summed calibration objective in all eight pairs (beta-free: -3.9% on Qwen3.5-35B-A3B, -7.8% on Llama-3.1-8B-Instruct) and, on the calibration windows, a full-model NLL that was measurably lower in five of the eight (interval below zero; beta-free on Llama-3.1-8B-Instruct: -0.00392 [-0.00467, -0.00317]) and measurably higher in one (β = 0 on Qwen3.5-35B-A3B). On test, seven of the eight intervals include zero; the eighth, beta-free on Llama-3.1-8B-Instruct, is a loss: NLL +0.00396 [+0.00236, +0.00556] per token, +0.0296 PPL (simultaneous 95% over five targets).
- **Why the default stays 0.2.** Strict descent costs time in every case and never improved test perplexity measurably; for the beta-free release on Llama-3.1-8B-Instruct it made it worse. `--requant-min-gain-eps 0` (or `requant.min_gain_eps: 0.0`) remains an explicit, supported setting, for instance to study the calibration objective itself; no default was changed with these results.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/experiments/acceptance_threshold-dark.svg">
  <img alt="Two forest plots of margin 0.0 minus margin 0.2 at a fixed target, simultaneous 95% intervals. Left, calibration windows: most intervals lie left of zero, so strict descent fits the calibration text better; beta 0 on Qwen3.5 lies right of zero. Right, test windows: every interval includes zero except Llama beta-free, which lies right of zero." src="docs/assets/experiments/acceptance_threshold.svg" width="100%">
</picture>

### 3.6 Computational Efficiency

Measured on one RTX 4090 per run; calibration activations on the CPU. Wall time is the whole quantization command (model load to saved checkpoint); solver time is the Phase-2 time reported in the run log.

| Model | Run | Quantization wall time (s) | Solver (s) | Outside the solver (s) | Accepted updates | Peak allocated / reserved (MiB) | Checkpoint (bytes) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | RTN only | 929 | — | — | — | 2,722 / 2,798 | 71,015,014,280 |
| Qwen3.5-35B-A3B | RTN only (release) | 370 | — | — | — | 2,722 / 2,798 | 71,015,014,280 |
| Qwen3.5-35B-A3B | earlier default (β = 0.25, block-wide) | 8,405 | — | — | — | 10,619 / 11,590 | 71,015,014,280 |
| Qwen3.5-35B-A3B | beta-free, margin 0.2 | 9,187 | 6,256 | 2,931 | 2,693,298,521 | 10,017 / 11,174 | 71,015,014,280 |
| Qwen3.5-35B-A3B | beta-free, margin 0.0 | 9,709 | 7,088 | 2,621 | 2,968,494,680 | 10,017 / 11,174 | 71,015,014,280 |
| Llama-3.1-8B-Instruct | RTN only | 107 | — | — | — | 1,985 / 2,184 | 16,060,556,616 |
| Llama-3.1-8B-Instruct | RTN only (release) | 119 | — | — | — | 1,985 / 2,184 | 16,060,556,616 |
| Llama-3.1-8B-Instruct | earlier default (β = 0.25, block-wide) | 3,124 | — | — | — | 6,857 / 9,358 | 16,060,556,616 |
| Llama-3.1-8B-Instruct | beta-free, margin 0.2 | 3,622 | 2,116 | 1,506 | 672,942,032 | 5,401 / 7,726 | 16,060,556,616 |
| Llama-3.1-8B-Instruct | beta-free, margin 0.0 | 5,409 | 4,037 | 1,372 | 1,062,652,698 | 5,401 / 7,726 | 16,060,556,616 |

- **Verified (measured).** RTN alone took 370 s and 929 s on Qwen3.5-35B-A3B and 107 s and 119 s on Llama-3.1-8B-Instruct (two runs each, same checkpoint); RTN + ReQuant (beta-free, margin 0.2) took 9,187 s and 3,622 s, 10× to 25× and 30× to 34× as long. The solver accounts for 68% and 58% of it; the remainder ("outside the solver") is model loading, RTN, the calibration forwards and saving. Peak GPU memory allocated by PyTorch rises from 2,722 to 10,017 MiB (Qwen3.5-35B-A3B) and from 1,985 to 5,401 MiB (Llama-3.1-8B-Instruct). Refined checkpoints are exactly as large as the RTN ones (Qwen3.5-35B-A3B 71,015,014,280 bytes, 66.1 GiB; Llama-3.1-8B-Instruct 16,060,556,616 bytes, 15.0 GiB). No run stopped a row at its step budget.
- **Analytical (from the schedule, not timed separately).** Per block, RTN + ReQuant with `mismatch: paired` runs one statistics replay per dependency stage (4 on a dense block, 5 on a sparse-MoE block), one reference replay per stage that pairs anything (4 on both block types: the routed `down_proj` stage needs none), one probe forward of one batch, and one final replay that advances the quantized activation bank, over all 512 calibration windows; RTN alone runs no block forward. It keeps a second (reference) activation bank on `--acts-device`. ReQuant moves integer codes on the initializer's grids and leaves the grids unchanged, so a packed export of the result has the initializer's format, size and inference cost (not measured here). Host memory was not measured.
- **Timing noise and GPU contention.** Runs shared the host with other jobs (four of its GPUs ran other users' work), so wall times carry a few percent of noise: the bit-identical β = 1 and beta-free checkpoints differed in wall time by 0.5% to 3.5%, and a repeat of the Llama-3.1-8B-Instruct beta-free run at margin 0.2 reproduced the checkpoint bit for bit (same SHA-256) in 3,547 s against 3,622 s (solver 2,120.6 s against 2,115.5 s). Differences of a few percent between single runs are not evidence, and short runs vary more: the two RTN-only runs of Qwen3.5-35B-A3B above wrote the same checkpoint 2.5× apart in time. The Llama-3.1-8B-Instruct β = 0 run at margin 0.2 also shared its GPU with a diagnostic job; its time is marked † and not used.

### 3.7 Numerical Correctness and Reproducibility

| Claim | Tests that check it (`tests/`) |
| --- | --- |
| Moves are scored on the stored BF16 / FP16 values, and an accepted move never raises the stored row loss | `test_requant_stored_weights_and_threshold.py`: `test_low_precision_solve_returns_stored_weights_and_never_raises_their_loss`, `test_ideal_step_scoring_would_have_raised_a_stored_row_loss`, `test_greedy_stored_search_equals_exhaustive_evaluation`, `test_rtn_driver_never_raises_the_stored_row_loss_of_the_full_rank_counterexample` |
| Dependency-aware calibration: each stage's statistics come from the committed weights of the stages that feed it | `test_rtn_calibration_schedule.py`: `test_run_matches_the_independent_reference`, `test_run_matches_the_reference_across_grids_and_dtypes`, `test_collected_statistics_are_those_of_the_committed_block`, `test_block_wide_collection_is_stale` (negative control); `test_gptq_dependency_order.py`: `test_qwen35_statistics_are_collected_on_finalized_predecessors`; `test_calibration_dependency.py` |
| The teacher stream keeps the original weights with activation quantization off, and advances once per block | `test_requant_mismatch_policy.py`: `test_rtn_reference_stream_is_the_full_precision_model`, `test_rtn_streamed_reference_matches_the_cached_reference`, `test_failed_reference_forward_restores_quantized_weights_and_quantizers`; `test_rtn_calibration_schedule.py`: `test_banks_advance_exactly_once_per_block` |
| Shared-input (H-only) statistics: `mismatch: none` and routed experts | `test_requant_mismatch_policy.py`: `test_no_statistic_is_h_only_and_identical_streams_add_nothing`, `test_routed_experts_stay_h_only_even_when_reference_inputs_are_offered`, `test_h_only_refinement_does_no_reference_work`, `test_every_initialiser_gets_the_same_phase2_statistic_policy` |
| Dead activation channels keep their Phase-1 codes and their teacher contribution | `test_requant_phase2_correctness.py`: `test_zero_activation_channel_keeps_the_teacher_contribution`, `test_candidate_scores_equal_direct_loss_differences_with_a_zero_channel`, `test_phase1_stabilization_stays_out_of_phase2_and_of_shared_statistics` |
| Unobserved MoE experts keep their Phase-1 weights and quantizers | `test_requant_phase2_correctness.py`: `test_unobserved_experts_keep_their_phase1_weights_and_quantizers`, `test_two_ranks_skip_globally_unobserved_experts_and_refine_locally_empty_ones`; `test_rtn_calibration_schedule.py`: `test_unobserved_expert_keeps_its_rtn_weights` |
| Distributed synchronization: two ranks collect in dependency order, merge statistics and take the same decisions as one process | `test_calibration_order_distributed.py`: `test_two_rank_statistics_follow_the_dependency_order`, `test_two_ranks_reproduce_the_single_process_run`, `test_two_rank_block_wide_collection_is_the_negative_control`; `test_requant_mismatch_policy.py`: `test_two_ranks_refine_against_the_paired_target_and_stay_in_sync`; `test_checkpoint_generations.py`: `test_two_rank_generations` (CPU, gloo; the NCCL variants need two CUDA devices) |
| Phase 2 compensates `requant.compensation` (default 0.5) of the mismatch, exactly once on every solve path, and descends the loss recomputed from the samples | `test_requant_fixed_compensation.py`: direct sample-level losses for paired and residual-sum targets (`cyclic` and `parallel_greedy`, single and batched solves, margins 0.2 and 0.0), exactly-once scaling, H-only invariance, the `AQ_RESEARCH_BETA` guard, run records and the version-7 resume refusal; `test_requant_compensation_gamma.py`: every value of the option on every path |
| Runs and checkpoints of the coefficient-free release stay valid | `test_requant_previous_release.py`: its configuration fingerprints, its paired checkpoints continued bit for bit with `compensation: 1` and `arithmetic: historical` and refused otherwise, its H-only checkpoints continued without an option |
| The faster paths change no bit | `test_requant_performance_equivalence.py`, `test_requant_performance_paths.py`, `test_requant_gpu_kernel.py`: statistics, solves and rotations against the straightforward computation |
| Checkpoint resume reproduces an uninterrupted run and refuses a different one | `test_calibration_order_resume.py`: `test_interrupted_run_resumes_bit_for_bit`, `test_run_interrupted_twice_resumes_bit_for_bit`, `test_checkpoint_of_another_objective_is_refused`; `test_requant_mismatch_policy.py`: `test_paired_rtn_resumes_both_streams_bit_for_bit`; `test_requant_acceptance_margin.py`: `test_margin_is_part_of_the_checkpoint_identity` |
| Acceptance rule, strict ties and the 0.0 margin | `test_requant_acceptance_margin.py`: `test_one_row_decision` (a `d = 128` row at loss 677: margin 0.2 rejects a change of −1, strict descent accepts it, both reject an exact tie), `test_strict_descent_keeps_the_budget_and_stops_when_nothing_improves`, `test_cli_and_saved_config_margin_reaches_the_row_solver` |

**Reproducibility.** The bit-identical checkpoints of the β = 1 and beta-free runs (four pairs) and of the repeated Llama-3.1-8B-Instruct run are in [3.6](#36-computational-efficiency). Across code revisions, `a879a1b` and `62391ea` wrote the same RTN-only checkpoint on both models, and on Llama-3.1-8B-Instruct the staged β = 0 control `C` (`ead2e6b`) and the sweep's β = 0 run (`62391ea` + β patch) wrote the same checkpoint. On Qwen3.5-35B-A3B these two differ (held-out PPL 7.3772 and 7.3859); there `ead2e6b` stages a sparse-MoE block in four steps and `62391ea` in five, and the cause of the difference was not isolated. A real command-line smoke test (Qwen3-0.6B, 64 windows, `--disk-layerwise`) killed a run after block 10, continued it with `--resume-from` and obtained the uninterrupted run's checkpoint bit for bit; resuming with a different margin was refused as a different run, and the exported checkpoint reloads with `transformers`.

**Fixed compensation against the research build.** 32 deterministic toy runs (RTN / GPTQ / GPTAQ + ReQuant; dense, sparse-MoE and reversed Qwen3.5-style registration; margins 0.2 and 0.0; `paired` and `none`; float32 and bfloat16; several group sizes; all `parallel_greedy`), each in its own process: `203ebe7` with [`research_beta_sweep.patch`](docs/assets/experiments/research_beta_sweep.patch) and `AQ_RESEARCH_BETA=0.5`, against the fixed-compensation code with the variable unset. Integer codes, stored weights, grids, logits and per-solve decisions (768 solves, 74,627 accepted moves, start and end losses) are identical in all 32; only the run records differ: they now carry `compensation: 0.5` in the 24 paired runs (`null` in the 8 `mismatch: none` runs). Against the coefficient-free code (`203ebe7`) the computations of the 8 `mismatch: none` runs are bit-identical and the 24 paired runs differ.

**Test suite.** It is not fully passing:

| Tree | Passed | Skipped | Failed | Notes |
| --- | ---: | ---: | ---: | --- |
| code at `64fb53f`, full suite (CPU) | 1,365 | 35 | 16 | the same 16 fail on its base `ead2e6b` in the same environment |
| fixed-compensation code (17 December 2026), full suite (CPU) | 1,398 | 35 | 16 | the same 16 tests as at `64fb53f` |
| code at `64fb53f`, the ten files of the table above and `test_hybrid_requant.py` (CPU) | 581 | 10 | 0 | the 10 skips are the NCCL variants (two CUDA devices) |

The pre-existing failures are environmental or unrelated to Phase 2: five lm-eval / vLLM accuracy tests (vLLM is not installed; lm-eval's vLLM adapter raises `NameError: name 'LLM' is not defined`), four tensor-parallel speed tests (Transformers 5.8.1's `DistributedConfig` has no `tp_plan`), and six Qwen3.5 MTP-rotation tests, five on tolerances (absolute differences up to 5.7e-6 against 1e-10 or 1e-12, main-logit drift 1.07e-5 and 1.91e-5 against 1e-5) and one with a real discrepancy between the regular and disk-layerwise GPTQ + rotation exports of a toy model (relative logit difference 1.40 against 1e-3), which is not fixed here; the sixteenth, a Q/K-refinement test, fails on float32 rounding of a reported statistic (teacher mass 1.0000000298 > 1), on `ead2e6b` as well; the one-line clamp of that value made on the earlier `main` (commit `1578444`) is not part of this version. (Since 24 December 2026 these seven pass. The six MTP-rotation tests had one cause: Transformers 5.8.1 does not hand a requested dtype on to the text model of a composite checkpoint, so the command line and the tests worked in the dtype named in `text_config`; the loaders now pass the config explicitly. The clamp is back.) Records: [docs/experimental_results.md](docs/experimental_results.md#9-test-suite).

### 3.8 Limitations

- **Lower calibration error is not lower held-out perplexity.** Strict descent lowered the calibration objective in every run and still raised Llama-3.1-8B-Instruct's test NLL for the beta-free build ([3.5](#35-effect-of-the-acceptance-threshold)).
- **The descent guarantee is conditional.** It holds for the objective that is scored, with one stage's statistics held fixed, for the stored (BF16) weights, up to floating-point rounding of the tracked loss. It says nothing about held-out data.
- **Removing β is a simplification with a cost:** up to 0.0099 PPL against the best tested β at the default margin on these models, more under strict descent. It is not shown to be free, and beta-free is not better than a tuned β. The fixed 0.5 of the current release was below the coefficient-free build in all four cells here, but it is one shared value, not tuned per model: it was not the best tested β everywhere, and it was not measured beyond these runs.
- **Scope.** Two models, one precision (W4A16 g128), one initializer (RTN), one calibration set and seed, WikiText-2 perplexity only (no downstream accuracy), four β values, one run per configuration. GPTQ / GPTAQ + ReQuant with the current objective were not measured on a GPU in this study.
- **Windows of one document are not independent:** the intervals describe window-to-window variation, not sampling of new text.
- **Historical numbers** depend on earlier solvers, collection schedules, coefficients, calibration sets and evaluation conventions; the archived results and the controls of [3.3](#33-effect-of-mismatch-correction) are records, not comparisons with the release. Some historical controls had not finished: Qwen3.5-35B-A3B: `A` (block-wide, β = 0).
- **A frozen-input (single-block) diagnostic for Llama-3.1-8B-Instruct is missing:** it ran out of GPU memory (`torch.OutOfMemoryError` while accumulating a float64 Hessian after layer 0) and was not repeated; the diagnostic exists for the debugging model only.

---

## Installation

```bash
cd AutoQuant-MoE
pip install -e .

# optional
pip install -e ".[rotation]"   # fast-hadamard-transform
pip install -e ".[eval]"       # lm-eval
pip install -e ".[eval-vllm]"  # lm-eval's vLLM adapter (--qa-backend vllm); may live in another env
```

`pip install -e .` is required so `torchrun` workers can import `auto_quant` without setting `PYTHONPATH`.

**Dependencies:** PyTorch, Transformers ≥ 4.38, safetensors. Qwen4 needs Transformers ≥ 5.26 (Python ≥ 3.11) and `tiktoken`. Calibration loaders are in-tree. Offline mirrors default to ``~/dataset`` (e.g. `/home/mayongge/dataset`); models used by configs live under ``~/models``.

---

## Quick start (Python API)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from auto_quant import AutoQuant, CalibrationConfig, GPTAQConfig

model = AutoModelForCausalLM.from_pretrained("path/to/model", torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained("path/to/model")

config = GPTAQConfig(bits=4, sym=True, use_requant=True, alpha=0.25)
quant = AutoQuant(
    model,
    quant_config=config,
    calibration_config=CalibrationConfig(nsamples=128, seqlen=2048),
    tokenizer=tokenizer,
    device="cuda:0",
)
quantizers = quant.quantize()
quant.export("./outputs/my-model-w4")  # `model` stays usable, with its online transforms

# The weights need their online transforms: from_pretrained alone loads another model.
from eval.model_loader import load_eval_model

model, settings = load_eval_model("./outputs/my-model-w4", device_map="cuda:0")
```

### Exporting and loading

An export leaves the model in memory as it is and writes a checkpoint of plain linears, with two records of what these need at inference: `quant_config.json` holds every setting, and `config.json` repeats the online transforms and the quantizers of activations and of the K cache. `load_eval_model`, `python -m eval` and the command line restore both. For the model in memory, `wrap_actquant_for_inference(model, quant.quant_config)` (`auto_quant.algorithms.quantization.act`) installs the quantizers; it replaces those of an earlier call, and 16 bits take them away.

- **A directory that is used again.** The new checkpoint takes the place of the old one when it is complete, so there has to be room for both until then; a failed export leaves the old one untouched. Everything that belonged to the old one goes: its weight files and their index, and what it recorded about rotations and quantizers. A `config.yaml` or `run_summary.json` of a run with other quantizers is renamed to `config.earlier.yaml` or `run_summary.earlier.json`.
- **Records that disagree.** `quant_config.json` and `config.json` are written together with the weights and decide. `config.yaml` and `run_summary.json` describe the run and fill in what checkpoints of earlier releases lack. A quantizer that two files describe differently, a file that cannot be read, or a rotation for a quantized K cache without its bits is an error that names the files: one of them describes another model than the one that was quantized.
- **One rotation.** A model that has online transforms, or is loaded from a checkpoint with them, cannot be rotated again: the weights would need both transforms, and a checkpoint names one.
- **Disk-layerwise runs.** `quant.export(...)` assembles their layer files (`assemble_hf_checkpoint`), with the settings that the run left in `layers/quant_config.json`. The layers of a rotated run of an earlier release lack that file: resume the run, which writes it, or pass `quant_config=`, the configuration as it was executed.

---

## CLI: `scripts/run_quantization.py`

### Small model (single GPU)

```bash
python scripts/run_quantization.py \
  --pretrained-model /path/to/Qwen3-0.6B \
  --quantized-model-dir ./outputs/qwen3-0.6b-w4 \
  --algorithm gptaq --requant \
  --bits 4 --n-samples 128 --seq-len 2048 \
  --device cuda:0
```

### YAML preset

```bash
python scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml
```

The presets write the defaults out (clip-scale search and every part of the rotation on), so that a control run only needs one value changed. Precedence is explicit CLI flag > YAML value > default: a flag that is not given leaves the YAML value alone, including `0`, `false`, `null` and nested values. The resolved config is written to `{output_dir}/config.yaml` before the run, unless a finished checkpoint in this directory still needs its own, and again with the checkpoint; the same object configures the run, and `run_summary.json` records the quantization config that executed (`quant_config`). Every `quant.*` field of a preset is either honoured or refused by name before the model is touched: `quant.quant_lm_head: true` and a non-empty `quant.layer_config` are not implemented by the block-wise drivers and raise a configuration error instead of being dropped.

### Qwen3.5-35B-A3B (8× GPU, disk-layerwise)

For models that do not fit in CPU RAM per rank:

```bash
cd /path/to/AutoQuant-MoE
conda activate gptq   # or your env with torch + transformers

export AUTOQUANT_ACT_KEEP=50   # keep enough activation checkpoints for resume

torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml \
  2>&1 | tee qwen35-35b.log
```

Under `torchrun`, each rank uses `cuda:{LOCAL_RANK}`, shards calibration samples, and saves its own activation shard. Rank 0 writes layer checkpoints. With `expert_parallel_solve: auto` (Qwen3.5 configs), RTN/ReQuant linears and GPTQ/GPTAQ sequential groups are sharded by expert id (`e % world_size`); weights and quantizer state are broadcast so every rank stays in sync — see `docs/todo_expert_parallel_solve.md`.

### Qwen4-35B-A3B (disk-layerwise)

```bash
export AUTOQUANT_ACT_EVERY=5   # one resume boundary is 34 GB with mismatch: paired

python scripts/run_quantization.py --config configs/qwen4/qwen4-35b-a3b-rtn-requant-w4.yaml \
  --pretrained-model /path/to/Qwen4-35B-A3B --quantized-model-dir outputs/qwen4-w4 --batch-size 8
```

The run starts by measuring the transforms of the `local` rotation on the first 32 calibration windows (12 minutes on one RTX 4090) and stores them with its layers. They depend on the model, the windows and the seed, not on the algorithm or the bit widths, so other runs can share them: `--rotation-state outputs/qwen4-w4/layers`. The exported checkpoint contains `online_rotation.safetensors` and names it in `config.json` (`quantization_config.quant_method: auto_quant_local_rotation`). The loaders of this repository (`python -m eval`, `eval_int4_model.py`, the Q/K tools) apply the transforms and refuse the checkpoint when the file is missing; an engine that does not know the transforms must not serve it (vLLM stops at the unknown method, plain `transformers` only warns).

`torchrun --nproc_per_node=N` shards the calibration windows and the experts as for Qwen3.5. The host needs memory for the activation banks (17.2 GB each for 512 windows of 2,048 tokens, divided by the number of ranks) and page cache for the n-gram table (41 GB, once per host).

### Resume from checkpoint

```bash
export AUTOQUANT_ACT_KEEP=50

torchrun --nproc_per_node=8 scripts/run_quantization.py \
  --config configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml \
  --resume-from outputs/qwen35-35b-rtn-rq-norotate \
  2>&1 | tee qwen35-35b-resume.log
```

**Resume rules**

- Requires `--disk-layerwise` (on in the Qwen3.5 YAML)
- Restarts after the newest **committed generation** in `checkpoint_manifest.json`: a boundary after block N is committed only after rank 0 wrote `layers/layer_0000..N.pt` and every rank published `activations/layer_{N}_acts_rank{R}.bin`; a crash before the commit leaves the previous boundary in force
- Every rank validates the candidate boundary before anything changes: layer files (rank 0: size and the attempt that wrote them), its own activation file (size, attempt, CRC32 checksums, tensors, shapes, sample ids) and the run identity. The newest boundary valid on **all** ranks wins; an incomplete or corrupt newest boundary falls back to an older committed one, an incompatible run (different calibration tokens, model, source weights, model configuration, execution dtype, quantization / rotation settings, `seq_len` or world size) stops every rank with the reason
- **Must match** the original run: same `torchrun` world size, `n_samples`, `seq_len`, and calibration data
- The quantization settings must compute the same thing, not be spelled the same way: configurations whose effective Phase-2 objective and remaining settings agree resume each other (under `mismatch: none`, `threshold: exact` and `threshold: surrogate` are the same rule; `alpha` is not read outside GPTAQ). Anything that changes the computation is refused, with the two objectives named. Run identities record the Phase-2 targets and `min_gain_eps`, so runs that differ in the margin or the targets never resume each other
- **Checkpoints written by an earlier release.** Run identities are version 8. A version-7 checkpoint (the coefficient-free commits, up to `203ebe7`) that refined paired linears fitted them to the full reference targets: it is refused unless the run computes the same, with `--requant-compensation 1 --requant-arithmetic historical`, and then continues under its own identity. One that never read a reference target (`mismatch: none`, or no ReQuant) resumes without an option. A version-8 checkpoint whose paired statistics were scaled before the subtraction (written before 23 December 2026) needs `--requant-arithmetic historical`. A checkpoint directory whose manifest records a version below 7 is refused before anything is adopted or pruned, for RTN, GPTQ and GPTAQ, with or without ReQuant: its configuration fingerprint covers the removed `requant.beta`, so it cannot be matched to a configuration of this release, and where it refined it did so under an objective that no longer exists (a coefficient-weighted paired target, block-wide RTN statistics). The message names the saved version; start from an empty checkpoint directory. This includes checkpoints from before the Phase-2 statistics fix, before the calibration order was recorded and before Phase-2 scored stored weights. The refusal has no override: `AUTOQUANT_RESUME_PRE_PHASE2_FIX=1` and `AUTOQUANT_RESUME_PRE_STORED_WEIGHT_FIX=1` do not lift it
- **Defaults changed on 24 and 25 December 2026.** A directory written with the former defaults is continued by a run that states them: `--no-rotate` (rotation was off), `--requant-reference-scope paired` (GPTQ / GPTAQ + ReQuant without residual sums), `--no-online-compensation` and `--no-cross-head-hadamard` (QuaRot without the online transforms), `--tie-gating` (tied embeddings without R1). The refusal names the options. Four kinds of run from that time cannot be continued, because the remaining blocks would be computed differently: rotated models with a bias in `v_proj` (it was not rotated); rotated models with sliding-window attention (a disk-layerwise run left their values unrotated and gave the other blocks other matrices than a run in memory); Qwen4 refined with `--requant` below 16 activation bits (its control projections read quantized inputs); and GPTQ / GPTAQ + ReQuant with `reference_scope` `writers`, `writers_stream` or `stream_and_readers` on models with a gated shared expert (solved in another order)
- The research switches of the environment that are in force (`AQ_ABLATION_ARM`, `AQ_EXP_DROP_MISMATCH`, `AQ_EXP_DROP_MISMATCH_AT`, `AQ_EXP_READER_WEIGHT_CLASS`) are part of the run identity: blocks solved under one are not completed without it
- **Calibration order.** The run identity records how a block's statistics collection is ordered where that changes results: `rtn_dependency_stages` for RTN + ReQuant with refinement, `dependency` for GPTQ / GPTAQ on a model whose dependency order differs from its module registration order (Qwen3.5 linear attention), nothing otherwise. A run that records an order, and any run that refines with ReQuant, refuses a checkpoint directory that records no run identity at all (directories written before manifests included): nothing tells which order or objective wrote it
- The source checkpoint is identified by content, once per run: each safetensors shard's size, header and a strided data sample (about 1 MiB read per shard), plus `config.json` and the shard index. Replacing the weights at the same path (even keeping the modification time) stops the resume before anything is adopted or pruned. The path the model was given by is compared as well, because the sample can miss a change in a few tensors: continue with the path of the first start, also when the files have moved (a link of that name is enough)
- Activation files are pruned only after a commit or an agreed resume: the newest `AUTOQUANT_ACT_KEEP` committed generations are kept (minimum 2 under data parallelism), together with nothing else of this rank (older or uncommitted boundaries, stale temporary files); other ranks' and unrelated files are untouched
- Activation banks are written and restored through a host staging buffer of `AUTOQUANT_ACT_STAGE_BYTES` (no full host copy of a GPU bank, no full materialization on restore); committed files are flushed to stable storage unless `AUTOQUANT_CKPT_FSYNC=0`
- Committed blocks' quantizers are served from their layer files, so host memory holds only the block being solved; the run's returned mapping loads them on access
- Directories written before manifests (`activations/layer_{N}_inps_rank{R}.pt`, no manifest) still resume for runs that neither record a calibration order nor refine with ReQuant (see above): boundaries are found by filename, validated the same way, and adopted into a new manifest (with a warning). Adopted boundaries are marked `legacy` and accept only token-less legacy files, so an interruption after adoption resumes from the same boundary again

**Monitor progress**

```bash
tail -f qwen35-35b-resume.log
ls outputs/qwen35-35b-rtn-rq-norotate/layers/ | wc -l   # expect 40 for Qwen3.5-35B
```

---

## Post-quant: int4 pack & eval

After disk-layerwise assembly, pack linear weights to uint8 int4 shards (~4× smaller than fake-quant BF16). Group-wise quantizers keep one `scale` / `zero` per column group (`[out, n_groups]`, plus a `g_idx` column map for dynamic act-order groups) in memory, in `quantizers.pt` / `layer_*.pt`, and in the int4 pack; symmetric packs store no zero points. A present `g_idx` always defines the column groups, including `group_size=1`, where the compact layout is as wide as the weight:

```bash
python scripts/pack_int4_checkpoint.py \
  --fake-quant-dir outputs/qwen35-35b-rtn-rq-norotate

python scripts/eval_int4_model.py \
  --model-dir outputs/qwen35-35b-rtn-rq-norotate \
  --int4-dir outputs/qwen35-35b-rtn-rq-norotate/int4 \
  --max-batches 16
```

Packing verifies that each quantizer's scale / zero reproduces the fake-quant weight and raises otherwise. Group-wise GPTQ / GPTAQ checkpoints written before quantizers kept every group's parameters fail this check; re-quantize them. Older per-element group metadata still loads: it is compacted when its groups are contiguous and stored per element otherwise; older int4 packs dequantize unchanged. Asymmetric zero points are stored as `uint8` when they fit `[0, 255]`, otherwise as `float32` (group-wise fits can produce zero points outside the code range). `eval_int4_model.py` refuses a pack that was not made from the layer files beside the checkpoint (a later run in the same directory replaces them): pack again with `--pack`. Layer files whose weights are not those of the checkpoint beside them, because an export from memory has replaced it, are not packed at all.

After packing, evaluate with the in-tree eval package:

```bash
python -m eval \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --dataset-root /home/mayongge/dataset \
  --eval-mode ppl \
  --eval-datasets wikitext2 \
  --max-batches 16 \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

FP vs quant (PPL + top-20 KL + lm-eval QA):

```bash
python -m eval \
  --fp-model /home/mayongge/models/Qwen3.5-35B-A3B \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --dataset-root /home/mayongge/dataset \
  --eval-mode both \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

PPL, accuracy and inference speed in one run (the speed phase starts after the
metric models are freed; here two replicas, one per GPU):

```bash
python -m eval \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --dataset-root /home/mayongge/dataset \
  --eval-mode all --speed-gpus 0,1 --speed-batch-size 8 --speed-num-batches 16 \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

The speed report states the timed runtime format: fake-quant checkpoints run
dense bf16 GEMMs; the int4 pack is not used by any inference kernel here.

Accuracy through lm-eval's official vLLM adapter: the same tasks and
`acc_avg`, with the engine loaded straight from the checkpoint after the PPL /
KL models are freed, by default tensor-parallel over every visible GPU in
bfloat16 (`--qa-tp-size 1` makes one replica per GPU instead). The workers run
the eval interpreter if it imports vLLM, else the python of the conda env named
`vllm` (or `--qa-vllm-python`); that interpreter needs lm-eval as well.
The engine applies QuaRot's online Hadamard transforms and the fake quantizers of
activations and of the K cache, for dense models and mixtures of experts. Qwen4's
transforms and SpinQuant are refused; keep the default `--qa-backend hf` for them:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m eval \
  --quant-model outputs/qwen35-35b-rtn-rq-norotate \
  --eval-mode qa --qa-backend vllm \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

See ``eval/README.md`` for details (replicas vs tensor parallelism vs layer
split, benchmark boundaries, report fields).
---

## Disk-layerwise output layout

```
outputs/my-run/
  config.yaml              # resolved run config
  run_summary.json         # timing, layer count, optional PPL subset
  quant_config.json        # what the loaders need: activation and K cache quantization, every part of the rotation; also in layers/
  online_rotation.safetensors  # local rotation (Qwen4) only: the transforms the checkpoint needs; also in layers/
  layers/
    layer_0000.pt          # quantized block state + quantizers
    layer_0001.pt
    ...
    non_block.pt           # rotated embeddings, norm and lm_head (QuaRot only)
  checkpoint_manifest.json # committed resume generations (rank 0)
  activations/             # per-rank shards (for resume)
    layer_0000_acts_rank0.bin
    ...
  model.safetensors        # assembled after all blocks finish
  model.safetensors.index.json
  quantizers.pt
  int4/                    # optional packed shards
    int4_0000.pt
    ...
  tokenizer files (copied)
```

Each `layer_XXXX.pt` holds `state_dict`, `quantizers`, and `layer_index`. After the last block, `assemble_hf_checkpoint` streams layers into a standard HF layout (MoE experts re-fused). It first requires a completed run: the newest committed generation is the final one, covers every decoder layer of the source (`num_hidden_layers`) and each layer file is the committed one (size, index, attempt token). Otherwise it fails before writing anything: there is no partial export (resume the run first), and missing blocks are never filled with FP source weights. Only tensors outside the quantized blocks (embeddings, norm, `lm_head`, vision / MTP towers) or that the in-memory blocks never held come from the source. Directories from before manifests export only with the complete contiguous layer set, with a warning.

---

## Key CLI flags

| Flag | Default | Description |
| --- | --- | --- |
| `--pretrained-model` | (required*) | HF model directory |
| `--quantized-model-dir` | (required*) | Output directory |
| `--config` | — | YAML preset under `configs/` |
| `--algorithm` | `gptq` | `rtn`, `gptq`, `gptaq` |
| `--requant` | off | Enable ReQuant phase-2 |
| `--requant-mismatch` | `paired` | Phase-2 reference for RTN, GPTQ and GPTAQ alike. `paired`: dense linears and the shared expert are scored against the reference stream on fresh quantized-stream inputs: a projection inside a branch against its paired output `W X`; a projection that writes the residual stream (attention output, MLP down, shared-expert down) against the reference residual sum minus what the quantized stream already carries. Routed experts stay H-only. `none`: H-only everywhere, target `W U` (YAML: `quant.requant.mismatch`) |
| `--requant-calib-act-quant` | `auto` | `auto` / `on`: with `--a-bits < 16` the quantized calibration stream of a `--requant` run is activation-quantized; `off`: it is not (YAML: `quant.requant.calib_act_quant: null/true/false`). Evaluation is unaffected |
| `--a-bits` | `16` | Activation bits at evaluation (16 = off); also the calibration activation bits of a `--requant` run, see above |
| `--a-asym` / `--no-a-asym` | on | Asymmetric / symmetric activation quantization (YAML: `quant.a_asym`) |
| `--a-groupsize` | `-1` | Activation features per quantization group: `-1` one range per token, `N > 0` one range per token and group of `N` consecutive features (the last group may be shorter). Used identically at calibration and evaluation (YAML: `quant.a_groupsize`) |
| `--k-bits` | `16` | Bits of the keys in the K cache (16 = off), at evaluation and in the calibration of a `--requant` run, like `--a-bits` (YAML: `quant.k_bits`). Values are not quantized |
| `--k-asym` / `--no-k-asym`, `--k-clip-ratio`, `--k-groupsize` | off, `1.0`, `-1` | Ranges of the quantized keys: symmetric, unclipped, one per token over all heads; the size of a head as group gives one range per head (YAML: `quant.k_asym`, …) |
| `--damp-percent` / `--block-size` | `0.01` / `128` | GPTQ / GPTAQ Hessian damping and lazy-update block (YAML: `quant.damp_percent`, `quant.block_size`) |
| `--static-groups` / `--no-static-groups` | off | GPTQ / GPTAQ: fix group quantizer parameters before error feedback (YAML: `quant.static_groups`) |
| `--ignore-layers` | none | Linear names (substring match) left in full precision (YAML: `quant.ignore_layers`) |
| `--alpha` | `0.25` | GPTAQ phase-1 correction strength (not used by phase 2). Saved to and read from YAML as `quant.alpha`; 0 is honoured |
| `--requant-min-gain-eps` | `0.2` | Relative acceptance margin of Phase-2 (YAML: `quant.requant.min_gain_eps`); 0 accepts every strict decrease (ties and increases are rejected; refinement stays on) |
| `--requant-threshold` | `exact` | Loss the margin is relative to: `exact` (the complete row loss `L_i` of the Phase-2 objective; collects one value per output row of each linear with a reference target) or `surrogate` (the historical rule: the code-dependent part of that loss). The objective is the same; the two agree at `--requant-min-gain-eps 0` and on H-only linears. YAML: `quant.requant.threshold` |
| `--requant-compensation` | `0.5` | Share of the mismatch a paired solve compensates, in [0, 1] (YAML: `quant.requant.compensation`). `1`: the full reference targets of the coefficient-free release; values other than the default are experimental |
| `--requant-token-mask` | `none` | `cumulative`: tokens with an extreme input mismatch are left out of the compensation of the projection where they show up and of all later ones; the Hessian keeps them. RTN + ReQuant, `--requant-mismatch paired`; measured with `--requant-residual-compensation 0.25`. Definition, limits and results: [docs/requant.md](docs/requant.md), section 7 (YAML: `quant.requant.token_mask`) |
| `--requant-token-mask-ratio` | `0.001` | Share of all calibration tokens each projection group selects under `--requant-token-mask cumulative` (YAML: `quant.requant.token_mask_ratio`) |
| `--requant-arithmetic` | `corrected` | `corrected`: subtract the operands of a reference-stream statistic, then scale. `historical`: scale and round first, bit for bit what earlier releases computed (YAML: `quant.requant.arithmetic`) |
| `--requant-lambda-anchor` | `0.0` | Optional GPTQ / GPTAQ + ReQuant anchor on the Phase-1 codes (YAML: `quant.requant.lambda_anchor`). 0 in every preset; refused with RTN + ReQuant |
| `--requant-early-stop-consecutive-cols` | `0` | Cyclic ReQuant: stop refining a linear after this many consecutive columns without an accepted move (0: off; YAML: `quant.requant.early_stop_consecutive_cols`) |
| `--requant-strategy` | `cyclic` | `cyclic` (column sweeps) or `parallel_greedy` (every output channel applies its best move per step until none improves; YAML: `quant.requant.strategy`) |
| `--requant-qk-mode` | `independent` | `independent`: q/k get ordinary ReQuant like every linear. `alternating`: joint Q/K refinement replaces it for q/k (GPTQ/GPTAQ + `--requant`; YAML: `quant.requant.qk.mode`) |
| `--requant-qk-rounds` / `--requant-qk-radius` / `--requant-qk-block` | `4` / `2` / `64` | Joint solver only (`alternating`): max Q-then-K rounds, integer search radius, columns per statistics block |
| `--requant-qk-objective` | `attention_kl` | `attention_kl`: full KL; `attention_prob_mse`: post-softmax MSE; legacy, only when named: `teacher_topk_kl_surrogate` (top-k quadratic surrogate), `logit` (raw logit MSE). `softmax` is rejected as ambiguous |
| `--requant-qk-acceptance` | `scalar` | Full objectives: `scalar` commits one exactly verified code at a time (strict descent at every committed code); `block` commits a proposed block on one endpoint check |
| `--requant-qk-topk` / `--requant-qk-temperature` | `32` / `1.0` | `teacher_topk_kl_surrogate` only (an error with other objectives): teacher keys per query; flattening of their weights (`inf`: uniform) |
| `--requant-qk-proj-weight` | `0.0` | Legacy objectives: projection-preserving term, relative to the attention term's curvature |
| `--requant-qk-guard` / `--no-requant-qk-guard` | per objective | Roll back sweeps that raise the block's attention-output error (default: on for legacy objectives, off for full ones) |
| `--clip-scale-search` / `--no-clip-scale-search` | on | Clip-based per-channel scale search (phase-1; YAML: `quant.clip_scale_search`) |
| `--clip-scale-search-dtype` | `weight` | Dtype the clip search compares candidate errors in: the weight's own, or `float32` (`bfloat16` sums tie candidates closer than 0.4 %, so `float32` changes the RTN grid of `bfloat16` weights; YAML: `quant.clip_scale_search_dtype`) |
| `--bits` | 4 | Weight bit width |
| `--group-size` | `-1` | `-1` = per-output-channel; `128` = group-wise |
| `--n-samples` | 128 | Calibration windows (wikitext-2) |
| `--seq-len` | 2048 | Tokens per calibration window |
| `--device-map` | `0` | `0`, `0,1,2,3`, or `auto` |
| `--disk-layerwise` | off | Stream blocks from disk |
| `--resume-from` | — | Resume directory (disk-layerwise) |
| `--eval-ppl` | off | Wikitext-2 PPL subset after quant |
| `--rotate` / `--no-rotate` | on | Rotation before quantization, with `--disk-layerwise` while the blocks are streamed (YAML: `quant.rotation.enabled`). Not given: a model without an exact rotation is quantized unrotated, with a warning. Given: such a model is refused |
| `--rotation-scheme` | `auto` | `global` (residual stream, folded into the weights), `local` (inputs of the quantized linears, online transforms) or `auto`: `local` for models with hyper-connections (Qwen4), else `global` |
| `--rotation-sites` | `auto` | `local` only: which inputs are transformed, comma-separated: `branch_input`, `attention_output`, `down_input` (`auto`: these three), `branch_output` |
| `--rotation-equalize` / `--no-…`, `--rotation-center` / `--no-…` | on | `local` only: feature scales `d` and shift `m` measured on the original model; off: random signs, no shift |
| `--rotation-windows` / `--rotation-state` | `32` / — | `local` only: calibration windows measured; transforms of an earlier run to use instead (its directory or file) |
| `--rotation-mode` | `quarot` | `quarot` or `spinquant` |
| `--online-compensation` / `--no-…` | on | `global` only: QuaRot's R4, a Hadamard transform in front of every `down_proj`, needed at inference as well (the checkpoint says so). With `--rotation-mode spinquant`: SpinQuant's R4, off by default |
| `--cross-head-hadamard` / `--no-…` | on | `global` only: a Hadamard transform across the attention heads in front of the output projection, needed at inference as well |
| `--qk-hadamard` / `--no-…` | on | `quarot` only: R3, queries and keys are rotated before the keys are quantized; acts with `--k-bits` below 16 |
| `--tie-gating` / `--no-tie-gating` | off | Keep tied embeddings tied, without R1. Off: `lm_head` gets a weight of its own and the rotation is complete |

\*Not required when `--config` provides `pretrained_model` and `output_dir`.

**Experimental Phase-2 options.** Off by default, and each is part of the run identity. `run_summary.json` lists the ones in force. They change the objective or its arithmetic and are kept as controls for experiments, not as recommended settings.

| Flag (YAML: `quant.requant.*`) | Values | What it changes |
| --- | --- | --- |
| `--requant-threshold` | `local`, `reducible` | Margin relative to the row's local quantization error, or to the part of its loss a continuous weight could still remove (`parallel_greedy` only) |
| `--requant-compensation-bound` | `local` | Scales a row's compensated mismatch down until its energy does not exceed the row's local quantization error (`parallel_greedy` only) |
| `--requant-token-weight` | `rmsnorm`, `rms`, `radial`, their combinations and `*_sym` forms, `mismatch`, `norm_residual`, `norm_residual_sym` | Token weights, or a projection of the target, for the projections that write the residual stream |
| `--requant-reader-weight` | `mismatch`, `energy_ratio` | Token weights for the projections that read the residual stream |
| `--requant-reference-scope` | `paired`, `writers`, `writers_stream`, `stream_and_readers` | Which solves read the reference stream. `paired`: residual writers against their paired output, the default of GPTQ and GPTAQ up to 23 December 2026 |
| `--requant-residual-compensation` | 0 to 1 | Share of the incoming error of the residual stream that a residual writer compensates, apart from `--requant-compensation`, which then weighs the projection's own mismatch only |
| `--requant-precision` | `mixed`, `high` | `mixed`: `float32` products accumulated in `float64`; `high`: `float64` products as well; both solve in `float64`. RTN + ReQuant only |
| `--requant-dir-comp` (`-robust`, `-top-features`, `-chunk-features`, `-rounds`, `-refresh`) | `gate`, `gate_up` | Refines the `gate` (and `up`) features of a SwiGLU MLP along the direction in which they change the next RMSNorm's output, starting from an H-only block (`mismatch` is not used). RTN + ReQuant, one process, not with `--disk-layerwise`; refused together with options it would ignore (token, reader or reference-scope settings, a compensation bound, margins `local` / `reducible`, `--requant-cross-layer-val existing`). A block whose MLP is no bias-free SiLU-gated MLP added directly to the residual stream keeps its H-only codes, with a warning |
| `--requant-cross-layer-val` (`-tokens`, `-samples`) | `dir_comp`, `existing` | Keeps, per block, the candidate with the smallest error after the next block on separate validation windows (`existing`: H-only, paired, and paired with token weight `mismatch`, all solved for the comparison). RTN + ReQuant, not with `--disk-layerwise` |

**Environment variables**

| Variable | Default | Description |
| --- | --- | --- |
| `AUTOQUANT_ACT_KEEP` | `2` | Committed activation generations kept (>= 1; at least 2 under data parallelism) |
| `AUTOQUANT_ACT_EVERY` | `1` | Commit a resume boundary after every N-th block (and the last); resume falls back to the latest committed one |
| `AUTOQUANT_ACT_STAGE_BYTES` | `64 MiB` | Host staging buffer for writing / restoring activation banks (at least one calibration window) |
| `AUTOQUANT_CKPT_FSYNC` | `1` | Flush committed layer / activation files and the manifest to stable storage (`0`: faster, a power loss may lose the newest boundary) |
| `AUTOQUANT_RESUME_PRE_STORED_WEIGHT_FIX` | unset | Without effect in this release: the checkpoints it applied to (refining `bfloat16` / `float16` runs written before Phase-2 scored stored weights) are refused by the run-identity version check, which has no override |
| `AUTOQUANT_RTN_REFERENCE` | `auto` | RTN + ReQuant, `mismatch: paired`: `stream` reference inputs one batch at a time (default without expert-parallel solve) or `cache` them per block (always under expert-parallel solve): one reference forward per block instead of one per stage, for about four activation banks more host memory; results are identical, and on one RTX 4090 it was no faster |
| `AQ_GREEDY_BACKEND` | `auto` | Solver of `parallel_greedy` rows on CUDA. `auto`: one compiled GPU kernel (needs Triton), checked against the tensor solver at run time and replaced by it on any difference; `torch`: the tensor solver; `triton`: the kernel, an error where a solve cannot use it. Same bits either way |
| `AQ_COLUMN_BACKEND` | `auto` | The same three values for the column solver of GPTQ and GPTAQ (Phase-1) on CUDA |
| `AQ_ACTIVATION_BACKEND` | `auto` | The same three values for online Hadamard transforms and activation quantization on CUDA |
| `AUTOQUANT_EXPERT_STATISTICS_MIB` | `auto` | GPU memory for the Hessians of routed experts that are collected together (`auto`: half of what the process can still get). Smaller: more passes over the calibration tokens; same bits |
| `AUTOQUANT_PIN_BANKS` | `auto` | Page-locked host memory for activation banks: `auto` while a quarter of the host's memory stays available, `0` never, `1` always |
| `AUTOQUANT_PREFETCH` | `1` | Copy the next calibration batch to the GPU while the current one is computed (page-locked banks only); `0`: off |
| `AUTOQUANT_REQUANT_CHUNK_BYTES` | unset | Cap on one shape-batched ReQuant chunk's estimated peak device bytes: stacked inputs, distinct Hessians and solve workspaces (does not change results) |
| `AUTOQUANT_GPTQ_SHARE_HESSIAN` | `1` | Plain GPTQ: one Hessian per sequential group (q/k/v, gate/up; members must read one input, checked at run time). `0`: one Hessian per linear (same result, more work) |
| `AUTOQUANT_STATS_EARLY_STOP` | `1` | GPTQ family: statistics-only block forwards stop once their hooked linears have fired (not for routed-expert stages; same result). `0`: always run the whole block |
| `AUTOQUANT_STAGE_TIMING_SYNC` | `0` | `1`: synchronize the GPU at every calibration stage boundary so the per-layer stage times are exact (slower) |
| `AUTOQUANT_DATASET_REVISIONS` | unset | Hub revision per corpus, e.g. `wikitext2=<commit>,ultrachat_2k=<tag>` (calibration and eval loads) |
| `AUTOQUANT_RANK_LOG_DIR` | `/tmp` | Per-rank log files under torchrun |
| `AUTOQUANT_DATA_ROOT` | `~/dataset` | Offline dataset mirrors root (default: `/home/mayongge/dataset` when present) |
| `AUTOQUANT_CACHE_DIR` | `<data_root>/cache` | Token cache directory |

Research switches (unset by default; the first four are part of the run identity):

| Variable | Description |
| --- | --- |
| `AQ_ABLATION_ARM` | Reference-target ablation arm: `U`, `R`, `W`, `RP`, `UR`, `S-U` or `S-UR` (`--requant-reference-scope` selects `W`, `R` and `RP` by name) |
| `AQ_EXP_DROP_MISMATCH` | `1`: RTN + ReQuant collects the statistics of a paired run but solves every linear against shared inputs |
| `AQ_EXP_DROP_MISMATCH_AT` | The same for single projections, e.g. `16:mlp.down_proj,17+:self_attn.o_proj` (`17+`: from block 17 on) |
| `AQ_EXP_READER_WEIGHT_CLASS` | A factor above 1, with `--requant-reader-weight`: weight 1 for a token that is below, or above, that multiple of the median energy in both streams, and 0 for the others |
| `AQ_EXP_MODEL_DTYPE` | `float32`: load, rotate, run and store the model in `float32` instead of `bfloat16` (not with `--disk-layerwise`) |
| `AQ_REQUANT_DIAG_DIR`, `AQ_REQUANT_CAPTURE_DIR`, `AQ_REQUANT_TOKEN_DIR` | Write per-solve records, the operands of the statistics, or per-token energies; results do not change (see `auto_quant/kernels/requant_diag.py`) |

---

## Config presets

```
configs/
  qwen3/          # Qwen3-0.6B (GPTQ + ReQuant + rotation)
  qwen3.5/        # Qwen3.5-35B-A3B (RTN+ReQuant, with/without rotation)
  qwen4/          # Qwen4-35B-A3B (RTN+ReQuant, W4 g128)
  llama2/         # Llama-2-7B (GPTQ+ReQuant, with/without rotation)
  w3a16/          # any model, W3 g128: RTN + ReQuant with the cumulative token mask
  w4a16/          # any model, W4: RTN, GPTQ, GPTAQ, each default; + CDQuant-style and ReQuant refinement; one rotation and scale search for all
```

Example — Qwen3.5-35B, W4A16, per-channel, RTN + ReQuant, no rotation:

```yaml
pretrained_model: /path/to/Qwen3.5-35B-A3B
output_dir: outputs/qwen35-35b-rtn-rq-norotate
disk_layerwise: true
device_map: "0,1,2,3,4,5,6,7"
acts_device: auto          # auto|cpu|cuda — where inps/fp_inps (+ FP cache) live
hessian_device: auto       # auto|cpu|cuda — where H/dXXT + Cholesky/P live
expert_parallel_solve: auto  # false|true|auto — shard quantization solve by expert under torchrun
solve_intra_parallel: 0     # 1=serial, N>1=width; 0=auto — ReQuant / per-channel GPTQ experts: all same-shape linears on rank (shape-batched); grouped / act-order GPTQ: min(16, n_groups) threads
eval_ppl: true

quant:
  algorithm: requant      # YAML alias → RTN + ReQuant, also without use_requant (use_requant: false is an error)
  bits: 4
  group_size: -1          # per-output-channel (not g128)
  use_requant: true
  requant:
    num_sweeps: 2
    num_candidates: 2
    # mismatch: paired            # default; none = H-only (shared-input target W U)
    # threshold: exact            # default; surrogate = the historical margin rule
    # min_gain_eps: 0.2           # default; 0 accepts every strict decrease
    # calib_act_quant: null       # null/true: activation-quantize calibration when a_bits < 16
    # strategy: parallel_greedy   # optional; default cyclic
    # qk:                         # optional, GPTQ/GPTAQ only; default mode: independent
    #   mode: alternating         # joint Q/K Phase-2 for q_proj / k_proj
    #   objective: attention_kl   # default; or attention_prob_mse, teacher_topk_kl_surrogate, logit
    #   acceptance: scalar        # full objectives; or block
    #   guard: null               # null: off for full objectives, on for legacy ones
    #   rounds: 4
    #   radius: 2
    #   block: 64
  rotation:
    enabled: false

calibration:
  nsamples: 256
  seqlen: 1024
```

---

## What gets quantized (Qwen3.5-MoE)

**Quantized (W4):** all decoder `nn.Linear` modules — attention, MLP, linear-attention projections, per-expert gate/up/down (after unfuse).

**Kept in full precision:**

- `lm_head`
- MoE routers: `mlp.gate`, `mlp.shared_expert_gate`
- Norms, embeddings, SSM `conv1d`, vision / MTP modules
  (the dense and MoE classes of Qwen3.5 keep `mtp.*` and offer `mtp_logits`)
- Anything matching `quant.ignore_layers`

**MoE / ReQuant specifics**

- Fused Qwen3.5 expert tensors are unfused in memory for per-expert quant, then re-fused on export.
- Gate/up linears that share activations are grouped for Hessian collection.
- **Routed experts:** ReQuant uses **H-only** (no reference target) because FP and quant passes see different token subsets; with `requant.mismatch: paired` the shared expert and every dense linear use a reference target (`dXXT`, or with RTN + ReQuant the residual-sum `cross` statistic of a projection that writes the residual stream).

---

## What gets quantized (Qwen4-MoE)

The same projections as in Qwen3.5-MoE: attention, linear attention, the shared expert and every routed expert (`qwen4_moe` and its preview name `qwen4_exp`).

**Kept in full precision as well:** the projections of the hyper-connections (`attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer`), of the n-gram embedding (`ple`) and of the sparse-attention index (`index_qk_proj`). They gate, inject or select, and hold about 1% of the parameters outside the n-gram table. (The vendor's FP8 build keeps these too, and quantizes the routed experts only.)

- **Residual stream.** Blocks pass on `hc_count` = 4 copies `S_b` of the hidden state, and a branch output `o` enters copy `b` as `α_b·o`, with weights `α` per token. A projection that writes the stream is therefore refined against the summed error of all copies, after RTN, GPTQ and GPTAQ alike. With `a = |α̂|` and `u = α̂ / a` of the quantized stream, `Σ_b |α̂_b Q V − (S_b − r̂_b)|² = |a Q V − Σ_b u_b (S_b − r̂_b)|² + const`, so the statistics are those of a plain stream with the tokens scaled by `a` and the stream difference projected on `u`.
- **N-gram table** (41 GB, second block). It stays on the host and its rows are looked up there: quantization maps the shards of the source checkpoint and reads them once in order (page cache, shared by the ranks), evaluation loads the table into memory. The export copies its shards, the vision tower and the MTP head bit for bit from the source, which is why the command line runs Qwen4 only with `--disk-layerwise`.
- **Rotation.** Every coordinate of the stream has a gate of its own, so no rotation of the stream can be folded into the weights ([proof](docs/QWEN4_ROTATION_THEORY.md)). AutoQuant transforms the inputs of the quantized linears instead (scheme `local`, the default for this model): `W x = (W S⁻¹)·S (x − m) + W m` with `S = H diag(d)`, five fast Hadamard transforms per block and token. The router, all gates, the sparse-attention index and the n-gram layer read the original coordinates. `--rotation-scheme global` is refused.
- **Activation quantization** (`--a-bits` below 16) covers the inputs of the quantized linears, never those of the control projections above.
- **Refused:** the Phase-2 options defined on a plain stream (`token_weight` other than `mismatch`, `reader_weight`, `dir_comp`, `cross_layer_val`, `qk.mode: alternating`), and `reference_scope: writers_stream` / `stream_and_readers` with `arithmetic: historical`.

---

## Project layout

```
auto_quant/
  algorithms/
    quantization/   # rtn / gptq / gptaq / requant configs + quantizers
    transforms/
      rotation/     # QuaRot (global, local), SpinQuant, exactness check
  calibration/      # block-wise driver (run_rtn, run_gptq, …)
  kernels/          # quant primitives, hessian, gptq, gptaq, requant; GPU kernels (Triton)
  modeling/
    analyzer.py     # block / linear discovery, MoE grouping
    disk_layerwise.py
    fused_moe/      # Qwen3.5 / Qwen4 MoE unfuse / refuse
  export/           # HF export, int4 pack / runtime
scripts/
  run_quantization.py
  pack_int4_checkpoint.py
  eval_int4_model.py
eval/                   # PPL / KL / lm-eval QA (python -m eval)
configs/
tests/
```

---

## Tests

```bash
# hybrid decoder ReQuant
PYTHONPATH=$PWD python tests/test_hybrid_requant.py

# ReQuant Phase-2 objective: one mismatch policy for RTN / GPTQ / GPTAQ, compensation 0.5 by default,
# calibration activation-quant, configuration paths, resume identity, two ranks (CPU)
PYTHONPATH=$PWD python -m pytest tests/test_requant_mismatch_policy.py -q
# Compensation: direct sample-level losses, exactly-once scaling, every value of the option, resume refusal;
# runs and checkpoints of the coefficient-free release (CPU)
PYTHONPATH=$PWD:$PWD/tests python -m pytest tests/test_requant_fixed_compensation.py \
  tests/test_requant_compensation_gamma.py tests/test_requant_previous_release.py -q
# Numerical precision against a float64 reference; faster paths against the straightforward computation
# (CPU; the GPU kernel and the CUDA cases run when CUDA is visible)
PYTHONPATH=$PWD:$PWD/tests python -m pytest tests/test_requant_numerical_precision.py \
  tests/test_requant_performance_equivalence.py tests/test_requant_performance_paths.py \
  tests/test_requant_gpu_kernel.py -q
# Phase-2 statistics: zero input channels, unobserved routed experts (1 and 2 ranks), paired-cache
# alignment, activation-quant validation, configuration round trips, resume across the fix (CPU)
PYTHONPATH=$PWD:$PWD/tests python -m pytest tests/test_requant_phase2_correctness.py -q
# Calibration order: dependency order of GPTQ / GPTAQ, staged collection and residual-sum targets
# of RTN + ReQuant, refusal of the removed options, resume identity, two ranks (CPU; NCCL when
# two CUDA devices are available)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_calibration_dependency.py \
  tests/test_gptq_dependency_order.py tests/test_rtn_calibration_schedule.py \
  tests/test_calibration_order_resume.py tests/test_calibration_order_distributed.py
# Acceptance margin and stored-weight scoring of the row solver (CPU)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_requant_acceptance_margin.py \
  tests/test_requant_stored_weights_and_threshold.py

# Qwen4: hyper-connection targets, per-window block arguments, n-gram table; quantization, export and resume of a
# tiny random model (skipped without the Qwen4 classes of transformers >= 5.26) (CPU)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_qwen4.py

# Defaults (clip search, rotation, compensation) in classes, CLI and presets; residual-sum targets of GPTQ / GPTAQ and
# their parts against a float64 reference; H-only refinement against CDQuant's published algorithm (CPU)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_default_settings.py tests/test_residual_compensation.py \
  tests/test_cdquant_correspondence.py

# Cumulative token mask: closed-form statistics, whole runs against an independent computation, resume, two ranks (CPU)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_token_mask.py

# Rotation: exactness check on small models of many architectures, transforms around the quantized linears (Qwen4) (CPU)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_rotation_exactness.py tests/test_local_rotation.py \
  tests/test_local_rotation_distributed.py tests/test_rotated_towers.py
# GPU kernels against the tensor operations, bit for bit; host memory (the CUDA cases run when CUDA is visible)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_activation_kernel.py tests/test_column_solver.py \
  tests/test_mlp_replay.py tests/test_bank_reader.py tests/test_host_memory.py
# QuaRot: every part against the formulas of the published code, through every stage against a double-precision
# reference, export and reload, the K cache (CPU, and CUDA when visible); Qwen3.5 rotation
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_quarot.py
# Checkpoints: what is loaded is what was exported, from memory and from disk, in directories that other runs used, with
# records missing or changed (CPU; two cases per kind of checkpoint use two GPUs when they are visible)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_checkpoint_integrity.py
# the same models through the published code itself (git clone https://github.com/spcl/QuaRot) (CPU)
AUTOQUANT_QUAROT_DIR=/path/to/QuaRot PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_quarot_official.py
PYTHONPATH=$PWD python tests/test_qwen35_rotation.py
# Dense + MoE SpinQuant
PYTHONPATH=$PWD python tests/test_spinquant_dense.py
PYTHONPATH=$PWD python tests/test_spinquant_moe.py

# RMSNorm fuse
PYTHONPATH=$PWD python tests/test_rmsnorm_fuse.py
```

---

## Limitations

- SpinQuant dense + MoE full-attention is wired (``mode=spinquant``); hybrid / disk-layerwise SpinQuant still unsupported
- A16W4 fake-quant for accuracy; int4 pack is a separate export step
- lm-eval QA requires optional ``pip install 'auto-quant-moe[eval]'`` (``[eval-vllm]`` for the vLLM backend)
- The default rotation leaves half of two transforms to the runtime: only the tools of this repository and vLLM with AutoQuant's plugin run such a checkpoint. vLLM without the plugin refuses it, plain transformers loads it with a warning and computes something else, tensor parallelism of the HF speed backend refuses it
- vLLM with the plugin computes with fake-quantized values in bf16, so it needs the memory and time of the unquantized model and those of the transforms and quantizers. SpinQuant's and Qwen4's transforms, LoRA and speculative decoding are refused
- K cache quantization covers the keys only, and attention with a `k_proj` whose forward applies the position embedding by `apply_rotary_pos_emb`; other models are refused
- Qwen4: the command line needs `--disk-layerwise`; vision and MTP modules are not quantized; its rotated checkpoints need the online transforms, which only the tools of this repository apply (`--no-rotate` for other engines)
- Rotation is checked on one block of every kind with random inputs; a model whose blocks do not run on the CPU is rotated with a warning that it was not checked
- Resume: requires identical DP world size and calibration settings
- Calibration order is declared by projection name (`auto_quant/modeling/dependency.py`); a model with unknown projection names registered against its forward order is refused by the forward-order check rather than reordered
- RTN + ReQuant replays the block once per dependency stage (4 stages on dense blocks, 5 on sparse-MoE blocks), plus reference replays with `mismatch: paired`; descending each stage's objective on the calibration set is not a perplexity guarantee
- Assembly still gathers every layer's (compact) quantizers into one `quantizers.pt` in host memory

---

## Citation

### ReQuant (this work)

If you use **ReQuant**, please cite our work (paper link TBD) and optionally this codebase:

```bibtex
@misc{requant2025,
  title  = {ReQuant: Discrete Grid Refinement for Post-Training Quantization},
  author = {PKU-MYG},
  year   = {2025},
  url    = {https://github.com/PKU-MYG/AutoQuant}
}
```

### AutoRound

AutoQuant follows the **project layout and pipeline design** of [Intel AutoRound](https://github.com/intel/auto-round) (`AutoQuant` entry point, algorithm configs + registry, calibration driver, export hooks). If you use that stack or compare against SignRound-style rounding, please also cite AutoRound:

```bibtex
@inproceedings{cheng2024signround,
  title     = {Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs},
  author    = {Cheng, Wenhua and Cai, Yiyang and Lv, Kaokao and Shen, Haihao and others},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2024},
  year      = {2024},
  url       = {https://arxiv.org/abs/2309.05516}
}
```

Code: [https://github.com/intel/auto-round](https://github.com/intel/auto-round)

### Related prior work

[GPTQ](https://arxiv.org/abs/2210.17323), [GPTAQ](https://github.com/GPTAQ), [QuaRot](https://arxiv.org/abs/2404.00456) (weight MSE clip), [AWQ](https://arxiv.org/abs/2306.00978).
