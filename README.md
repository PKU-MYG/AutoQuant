# AutoQuant

Standalone **weight-only post-training quantization (PTQ)** for causal LMs, with first-class support for **MoE** and **Qwen3.5 hybrid decoders** (linear attention + full attention).

This repository extends [AutoQuant](https://github.com/PKU-MYG/AutoQuant) with:

- **[ReQuant](https://github.com/PKU-MYG/AutoQuant)** — plug-and-play phase-2 refinement on the discrete quantization grid (orthogonal to RTN / GPTQ / GPTAQ / AWQ)
- **Disk-layerwise streaming** — quantize 35B+ models without a full CPU replica per rank
- **Checkpoint resume** — restart from `layers/layer_*.pt` + per-rank activations
- **Int4 packing** — pack fake-quant weights into compact `uint8` shards for deployment smoke tests

Core numerics (weight quantizer, Hessian Cholesky, GPTQ / GPTAQ error feedback, ReQuant coordinate descent) are ported from the reference implementation and verified bit-identical in `tests/test_kernel_equivalence.py`.

**Quantization results:** [Qwen3.5 / Qwen3.8 results (2026-11-03)](docs/quantization_results.md), including PPL, 10-task accuracy, evaluation settings, and [archived source records](docs/results/2026-11-03/README.md). These results were measured with an earlier release, whose configuration still had the ReQuant compensation coefficient `requant.beta` (the archived `config.yaml` files show it); they are records, not runnable presets, and their ReQuant rows were not produced by the current Phase-2 objective.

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
L_i(Q) = k * || T_i - q_i D ||^2
```

where `D` (`[in, tokens]`) are the inputs the **quantized** stream gives this linear once every projection that feeds it holds its final (committed, stored) weights, and `T` is the target. There is no compensation coefficient: a reference target is used as it is, or not at all.

| Where the linear sits | Features `D` | Target `T` |
| --- | --- | --- |
| inside a branch (q/k/v, `in_proj_*`, gate/up, ...) with `mismatch: paired` | fresh quantized-stream input `U` | paired reference output `W X` (`X`: the reference stream's input of the same tokens) |
| attention output writing the residual stream (`self_attn.o_proj`, `linear_attn.out_proj`) | fresh input of the projection | `r - h_hat`: reference state after the attention addition minus the quantized stream's block input |
| dense MLP output (`mlp.down_proj`) | fresh `act(gate(x)) * up(x)` | `y - r_hat`: reference block output minus the quantized stream's post-attention state |
| shared expert of a sparse-MoE block (`mlp.shared_expert.down_proj`) | `V * g_hat` (its input times the quantized stream's sigmoid gate) | `y - r_hat - Z_hat` (`Z_hat`: the quantized stream's routed-expert sum, copied before the gated shared output is added to it in place); a fixed bias `b` is subtracted once as `g_hat * b` |
| routed experts | shared inputs | `W U` (H-only: the two streams route different tokens to an expert, so its inputs cannot be paired) |
| any linear with `mismatch: none` | shared inputs | `W U` (H-only) |

`hat` marks the quantized (student) stream; un-hatted states are the reference (teacher: original weights, activation quantization off). Stored BF16 states are cast to FP32 before the subtraction. In exact arithmetic `L` at a residual writer is `k * ||reference post-addition state - quantized post-addition state||^2`, so descending it lowers the error of the residual stream itself, including the error the block inherited; no skip term is subtracted twice.

Residual-sum targets (rows 2 to 4) are used by **RTN + ReQuant**. A projection is treated as a residual writer only after one forward of the block confirms it (`end = start (+ Z) + gate * output` reproduced within a relative tolerance of 1e-3); otherwise a warning is logged and it keeps the paired target `W X`. GPTQ / GPTAQ + ReQuant refine every non-routed linear, residual writers included, against the paired output `W X`; their Phase-2 has no coefficient either. The run identity records which of the two applies (`residual_writer:residual_sum` or `residual_writer:paired_output`).

Statistics, all token-normalised with `k = 2/n`:

```
H      = k D D^T                      ([in, in])
cross  = k (T - W D) D^T              ([out, in])   residual writers
dXXT   = k (X - U) U^T                ([in, in])    paired linears (cross = W @ dXXT)
energy = k ||(T - W D)_i||^2 per row  ([out])       the move-independent part of L_i
```

With `e = W - Q`: `L_i = e_i H e_i^T + 2 e_i . cross_i + energy_i`, and the half gradient is `G = e H + cross = k (T - Q D) D^T`. Every integer move is scored against `L_i`.

- **One policy for every initialiser.** `mismatch` means the same after RTN, GPTQ and GPTAQ: `paired` scores eligible linears (dense linears, the shared expert) against the reference stream, `none` is H-only everywhere. GPTAQ's Phase-1 strength `alpha` is unchanged and never enters Phase-2: Phase-2 receives the original weight, the undamped `H` and the raw `dXXT`, so its score depends on the current codes only, not on how Phase-1 reached them.
- **No compensation coefficient.** `requant.beta` / `--requant-beta` were removed and nothing replaces them: a reference target is used as it is (`mismatch: paired`) or not at all (`mismatch: none`). A configuration that still carries the option is refused; see *Migrating from `requant.beta`* below.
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
- **Calibration order.** A projection's quantized-stream statistics are collected after every projection that feeds it reached its final weights. GPTQ / GPTAQ (with or without ReQuant) solve a block's groups in forward dependency order, not in module registration order: Qwen3.5 registers `linear_attn.out_proj` before the `in_proj_*` it reads. RTN + ReQuant fixes the grid and the starting codes of the whole block with RTN, then works one dependency stage at a time: replay the block from its incoming reference state with the original weights (streamed per batch, or cached once per block) to read the reference inputs and residual states the stage needs, replay it from its incoming quantized state with the weights committed so far and collect the statistics of this stage only, solve the stage, write the stored weights back and synchronise ranks. Only after the last stage is the block run once more to advance the quantized activation bank. This order always applies; `requant.rtn_calibration_schedule` was removed. Stages per block type, the mapping to the GPTAQ reference loop, resume rules and cost are in [docs/calibration_order.md](docs/calibration_order.md).
- **Routed experts are H-only** in both phases, in both modes: the reference and quantized streams route different token subsets to an expert, so its inputs cannot be paired (they are never paired by position). The run log counts `paired` / `residual` / `h_only` / `routed_h_only` Phase-2 jobs per block; an eligible linear that loses its statistic raises instead of falling back.
- **Calibration at low activation bits** (`quant.requant.calib_act_quant`, `--requant-calib-act-quant auto|on|off`). With ReQuant and `a_bits < 16` the quantized calibration stream is activation-quantized (default), so `U` is the input the weight sees when deployed; the reference stream never is. `off` calibrates on unquantized activations. At `a_bits: 16` the switch is an exact no-op. Evaluation always uses `a_bits`.
- **Cost.** RTN + ReQuant replays the block once per dependency stage to collect that stage's statistics (4 stages on dense blocks, 5 on sparse-MoE blocks) and once more after the last stage to advance the quantized activation bank. With `paired` it also runs one reference replay per stage that pairs anything (on sparse-MoE blocks the routed `down_proj` stage needs none), one probe forward of one batch per block, and keeps a second activation bank. Reference inputs are streamed, one batch alive at a time; under `expert_parallel_solve` they are captured once per block, before RTN, and cached instead (`AUTOQUANT_RTN_REFERENCE=cache` forces that, with identical results). `none` runs no reference forward and keeps no reference bank. GPTQ + ReQuant with `paired` captures each block's reference inputs once; GPTAQ + ReQuant collects `dXXT` for Phase-1 anyway, unless `alpha` is 0: with `alpha = 0`, `mismatch: none` and no joint Q/K refinement nothing reads the reference stream, and it is neither captured nor banked (`alpha ≠ 0` keeps Phase-1's correction whatever `mismatch` is).
- **Paired means aligned.** A reference-input cache that is shorter or longer than the quantized statistics forwards, or whose token count differs for a batch, is rejected before the affected solve (no fallback to H-only, no silent truncation). Activation-quant settings are validated before any wrapper is installed, and a failure while a block is being opened removes the wrappers it installed.

**Migrating from `requant.beta`.** The compensation coefficient and the RTN collection schedule were removed; nothing replaces them.

- **What is refused.** `quant.requant.beta`, `--requant-beta`, `quant.requant.rtn_calibration_schedule` and `--requant-rtn-calibration-schedule`. A config, YAML file, namespace or command line that still carries one of them is refused with a message that says what to do (`requant.beta was removed ... Remove the option`); the option is never ignored. `ReQuantHParams` has no such fields (passing one raises `TypeError`), and `auto_quant.config.DEFAULT_REQUANT_BETA` and the `beta` argument of the kernels no longer exist.
- **What to use instead.** Remove the option. `mismatch: paired` (default) uses the reference targets of the table above; `mismatch: none` is the shared-input (H-only) objective that `beta: 0` selected. RTN + ReQuant always collects statistics one dependency stage at a time (what `dependency_aware` selected); the block-wide `single_pass` collection no longer exists.
- **Changed default.** `requant.threshold` / `--requant-threshold` default to `exact` (was `surrogate`). `requant.min_gain_eps` / `--requant-min-gain-eps` keep their default 0.2.
- **Checkpoints.** Run identities are version 7. A checkpoint directory written by an earlier release is refused on resume with an explanation; start from an empty checkpoint directory (see [Resume from checkpoint](#resume-from-checkpoint)). The archived `config.yaml` files under `docs/results/` still show `beta`: they are records, not runnable presets.
- **Unchanged.** GPTAQ's `alpha` (Phase 1), the GatedDeltaNet gate `beta = sigmoid(b)` inside Qwen3.5 linear attention (the model's own), and runs without ReQuant.

What corresponds to an earlier run (as a fresh run; no earlier checkpoint is resumed):

| Earlier run | This release |
| --- | --- |
| ReQuant disabled | unchanged |
| GPTQ / GPTAQ + ReQuant with `beta: 0` or `mismatch: none`; GPTAQ + ReQuant before `requant.mismatch` existed (its Phase-2 was H-only) | `mismatch: none` |
| GPTQ / GPTAQ + ReQuant, `mismatch: paired` with `beta: 1` | `mismatch: paired`: the target is `W X`, the one `beta: 1` selected. `threshold: surrogate` selects the margin rule that was the default then |
| GPTQ / GPTAQ + ReQuant, `mismatch: paired` with `0 < beta < 1` (the earlier defaults 0.25 and 0.3 included) | no equivalent: the interpolated target `W[U + beta (X − U)]` no longer exists |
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

The teacher uses the FP weights on the FP stream. Under QuaRot both streams are the rotated model, including the online `down_proj` Hadamard. The solver's attention formula is checked against the attention module (mask, GQA, bias, RMSNorm, RoPE, scaling); unsupported variants raise.

Under `torchrun` each rank keeps its calibration shard. The solver's token sums are all-reduced, so every rank takes the same decisions, and a checksum confirms identical codes. Per-rank memory grows with the local tokens: the student inputs, fp32 teacher q*/k*, and the solver's fp32 working copy.

Settings:
- `rounds`, `radius`, `block`, `objective`, `acceptance`, `topk`, `temperature`, `proj_weight`, `guard` apply only to the joint solver. Unset (`null`) options take the objective's defaults. Options that do not apply to the selected objective are rejected: `topk` / `temperature` (surrogate only), `proj_weight` (legacy only), `acceptance` (full objectives only). `teacher_topk_kl_surrogate` and `proj_weight > 0` reject per-head q/k RMSNorm (Qwen3); `logit`, `attention_kl` and `attention_prob_mse` support it.
- `num_sweeps`, `num_candidates`, `min_gain_eps`, `lambda_anchor`, `strategy` apply only to the other linears. The joint solver accepts a move only when it strictly decreases its objective.

Not supported (rejected explicitly): A4 activations, RTN + ReQuant, SpinQuant, fused QKV and gated attention. Validate PPL before relying on it (see the saved-checkpoint results above).

**Recommended for Qwen3.5-35B-A3B:** `RTN + ReQuant`, no rotation (`configs/qwen3.5/qwen3.5-35b-rtn-requant-norotate.yaml`). GPTQ / GPTAQ block drivers do not yet support hybrid Qwen3.5 decoders.

---

## Features

| Area | Support |
| --- | --- |
| **Algorithms** | RTN, GPTQ, GPTAQ — each optionally `+ ReQuant` |
| **Rotation** | QuaRot / SpinQuant-style Hadamard; **disk-layerwise uses streaming rotate-on-hydrate** |
| **MoE** | Qwen3.5 fused-expert unfuse → per-expert quant → re-fuse on export; router stays FP |
| **Hybrid decoders** | Per-layer-type calibration kwargs (Qwen3.5 linear / full attention mix) |
| **Multi-GPU** | Data-parallel calibration via `torchrun` (Hessian all-reduce); optional `expert_parallel_solve` shards solves by expert; `solve_intra_parallel` runs owned experts concurrently per rank |
| **Disk-layerwise** | Meta-model skeleton; hydrate one block at a time; assemble HF checkpoint at end |
| **Resume** | Continue from `layers/layer_*.pt` + `activations/` |
| **Export** | HF safetensors + `quantizers.pt`; optional int4 pack |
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

Set `rotation.enabled: true` (or `--rotate`) for rotation before quantization.
Default `rotation.mode: quarot`. SpinQuant: `mode: spinquant` (R1/R2 offline,
optional R3/R4 online; dense + homogeneous MoE full-attention; hybrid /
disk-layerwise unsupported).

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

**Dependencies:** PyTorch, Transformers ≥ 4.38, safetensors. Calibration loaders are in-tree. Offline mirrors default to ``~/dataset`` (e.g. `/home/mayongge/dataset`); models used by configs live under ``~/models``.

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
quant.export("./outputs/my-model-w4")
```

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

Precedence is explicit CLI flag > YAML value > default: a flag that is not given leaves the YAML value alone, including `0`, `false`, `null` and nested values. The resolved config is written to `{output_dir}/config.yaml`; the same object configures the run, and `run_summary.json` records the quantization config that executed (`quant_config`). Every `quant.*` field of a preset is either honoured or refused by name before the model is touched: `quant.quant_lm_head: true` and a non-empty `quant.layer_config` are not implemented by the block-wise drivers and raise a configuration error instead of being dropped.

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
- **Checkpoints written by an earlier release are not resumable.** Run identities are version 7. A checkpoint directory whose manifest records an earlier version is refused before anything is adopted or pruned, for RTN, GPTQ and GPTAQ, with or without ReQuant: its configuration fingerprint covers the removed `requant.beta`, so it cannot be matched to a configuration of this release, and where it refined it did so under an objective that no longer exists (a coefficient-weighted paired target, block-wide RTN statistics). The message names the saved version; start from an empty checkpoint directory. This includes checkpoints from before the Phase-2 statistics fix, before the calibration order was recorded and before Phase-2 scored stored weights. The refusal has no override: `AUTOQUANT_RESUME_PRE_PHASE2_FIX=1` and `AUTOQUANT_RESUME_PRE_STORED_WEIGHT_FIX=1` do not lift it
- **Calibration order.** The run identity records how a block's statistics collection is ordered where that changes results: `rtn_dependency_stages` for RTN + ReQuant with refinement, `dependency` for GPTQ / GPTAQ on a model whose dependency order differs from its module registration order (Qwen3.5 linear attention), nothing otherwise. A run that records an order, and any run that refines with ReQuant, refuses a checkpoint directory that records no run identity at all (directories written before manifests included): nothing tells which order or objective wrote it
- The source checkpoint is identified by content, once per run: each safetensors shard's size, header and a strided data sample (about 1 MiB read per shard), plus `config.json` and the shard index. Replacing the weights at the same path (even keeping the modification time) stops the resume before anything is adopted or pruned; a byte-identical copy at another path (e.g. node-local disks) resumes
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

Packing verifies that each quantizer's scale / zero reproduces the fake-quant weight and raises otherwise. Group-wise GPTQ / GPTAQ checkpoints written before quantizers kept every group's parameters fail this check; re-quantize them. Older per-element group metadata still loads: it is compacted when its groups are contiguous and stored per element otherwise; older int4 packs dequantize unchanged. Asymmetric zero points are stored as `uint8` when they fit `[0, 255]`, otherwise as `float32` (group-wise fits can produce zero points outside the code range).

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
Checkpoints that need online rotation or activation quantization are refused
for this backend; keep the default `--qa-backend hf` for them:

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
  layers/
    layer_0000.pt          # quantized block state + quantizers
    layer_0001.pt
    ...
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
| `--requant-mismatch` | `paired` | Phase-2 reference for RTN, GPTQ and GPTAQ alike. `paired`: dense linears and the shared expert are scored against the reference stream on fresh quantized-stream inputs: a projection inside a branch against its paired output `W X`; with RTN + ReQuant a projection that writes the residual stream (attention output, MLP down, shared-expert down) against the reference residual sum minus what the quantized stream already carries. Routed experts stay H-only. `none`: H-only everywhere, target `W U` (YAML: `quant.requant.mismatch`) |
| `--requant-calib-act-quant` | `auto` | `auto` / `on`: with `--a-bits < 16` the quantized calibration stream of a `--requant` run is activation-quantized; `off`: it is not (YAML: `quant.requant.calib_act_quant: null/true/false`). Evaluation is unaffected |
| `--a-bits` | `16` | Activation bits at evaluation (16 = off); also the calibration activation bits of a `--requant` run, see above |
| `--a-asym` / `--no-a-asym` | on | Asymmetric / symmetric activation quantization (YAML: `quant.a_asym`) |
| `--a-groupsize` | `-1` | Activation features per quantization group: `-1` one range per token, `N > 0` one range per token and group of `N` consecutive features (the last group may be shorter). Used identically at calibration and evaluation (YAML: `quant.a_groupsize`) |
| `--damp-percent` / `--block-size` | `0.01` / `128` | GPTQ / GPTAQ Hessian damping and lazy-update block (YAML: `quant.damp_percent`, `quant.block_size`) |
| `--static-groups` / `--no-static-groups` | off | GPTQ / GPTAQ: fix group quantizer parameters before error feedback (YAML: `quant.static_groups`) |
| `--ignore-layers` | none | Linear names (substring match) left in full precision (YAML: `quant.ignore_layers`) |
| `--alpha` | `0.25` | GPTAQ phase-1 correction strength (not used by phase 2). Saved to and read from YAML as `quant.alpha`; 0 is honoured |
| `--requant-min-gain-eps` | `0.2` | Relative acceptance margin of Phase-2 (YAML: `quant.requant.min_gain_eps`); 0 accepts every strict decrease (ties and increases are rejected; refinement stays on) |
| `--requant-threshold` | `exact` | Loss the margin is relative to: `exact` (the complete row loss `L_i` of the Phase-2 objective; collects one value per output row of each linear with a reference target) or `surrogate` (the historical rule: the code-dependent part of that loss). The objective is the same; the two agree at `--requant-min-gain-eps 0` and on H-only linears. YAML: `quant.requant.threshold` |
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
| `--bits` | 4 | Weight bit width |
| `--group-size` | `-1` | `-1` = per-output-channel; `128` = group-wise |
| `--n-samples` | 128 | Calibration windows (wikitext-2) |
| `--seq-len` | 2048 | Tokens per calibration window |
| `--device-map` | `0` | `0`, `0,1,2,3`, or `auto` |
| `--disk-layerwise` | off | Stream blocks from disk |
| `--resume-from` | — | Resume directory (disk-layerwise) |
| `--eval-ppl` | off | Wikitext-2 PPL subset after quant |
| `--rotate` | off | Hadamard rotation (works with disk-layerwise via streaming) |

\*Not required when `--config` provides `pretrained_model` and `output_dir`.

**Environment variables**

| Variable | Default | Description |
| --- | --- | --- |
| `AUTOQUANT_ACT_KEEP` | `2` | Committed activation generations kept (>= 1; at least 2 under data parallelism) |
| `AUTOQUANT_ACT_EVERY` | `1` | Commit a resume boundary after every N-th block (and the last); resume falls back to the latest committed one |
| `AUTOQUANT_ACT_STAGE_BYTES` | `64 MiB` | Host staging buffer for writing / restoring activation banks (at least one calibration window) |
| `AUTOQUANT_CKPT_FSYNC` | `1` | Flush committed layer / activation files and the manifest to stable storage (`0`: faster, a power loss may lose the newest boundary) |
| `AUTOQUANT_RESUME_PRE_STORED_WEIGHT_FIX` | unset | Without effect in this release: the checkpoints it applied to (refining `bfloat16` / `float16` runs written before Phase-2 scored stored weights) are refused by the run-identity version check, which has no override |
| `AUTOQUANT_RTN_REFERENCE` | `auto` | RTN + ReQuant, `mismatch: paired`: `stream` reference inputs one batch at a time (default without expert-parallel solve) or `cache` them per block (always under expert-parallel solve); results are identical |
| `AUTOQUANT_REQUANT_CHUNK_BYTES` | unset | Cap on one shape-batched ReQuant chunk's estimated peak device bytes: stacked inputs, distinct Hessians and solve workspaces (does not change results) |
| `AUTOQUANT_GPTQ_SHARE_HESSIAN` | `1` | Plain GPTQ: one Hessian per sequential group (q/k/v, gate/up; members must read one input, checked at run time). `0`: one Hessian per linear (same result, more work) |
| `AUTOQUANT_STATS_EARLY_STOP` | `1` | GPTQ family: statistics-only block forwards stop once their hooked linears have fired (not for routed-expert stages; same result). `0`: always run the whole block |
| `AUTOQUANT_STAGE_TIMING_SYNC` | `0` | `1`: synchronize the GPU at every calibration stage boundary so the per-layer stage times are exact (slower) |
| `AUTOQUANT_DATASET_REVISIONS` | unset | Hub revision per corpus, e.g. `wikitext2=<commit>,ultrachat_2k=<tag>` (calibration and eval loads) |
| `AUTOQUANT_RANK_LOG_DIR` | `/tmp` | Per-rank log files under torchrun |
| `AUTOQUANT_DATA_ROOT` | `~/dataset` | Offline dataset mirrors root (default: `/home/mayongge/dataset` when present) |
| `AUTOQUANT_CACHE_DIR` | `<data_root>/cache` | Token cache directory |

---

## Config presets

```
configs/
  qwen3/          # Qwen3-0.6B (GPTQ + ReQuant + rotation)
  qwen3.5/        # Qwen3.5-35B-A3B (RTN+ReQuant, with/without rotation)
  w4a16/          # generic W4 ablations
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
  (`Qwen3_5ForConditionalGeneration` keeps `mtp.*` and `mtp_logits`; MoE MTP tensors are copied through on export)
- Anything matching `quant.ignore_layers`

**MoE / ReQuant specifics**

- Fused Qwen3.5 expert tensors are unfused in memory for per-expert quant, then re-fused on export.
- Gate/up linears that share activations are grouped for Hessian collection.
- **Routed experts:** ReQuant uses **H-only** (no reference target) because FP and quant passes see different token subsets; with `requant.mismatch: paired` the shared expert and every dense linear use a reference target (`dXXT`, or with RTN + ReQuant the residual-sum `cross` statistic of a projection that writes the residual stream).

---

## Project layout

```
auto_quant/
  algorithms/
    quantization/   # rtn / gptq / gptaq / requant configs + quantizers
    transforms/
      rotation/     # QuaRot Hadamard rotation
  calibration/      # block-wise driver (run_rtn, run_gptq, …)
  kernels/          # quant primitives, hessian, gptq, gptaq, requant
  modeling/
    analyzer.py     # block / linear discovery, MoE grouping
    disk_layerwise.py
    fused_moe/      # Qwen3.5 MoE unfuse / refuse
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

# ReQuant Phase-2 objective: one mismatch policy for RTN / GPTQ / GPTAQ, no coefficient,
# calibration activation-quant, configuration paths, resume identity, two ranks (CPU)
PYTHONPATH=$PWD python -m pytest tests/test_requant_mismatch_policy.py -q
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

# QuaRot / Qwen3.5 rotation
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
- vLLM accuracy cannot evaluate checkpoints that need online rotation / activation-quantization wrappers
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
