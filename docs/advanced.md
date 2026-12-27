# Advanced and experimental settings

A normal run needs none of this page. The method and its core settings are in [requant.md](requant.md), and the README has the standard commands.

All `quant.requant` fields, by what they are for. `python scripts/run_quantization.py --help` lists the options in the same groups.

| Group | Fields |
| --- | --- |
| Core | `mismatch`, `compensation`, `residual_compensation`, `token_mask`, `token_mask_ratio`, `strategy` |
| Advanced solver settings | `num_sweeps`, `num_candidates`, `min_gain_eps`, `threshold`, `lambda_anchor`, `early_stop_consecutive_cols`, `calib_act_quant` |
| Experiments and ablations | `compensation_bound`, `token_weight`, `reader_weight`, `reference_scope`, `precision`, `arithmetic`, `dir_comp*`, `cross_layer_val*`, `qk.*` |

An empty value (`null`) of a `quant.requant` field is its default, `0` and `false` are values. `mismatch` and `threshold` have to be named. A checkpoint of an earlier release that recorded an empty `strategy` or `token_mask` is continued.

## Ablations of the paper preset

Each line takes one component out of `configs/w3a16/rtn-requant-token-mask.yaml`, and with it what cannot run without it:

| Without | Add to the command |
| --- | --- |
| cumulative token mask | `--requant-token-mask none` |
| residual mismatch compensation | `--requant-residual-compensation 0` |
| input mismatch compensation (the mask needs it) | `--requant-token-mask none --requant-compensation 0` |
| any compensation (H-only, CDQuant-style) | `--requant-token-mask none --requant-mismatch none --requant-residual-compensation 0` |
| refinement (plain RTN) | `--requant-sweeps 0` |
| R4 | `--no-r4` |
| rotation | `--no-rotate` |
| clip-scale search | `--no-clip-scale-search` |

## Solver settings

| Flag | Default | Description |
| --- | --- | --- |
| `--requant-sweeps` | `4` | Sweeps over the columns; with `parallel_greedy` a row makes at most this many times `in_features` moves (YAML: `quant.requant.num_sweeps`). `0`: no refinement |
| `--requant-candidates` | `2` | Largest number of grid steps of one move (YAML: `quant.requant.num_candidates`) |
| `--requant-calib-act-quant` | `auto` | `auto` / `on`: with `--a-bits < 16` the quantized calibration stream of a `--requant` run is activation-quantized; `off`: it is not (YAML: `quant.requant.calib_act_quant: null/true/false`). Evaluation is unaffected |
| `--requant-min-gain-eps` | `0.2` | Relative acceptance margin of Phase-2 (YAML: `quant.requant.min_gain_eps`); 0 accepts every strict decrease (ties and increases are rejected; refinement stays on) |
| `--requant-threshold` | `exact` | Loss the margin is relative to: `exact` (the complete row loss `L_i` of the Phase-2 objective; collects one value per output row of each linear with a reference target) or `surrogate` (the historical rule: the code-dependent part of that loss). The objective is the same; the two agree at `--requant-min-gain-eps 0` and on H-only linears. YAML: `quant.requant.threshold` |
| `--requant-lambda-anchor` | `0.0` | Optional GPTQ / GPTAQ + ReQuant anchor on the Phase-1 codes (YAML: `quant.requant.lambda_anchor`). 0 in every preset; refused with RTN + ReQuant |
| `--requant-early-stop-consecutive-cols` | `0` | Cyclic ReQuant: stop refining a linear after this many consecutive columns without an accepted move (0: off; YAML: `quant.requant.early_stop_consecutive_cols`) |

## Experimental Phase-2 options

Off by default, and each is part of the run identity. `run_summary.json` lists the ones in force. They change the objective or its arithmetic and are kept as controls for experiments, not as recommended settings.

| Flag (YAML: `quant.requant.*`) | Values | What it changes |
| --- | --- | --- |
| `--requant-threshold` | `local`, `reducible` | Margin relative to the row's local quantization error, or to the part of its loss a continuous weight could still remove (`parallel_greedy` only) |
| `--requant-compensation-bound` | `local` | Scales a row's compensated mismatch down until its energy does not exceed the row's local quantization error (`parallel_greedy` only) |
| `--requant-token-weight` | `rmsnorm`, `rms`, `radial`, their combinations and `*_sym` forms, `mismatch`, `norm_residual`, `norm_residual_sym` | Token weights, or a projection of the target, for the projections that write the residual stream |
| `--requant-reader-weight` | `mismatch`, `energy_ratio` | Token weights for the projections that read the residual stream |
| `--requant-reference-scope` | `paired`, `writers`, `writers_stream`, `stream_and_readers` | Which solves read the reference stream. `paired`: residual writers against their paired output, the default of GPTQ and GPTAQ up to 23 December 2026 |
| `--requant-precision` | `mixed`, `high` | `mixed`: `float32` products accumulated in `float64`; `high`: `float64` products as well; both solve in `float64`. RTN + ReQuant only |
| `--requant-dir-comp` (`-robust`, `-top-features`, `-chunk-features`, `-rounds`, `-refresh`) | `gate`, `gate_up` | Refines the `gate` (and `up`) features of a SwiGLU MLP along the direction in which they change the next RMSNorm's output, starting from an H-only block (`mismatch` is not used). RTN + ReQuant, one process, not with `--disk-layerwise`; refused together with options it would ignore (token, reader or reference-scope settings, a compensation bound, margins `local` / `reducible`, `--requant-cross-layer-val existing`). A block whose MLP is no bias-free SiLU-gated MLP added directly to the residual stream keeps its H-only codes, with a warning |
| `--requant-cross-layer-val` (`-tokens`, `-samples`) | `dir_comp`, `existing` | Keeps, per block, the candidate with the smallest error after the next block on separate validation windows (`existing`: H-only, paired, and paired with token weight `mismatch`, all solved for the comparison). RTN + ReQuant, not with `--disk-layerwise` |
| `--requant-arithmetic` | `historical` | Scales and rounds both streams before it subtracts them, bit for bit what earlier releases computed; the default `corrected` subtracts first |

## Joint Q/K refinement

Inside the pipeline (`quant.requant.qk.mode: alternating`, `--requant-qk-mode alternating`; GPTQ / GPTAQ + ReQuant only, opt-in). `q_proj` / `k_proj` get GPTQ Phase-1 followed by the joint alternating solver described below, instead of ordinary ReQuant. The objective defaults to `attention_kl` with scalar acceptance and no guard. Every other linear keeps ordinary ReQuant (`quant.requant.strategy`), all in the same block-wise run. Per block, the update order is:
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

Not supported (rejected explicitly): A4 activations, a quantized K cache, RTN + ReQuant, SpinQuant, fused QKV and gated attention. Validate PPL before relying on it (see the results of saved checkpoints below).

| Flag | Default | Description |
| --- | --- | --- |
| `--requant-qk-mode` | `independent` | `independent`: q/k get ordinary ReQuant like every linear. `alternating`: joint Q/K refinement replaces it for q/k (GPTQ/GPTAQ + `--requant`; YAML: `quant.requant.qk.mode`) |
| `--requant-qk-rounds` / `--requant-qk-radius` / `--requant-qk-block` | `4` / `2` / `64` | Joint solver only (`alternating`): max Q-then-K rounds, integer search radius, columns per statistics block |
| `--requant-qk-objective` | `attention_kl` | `attention_kl`: full KL; `attention_prob_mse`: post-softmax MSE; legacy, only when named: `teacher_topk_kl_surrogate` (top-k quadratic surrogate), `logit` (raw logit MSE). `softmax` is rejected as ambiguous |
| `--requant-qk-acceptance` | `scalar` | Full objectives: `scalar` commits one exactly verified code at a time (strict descent at every committed code); `block` commits a proposed block on one endpoint check |
| `--requant-qk-topk` / `--requant-qk-temperature` | `32` / `1.0` | `teacher_topk_kl_surrogate` only (an error with other objectives): teacher keys per query; flattening of their weights (`inf`: uniform) |
| `--requant-qk-proj-weight` | `0.0` | Legacy objectives: projection-preserving term, relative to the attention term's curvature |
| `--requant-qk-guard` / `--no-requant-qk-guard` | per objective | Roll back sweeps that raise the block's attention-output error (default: on for legacy objectives, off for full ones) |

### Q/K refinement of a saved checkpoint

`scripts/refine_qk_checkpoint.py` (`auto_quant/kernels/qk_refine.py`) refines only the `q_proj` / `k_proj` codes of a checkpoint quantized with `--disk-layerwise` (its `quantizers.pt` holds the fixed grid). `--mode independent` runs the original ReQuant Phase-2 on each projection. `--mode alternating` scores every integer move by its effect on the joint attention scores `q̂·k̂` against the teacher's (causal mask, GQA, bias and RoPE). Each round sweeps Q with K fixed, then K with the updated Q. The objective (`--objective`) is one of:
- `attention_kl` (default): full teacher-to-student attention KL over every visible key, with student-based block curvature and exact full-key acceptance.
- `attention_prob_mse`: half squared **post-softmax probability** error, with Gauss–Newton block proposals and exact full-key acceptance. Both full objectives support Q/K RMSNorm, including changes to its denominator.
- `teacher_topk_kl_surrogate` (legacy, only when named): the second-order expansion of the attention KL at the teacher, `Σ_t Σ_{u∈top-k} p*_tu (δ_tu − δ̄_t)²` with `δ = (q̂·k̂ − q*·k*)/√h` and `δ̄_t` its `p*`-weighted mean, over each query's `--topk` largest teacher probabilities. Q moves use the exact curvature. K moves use a majorizer that guarantees a cumulative decrease from each row's start.
- `logit` (legacy, only when named): the original raw squared logit error `Σ (q̂·k̂ − q*·k*)²` over all visible pairs, computed with running sums instead of a `T×T` score matrix.

The old name `softmax` (it meant the top-k surrogate) is rejected as ambiguous, both on the command line and in configs, so a stale setting can neither silently run the surrogate nor silently become full KL. `--topk` / `--temperature` apply only to `teacher_topk_kl_surrogate` and `--proj-weight` only to the legacy objectives; giving them with a full objective is an error, not a no-op.

Full objectives separate the statistics block from the acceptance granularity (`--acceptance`). `--block` sets how many columns share one gradient/curvature estimate. With `scalar` (default), each column's move is proposed from that block's statistics, accounting for the moves already committed in the block. The proposed code is scored exactly as a one-code change of the latest committed state, and committed alone only on a strict decrease, so every committed update lowers the exact loss. With `block`, a whole proposed block is committed on one endpoint check: the block's total loss decreases, but individual codes inside it can raise it. The result JSON records `acceptance`, `commit_granularity`, `committed_updates` (count, codes per update, the largest exact delta and how well the summed deltas account for the end-to-end change) and `strict_descent_every_code`. See [full attention objectives and the matched benchmark](qk_attention_objectives.md) for formulas, budgets, validation selection, metric definitions and reproducible commands.

`--proj-weight` adds a term that keeps the q/k projections near the teacher's (legacy objectives). `--guard` rolls back any sweep that raises the attention block's output error `‖O − O*‖²/‖O*‖²` on the calibration windows. It is on by default for the legacy objectives, and off for the full ones, whose acceptance loss is the objective itself; `--guard` / `--no-guard` override this. `scripts/eval_qk_checkpoint.py` reports wikitext-2 PPL (`--split validation` for selection, `test` for final numbers) and, per layer on held-out windows, the q/k logit MSE, the attention KL and the attention-output error.

Why `logit` is no longer the default: on Qwen2.5-1.5B (GPTQ W4), the `logit` objective cut layer 0's logit MSE but raised test PPL from 13.70 to 16837. Most of that layer's logit error is constant along each query's row (large q/k biases), and the softmax ignores that component. Reducing it moved 72% of q codes and 92% of k codes, and attention KL rose about 14,000×.

## Rotation

One setting decides about QuaRot's R4: `rotation.online_compensation` (`--r4` / `--no-r4`; `--online-compensation` is the former name of the option). `rotation.rotate_mlp: false` in an older configuration turns it off, also next to `online_compensation: true`, as it always did; `rotate_mlp: true` changes nothing. In Python `rotation.rotates_down_input` still reads the result.
None of the rotation settings has to do with ReQuant's `compensation`.

| Flag | Default | Description |
| --- | --- | --- |
| `--rotation-scheme` | `auto` | `global` (residual stream, folded into the weights), `local` (inputs of the quantized linears, online transforms) or `auto`: `local` for models with hyper-connections (Qwen4), else `global` |
| `--rotation-sites` | `auto` | `local` only: which inputs are transformed, comma-separated: `branch_input`, `attention_output`, `down_input` (`auto`: these three), `branch_output` |
| `--rotation-equalize` / `--no-…`, `--rotation-center` / `--no-…` | on | `local` only: feature scales `d` and shift `m` measured on the original model; off: random signs, no shift |
| `--rotation-windows` / `--rotation-state` | `32` / — | `local` only: calibration windows measured; transforms of an earlier run to use instead (its directory or file) |
| `--rotation-mode` | `quarot` | `quarot` or `spinquant` |

## Phase 1 and activation quantization

| Flag | Default | Description |
| --- | --- | --- |
| `--damp-percent` / `--block-size` | `0.01` / `128` | GPTQ / GPTAQ Hessian damping and lazy-update block (YAML: `quant.damp_percent`, `quant.block_size`) |
| `--static-groups` / `--no-static-groups` | off | GPTQ / GPTAQ: fix group quantizer parameters before error feedback (YAML: `quant.static_groups`) |
| `--clip-scale-search-dtype` | `weight` | Dtype the clip search compares candidate errors in: the weight's own, or `float32` (`bfloat16` sums tie candidates closer than 0.4 %, so `float32` changes the RTN grid of `bfloat16` weights; YAML: `quant.clip_scale_search_dtype`) |
| `--a-asym` / `--no-a-asym` | on | Asymmetric / symmetric activation quantization (YAML: `quant.a_asym`) |
| `--a-groupsize` | `-1` | Activation features per quantization group: `-1` one range per token, `N > 0` one range per token and group of `N` consecutive features (the last group may be shorter). Used identically at calibration and evaluation (YAML: `quant.a_groupsize`) |
| `--k-asym` / `--no-k-asym`, `--k-clip-ratio`, `--k-groupsize` | off, `1.0`, `-1` | Ranges of the quantized keys: symmetric, unclipped, one per token over all heads; the size of a head as group gives one range per head (YAML: `quant.k_asym`, …) |

## Research switches of the environment

Unset by default; the first four are part of the run identity:

| Variable | Description |
| --- | --- |
| `AQ_ABLATION_ARM` | Reference-target ablation arm: `U`, `R`, `W`, `RP`, `UR`, `S-U` or `S-UR` (`--requant-reference-scope` selects `W`, `R` and `RP` by name) |
| `AQ_EXP_DROP_MISMATCH` | `1`: RTN + ReQuant collects the statistics of a paired run but solves every linear against shared inputs |
| `AQ_EXP_DROP_MISMATCH_AT` | The same for single projections, e.g. `16:mlp.down_proj,17+:self_attn.o_proj` (`17+`: from block 17 on) |
| `AQ_EXP_READER_WEIGHT_CLASS` | A factor above 1, with `--requant-reader-weight`: weight 1 for a token that is below, or above, that multiple of the median energy in both streams, and 0 for the others |
| `AQ_EXP_MODEL_DTYPE` | `float32`: load, rotate, run and store the model in `float32` instead of `bfloat16` (not with `--disk-layerwise`) |
| `AQ_REQUANT_DIAG_DIR`, `AQ_REQUANT_CAPTURE_DIR`, `AQ_REQUANT_TOKEN_DIR` | Write per-solve records, the operands of the statistics, or per-token energies; results do not change (see `auto_quant/kernels/requant_diag.py`) |
