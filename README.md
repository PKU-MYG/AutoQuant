# AutoQuant

Standalone **weight-only post-training quantization (PTQ)** for causal LMs, with first-class support for **MoE** and **Qwen3.5 hybrid decoders** (linear attention + full attention).

This repository extends [AutoQuant](https://github.com/PKU-MYG/AutoQuant) with:

- **[ReQuant](https://github.com/PKU-MYG/AutoQuant)** — plug-and-play phase-2 refinement on the discrete quantization grid (orthogonal to RTN / GPTQ / GPTAQ / AWQ)
- **Disk-layerwise streaming** — quantize 35B+ models without a full CPU replica per rank
- **Checkpoint resume** — restart from `layers/layer_*.pt` + per-rank activations
- **Int4 packing** — pack fake-quant weights into compact `uint8` shards for deployment smoke tests

Core numerics (weight quantizer, Hessian Cholesky, GPTQ / GPTAQ error feedback, ReQuant coordinate descent) are ported from the reference implementation and verified bit-identical in `tests/test_kernel_equivalence.py`.

**Quantization results:** [Qwen3.5 / Qwen3.8 results (2026-11-03)](docs/quantization_results.md), including PPL, 10-task accuracy, evaluation settings, and [archived source records](docs/results/2026-11-03/README.md).

---

## Method overview

PTQ in AutoQuant is a **two-stage** pipeline when ReQuant is enabled:

| Stage | What happens | Scale | Weights |
| --- | --- | --- | --- |
| **Phase-1** (RTN / GPTQ / GPTAQ) | Per-channel quant params + initial fake-quant | Clip-based scale search when `--clip-scale-search` / `quant.clip_scale_search` (default on; [QuaRot](https://arxiv.org/abs/2404.00456)-style) | RTN: round-to-nearest; GPTQ-family: greedy column-wise |
| **Phase-2** (**ReQuant**, optional) | Coordinate descent on the **fixed** int grid | **Fixed** from phase-1 | Search integer codes `W_int` with Hessian `H` and, with `mismatch: paired`, the paired-input statistic `dXXT` |

ReQuant reuses phase-1 scales/zero-points and only refines **integer weight codes** — it does not re-search scale. See the ReQuant repository for the full objective and acceptance rule.

Two descent orders share that objective (`quant.requant.strategy`): `cyclic` (default) sweeps the columns `num_sweeps` times; `parallel_greedy` evaluates every coordinate's best integer step in closed form, applies the best move of every output channel at once (channels are independent), updates the gradient incrementally, and stops when no channel has an acceptable move (`num_sweeps * in_features` steps at most). `scripts/bench_requant_strategies.py` compares them.

**Phase-2 objective and activation mismatch** (`quant.requant.mismatch`, `--requant-mismatch`). Later layers of a quantized model read inputs `U` that differ from the full-precision inputs `X` (upstream weight error and, below 16 activation bits, activation quantization). With `n` calibration tokens ReQuant keeps

```
H = (2/n) U Uᵀ        C = dXXT = (2/n) (X − U) Uᵀ
G = (W − Q) H + β_eff · W C
L_β(Q) = (2/n) ‖ W [U + β_eff (X − U)] − Q U ‖²
```

and scores every integer move against `L_β`. `β_eff = 0` is the shared-input objective (target `W U`), `β_eff = 1` the full reference output (target `W X`).

| `mismatch` | Dense linears, shared expert | Routed MoE experts |
| --- | --- | --- |
| `paired` (default) | `β_eff = requant.beta` | `β_eff = 0` (H-only) |
| `none` | `β_eff = 0` (H-only) | `β_eff = 0` (H-only) |

- **One policy for every initialiser.** RTN, GPTQ and GPTAQ + ReQuant collect `C` and use it in Phase-2 the same way. GPTAQ's Phase-1 strength `alpha` and Phase-2 `beta` are independent and never forced to match: Phase-2 receives the original weight, the undamped `H` and the raw `C`, so its score depends on the current codes only, not on how Phase-1 reached them.
- **`beta` defaults to 0.25** on the CLI, in YAML and in Python (`auto_quant.config.DEFAULT_REQUANT_BETA`). Full correction (`beta: 1`) fits the calibration set's mismatch and can overfit it; `beta: 0` is honoured and collects no statistic. YAML / Python configs that omitted `beta` used 0.3 before; set `beta: 0.3` to keep that value.
- **What is guaranteed.** For fixed statistics `H`, `C` and the original weight `W`, each accepted move lowers the objective that is scored, `L_β` (plus `lambda_anchor · ‖Q − Q_start‖²` when an anchor is set), up to floating-point rounding. Only `β_eff = 1` without an anchor makes that the full reference-output loss. For other `beta` a move can lower `L_β` and raise the full reference-output loss, and `alpha = beta` does not change that (unit grid, `w = 1`, `X = 2`, `U = 1`, code 2, `beta = 0.25`: moving to code 1 takes `L_β` from 1.125 to 0.125 and the full reference loss from 0 to 2). Nothing here is a held-out guarantee.
- **Acceptance margin** (`quant.requant.min_gain_eps`, default 0.2; `quant.requant.threshold`, `--requant-threshold surrogate|exact`). A move on row `i` is accepted when it lowers the row's objective by more than `min_gain_eps × L_i / d` (`d` input channels). Two definitions of `L_i`, with `e = w − q`:
  - `surrogate` (default, the historical rule): `L_i = max(S_i, 1e-12)`, `S_i = e H eᵀ + 2β e (wC)ᵀ`, the part of the row loss that depends on the codes. `S_i` can be zero or negative on a paired linear; the margin then vanishes and every strict decrease is accepted.
  - `exact`: `L_i = S_i + K_i` with `K_i = β² (2/n) Σ_t [w (X_t − U_t)]²`, so `L_i` is the complete nonnegative row loss `(2/n) ‖w[U + β(X − U)] − qU‖²`. `K_i` is not a function of `H` and `C` (inputs `X = [3.4, 0]` and `X = [3.4, 4]` against `U = [1, 0]` give the same `H` and `C` and row losses 0.36 and 1.36 at `w = q = 1`, `β = 0.25`), so it is accumulated per output row in the statistics pass that already holds `X` and `U`: one `[out]` vector per paired linear, merged across ranks like `H`, no extra forward and no extra `d × d` matrix.

  Both rules descend the same `L_β`; they differ only in which decreases count as worth taking. `exact` accepts a subset of what `surrogate` accepts at the same state (unit grid, `w = q = 1`, `U = [1, 0]`, `X = [3.04, 0]`, `β = 0.25`, `min_gain_eps = 0.2`: the step to code 2 lowers the row loss from 0.2601 to 0.2401; `surrogate` accepts it, `exact` requires more than 0.05202 and keeps code 1). With an anchor, both rules add `lambda_anchor · ‖q − q_start‖²` to `L_i`, as the scored objective does. With `min_gain_eps: 0`, on H-only linears (routed experts, `mismatch: none`, `beta: 0`) and for the joint Q/K solver the two are the same rule and no row statistic is collected. `surrogate` stays the default: existing runs, presets and resume fingerprints are unchanged, and neither rule has been shown to give better perplexity. A run records the rule in effect in `run_summary.json` (`requant.threshold`, `requant.requested_threshold`, `requant.min_gain_eps`).
- **Weights stored in `bfloat16` / `float16`.** Phase-2 solves in `float32`, but a refined linear is written in the model's weight dtype. When that dtype is coarser than the solve, a code's stored value is `stored((z − zero) · scale)`, not an exact multiple of the scale, and the difference between two codes is not `k · scale`. Phase-2 then keeps `Q` as stored, decodes every candidate the way it will be written, and scores and applies its actual displacement `δ = stored(q_new) − stored(q_old)` (`ΔL = δ² H_jj − 2 δ G_ij`, `G_i ← G_i − δ H_j`). The tracked loss is the loss of the weights that end up in the checkpoint, and accepted moves lower it. Earlier versions scored the ideal step and could accept a move that raised the stored row loss (a full-rank `bfloat16` case went from 0.5703125 to 0.71484375, +2.74% row loss). `float32` (and `float64`) weights use the uniform-step arithmetic unchanged, bit for bit. Checkpoints of a refining `bfloat16` / `float16` run written before this change are refused on resume, see [Resume from checkpoint](#resume-from-checkpoint).
- **`num_sweeps: 0`.** `--requant` with zero sweeps runs no Phase-2. With RTN it is plain RTN (no block forward at all). With GPTQ / GPTAQ at `a_bits < 16` it still calibrates Phase-1 on the activation-quantized stream (`calib_act_quant: auto`), which plain GPTQ / GPTAQ (no `--requant`) does not. To measure what Phase-2 adds at low activation bits, compare `num_sweeps: 0` with `num_sweeps: N` under `--requant` (Phase-1 calibration held fixed), not `--requant` against its absence.
- **Input channels without evidence.** Phase-2 scores against the statistics as collected and the original weight; Phase-1's stabilization (unit diagonal, zeroed weight column and damping for a channel whose quantized-stream input is zero on every token) stays in Phase-1's working buffers. Such a channel `j` has `H[j, ·] = 0` and `C[·, j] = 0`, so no move on it changes `L_β` and its Phase-1 codes are kept (RTN: the rounded weight; GPTQ / GPTAQ: the code Phase-1 wrote). Its reference input can still be nonzero (`C[j, ·] ≠ 0`, e.g. an activation that 4-bit quantization rounds to zero), and `W[:, j] · C[j, ·]` then belongs to the target of every other column. Earlier versions cleared `W[:, j]` before Phase-2, which dropped that term and could accept moves that raise `L_β`; RTN + ReQuant also zeroed the column's weights.
- **Unobserved routed experts are not refined.** An expert that received no calibration token on any rank (global token count 0 after the cross-rank merge) keeps its Phase-1 weights, scales, zero points and group indices exactly; the block log reports it as `skipped (no calibration token on any rank)`, apart from the H-only solves. A rank without local tokens still takes part when another rank has some, and an empty input batch adds nothing to the statistics. Earlier versions of RTN + ReQuant set such an expert's weights to zero. (GPTQ / GPTAQ already left it at RTN of the original weight; that is unchanged.)
- **Asymmetric grids with `group_size > 0` differ between drivers, on purpose.** RTN fits each column group's own min / max, so a group of one sign gets a range that excludes zero and a zero point outside `[0, 2^bits − 1]`; GPTQ / GPTAQ fit a range that contains zero. Phase-2 keeps whichever grid Phase-1 fitted and only moves codes inside `[0, 2^bits − 1]`. The int4 exporter stores zero points that are integers in 0–255 as `uint8` and any other (a negative one, for instance) as `float32`, and refuses to pack a linear whose codes, scale and zero point do not reproduce its weight, so both conventions export. Neither is changed: doing so would alter the results of existing runs.
- **No regularizer by default.** `lambda_anchor` is 0 in every preset and in the paper experiments. A nonzero value is an optional GPTQ / GPTAQ + ReQuant setting (`quant.requant.lambda_anchor`, `--requant-lambda-anchor`); RTN + ReQuant has no anchor and refuses a nonzero value before touching the model.
- **Calibration order.** A projection's quantized-stream statistics are collected after every projection that feeds it reached its final weights. GPTQ / GPTAQ (with or without ReQuant) solve a block's groups in forward dependency order, not in module registration order: Qwen3.5 registers `linear_attn.out_proj` before the `in_proj_*` it reads, and used to be solved on the inputs of unquantized predecessors. RTN + ReQuant keeps its historical schedule by default (`quant.requant.rtn_calibration_schedule: single_pass`: one collection on the RTN block); `dependency_aware` refines one dependency stage at a time and replays the block before each stage. Either way Phase-2 descends `L_β` only; the order does not control the block's output error (see [docs/calibration_order.md](docs/calibration_order.md)).
- **Routed experts are H-only** in both phases, in both modes: the reference and quantized streams route different token subsets to an expert, so its inputs cannot be paired (they are never paired by position). The run log counts `paired` / `h_only` / `routed_h_only` Phase-2 jobs per block; an eligible linear that loses its statistic raises instead of falling back.
- **Calibration at low activation bits** (`quant.requant.calib_act_quant`, `--requant-calib-act-quant auto|on|off`). With ReQuant and `a_bits < 16` the quantized calibration stream is activation-quantized (default), so `U` is the input the weight sees when deployed; the reference stream never is. `off` calibrates on unquantized activations. At `a_bits: 16` the switch is an exact no-op. Evaluation always uses `a_bits`.
- **Cost.** RTN + ReQuant with `paired` runs one extra block forward per block (reference stream; 3 forwards instead of 2) and keeps a second activation bank. Reference inputs are streamed, one batch alive at a time; under `expert_parallel_solve` they are cached per block instead (`AUTOQUANT_RTN_REFERENCE=cache` forces that, with identical results). `none` or `beta: 0` runs no reference forward and keeps no reference bank. GPTQ + ReQuant already paid this; GPTAQ + ReQuant collects `C` for Phase-1 anyway, unless `alpha` is 0: with `alpha = 0`, `β_eff = 0` and no joint Q/K refinement nothing reads the reference stream, and it is neither captured nor banked (`alpha ≠ 0` keeps Phase-1's correction whatever `beta` is).
- **Paired means aligned.** A reference-input cache that is shorter or longer than the quantized statistics forwards, or whose token count differs for a batch, is rejected before the affected solve (no fallback to H-only, no silent truncation). Activation-quant settings are validated before any wrapper is installed, and a failure while a block is being opened removes the wrappers it installed.

Reproducing runs made before `requant.mismatch` existed (other settings are refused with an explanation; resuming their checkpoints additionally needs the acknowledgement described under [Resume from checkpoint](#resume-from-checkpoint), because they predate the statistics fix above):

| Earlier run | Settings that reproduce it |
| --- | --- |
| RTN + ReQuant, any `a_bits` | `mismatch: none`, `calib_act_quant: false` (it was H-only and calibrated without activation quant) |
| GPTAQ + ReQuant | `mismatch: none` (its Phase-2 was H-only) |
| GPTQ + ReQuant | `mismatch: paired` with the `beta` it used (0.3 if a YAML / Python config omitted it, 0.25 from CLI flags alone) |
| ReQuant disabled | unchanged |

`scripts/ablate_rtn_w4a4_mismatch.py` separates the two RTN W4A4 factors (calibration activation-quant on / off × mismatch correction on / off, all evaluated at A4) on the CPU toy fixture, under a fixed-prefix local protocol and end to end, with A16 controls, a `beta` sweep, and the same four arms under the three acceptance margins (`surrogate`, `exact`, `min_gain_eps: 0`); `--weight-dtype bfloat16` runs it on low-precision weights. Its numbers are reconstruction errors of a random toy model, not perplexity.

`scripts/study_requant_target_and_margin.py` runs matched Phase-2 arms on sampled query-projection rows of a local Qwen3 checkpoint behind a frozen W4 RTN prefix: target (`beta` 0 / 0.25 / 1) × search rule (`cyclic` / `parallel_greedy`) × margin (zero / `surrogate` / `exact`), from one GPTQ and one RTN start per block and calibration draw. `beta: 0` is a shared-input, CDQuant-style objective solved by AutoQuant's kernels, not a reproduction of published CDQuant. It reports local reconstruction errors only.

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
- `num_sweeps`, `num_candidates`, `beta`, `min_gain_eps`, `lambda_anchor`, `strategy` apply only to the other linears. The joint solver accepts a move only when it strictly decreases its objective.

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
- The quantization settings must compute the same thing, not be spelled the same way: configurations whose effective Phase-2 objective and remaining settings agree resume each other (`mismatch: none` with any `beta` and `mismatch: paired` with `beta: 0` are both H-only). Anything that changes the computation is refused, with the two objectives named
- **ReQuant checkpoints written before the Phase-2 statistics fix** (identity without `phase2_statistics`) are refused when refinement is enabled: their committed layers may contain a refined layer with a zero input channel or an erased unobserved expert, and would be mixed with corrected layers. Restart from block 0 (remove `layers/`, `activations/` and `checkpoint_manifest.json`), or, if you know no committed layer was affected, set `AUTOQUANT_RESUME_PRE_PHASE2_FIX=1` to continue (a warning is logged; committed layers are kept as they are). Runs without `--requant` resume as before
- **GPTQ / GPTAQ checkpoints of Qwen3.5 (linear-attention) models written before the calibration order was recorded** (identity without `calibration_order`) are refused, with or without ReQuant: their committed layers solved `linear_attn.out_proj` before its input projections. Start from an empty checkpoint directory. Models whose registration order already is a dependency order (Llama, dense Qwen3) and RTN runs with the default schedule resume as before; RTN `dependency_aware` and `single_pass` checkpoints do not continue each other.
- **Refining `bfloat16` / `float16` checkpoints written before Phase-2 scored stored weights** (identity without `phase2_stored_weights`) are refused: their committed layers were refined against ideal-step scores and would be mixed with layers refined against stored weights. Restart from block 0, or set `AUTOQUANT_RESUME_PRE_STORED_WEIGHT_FIX=1` to continue with the committed layers as they are (a warning is logged). `float32` runs and runs without refinement are not affected
- The source checkpoint is identified by content, once per run: each safetensors shard's size, header and a strided data sample (about 1 MiB read per shard), plus `config.json` and the shard index. Replacing the weights at the same path (even keeping the modification time) stops the resume before anything is adopted or pruned; a byte-identical copy at another path (e.g. node-local disks) resumes. Checkpoints from the previous release (run identity v1, no source fingerprint) still resume, with a warning naming the fields that could not be checked
- Activation files are pruned only after a commit or an agreed resume: the newest `AUTOQUANT_ACT_KEEP` committed generations are kept (minimum 2 under data parallelism), together with nothing else of this rank (older or uncommitted boundaries, stale temporary files); other ranks' and unrelated files are untouched
- Activation banks are written and restored through a host staging buffer of `AUTOQUANT_ACT_STAGE_BYTES` (no full host copy of a GPU bank, no full materialization on restore); committed files are flushed to stable storage unless `AUTOQUANT_CKPT_FSYNC=0`
- Committed blocks' quantizers are served from their layer files, so host memory holds only the block being solved; the run's returned mapping loads them on access
- Directories written before manifests (`activations/layer_{N}_inps_rank{R}.pt`, no manifest) still resume: boundaries are found by filename, validated the same way, and adopted into a new manifest (with a warning). Adopted boundaries are marked `legacy` and accept only token-less legacy files, so an interruption after adoption resumes from the same boundary again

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
| `--requant-mismatch` | `paired` | Phase-2 reference for RTN, GPTQ and GPTAQ alike. `paired`: dense linears and the shared expert target `W[U + beta (X − U)]`, routed experts stay H-only. `none`: H-only everywhere (YAML: `quant.requant.mismatch`) |
| `--requant-beta` | `0.25` | Weight of the paired-input correction (0: shared-input target, 1: full reference output). Same default in YAML / Python (`quant.requant.beta`; 0.3 before when omitted there). Independent of `--alpha` |
| `--requant-calib-act-quant` | `auto` | `auto` / `on`: with `--a-bits < 16` the quantized calibration stream of a `--requant` run is activation-quantized; `off`: it is not (YAML: `quant.requant.calib_act_quant: null/true/false`). Evaluation is unaffected |
| `--a-bits` | `16` | Activation bits at evaluation (16 = off); also the calibration activation bits of a `--requant` run, see above |
| `--a-asym` / `--no-a-asym` | on | Asymmetric / symmetric activation quantization (YAML: `quant.a_asym`) |
| `--a-groupsize` | `-1` | Activation features per quantization group: `-1` one range per token, `N > 0` one range per token and group of `N` consecutive features (the last group may be shorter). Used identically at calibration and evaluation (YAML: `quant.a_groupsize`) |
| `--damp-percent` / `--block-size` | `0.01` / `128` | GPTQ / GPTAQ Hessian damping and lazy-update block (YAML: `quant.damp_percent`, `quant.block_size`) |
| `--static-groups` / `--no-static-groups` | off | GPTQ / GPTAQ: fix group quantizer parameters before error feedback (YAML: `quant.static_groups`) |
| `--ignore-layers` | none | Linear names (substring match) left in full precision (YAML: `quant.ignore_layers`) |
| `--alpha` | `0.25` | GPTAQ phase-1 correction strength (not used by phase 2). Saved to and read from YAML as `quant.alpha`; 0 is honoured |
| `--requant-min-gain-eps` | `0.2` | Relative acceptance margin of Phase-2 (YAML: `quant.requant.min_gain_eps`); 0 accepts every strict decrease |
| `--requant-threshold` | `surrogate` | Loss the margin is relative to: `surrogate` (code-dependent part of the row loss, historical) or `exact` (complete row loss `L_β`; collects one value per output row of each paired linear). YAML: `quant.requant.threshold` |
| `--requant-rtn-calibration-schedule` | `single_pass` | RTN + ReQuant only: when a block's quantized-stream statistics are collected. `single_pass` (historical): once, on the RTN block. `dependency_aware`: per dependency stage, after the stages that feed it were refined and written back (one set of block forwards per stage). YAML: `quant.requant.rtn_calibration_schedule`. Refused with GPTQ / GPTAQ, which always calibrate in dependency order |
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
| `AUTOQUANT_RESUME_PRE_STORED_WEIGHT_FIX` | unset | `1`: resume a refining `bfloat16` / `float16` checkpoint written before Phase-2 scored stored weights (committed layers are kept as they are) |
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
    # mismatch: paired            # default; none = H-only (RTN + ReQuant before this option)
    # beta: 0.25                  # default; weight of the paired-input correction (0..1)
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
- **Routed experts:** ReQuant uses **H-only** (no `dXXT`) because FP and quant passes see different token subsets; with `requant.mismatch: paired` the shared expert and every dense linear use `dXXT`.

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

# ReQuant Phase-2 objective: one mismatch policy for RTN / GPTQ / GPTAQ, alpha vs beta,
# calibration activation-quant, configuration paths, resume identity, two ranks (CPU)
PYTHONPATH=$PWD python -m pytest tests/test_requant_mismatch_policy.py -q
# Phase-2 statistics: zero input channels, unobserved routed experts (1 and 2 ranks), paired-cache
# alignment, activation-quant validation, configuration round trips, resume across the fix (CPU)
PYTHONPATH=$PWD:$PWD/tests python -m pytest tests/test_requant_phase2_correctness.py -q
# Calibration order: dependency order of GPTQ / GPTAQ, the RTN statistics schedules, residual
# diagnostics, resume identity, two ranks (CPU; NCCL when two CUDA devices are available)
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q tests/test_calibration_dependency.py \
  tests/test_gptq_dependency_order.py tests/test_rtn_calibration_schedule.py \
  tests/test_residual_diagnostics.py tests/test_calibration_order_resume.py \
  tests/test_calibration_order_distributed.py
# RTN W4A4: calibration activation-quant x mismatch correction (toy fixture, CPU)
PYTHONPATH=$PWD python scripts/ablate_rtn_w4a4_mismatch.py --seeds 10 --out /tmp/rtn_w4a4_ablation.json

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
- `rtn_calibration_schedule: dependency_aware` replays the block once per dependency stage (about four times the statistics forwards of `single_pass`); it removes stale projection inputs, not the residual-stream cross term, and is not a perplexity guarantee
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
