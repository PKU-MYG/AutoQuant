# Calibration order: which inputs a projection is calibrated on

Block-wise calibration quantizes the projections of a decoder block one group
at a time. A projection's quantized-stream ("student") statistics are valid
when every projection that feeds it has reached its final weights before they
are collected: nothing upstream changes afterwards, so the input the
statistics were collected on is the input the projection receives in the
finished block. This page describes the collection order every run uses, how
it maps to the GPTAQ reference loop, the targets ReQuant refines
against, and what the order does and does not guarantee.

No option selects another order. `requant.rtn_calibration_schedule` /
`--requant-rtn-calibration-schedule` were removed together with the ReQuant
option `requant.beta` / `--requant-beta` (Phase-2 now compensates 0.5 of the
mismatch unless `requant.compensation` says otherwise). A config, YAML file, namespace or command line that still carries one of them is refused
with a message that says what to do (remove the option).

## What was wrong

**GPTQ / GPTAQ (with or without ReQuant).** The groups of a block were solved
in the order `named_modules()` yields them. That is the order modules were
*registered* in, not the order the forward runs them in. In `transformers`
5.8.1 `Qwen3_5MoeGatedDeltaNet` registers `linear_attn.out_proj` before
`in_proj_qkv`, `in_proj_z`, `in_proj_b` and `in_proj_a`, while its forward
runs the four input projections first. `out_proj` was therefore solved on the
inputs its *unquantized* predecessors produce, and the four input projections
were quantized afterwards. Only models with such a registration are affected
(Qwen3.5 linear-attention blocks); for Llama and dense Qwen3 the two orders
coincide.

**RTN + ReQuant.** The block was rounded to nearest, one set of forwards
through the rounded block collected every projection's statistics, then all
projections were refined. A projection that reads another one's output
(`o_proj`, `out_proj`, `down_proj`, and the MLP's `gate_proj` / `up_proj`,
which read what the attention wrote) was refined on the inputs its
*unrefined* predecessors produce. That block-wide collection (`single_pass`)
no longer exists: RTN + ReQuant always collects one dependency stage at a
time (what `dependency_aware` selected).

## Dependency order (`auto_quant/modeling/dependency.py`)

Two things replace the registration order.

1. **A declared structure.** A projection belongs to a *branch* (the module
   that owns it) and either reads the branch input (`in`: attention
   `q_proj` / `k_proj` / `v_proj`, `in_proj_*`; MLP `gate_proj` / `up_proj`)
   or what the branch's `in` projections produced (`out`: `o_proj`,
   `out_proj`, `down_proj`). The experts of one MoE, routed and shared, are
   parallel branches: they read the same MoE input and never each other's
   output.
   - `ModelAnalyzer.get_sequential_groups` returns the shared-input groups
     with every group behind the groups declared to feed it (a stable
     topological order: groups without a declared dependency keep their
     relative order, and a list that is already consistent is returned
     unchanged). `get_registration_groups` returns the previous order.
   - `dependency_stages` splits the ordered groups into stages whose members
     cannot feed each other. A standard block has four: attention readers,
     attention writer, every `gate_proj` / `up_proj` (dense, shared, routed),
     every `down_proj`.
   - Shared-input grouping is a separate question from ordering. Two
     projections share statistics only when they read the same activation
     (`q/k/v` of one attention, `gate/up` of one MLP or expert). Equal shapes
     do not make a group: experts of the same size are never grouped.
2. **A check against the forward that actually runs**
   (`ForwardOrderWitness`). During the first statistics forward of a step,
   hooks record the order in which the collected projections and the ones
   still to be solved are called. If a pending projection ran before a
   collected one that it may feed, the run stops with a
   `CalibrationOrderError` naming both. A model whose projections the
   declaration does not know, registered against its forward order, is
   refused instead of being calibrated on stale inputs.
   `AUTOQUANT_FORWARD_ORDER_CHECK=0` disables the check.

Skipped projections (`lm_head`, router / gate linears, `ignore_layers`) stay
full precision, are not waited for, and still shape the inputs of what they
feed.

## GPTQ / GPTAQ

The groups are solved in dependency order, whether ReQuant is enabled or not:
statistics, Phase-1 solve, Phase-2 refinement, write-back and (expert-parallel
solve) cross-rank synchronization of a group all finish before the statistics
of the next group are collected. The teacher stream is untouched: reference
inputs are captured from the original weights on the incoming reference
states, once per block.

This changes the result of every GPTQ-family run on a model whose dependency
order differs from its registration order, plain GPTQ included, and of no
other run.

With ReQuant, Phase-2 of the GPTQ family uses the targets of RTN + ReQuant
(`requant.mismatch: paired`): the paired reference output `W X` for a
projection inside a branch, the residual sum below for one that writes the
residual stream; `mismatch: none` refines against `W U`. A paired solve fits
`W U + 0.5 (T - W U)`: `requant.compensation` (default 0.5) applies to every
target. The residual states of the reference stream are recorded in the one
teacher forward per block that also captures the reference inputs. A gated
shared expert's `down_proj` is solved last, behind the routed experts whose
sum its target subtracts. Up to 23 December 2026 the GPTQ family refined
residual writers against `W X`; `requant.reference_scope: paired` still does.

## RTN + ReQuant: staged collection

RTN fixes the grid and the starting codes of the whole block. ReQuant then
refines the block one dependency stage at a time. Per stage:

1. replay the block from the block's incoming reference state with the
   original weights (one streamed reference forward per batch, or a cached
   one) to read the reference inputs / residual states this stage needs;
2. replay the block from the block's incoming quantized state with the
   weights committed so far and collect the statistics of this stage only;
3. solve this stage, write the stored weights back, synchronise ranks.

Only after the last stage is the block run once more to advance the quantized
activation bank; the reference bank advances once as well. Stages are built
from actual dependencies (the shared group builder
`ModelAnalyzer.get_sequential_groups`), never from module registration order.
Siblings that read the same unchanged tensor share one pass.

This applies whenever RTN + ReQuant refines. Without refinement (plain RTN,
`num_sweeps: 0`) no block forward runs. `run_summary.json` records the order
and the targets under `requant_objective` (`calibration_order`, `targets`).
The objective, the row solver, the candidate radius, the acceptance threshold
and stored-weight scoring are described in the README.

### Stages per block type

| block | stages |
| --- | --- |
| dense block (Llama, Qwen3) | `[q, k, v]` -> `[o_proj]` -> `[gate, up]` -> `[down_proj]` |
| Qwen3.5 full attention | the same attention stages |
| Qwen3.5 linear attention (GatedDeltaNet) | `[in_proj_qkv, in_proj_z, in_proj_b, in_proj_a]` -> `[out_proj]`, replayed through the native forward (convolution, recurrence, gates, normalisation) with fresh state every time |
| sparse-MoE MLP | expert `gate/up` projections (+ shared expert's) -> routed `down_proj` -> shared expert `down_proj` last (its target subtracts the committed routed sum) |

A dense block has 4 stages, a block with a sparse-MoE MLP 5. Groups that hold
no quantized linear are not refined and nothing waits for them. Independent
experts are collected and solved together within a stage: a stage costs one
set of block forwards, not one per expert. The per-block log line reports the
number of dependency stages.

### Mapping to the GPTAQ reference loop

This is the collection order of the GPTAQ reference loop
([`fake_quant/gptaq_utils.py`, `gptaq_fwrd`](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L192-L266)):

| GPTAQ reference loop | RTN + ReQuant |
| --- | --- |
| one clean teacher traversal per layer | the reference stream runs the block with the original weights and activation quantization off, from the block's incoming reference state |
| for each sequential group: replay the layer from the same incoming student activations with the weights updated so far | for each dependency stage: replay the block from the block's incoming quantized state with the weights committed so far |
| statistics on the group's input | the statistics of this stage only |
| solve, write back | solve this stage, write the stored weights back, synchronise ranks |
| next group | next stage |
| the layer output is propagated once at the end | the block is run once more after the last stage to advance the quantized activation bank |

Differences kept on purpose:

- ReQuant starts from RTN codes on a fixed grid and refines with its discrete
  row solver; GPTAQ runs its column-wise OBS update.
- The teacher may be replayed per stage in streamed mode instead of caching
  every clean input.

### Teacher and student streams

- every reference forward uses the block's incoming reference states and the
  original weights, with activation quantization off;
- every statistics replay starts from the same incoming quantized states, and
  no statistics replay writes to the quantized bank;
- the quantized bank advances once per block, after the last stage; the
  reference bank advances once per block (`AUTOQUANT_RTN_REFERENCE=stream`:
  one reference replay per stage that needs the reference, the last of which
  writes its outputs back, or one plain reference forward when no stage needs
  it; `cache`, used with expert-parallel solve: the reference inputs and
  residual states are captured once, before RTN). Both modes give the same
  statistics. Direction-aware compensation and cross-layer validation replay
  the reference themselves and always stream it;
- with `mismatch: none` no reference forward runs and no reference bank
  exists.

Routed experts stay H-only, an expert without a calibration token on any
rank keeps its RTN weights and grid, a rank without local tokens for an
expert still takes part when another rank has some, and an eligible paired
projection without reference inputs raises.

### Residual-sum targets

For one linear with original weight `W` (`[out, in]`), stored quantized
weight `Q`, `n` calibration tokens and `k = 2/n`, every refined output row
`i` descends

```
L_i(Q) = k * || T_i - q_i D ||^2
```

where `D` (`[in, tokens]`) are the inputs the quantized stream gives this
linear once every projection that feeds it holds its final (committed,
stored) weights, and `T` is the target:

| Where the linear sits | Features `D` | Target `T` |
| --- | --- | --- |
| inside a branch (q/k/v, `in_proj_*`, gate/up, ...) with `mismatch: paired` | fresh quantized-stream input `U` | paired reference output `W X` (`X`: the reference stream's input of the same tokens) |
| attention output writing the residual stream (`self_attn.o_proj`, `linear_attn.out_proj`) | fresh input of the projection | `r - h_hat`: reference state after the attention addition minus the quantized stream's block input |
| dense MLP output (`mlp.down_proj`) | fresh `act(gate(x)) * up(x)` | `y - r_hat`: reference block output minus the quantized stream's post-attention state |
| shared expert of a sparse-MoE block (`mlp.shared_expert.down_proj`) | `V * g_hat` (its input times the quantized stream's sigmoid gate) | `y - r_hat - Z_hat` (`Z_hat`: the quantized stream's routed-expert sum, copied before the gated shared output is added to it in place); a fixed bias `b` is subtracted once as `g_hat * b` |
| routed experts | shared inputs | `W U` (H-only: the two streams route different tokens to an expert, so its inputs cannot be paired) |
| any linear with `mismatch: none` | shared inputs | `W U` (H-only) |

`hat` marks the quantized (student) stream; un-hatted states are the
reference (teacher: original weights, activation quantization off). Stored
BF16 states are cast to FP32 before the subtraction. In exact arithmetic `L`
at a residual writer is `k * ||reference post-addition state - quantized
post-addition state||^2`, so descending it lowers the error of the residual
stream itself, including the error the block inherited; no skip term is
subtracted twice.

A projection is treated as a residual writer only after one forward of the
block confirms it: `end = start (+ Z) + gate * output` must be reproduced
within a relative tolerance of 1e-3 (`PROBE_TOLERANCE` in
`auto_quant/calibration/residual_targets.py`). Otherwise a warning is logged
and the projection keeps the paired target `W X`. The per-block log line
lists the residual targets in use (`name -> target`).

Statistics (`auto_quant/kernels/hessian.py`), all token-normalised with
`k = 2/n`:

```
H      = k D D^T                      ([in, in])
cross  = k (T - W D) D^T              ([out, in])   residual writers (`accumulate_target_`)
dXXT   = k (X - U) U^T                ([in, in])    paired linears (cross = W @ dXXT)
energy = k ||(T - W D)_i||^2 per row  ([out])       the move-independent part of L_i
```

With `e = W - Q`: `L_i = e_i H e_i^T + 2 e_i . cross_i + energy_i` and the
half gradient is `G = e H + cross = k (T - Q D) D^T`.

## What the order guarantees, and what it does not

For fixed statistics Phase-2 descends the row objective it is given, `L_i`.

- Every projection is refined on the inputs its committed predecessors
  produce, which are its inputs in the finished block. On the calibration
  set there is no *reversal*: no later refinement changes the inputs an
  objective was descended on. This holds for RTN + ReQuant and for the GPTQ
  family.
- With `mismatch: paired`, a verified residual writer is refined against the
  residual sum, so its objective is the error of the residual stream after
  the addition (see above).
- A projection refined against its paired output `W X` (a projection inside
  a branch; with `reference_scope: paired` every non-routed projection; a
  residual writer the probe did not confirm) controls the error of its own
  output, not of the block's **output**. With `e` the error of the incoming states and
  `d` the error of the block's increment,

  ```
  ‖e + d_after‖² − ‖e + d_before‖² = ‖d_after‖² − ‖d_before‖² + 2⟨e, d_after − d_before⟩
  ```

  so such a refinement can make the increment more accurate and the output
  less accurate.
- Nothing here is a held-out guarantee or a statement about perplexity.

## Resume

Run identities are version 8. They carry `calibration_order` and, for a run
with ReQuant, `requant_objective` with the Phase-2 `targets`, the
`compensation` of a paired objective and `min_gain_eps`, so runs that differ in
the order, the targets, the compensation or the margin never resume each other.

| run | `calibration_order` | `requant_objective.targets` with `mismatch: paired` |
| --- | --- | --- |
| RTN + ReQuant (refinement on) | `rtn_dependency_stages` | `branch:paired_output,residual_writer:residual_sum,routed_expert:shared_input` |
| GPTQ / GPTAQ, dependency order ≠ registration order (Qwen3.5 linear attention) | `dependency` | the same with ReQuant; with `reference_scope: paired` `branch:paired_output,residual_writer:paired_output,routed_expert:shared_input` |
| GPTQ / GPTAQ, orders coincide (Llama, dense Qwen3) | `null` | as above |
| GPTQ / GPTAQ + ReQuant, `reference_scope` `writers`, `writers_stream` or `stream_and_readers`, gated shared expert | `dependency_shared_writer_last` | the scope is recorded with the experimental options |
| plain RTN, or `num_sweeps: 0` | `null` | none |

With `mismatch: none`, `targets` is `null`.

- A checkpoint directory whose manifest records a run identity below version 7
  is refused, for every algorithm, with an explanation: its
  configuration fingerprint covers the removed `requant.beta`, and where it
  refined it did so under an objective that no longer exists (a
  coefficient-weighted paired target, block-wide RTN statistics). Start from
  an empty checkpoint directory. The refusal has no override.
- A version-7 directory (the coefficient-free commits, up to `203ebe7`) that
  refined paired linears fitted them to the full reference targets. A run with
  `requant.compensation: 1` and `requant.arithmetic: historical` computes the
  same and continues it, under the identity the directory has; every other
  run is refused. A version-7 run that never read a reference target
  (`mismatch: none`, or no ReQuant) resumes without an option.
- A checkpoint directory that records no run identity at all is refused by a
  run whose `calibration_order` is not `null` and by any run that refines
  with ReQuant (nothing tells which order or objective wrote it). A run that
  does neither still resumes such a directory, with a warning.
- A GPTQ / GPTAQ + ReQuant directory written up to 23 December 2026 with
  `mismatch: paired` refined its residual writers against `W X`: a run with
  `requant.reference_scope: paired` continues it, the default is refused and
  names that option.
- For GPTQ / GPTAQ the order is derived from the model after `ignore_layers`:
  a configuration that skips every reordered projection records `null`.

## Cost

Per block, RTN + ReQuant runs:

- one statistics replay per stage (4 stages on dense blocks, 5 on sparse-MoE
  blocks);
- with `mismatch: paired`, one reference replay per stage that pairs
  anything (on sparse-MoE blocks one stage, routed `down_proj`, needs none)
  in streamed mode, or one reference pass before RTN in cached mode;
- with `mismatch: paired`, one probe forward of one batch;
- the final replay that advances the quantized activation bank.

`mismatch: paired` keeps a second activation bank. In cached mode it also keeps,
for the block being solved, the reference inputs of every group that reads them
(on a dense block `q/k/v` and `gate/up`) and the two reference residual sums:
four more banks, 34 GB for Qwen3-8B with 512 windows of 2,048 tokens. That
buys one reference forward per block instead of one per stage and one for the
token-energy medians. On one RTX 4090 that was no faster (Qwen3-8B: 61 to 67 s
per layer, against 55 to 63 s streamed): filling and reading the banks takes as
long as the forwards it saves. `mismatch: none` runs no reference forward and no probe,
and keeps no reference bank.

## Tests

```bash
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q \
  tests/test_calibration_dependency.py tests/test_gptq_dependency_order.py \
  tests/test_rtn_calibration_schedule.py tests/test_calibration_order_resume.py \
  tests/test_calibration_order_distributed.py
```

The references in these tests do not use the calibration driver: activations
come from plain hooks on whole-model forwards and statistics are accumulated
per linear in execution order. The production runs must match the references
bit for bit, and the statistics they solved with must equal the closed forms
in float64. The block-wide collection of earlier releases is rebuilt in
`tests/test_rtn_calibration_schedule.py` as a negative control only.
