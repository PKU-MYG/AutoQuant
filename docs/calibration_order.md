# Calibration order: which inputs a projection is calibrated on

Block-wise calibration quantizes the projections of a decoder block one group
at a time. A projection's quantized-stream ("student") statistics are valid
when every projection that feeds it has reached its final weights before they
are collected: nothing upstream changes afterwards, so the input the
statistics were collected on is the input the projection receives in the
finished block. This page describes how the order is chosen, what changed,
and what the order does and does not guarantee.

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

**RTN + ReQuant.** The block is rounded to nearest, one set of forwards
through the rounded block collects every projection's statistics, then all
projections are refined. A projection that reads another one's output
(`o_proj`, `out_proj`, `down_proj`, and the MLP's `gate_proj` / `up_proj`,
which read what the attention wrote) is refined on the inputs its *unrefined*
predecessors produce. This is the documented historical behaviour and stays
the default; an opt-in schedule removes the staleness.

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

## RTN + ReQuant: `requant.rtn_calibration_schedule`

| value | behaviour |
| --- | --- |
| `single_pass` (default) | Historical. One collection on the RTN block, then every projection is refined. Bit-identical to previous releases. |
| `dependency_aware` | Opt-in. The block is refined one dependency stage at a time; before each stage the calibration batches are replayed through the block as refined so far. |

YAML `quant.requant.rtn_calibration_schedule`, Python
`ReQuantHParams(rtn_calibration_schedule=...)`, CLI
`--requant-rtn-calibration-schedule`. The option only changes *when* student
statistics are collected: the objective `L_β`, the solver, the candidate
radius, the acceptance threshold, stored-weight scoring and the pairing
policy are the same. It applies to RTN + ReQuant; GPTQ / GPTAQ always
calibrate in dependency order and refuse `dependency_aware` instead of
ignoring it. Without refinement (plain RTN, `num_sweeps: 0`) no block forward
runs and the effective schedule is `single_pass`. `run_summary.json` records
the requested and the effective value under `requant_objective`.

What `dependency_aware` does for one block:

1. RTN-initialize every projection once (weights, codes, scales, zero points
   and group indices as in `single_pass`); keep one copy of the original
   weights.
2. For each dependency stage: replay this rank's calibration shard from the
   block's **incoming** student states through the block as refined so far;
   collect the statistics of that stage's groups only; merge them across
   ranks; refine every eligible projection once; write the weights back and,
   under expert-parallel solve, synchronize them.
3. Propagate the finished block's outputs to the student bank, once.

Teacher and student streams:

- every teacher capture uses the block's incoming teacher states and the
  original weights, with activation quantization off;
- every student replay starts from the same incoming student states, and no
  statistics replay writes to the student bank;
- the student bank advances once per block, after the last stage; the
  teacher bank advances once per block (`AUTOQUANT_RTN_REFERENCE=stream`:
  one reference replay per stage that has a paired group, the last of which
  writes its outputs back; `cache`, used with expert-parallel solve: the
  reference inputs are captured once before RTN);
- without a paired objective (`beta: 0` or `mismatch: none`) no reference
  forward runs and no teacher bank exists, as before.

Routed experts stay H-only, an expert without a calibration token on any
rank keeps its RTN weights and grid, a rank without local tokens for an
expert still takes part when another rank has some, and an eligible paired
projection without reference inputs raises. Independent experts are
collected and solved together within a stage: the schedule costs one set of
block forwards per stage (four for an attention + MLP block) instead of one,
not one per expert.

## What the order guarantees, and what it does not

For fixed statistics Phase-2 descends the objective it is given, `L_β`.

- `single_pass` descends each projection's `L_β` on the inputs of the RTN
  block. On the inputs the refined block produces, the objective of a
  projection downstream of a refined one can get worse (a *reversal*).
- `dependency_aware` (and the GPTQ family) descends each projection's `L_β`
  on the inputs its finalized predecessors produce, which are its inputs in
  the finished block. On the calibration set there is no reversal.
- Neither controls the block's **output** error. With `e` the error of the
  incoming states and `d` the error of the block's increment,

  ```
  ‖e + d_after‖² − ‖e + d_before‖² = ‖d_after‖² − ‖d_before‖² + 2⟨e, d_after − d_before⟩
  ```

  so a refinement can make the increment more accurate and the output less
  accurate. Correcting stale inputs does not remove the cross term, does not
  make `beta: 1` optimal, and is not a statement about perplexity.

`auto_quant/calibration/residual_diagnostics.py` measures these quantities
offline (projection losses on frozen and updated inputs, reversals, increment
and output error, the cross term). For the GPTQ family it compares the inputs
each projection's statistics were collected on with its inputs in the
finished block (`input_staleness`: the two quantization losses and the
relative distance of the two second-moment matrices; both are zero in
dependency order). It is not imported by the calibration drivers.

## Resume

Run identities are version 6 and carry `calibration_order`:

| run | `calibration_order` | checkpoints from earlier releases |
| --- | --- | --- |
| GPTQ / GPTAQ, dependency order ≠ registration order (Qwen3.5 linear attention) | `dependency` | refused: their committed layers were calibrated in registration order. Start from an empty checkpoint directory. |
| GPTQ / GPTAQ, orders coincide (Llama, dense Qwen3) | `null` | resumed as before |
| RTN, `single_pass` | `null` | resumed as before (the configuration fingerprint is unchanged) |
| RTN, `dependency_aware` | `rtn_dependency_aware` | not continued from a `single_pass` checkpoint, and the reverse |

A checkpoint directory that records no run identity at all is refused by a
run whose `calibration_order` is not `null`. The order is derived from the
model (after `ignore_layers`), so a configuration that skips every reordered
projection keeps resuming.

## Acceptance runs

`scripts/acceptance/calibration_order_run.py` performs one real-model run
(fresh checkpoint load, disjoint seeded calibration windows, held-out
perplexity, no model export) and writes `result.json` with token hashes, the
effective objective and solver, the dependency stages, wall time, peak GPU
memory, a digest of the quantized weights and the diagnostics (RTN:
projection losses and reversals; GPTQ family: `input_staleness`; all: the
residual decomposition per block).
`scripts/acceptance/calibration_order_matrix.sh` lists the runs of both
experiments (A: GPTQ-family order, original against corrected; B: RTN
`single_pass` against `dependency_aware`).

## Tests

```bash
PYTHONPATH=$PWD:$PWD/tests python -m pytest -q \
  tests/test_calibration_dependency.py tests/test_gptq_dependency_order.py \
  tests/test_rtn_calibration_schedule.py tests/test_residual_diagnostics.py \
  tests/test_calibration_order_resume.py tests/test_calibration_order_distributed.py
```

The references in these tests do not use the calibration driver: activations
come from plain hooks on whole-model forwards, statistics from the closed
forms in float64 (`H = (2/n) UᵀU`, `C = (2/n)(X − U)ᵀU` in the stored
`dXXT` orientation, row energy `(2/n)‖w_i(X − U)‖²`), and RTN + ReQuant is
re-implemented per linear in execution order and compared bit for bit.
