# Exact post-norm Q/K code selection for GLA (`gla_exact_postnorm`)

Derivation: [`docs/specs/GLA_QK_EXACT_POSTNORM_REVISED_EN.md`](specs/GLA_QK_EXACT_POSTNORM_REVISED_EN.md)
(corrected 15 Nov 2026: (R13) is an a-priori upper bound, and the worked K example uses targets from an
explicit teacher; its numbers are asserted by `scripts/gla_exact_worked_example.py`).
Code: `auto_quant/kernels/gla_exact.py`, mode `gla_exact_postnorm` of `scripts/refine_gla_checkpoint.py`.

## What the solver does

* **Objective.** The exact post-RMSNorm loss of the per-head readout, with the norm's affine weight and
  without the output gate: `F = (1/C) sum ||n(o) - y*||^2`, `C = S T H d_v`. The target `y*` is the
  teacher readout passed through the same norm.
* **Order.** `--rounds` sweeps. Each sweep visits the sides in `--order` (`qk`), the output channels
  `i = 0..d_k-1` of each side, and the input columns `j = 0..D-1` of each channel. One visit edits weight
  `(channel i, column j)` in every head of the side at once. The heads' loss rows are disjoint, so the
  decisions are those of the sequential order. A sweep without a commit stops the descent. The original
  `independent` mode is unchanged.
* **Selection.** Every legal offset `|m| <= --radius` is a candidate. Its displacement is computed from
  the decoded stored values (the checkpoint's storage dtype). Equal displacements are merged into the
  smallest code, and zero displacements are dropped. Ties go to the smallest code. A candidate is
  committed only if its loss change is `< -tau`.
* **Exact cached scores.** Each candidate is scored by the difference formula (R3), using the current
  opposite projection:
  * Q uses one direction per row and the five direction scalars. After a commit, the update is (R5) with
    step `a x_tj`.
  * K uses tiles of the recurrent directions (R8)-(R10). After a commit, (R1) is applied first, then
    (R5) with the cross-column Gram column. The pending key displacements (R11) are flushed at the end
    of the tile.
  * The anchors are rebuilt from the stored weights at the start of every channel.
* **Deployed arithmetic.** With `--solver-dtype float32`, the deployed computation is the model's own:
  `F.linear`, `gla_chunk_readout` and the RMSNorm, all in float32. Each cached score carries a radius
  `E_m`, made of four parts:
  * an a-priori bound on the deployed readout error from an absolute-value chunk readout;
  * the float64 anchor and direction drift;
  * the norm's rounding and its Lipschitz constant;
  * a first-order bound on the float64 rounding of the cache.

  Rule (R12) keeps every candidate with `lower <= best_upper` and `lower < -tau`. Prop. 3 then decides:
  case 1 keeps the incumbent, case 2 commits the single candidate, case 3 rescores the kept candidates
  with the deployed forward in order of their lower bounds, with early stopping. The deployed loss of
  the incumbent is refreshed lazily after a commit that was not rescored. Section 9.3 explains why a
  valid a-priori bound is wide in float32, so almost every candidate is rescored there. In float64 the
  cache settles most visits.
* **GPU operators.**
  * The cached scores of all offsets of all heads of a visit are one batched (R3) evaluation over
    `[heads, offsets, rows]`.
  * Q directions are built once per channel and reused for every column. A commit moves only their
    products, by (R5).
  * K Grams `K^I, K^W` are built once per tile. A commit updates every remaining column's products with
    the committed column's Gram column.
  * Displacements and legality are computed once per run. The row layouts are rebuilt only after a
    commit.
  * Deployed rescoring scores one candidate per head per forward, because the head losses are
    independent. The forward is `_DeployedReadout`: it caches, per run, everything in the readout that
    does not depend on the moving projection (decay exponentials and their products with the fixed
    queries, decays, and the chunk states for a moving Q). It keeps the operation order, shapes and
    layouts of `gla_chunk_readout`, so the result is the same bit for bit.
  * The audit oracle calls `gla_chunk_readout` itself, so it checks the cache at every visit. The
    incumbent-loss check compares production's carried incumbent losses with the oracle's.
* **Memory.** The K tile width follows `--exact-tile-bytes`, which defaults to 1 GiB of float64 working
  set. The deployed-readout cache is limited to 4 GiB (about 0.3 GiB for 4 x 512 tokens on GLA-340M);
above that limit, rescoring falls back to `gla_chunk_readout`. The deployed and absolute-value readouts are
processed in blocks of 2^25 elements.

## Lockstep audit (`--audit`)

At every visit, an oracle starts from the same pre-commit state. It evaluates the incumbent and every
legal code through the deployed forward, which costs `2 radius + 1` evaluations of all heads, and applies
rule (S). The production solver then decides on its own. The two outcomes, commit or keep plus the
resulting integer code, are compared for every head, and production's decision is applied.

The JSON (`exact_summary.audit`) records:

* the number of visits;
* the number of mismatches, split into decision and code mismatches;
* the first differing coordinate (layer, sweep, side, channel, column, head);
* the number of oracle forwards and the oracle's time;
* a consistency check of the incumbent losses that production carries.

The oracle's time is reported as `audit_s` and is excluded from `refinement_s`.

`exact_summary.stats.{q,k}` and `exact_summary.overall` give `mean_rescored_per_visit`: the number of
distinct non-zero stored displacements that production rescored directly, divided by the number of
visits. Visits decided from the cache count as 0. The oracle's evaluations are excluded.

## Run and report

```bash
python scripts/refine_gla_checkpoint.py --mode gla_exact_postnorm --audit --rounds 1 \
    --fp-model FP --checkpoint CKPT --max-layers 1 --n-samples 4 --seq-len 512 --seed 0 \
    --result-json audit.json --device cuda:0
python scripts/report_gla_exact.py --audit-json audit.json --independent-json ind.json --exact-json exact.json \
    --independent-eval ind_eval.json --exact-eval exact_eval.json
```

On CUDA, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. The mode disables TF32 itself.

The report fails if the runs differ in source checkpoint, calibration windows, seed, layers or eval settings.
It also fails if the audit run does not reproduce the timed exact run's codes, decision counts and final
deployed loss. The audit applies the production decisions, so any difference means non-deterministic
arithmetic or a side effect of the oracle.

Cost: one visit costs up to `M_*` deployed forwards of all heads, plus `2 radius + 1` more for the audit.
A GLA-340M layer has `2 x 128 x 1024` visit steps per sweep, so start with one layer, one sweep and a few
thousand calibration tokens.

Tests: `tests/test_gla_exact_postnorm.py`. They run on the CPU by default; set
`AUTOQUANT_TEST_DEVICE=cuda` to run them on the GPU.
