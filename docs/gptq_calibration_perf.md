# GPTQ calibration path: optimizations, review, GPU validation

Branch `optimize/plain-gptq-shape-batch` (base `a441eb6`), 2026-10-26.

No GPU was available for this work. **Verified** below means checked on CPU
(macOS, torch 2.14.1, 6 threads) by tests or measurements in this branch.
**Expected** means reasoned from the code and *not measured*; the
[GPU validation](#gpu-validation) section lists the steps that turn each
expectation into a measurement. No GPU speedup is claimed.

## Summary

| Change | Verified on CPU | Expected on GPU (unmeasured) |
| --- | --- | --- |
| Plain GPTQ shares one Hessian per sequential group (q/k/v, gate/up incl. every routed expert) | Bit-identical weights and quantizers vs one Hessian per linear (single process, batch 1 / 2, serial and batched solve; two-rank gloo DP+EP) | Fewer `XᵀX` accumulations (3→1 for q/k/v, 2→1 for gate/up), all-reduce payload cut by the same factor, lower Hessian residency during an expert stage |
| Statistics forwards stop the block once their hooked linears fired | Bit-identical results (GPTQ, GPTAQ, GPTQ+ReQuant, grouped act-order; batch 1 / 3); the routed MoE stops running for attention / shared-expert statistics; 3.1–4.5× faster on a synthetic attention+MoE statistics pass | Large reduction of forward time for non-expert groups of MoE blocks (they no longer execute the routed experts after the first batch) |
| Shape-batched Phase-1 now serves plain GPTQ experts (and GPTAQ's H-only experts) | Bit-identical to the serial solve; 2.1–3.5× faster on CPU; end-to-end toy MoE with `solve_intra_parallel=0`: 8.5 s → 0.9 s | Removes the per-expert column loop (≈ `cols` × ~10 small kernels per linear); likely the largest GPU win for MoE GPTQ. **Opt-in** via `solve_intra_parallel != 1` |
| Shared Hessians factorized once in the batched solver | Cholesky count halves for gate/up stages (tested) | Proportional Cholesky time / memory saving |
| Qwen3.5 unfused-expert dispatch: one host sync per forward instead of ~4 per routed expert | Bit-identical outputs and per-expert token order; no CPU gain (×0.95, nothing to synchronize on CPU) | Less CPU↔GPU serialization in every MoE forward (calibration and eval) |
| Bank rows sliced instead of gathered; no per-stage `empty_cache` on single-GPU | Covered by existing replay tests + an in-place-mutation test | One fewer host memcpy per batch per forward with a CPU activation bank; no allocator flush per expert stage without DP |
| Lightweight per-layer stage timing | Logged on every layer and as run totals (tested) | — |

End-to-end, HEAD (`a441eb6`) vs this branch on a 4-layer Qwen3.5-like toy MoE
(d=128, 16 experts, 32×64 calibration tokens, batch 4), **CPU**:

| Algorithm | `solve_intra_parallel` | HEAD | this branch | Bit-identical to HEAD |
| --- | --- | --- | --- | --- |
| GPTQ | 1 | 1.73 s | 1.28 s | yes |
| GPTQ | 0 | 8.47 s | 0.85 s | yes |
| GPTAQ | 1 | 1.76 s | 1.43 s | yes |
| GPTAQ | 0 | 8.51 s | 0.96 s | yes |
| GPTQ+ReQuant | 1 | 3.55 s | 3.25 s | yes |
| GPTQ+ReQuant | 0 | 1.67 s | 1.38 s | yes |

Toy-scale CPU timings say nothing about GPU wall-clock; they show the paths
run and agree.

## 1. Hessian sharing for plain GPTQ

**Before.** GPTAQ and GPTQ+ReQuant hooked only the first linear of a
sequential group and pointed the other members at its statistics; plain GPTQ
hooked every member, accumulating identical Hessians 3× for q/k/v and 2× for
every gate/up pair (including all routed experts), and all-reducing each one
under data parallelism.

**Why it was not simply switched on.** `GPTQ.fasterquant` took `self.H`
without a copy and damped it in place (`H[diag, diag] += damp`, dead-column
fix). With a shared tensor the second member would have solved from a
doubly-damped Hessian. GPTAQ and GPTQReQuant already clone; `GPTQ` now does
too (`auto_quant/kernels/gptq.py`). Regression test:
`test_plain_gptq_solve_leaves_a_shared_hessian_untouched`.

**Why it is exact.** The analyzer groups linears whose leaf names mark them as
readers of one activation (`_ATTN_IN_PROJ`, `_MLP_IN_PROJ` under one parent).
When every member receives the same input tensor, every member's
token-normalized `H = 2/n Σ xxᵀ` is the same computation on the same data, so
the shared Hessian equals each member's own, bit for bit; the DP merge of one
tensor equals the merge of identical copies. For routed experts, gate and up
are called together inside the expert forward on the same `current_state`
(see `Qwen3_5MoeMLP.forward`), so they also see the same token subset.

**Runtime guard.** Because grouping is by name, `_StatisticsPass`
(`auto_quant/calibration/driver.py`) checks, for every shared group and every
batch that runs to completion, that each member receives the first member's
input (the same tensor object, or equal values) and is called equally often.
A violation raises with a hint (`AUTOQUANT_GPTQ_SHARE_HESSIAN=0` for plain
GPTQ). This guard also covers GPTAQ / GPTQ+ReQuant, which previously trusted
the grouping silently.

**Knob.** `AUTOQUANT_GPTQ_SHARE_HESSIAN=0` restores one Hessian per linear for
plain GPTQ (same result, more work). Non-first members of a shared group no
longer keep the zero accumulators they never fill.

Tests: `test_shared_plain_hessian_matches_one_hessian_per_linear` (4-layer
hybrid toy MoE, batch 1 and 2, serial and batched solve, also asserts fewer
`add_batch` calls), `test_two_rank_shared_hessian_matches_single_process_per_linear`
(gloo, DP shards + expert-parallel solve vs a single-process run with sharing
and early stop off), `test_shared_group_with_*`.

## 2. Calibration batching and redundant forwards

**Batching (`batch_size > 1`) verified correct.** Hessians are
token-normalized (`n += batch × seq`), so the grouping of windows into batches
only changes summation order. The captured forward context is sliced for an
uneven final batch (`BlockContext.resized`), and data-parallel shards
re-batch their own rows. `test_batch_size_two_matches_batch_size_one` runs 7
windows as 7×1 and as 2+2+2+1: every group's merged Hessian agrees to
`rtol=1e-5`, and the weights agree (bit-identical on this CPU; the test allows
≤0.5 % of entries to differ because batched GEMMs may round differently).

**Forwards per block.** Sequential GPTQ needs one statistics forward per
sequential group (each sees the already-quantized upstream linears), one per
routed-expert stage, plus the final update forward (and an FP forward for
GPTAQ/ReQuant). Before, every statistics forward ran the *whole* block. For a
Qwen3.5 linear-attention block that is 7 non-expert groups (`in_proj_qkv`,
`in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`, shared-expert gate/up,
shared-expert down) whose forwards each executed the full routed MoE.

**Early stop** (`_StatisticsPass`, `StopAfterRecording`): the first batch of a group runs the whole
block and counts the hooked linears' calls; if each was called exactly once,
later batches raise `StopStatistics` right after the last hooked linear
fires. Nothing after that point feeds the statistics, so they are unchanged.
In `LinearQwen3_5MoeSparseMoeBlock.forward` the shared expert runs before the
routed experts, so the shared-expert groups stop before them too.

Guards, each with a test:

* a linear called more than once per forward keeps early stop off
  (`test_early_stop_stays_off_when_a_linear_is_called_twice`);
* `StopStatistics` derives from `BaseException`, so model code catching
  `Exception` around a projection cannot swallow it and repeat the call; a
  repeated call after a stop is never counted
  (`test_early_stop_cannot_be_swallowed_by_model_fallbacks`);
* routed-expert stages never stop early (routing decides which experts run).

Not merged, on purpose: the final update forward must run with the
just-quantized last group, and the expert stages run whole blocks. Statistics
forwards of independent groups (e.g. the four solo linear-attention input
projections, which read one input) could share one forward and one Hessian if
the grouping recognized them; that changes grouping semantics for
GPTAQ/ReQuant and is left as a follow-up.

**Bank rows.** A contiguous batch of activation-bank rows is now sliced (a
view) instead of gathered: with a CPU bank the `.to(dev)` copy is the only
copy, and update forwards copy straight into the bank. On the bank's own
device the view is cloned, so a block that writes into its input cannot
corrupt the bank (`test_contiguous_bank_rows_are_not_mutated_by_the_block`).

## 3. MoE expert loop: Python overhead and synchronization

| Finding | Status |
| --- | --- |
| Plain GPTQ solved routed experts one linear at a time: a `cols`-iteration Python column loop with ~10 small kernels per column, per expert linear (or a thread pool when `solve_intra_parallel != 1`) | Fixed: shape-batched Phase-1 (section 4) |
| Qwen3.5 dispatch (`experts_forward`): per hit expert a `bool(tensor)`, a tensor→int index, `expert_mask[e]` (another tensor→int) and a `torch.where` — ~4 host syncs per expert per forward, plus an `[E, top_k, tokens]` one-hot mask | Fixed: one stable argsort + `bincount(...).tolist()` (one sync) yields each expert's (slot, token) pairs in the *same order* as before; bit-identical outputs and expert inputs (`test_qwen35_expert_dispatch_matches_previous_loop`). HF modules not replaced by `fused_moe` are untouched |
| `GPTQ` / `GPTAQ` wrappers cloned the whole weight in `__init__` only to read its shape (a full copy of every expert's weights per stage) | Fixed |
| Every member of a shared group allocated a `cols²` accumulator it never filled | Fixed: dropped at construction |
| `torch.cuda.empty_cache()` before every expert-stage merge, also on single-GPU runs where the merge is a no-op | Fixed: only under DP |
| Batched solver: one `isnan(...).any()` host sync per expert | Fixed: one per batch |
| Batched solver: per-item `(H == 0).all()`, Cholesky info / `isfinite` checks (≈3 syncs per distinct Hessian) | Kept: they are what keeps each item bit-identical to the serial solve; a batched `cholesky_ex` would remove them but uses different CUDA kernels |
| `_persist_block` moves each quantizer to CPU separately (3 small D2H copies per linear) | Kept; small next to the forwards; candidate if stage timing shows `persist` matters |

## 4. Review of the shape-batched Phase-1 solver

`gptq_phase1_shape_batched` / `_execute_gptq_phase1_shape_batched`
(`auto_quant/kernels/requant.py`) existed for GPTQ+ReQuant expert wrappers;
plain `GPTQ` wrappers never reached it. Findings:

1. **Damping retries diverged from the serial solve (bug, fixed).** On a
   Cholesky failure the serial solves add more damping to the *already
   damped* `H`; the batch restarted from the undamped `H` each time. An
   indefinite Hessian took 8 retries serially and 85 batched and gave
   different weights (2048 entries of a 256×64 8-bit test). The docstring
   claimed bit-exact retries. Now `_phase1_inverse_hessian` mirrors the serial
   steps exactly (`test_shape_batched_damping_retries_match_serial`).
2. **Damping on another device than serial (fixed).** The batch moved `H` to
   the compute device before damping; serial damps on `H`'s storage device
   (CPU for wide layers / `hessian_device=cpu`), so `mean(diag(H))` could
   round differently. Now damped where serial damps it.
3. **Support check accepted `GPTQReQuant(use_dxxt=True, use_phase1_dxxt=False)`**
   and would have silently dropped its Phase-2 `dXXT` (not reachable from the
   driver today; fixed).
4. **ReQuant leak for plain GPTQ (prevented).** The executor read
   `config.requant.num_sweeps` unconditionally, and `ReQuantHParams` defaults
   to 4 sweeps even with `use_requant=False`. Plain `GPTQ` items now always
   get `requant_sweeps=0`, mixed batches are refused, and the solver raises if
   asked to ReQuant a plain wrapper
   (`test_plain_gptq_shape_batch_never_runs_requant`).
5. **`group_size` 0 / `None`** crashed (`int(None)`) or disabled batching;
   now normalized like the driver's `_group_size`.
6. **16-bit quantizers** would have crashed (`scale` never fitted); now
   unsupported → serial fallback.
7. **Shared Hessians** were cloned and factorized once per member; now once per
   distinct tensor, expanded into the same contiguous `[B, d, d]` layout a
   per-item stack has, so numerics are unchanged
   (`test_shared_hessian_is_factorized_once`).
8. **Numerics on CUDA (open, measure).** The column updates are elementwise
   and identical to the serial outer products; the block tail is `bmm` where
   serial uses `mm`. Bit-identical on CPU (all tests); cuBLAS may pick
   different kernels for the batched call, so GPU results can differ in the
   last bits. The pre-existing GPTQ+ReQuant batched path has the same
   property. The benchmark reports any mismatch.
9. **Memory.** A batch holds `[B, d, d]` inverse Hessians plus `[B, n, d]`
   weights (fp32). With `solve_intra_parallel=0` all same-shaped owned experts
   form one batch (e.g. 128 experts × 2 projections × 2048² × 4 B ≈ 4 GiB of
   `Hinv` for gate/up). Use `solve_intra_parallel=N` to cap the batch on small
   GPUs.
10. **Still opt-in.** The default `solve_intra_parallel=1` keeps the serial
    solve (no numeric change on any device). Batching applies to per-channel,
    non-act-order solves only, and `scripts/run_quantization.py` defaults to
    `--act-order` (as does `configs/w4a16/gptq.yaml`): pass `--no-act-order`
    (and `--group-size -1`) to use it. Act-order runs keep the serial /
    thread-pool solve; sharing and early stop still apply to them.

## Stage timing

Each GPTQ-family layer logs, on rank 0:

```
gptq: layer 4/48 done on cuda:0 (13 groups) in 41.2s (load=… fp=… stats=… merge=… solve=… sync=… requant=… update=… persist=… stats_fwd=24 (early-stopped 12))
```

and a `stage totals over N layers` line at the end. Times are host
`perf_counter` per stage. CUDA work is asynchronous, so device time can be
billed to the next stage that synchronizes; set
`AUTOQUANT_STAGE_TIMING_SYNC=1` for exact attribution (adds a synchronize per
stage boundary; use for measurement runs only).

## Environment knobs

| Variable | Default | Effect |
| --- | --- | --- |
| `AUTOQUANT_GPTQ_SHARE_HESSIAN` | `1` | `0`: one Hessian per linear for plain GPTQ |
| `AUTOQUANT_STATS_EARLY_STOP` | `1` | `0`: statistics forwards always run the whole block |
| `AUTOQUANT_STAGE_TIMING_SYNC` | `0` | `1`: synchronize at stage boundaries for exact stage times |

None of them enters the checkpoint run identity; results are the same with
either setting (verified on CPU).

## GPU validation

Run on the target GPU box from the repo root.

**1. Tests on GPU hardware** (the CPU tests run anywhere; the last one needs 2 GPUs):

```bash
pytest -q tests/test_gptq_calibration_paths.py tests/test_expert_stage_batching.py \
  tests/test_gptq_expert_parallel.py tests/test_batch_size_and_seed.py
```

**2. Micro-benchmarks** (`scripts/bench_gptq_calibration.py`). Each line
prints baseline vs optimized time, speedup, and `bit-identical=`; the Phase-1
line also prints mismatched entries and the worst difference in quantization
grid steps.

```bash
# Phase-1 solve at Qwen3-30B-A3B gate/up shapes (128 experts → 256 linears)
python scripts/bench_gptq_calibration.py phase1 --device cuda:0 --experts 128 --rows 768 --cols 2048
python scripts/bench_gptq_calibration.py phase1 --device cuda:0 --experts 128 --rows 768 --cols 2048 --batch 64
# Statistics forward of a q/k/v group through attention + 128-expert MoE
python scripts/bench_gptq_calibration.py stats --device cuda:0 --experts 128 --hidden 2048 \
  --moe-hidden 768 --heads 16 --top-k 8 --tokens 8192 --batch-size 4 --batches 16
# Qwen3.5 dispatch (256 experts, top-8), bf16
python scripts/bench_gptq_calibration.py dispatch --device cuda:0 --experts 256 --hidden 2048 \
  --moe-hidden 512 --top-k 8 --tokens 8192 --dtype bfloat16
```

Expectations to confirm: `stats` and `dispatch` bit-identical (same kernels
on the same inputs); `phase1` either bit-identical or with a small
mismatched fraction at ≤1 grid step (from `bmm` vs `mm` rounding). Record
peak memory with `torch.cuda.max_memory_allocated()` if `--batch 0` is
tight.

**3. End-to-end A/B on a real model.** Same config, same GPUs, twice:

```bash
# A: this branch with every new fast path off and the serial solve
AUTOQUANT_GPTQ_SHARE_HESSIAN=0 AUTOQUANT_STATS_EARLY_STOP=0 AUTOQUANT_STAGE_TIMING_SYNC=1 \
  python scripts/run_quantization.py --config <cfg>.yaml --solve-intra-parallel 1 \
  --quantized-model-dir outputs/ab-A 2>&1 | tee outputs/ab-A.log
# B: defaults + shape-batched expert solves
AUTOQUANT_STAGE_TIMING_SYNC=1 \
  python scripts/run_quantization.py --config <cfg>.yaml --solve-intra-parallel 0 \
  --quantized-model-dir outputs/ab-B 2>&1 | tee outputs/ab-B.log
grep "stage totals" outputs/ab-A.log outputs/ab-B.log
```

Pass `--no-act-order --group-size -1` to both runs (the CLI defaults to
act-order, which keeps the serial solve) to exercise the batched solver in B.
For a true before/after, also run A from a worktree of the base commit
(`git worktree add ../aq-base a441eb6`); A above still contains the
non-optional changes (dispatch, bank slicing, wrapper allocation, batched
solver fixes). Compare the checkpoints:

```python
import glob, torch
from safetensors import safe_open
def tensors(d):
    out = {}
    for f in sorted(glob.glob(f"{d}/*.safetensors")):
        with safe_open(f, "pt") as h:
            out.update({k: h.get_tensor(k) for k in h.keys()})
    return out
a, b = tensors("outputs/ab-A"), tensors("outputs/ab-B")
diff = [k for k in a if not torch.equal(a[k], b[k])]
print(f"{len(diff)}/{len(a)} tensors differ", diff[:10])
```

Run A and B with `--solve-intra-parallel 1` on both sides to isolate sharing +
early stop: those must give identical checkpoints. With B at
`--solve-intra-parallel 0`, any differing tensors must be routed-expert
weights (batched solve); then compare PPL (`--eval-ppl` or
`scripts/eval_quant_model.sh`) before accepting.

**4. Multi-GPU.** Repeat step 3 under `torchrun` with
`--expert-parallel-solve auto` and check the `merge` / `sync` stage totals;
`tests/test_gptq_expert_parallel.py::test_two_rank_nccl_weights_are_identical`
covers NCCL rank agreement.
