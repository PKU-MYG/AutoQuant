# TODO: Expert Parallel Solves (Plan A)

Objective: build on the existing **sample data parallelism** (`torchrun` shards samples and all-reduces \(H\)) by distributing **RTN / ReQuant solves** across ranks by expert (and shardable Linear modules), eliminating redundant solves of the same weights on every GPU. Weight placement is **not** sharded: this plan does not use AutoRound-style placement of experts on separate GPUs.

Status: **Phases 0–2 implemented** (RTN+ReQuant); GPTQ/GPTAQ and packed broadcasts remain future work.\
Related code: `auto_quant/calibration/driver.py` (`run_rtn`), `auto_quant/kernels/requant.py` (`requant_layer`), and `auto_quant/utils/distributed.py`.

---

## 1. Problem and Expected Benefits

### Current Behavior (`torchrun` + RTN+ReQuant)

| Stage | Already Parallel? | Details |
|------|------------|------|
| Block forward / accumulate \(H\) | ✅ Sample data parallelism | Shard `local_js` + `merge_hessian_` |
| RTN `find_params` + fake-quant | ❌ Repeated on every GPU | 256 experts × 3 Linear modules × 40 layers × world size |
| ReQuant `requant_from_config` | ❌ Repeated on every GPU | Same redundancy, usually more expensive |
| Update `inps` / save to disk | Independently on each GPU | Weights must match across ranks |

### What Plan A Changes

```text
Keep: full layer weights on every rank + sample-parallel H accumulation + H merging
Change: during the solve stage, rank r solves only expert subset S_r, then synchronizes weights
```

For Qwen3.5-35B-A3B, one layer is ~1.5 GiB and each Linear module's \(H\) is small, so **GPU memory usage remains essentially unchanged**. Wall-clock savings mainly come from the RTN+ReQuant solve stage; the whole job will not become exactly 8× faster because forward passes, merging, and I/O remain.

---

## 2. Overall Flow (Per Layer)

```text
1. Hydrate the block (disk-layerwise, as in the current implementation)
2. [All ranks] FP forward (local samples) → FPInputsCache / fp_weights
3. [All ranks] Sample-parallel forward → accumulate each group's H (existing single-pass hooks)
4. [All ranks] merge_hessian_ produces global H
5. ─── Begin expert-parallel solve stage ───
6. Partition work units: one task per quantizable Linear module (or sequential group)
7. Rank r processes only its assigned subset:
     - RTN: find_params + fake_quantize + write mod.weight
     - ReQuant: requant_from_config + write mod.weight
8. Synchronize: broadcast/allgather weights updated by each rank (+ corresponding quantizer state) to all ranks
9. ─── End expert-parallel solve stage ───
10. [All ranks] Forward again with matching weights; update inps[local_js]
11. finalize_block / save_activations (as in the current implementation; see §5 for disk-write conventions)
```

**Invariant**: before step 10, every Linear module's `weight` (and phase-1 scale/zero) in the layer must be bit-identical across all ranks. If floating-point reduction-order differences are allowed, define a consistent policy; see §6.

---

## 3. Work Partitioning Strategy

### 3.1 Task Granularity (Recommended)

Use each **fully qualified Linear module name** as a task (for example, `mlp.experts.17.down_proj`), rather than treating an entire expert MLP as an indivisible unit:

- gate / up / down can be assigned to different ranks. \(H\) is already prepared by group; when a group shares \(H\), any rank holding it can solve any member. Alternatively, define the group owner as the hash of the first name in the group.
- If an existing `sequential` group shares \(H\), merging produces one \(H\) per group. Its modules can still be solved serially by **one rank** for simplicity, or split across ranks, provided each rank has a copy of \(H\), as it already does after merging.

**Recommended for v1**: after merging, **every rank retains \(H\) for all groups**, as in the current implementation. Assign solves by Linear module name using round-robin or hashing; modules in the same group may belong to different ranks.

### 3.2 Assignment Function

```text
owner(name) = hash(name) % world_size
# Or: parse id from experts.{id}, then owner = id % world_size
# attn / shared / router: assign exclusively to rank 0 or hash these as well
```

For MoE, **assignment by expert id** is recommended:

```text
mlp.experts.{e}.*  →  owner = e % world_size
Other modules (attn, shared_expert, gate/router) → owner = 0   # or a separate round-robin assignment
```

Load: 256 experts across 8 GPUs gives roughly 32 experts per GPU. The attention/shared modules are few, so a slightly heavier load on rank 0 is acceptable. v2 can add load balancing based on `in_features` or historical solve times.

### 3.3 Single GPU / world=1

`owner ≡ 0`; behavior is identical to the current implementation, with no synchronization.

---

## 4. Implementation Entry Points (Suggested Patch Locations)

### 4.1 `requant_layer` (First Priority)

File: `auto_quant/kernels/requant.py`

Current:

```python
for state in group_states:
    merge_hessian_(...)
    for name in names:
        requant_from_config(...)  # Every rank runs every solve
        mod.weight.data = Q_new
```

Change to:

```python
for state in group_states:
    merge_hessian_(...)
    for name in names:
        if owner(name) != rank:
            continue
        ... requant_from_config ...
        mod.weight.data = Q_new
sync_expert_weights_(full, assigned_names, group)  # New
```

### 4.2 RTN Phase 1 (Same Layer, Same Partition)

File: `auto_quant/calibration/driver.py` → `run_rtn`

Currently, every rank runs `find_params` + `fake_quantize` over `full.items()`. RTN should **use the same `owner(name)` as ReQuant**:

- Non-owner ranks skip local RTN; weights are synchronized later.
- `fp_weights` must be cloned **before** RTN, as they already are. ReQuant uses the FP anchor regardless of which rank runs RTN.
- Non-owner ranks receive scale/zero for `quantizers[key]` during synchronization, or the owner broadcasts quantizer buffers after computing them.

Use the following fixed ordering:

```text
fp_weights clone
→ Parallel RTN (by owner) → synchronize weights + quantizers
→ Parallel ReQuant (by owner, with H already merged) → synchronize weights
→ Update inps
```

If ReQuant only changes integer codes on a fixed grid and leaves scales unchanged, the second synchronization only needs weights. Quantizers already match after RTN synchronization.

### 4.3 GPTQ / GPTAQ Paths (Future Work)

`fasterquant` in `run_gptq_family` also runs on every GPU. Plan A applies here too, but:

- GPTAQ shares \(H\)/\(dXXT\) within a group, and column updates write to the same `mod.weight`. **Each sequential group must have a single owner**; q/k/v cannot be split for parallel solves if they share inputs and wrapper state.
- v1 can cover **RTN+ReQuant** only, with the GPTQ family deferred to v2.

### 4.4 New Distributed Primitives

File: `auto_quant/utils/distributed.py` (suggested)

```text
[ ] owner_for_linear(name, world, policy="expert_id") -> int
[ ] sync_module_weights_(modules_by_name, name_to_owner, group)
      # For each name: the owner broadcasts the weight tensor (NCCL)
[ ] sync_quantizer_state_(quantizers, name_to_owner, group)
      # Small buffers such as scale / zero / bits
```

Implementation notes:

- `broadcast` sends from `owner`; non-owner ranks use `mod.weight.copy_(buf)`.
- Preserve the existing dtype behavior: bf16 weights can be computed in fp32 before being written back.
- With hundreds of experts, individual broadcasts may incur substantial launch overhead. This is acceptable for v1; v1.1 can pack tensors by owner into a flat `torch.cat` buffer and broadcast once.

---

## 5. Disk-Layerwise Execution / Disk Writes

- Current implementation: each rank calls `finalize_block` to write `layers/layer_XXXX.pt`, or possibly only the main rank does; check `is_main`.
- Plan A writes to disk **after** synchronization, so layer files written by any rank should match.
- Convention: **only rank 0 writes** incremental `layers/` and `quantizers` data to avoid concurrent writes. Alternatively, let each rank write and verify hashes afterward, at greater cost.
- `activations/` remains sharded by rank.

TODO: check whether `DiskLayerwiseContext.finalize_block` already has an `is_main` guard; add one if needed.

---

## 6. Correctness and Testing

### 6.1 Correctness Conditions

- Merged \(H\)/\(dXXT\) matches single-GPU execution, as already supported.
- The owner's RTN/ReQuant numerical path matches solving the layer independently on that GPU.
- After synchronization, `weight` matches across all ranks, ensuring consistent subsequent `inps` updates. Sample shards differ across GPUs, but the weights they use are identical.

### 6.2 Test Plan

| Priority | Test | Expected Result |
|--------|------|------|
| P0 | world=1, toggle on/off | Bit-identical results or strict agreement with the current implementation |
| P0 | Single-layer toy MoE, world=2 versus world=1 weights | Maximum absolute difference &lt; tolerance, ideally 0 |
| P1 | One Qwen3.5 layer, 8 GPUs versus 1 GPU | Matching layer state_dict |
| P1 | Short end-to-end calibration / PPL smoke test | No crashes; PPL of the same order of magnitude |
| P2 | Resume + disk-layerwise | Matching weights after interruption and resumption |

### 6.3 Configuration Toggle

```yaml
# ExperimentConfig / CLI
expert_parallel_solve: false   # Off by default; preserve existing behavior
# Or
solve_parallel: auto | off | expert
```

`auto`: enable when `world>1` and MoE experts are detected.

---

## 7. GPU Memory and Performance Considerations

| Item | Conclusion |
|------|------|
| Every GPU still hydrates the full layer | GPU memory usage ≈ current implementation, with no extra increase |
| Every GPU still holds all \(H\) matrices after merging | Small footprint; broadcasting only assigned \(H\) matrices could save more later, but is optional |
| Synchronization traffic | Roughly 1.5 GiB of weight allgather/broadcast per layer; transmitting only the modified expert subset would improve this |
| Optimization | **Broadcast only parameters modified in this layer** (the owners' subsets); if attention is assigned only to rank 0, broadcast it once from rank 0 |
| Risks | Per-tensor broadcast latency calls for packing; when overlapping NCCL with disk I/O, avoid writing halfway through synchronization |

---

## 8. Phased TODO Checklist

### Phase 0 — Measurement (First, to Assess the Benefit)

- [x] Log per-layer timings in `run_rtn`: `t_fp_fwd` / `t_rtn` / `t_rtn_sync` / `t_requant` / `t_inps_upd` / `t_save`
- [ ] Run 1–2 layers on the existing 8-GPU setup and measure the fraction spent in `t_rtn + t_requant`; if &lt;20%, Plan A offers limited benefit and should be reassessed.

### Phase 1 — Infrastructure

- [x] `owner_for_linear` + unit tests (expert id / non-expert → 0)
- [x] `broadcast_tensor_` / `sync_module_weights_` (world=1 no-op unit tests; manual multi-GPU tests with torchrun)
- [x] `expert_parallel_solve` configuration + CLI + persistence in `config.yaml`

### Phase 2 — RTN+ReQuant Integration

- [x] `run_rtn`: run RTN by owner; synchronize weights + quantizers
- [x] `requant_layer`: run ReQuant by owner; synchronize weights
- [x] Disk-layerwise: only the main rank writes layer files (already guarded by `dp.is_main()`)
- [x] world=1 unit tests; world=2 alignment left for manual testing

### Phase 3 — Hardening

- [ ] Pack broadcasts to reduce hundreds of NCCL launches.
- [ ] Synchronize only the list of dirty parameter names.
- [ ] Compare wall-clock time and PPL in short Qwen3.5-35B runs.
- [ ] Document the relationship with `acts_device` / sample data parallelism.
- [x] Parallel solves for multiple experts within a rank on one GPU (top-level `solve_intra_parallel` / `--solve-intra-parallel`: ReQuant stacks jobs of the same shape along a batch dimension; `0/auto` includes all jobs of that shape owned by the rank. ThreadPool has been removed for ReQuant. GPTQ/GPTAQ still use threads + streams, with auto capped at 8. This composes with cross-rank `expert_parallel_solve`.)

### Phase 4 — Optional Extensions

- [ ] GPTQ/GPTAQ: integrate ownership at the **sequential group** level.
- [ ] Load balancing by elapsed time or `numel`.
- [ ] Large non-MoE models: shard solves by Linear module `numel`, using the same synchronization.

---

## 9. Out of Scope

- ❌ AutoRound-style permanent placement of expert weights on separate GPUs to reduce memory usage for large models
- ❌ Splitting block forwards / routing by expert; sample data parallelism already covers forward parallelism
- ❌ Forcing all `FPInputsCache` data onto GPUs for speed; this is a separate issue, covered by `acts_device`
- ❌ Changing the ReQuant / GPTAQ numerical formulas

---

## 10. Suggested Implementation Order

**Phase 0: instrument and measure the solve-stage fraction → Phase 1: add synchronization primitives → Phase 2: integrate RTN+ReQuant only → verify alignment on one layer before running the full model.**
