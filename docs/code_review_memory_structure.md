# AutoQuant: Activation, Cache, Memory, and Structural Review

Review date: 2026-10-18\
Branch: `experimental/expert-parallel-solve-verified`\
Base commit: `51f6914921fd6044a32d6cdad94782932e16af31`\
Review target: the current working tree, including the uncommitted changes addressing the earlier R1–R7 review.\
Resolution: F1–F12 fixed in the working tree on 2026-10-19; see [Resolution Status](#resolution-status-2026-10-19). The limitations left by that pass were addressed in a second pass the same day; see [Second Pass](#second-pass-remaining-limitations-2026-10-19).

## Assessment and Evidence Boundaries

The most urgent remaining issues are incorrect batched activation updates, a device mismatch in RTN+ReQuant statistics collection, and stale tokenized-input caches. Memory pressure also has identifiable owners: whole job lists, hydrated context-capture prefixes, full calibration banks on every rank, and expanded group metadata. Adding more allocator-cache clearing calls would not resolve those ownership problems.

This review identifies **12 concrete behaviors requiring correction or a documented design change**, followed by six structural recommendations. Thirteen focused diagnostic probes were executed, including a passing control for atomic layer-file publication. A separate selection of the current regression tests returned **92 passed in 10.17 seconds**.

The diagnostics distinguish numerical failures, controlled fault/concurrency tests, CPU storage observations, and a FakeTensor device-contract check. **Physical CUDA/NCCL execution, GPU peak memory, production-model PPL, and throughput were not measured.** GPU memory consequences below are derived from source-level ownership and tensor-size arithmetic, rather than presented as measured OOM events.

The earlier [code review](code_review.md) records the historical baseline. Its original R1–R7 findings should not be treated as an up-to-date statement that those fixes are absent. The current review preserves existing implementation changes and proposes further work.

## Resolution Status (2026-10-19)

All twelve findings were re-verified against the working tree before changing it (each reproduced as described), then fixed on the same branch without committing. Regression tests assert the corrected behavior; each new test file was also run against a snapshot of the pre-fix working tree, where the tests targeting the defect fail and the controls pass. Weights and quantizer parameters were compared bit-for-bit against that snapshot in 33 configurations (see [Validation of the Fixes](#validation-of-the-fixes)).

| ID | Status | Change (main files) | Regression tests |
| --- | --- | --- | --- |
| F1 | Resolved | `block_hidden_states()` normalizes tensor / tuple / `last_hidden_state` outputs and requires the exact `[batch, seq, hidden]` input shape at the shared replay boundary ([block_replay.py](../auto_quant/modeling/block_replay.py)); calibration and evaluation both use it | `tests/test_block_replay.py` |
| F2 | Resolved; physical CUDA untested | One accumulator, `accumulate_hessian_()`, moves inputs to the accumulator's device / fp32 for GPTQ, GPTAQ, GPTQ+ReQuant and the `requant_layer` hook (`_GroupStatsHook`) ([hessian.py](../auto_quant/kernels/hessian.py)) | `tests/test_hessian_device_contract.py` |
| F3 | Resolved; hub revisions pinned and validated in the second pass | Versioned encoding entries keyed / validated by tokenizer content and dataset source ([eval/data.py](../eval/data.py), [eval/cache_store.py](../eval/cache_store.py)) | `tests/test_eval_cache_identity.py` |
| F4 | Resolved; stacked buffers and lazy `requant_layer` jobs bounded in the second pass (CPU-measured; CUDA peak unverified) | Descriptor grouping before transfer, chunk-only materialization, workspace release after publication, optional `AUTOQUANT_REQUANT_CHUNK_BYTES` ([requant.py](../auto_quant/kernels/requant.py)) | `tests/test_requant_job_residency.py` |
| F5 | Resolved | Per-type kwargs recorded by stand-in blocks (no block hydrated, moved or executed); per-module placement restore ([block_replay.py](../auto_quant/modeling/block_replay.py), [driver.py](../auto_quant/calibration/driver.py)) | `tests/test_block_replay.py`, `tests/test_disk_layerwise_resume.py` |
| F6 | Resolved (no weight rollback, by contract) | `_calibration_session`, `_removing_hooks`, `finally` restores in capture, `requant_layer` and evaluation; evaluation validates before mutating | `tests/test_calibration_failure_cleanup.py` |
| F7 | Resolved; committed cross-rank generations added in the second pass | Whole-checkpoint validation before mutation plus a saved run identity ([driver.py](../auto_quant/calibration/driver.py), [disk_layerwise.py](../auto_quant/modeling/disk_layerwise.py)) | `tests/test_disk_layerwise_resume.py` |
| F8 | Resolved for host staging (second pass); launched per-rank scaling unverified | Rank-local banks with global sample ids; whole-bank checkpoint save (no gather); `AUTOQUANT_ACT_EVERY`; bytes / seconds recorded. GPU-resident banks are still staged to CPU in one copy | `tests/test_block_replay.py`, `tests/test_disk_layerwise_resume.py` |
| F9 | Resolved; build lock added in the second pass | `atomic_torch_save()` with a unique temporary file for derived caches, activation and layer checkpoints ([atomic_io.py](../auto_quant/utils/atomic_io.py)) | `tests/test_eval_cache_identity.py` |
| F10 | Resolved | Retention reconciled after each save and on resume; validated `act_keep` / `act_every`; minimum 2 under data parallelism | `tests/test_disk_layerwise_resume.py` |
| F11 | Resolved; committed layers' quantizers served from disk in the second pass (assembly still merges) | Compact `[out, n_groups]` group parameters plus `g_idx` for dynamic act-order groups; `expanded_params()` for compute; int4 `group_size` / `g_idx` fields; legacy layouts still load | `tests/test_group_metadata_compact.py` (+ updated R2 / R3 / clip-search / EP tests) |
| F12 | Resolved; explicit teacher contract in the second pass | `checkpoint_identity(identity="auto" \| "strict" \| "sampled" \| "generation", generation=...)`, computed once per run; index-gathered samples; `--ref-cache-identity` | `tests/test_eval_cache_identity.py` |

**Not executed on this machine (macOS ARM64, no CUDA):** physical CUDA kernels, NCCL collectives, multi-GPU placement with distinct home devices, CUDA peak / reserved memory, CPU-vs-CUDA statistics parity, production-model PPL and throughput, and launched multi-node memory scaling. In the first pass, eight CUDA / NCCL tests returned early and reported "passed"; since the second pass they and five new hardware tests are explicit pytest skips (list under [Second Pass](#second-pass-remaining-limitations-2026-10-19)). Distributed checks ran only as two-rank gloo/CPU processes.

## Second Pass: Remaining Limitations (2026-10-19)

The limitations recorded below for F3, F4, F7–F9, F11, F12 and S2 / S5 were re-verified against the working tree and addressed on the same branch. The first pass is staged in the index; the second pass is unstaged on top of it, so `git diff` shows only this pass. Nothing was committed.

| Item | Status | Change (main files) | Regression tests |
| --- | --- | --- | --- |
| Committed checkpoint generations across ranks (F7, F10, S5) | **Resolved** (two-rank gloo); NCCL unverified | A boundary is committed only after every rank published its activation file: ranks all-gather their write status, rank 0 records the generation in `checkpoint_manifest.json` (layer files with size and writing attempt, per-rank activation files with size), then every rank prunes. Resume walks committed generations from the newest; each rank validates layer files (rank 0), its activation file (size, attempt token, CRC32, tensors, shapes, sample ids) and the run identity; the newest boundary valid everywhere is chosen by an all-reduce; incomplete boundaries fall back, an incompatible run stops every rank. Files are pruned only after the commit / agreement. Pre-manifest directories resume by filename and are adopted ([resume_checkpoints.py](../auto_quant/modeling/resume_checkpoints.py), [disk_layerwise.py](../auto_quant/modeling/disk_layerwise.py)) | `tests/test_checkpoint_generations.py` (11 single-process cases, 3 two-rank gloo scenarios; 3 NCCL variants skipped) |
| Activation checkpoint staging (F8) | **Resolved** for host staging; launched per-rank scaling unverified | Banks are streamed to a footer-indexed tensor file through one reused host buffer (`AUTOQUANT_ACT_STAGE_BYTES`, default 64 MiB, at least one window) and restored into the banks the same way; resume validation reads only headers plus a streamed checksum. Legacy `torch.save` checkpoints are memory-mapped ([tensor_stream.py](../auto_quant/utils/tensor_stream.py)) | `tests/test_tensor_stream.py` (CUDA staging test skipped) |
| ReQuant workspaces and stacked buffers (F4) | **Resolved** (CPU-measured); CUDA allocator peak unverified | `requant_layer` jobs build their inputs lazily per chunk; batched chunks copy jobs straight into stacked device buffers; equal `H` / `dXXT` of a group are shared and stacked once (`h_index`); the batched kernel writes `E @ H` in place and frees `W_orig` / `E` before the sweeps; `requant_layer` no longer keeps a never-read damped `H` copy or collection-state references; `AUTOQUANT_REQUANT_CHUNK_BYTES` now caps an estimated peak (stacking, initialization and sweep phases); RTN+ReQuant FP anchors are cloned in the weight dtype ([requant.py](../auto_quant/kernels/requant.py)) | `tests/test_requant_job_residency.py` (CUDA peak test skipped) |
| Completed quantizer metadata (F11) | **Resolved** for disk-layerwise runs; partial overall | `QuantizerStore` replaces each committed block's quantizers by references to its layer checkpoint (loaded on access, one file cached); resumed runs adopt committed layers' quantizers. In-memory runs return a plain `dict` (the model itself is in memory). `assemble_hf_checkpoint` still merges every layer's compact quantizers into one `quantizers.pt` in host memory ([quantizer_store.py](../auto_quant/calibration/quantizer_store.py)) | `tests/test_checkpoint_generations.py` (`test_committed_layers_serve_quantizers_from_disk`, `test_legacy_per_element_quantizers_load_from_layer_files`) |
| Hugging Face dataset revisions (F3) | **Resolved** for eval encodings; calibration token caches partial | `AUTOQUANT_DATASET_REVISIONS` pins a revision per corpus; `dataset_source()` resolves it (hub, else the local HF hub cache ref) to a commit, eval texts load at that commit and the commit keys the encoding cache, so a moved branch rebuilds it; without a resolvable commit the entry is validated by a digest of the loaded texts. Pins also reach calibration loads, but the user-managed calibration token cache (`cache/tokens/{model}-{dataset}_s{n}_blk{len}.pt`) is still keyed by name ([text_data.py](../auto_quant/calibration/text_data.py), [eval/data.py](../eval/data.py)) | `tests/test_eval_cache_coordination.py` |
| Mutable-teacher cache identity (F12) | **Resolved** | The identity contract is explicit and part of the key: `strict` (full hash), `sampled` (files / revision + samples; the caller asserts an unmodified teacher), `generation` (caller label required). API `auto` means `strict` unless a label is given; `python -m eval` loads the teacher itself and maps `auto` to `sampled`; `--fp-model-generation`. Strict hashing reads contiguous CPU tensors in place on a thread pool ([eval/kl.py](../eval/kl.py), [eval/runner.py](../eval/runner.py)) | `tests/test_eval_cache_identity.py` |
| Concurrent cache builders (F9) | **Resolved**; unlocked fallback where `flock` is unavailable | `cache_store.load_or_build()` takes an advisory `flock` on `.<entry>.lock`, re-reads, and builds only if still missing; used for encodings, reference hidden states and `lm_head` copies ([eval/cache_store.py](../eval/cache_store.py)) | `tests/test_eval_cache_coordination.py` (threads, three spawned processes, crashed builder) |
| GPTQ driver lifecycle (S2) | **Resolved** for the stage split; typed statistics / job states and a session-local Hessian device policy not done | `_run_gptq_family` is now `_open_session` → `_capture_calibration` → `_resume_session` → per block `_open_block` → `_quantize_gptq_block` (`_solve_serial_group` / `_solve_expert_stage`) → `_persist_block`; the closures became module functions with explicit `_Session`, `_Block` and `_GPTQPolicy` arguments. RTN shares the session, capture, resume and persistence stages ([driver.py](../auto_quant/calibration/driver.py)) | Bit-exact comparison below; existing driver tests |
| Hardware-gated tests | **Resolved** | `tests/_hardware.py` markers turn early returns into explicit skips with a reason | All CUDA / NCCL tests |

### Second-Pass Measurements (CPU only)

Peaks are distinct tensor storages allocated inside the measured call and alive at the same time, recorded by a dispatch-mode tracker (`tests/_memory.py`); allocator rounding is not modelled. "Before" is a snapshot of the working tree before this pass, "after" the current tree, on the same inputs; weights were identical in every pair. Timings are single runs on macOS ARM64 with the page cache warm (macOS `fsync` does not force the drive cache), so they are indicative only.

| Workload | Before | After |
| --- | ---: | ---: |
| `requant_layer`, 16 linears `[256, 512]`, auto width | 128.0 MiB | 80.0 MiB |
| Same, `AUTOQUANT_REQUANT_CHUNK_BYTES` = 32 MiB / 16 MiB | not supported | 40.0 MiB / 28.0 MiB (excess over the budget: statistics of jobs waiting for a later chunk) |
| `requant_layer`, 4 linears `[32, 256]` (regression test) | 4.03 MiB | 2.66 MiB (estimate 2.82 MiB) |
| Batched Phase-2 chunk, 16 jobs `[256, 512]`, pairs sharing `H` / `dXXT` | 104.0 MiB | 88.0 MiB (estimate 88.4 MiB) |
| Activation save, two 64 MiB bf16 banks, contiguous CPU | 0 MiB staged | 0 MiB staged |
| Activation save, banks not readable in place (stand-in for a CUDA bank) | 128.0 MiB staged | 8.0 MiB staged (`AUTOQUANT_ACT_STAGE_BYTES` = 8 MiB) |
| Activation restore into the banks | 128.0 MiB materialized | 8.0 MiB staged |
| Activation save / restore throughput (contiguous, page cache) | 4,019 / 8,979 MiB/s | 8,176 / 13,639 MiB/s (fsync on); 8,507 / 14,954 MiB/s (fsync off) |
| Live quantizer metadata after an 8-block disk-layerwise run (158 linears, group size 4) | 158 quantizers, 67,328 B | 0 live (served from layer files) |
| Strict teacher hash, 256 MiB fp32 | 2,840 MiB/s | 21,646 MiB/s (8 threads, in-place reads) |

### Unverified Without Hardware

- CUDA allocator peaks of ReQuant chunks and activation staging from CUDA banks (`test_cuda_chunk_peak_is_within_the_estimate`, `test_cuda_bank_staging_is_bounded`: skipped).
- NCCL object collectives in the generation commit / resume protocol (`test_two_rank_generations_nccl[*]`: skipped); gloo runs cover the protocol.
- The eight earlier CUDA / NCCL tests, now explicit skips: `test_two_rank_nccl_weights_are_identical`, `test_two_rank_nccl_rtn_weights_are_identical`, `test_four_rank_nccl_rtn_weights_are_identical`, `test_nccl_merge_stages_cpu_hessian`, `test_intra_parallel_matches_serial_cuda`, `test_batched_kernel_matches_serial_cuda`, `test_execute_jobs_batch_matches_serial_cuda`, `test_cuda_bf16_chunk_vs_nested`; `test_matches_autoquant_main_orig_if_present` is skipped because `/home/mayongge/AutoQuant-main-orig` is absent.
- GPU memory, production-model PPL and throughput: no GPU and no production checkpoint on this machine; **not measured**.
- Launched multi-node runs (per-rank memory scaling, shared vs node-local filesystems for layer files and manifests).

### Second-Pass Validation

| Item | Result |
| --- | --- |
| Full suite | **259 passed, 14 skipped** (all hardware / checkout gates), 6 warnings (pre-existing), 33.7 s; 48 tests added in this pass |
| Review's selected command | **92 passed** in 9.5 s |
| Bit-exact comparison with the tree before this pass | **100 cases, 24,816 tensors, 0 differences**: 15 algorithm configurations (GPTQ, GPTAQ, GPTQ / GPTAQ + ReQuant, RTN, RTN + ReQuant; per-channel, group size 4, act-order, static groups, clip search, early stop) × solve widths 1 / 4 / auto × calibration batch sizes 1 / 2, plus 4 disk-layerwise streamed runs (layer files and quantizers) and 3 two-rank gloo DP + EP runs (both ranks) |
| Mutation check | Each of 13 deliberate defects is caught by the targeted tests: commit without all ranks, local status without agreement (both fail through a 90 s collective timeout rather than hanging), prune before validation, no checksum verification, no layer attempt check, full staging copy, no Hessian sharing, materialize all lazy jobs first, quantizers kept live, no build lock, unpinned hub load, commit not in the identity, `auto` trusting files |
| New tests vs the tree before this pass | `test_requant_job_residency` 7 of 9 fail there (the 2 passing are first-pass controls); the generation, staging, revision and lock tests need APIs that did not exist |

Commands:

```bash
# Full suite and the review's selection
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
python -m pytest -q -p no:cacheprovider -rs tests/

# Second-pass tests
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q -p no:cacheprovider -rs \
  tests/test_checkpoint_generations.py tests/test_tensor_stream.py \
  tests/test_requant_job_residency.py tests/test_eval_cache_coordination.py \
  tests/test_eval_cache_identity.py tests/test_disk_layerwise_resume.py
```

Remaining after the second pass:
- `assemble_hf_checkpoint` holds every layer's compact quantizers at once to write `quantizers.pt`; in-memory runs keep their quantizers live.
- The ReQuant chunk estimate excludes allocator rounding, and statistics of jobs waiting for a later chunk stay resident outside the chunk budget (one `H` / `dXXT` per sequential group).
- Activation staging is bounded per tensor, but a checkpoint still writes `2A / W` bytes per committed boundary; `AUTOQUANT_ACT_EVERY` remains the I/O control.
- Layer files are validated by size and attempt token, not by content checksum.
- Calibration token caches are keyed by name, not by dataset revision.
- Non-zero ranks reference rank 0's layer files for committed quantizers; on node-local filesystems those references are unreadable there (only rank 0 uses the returned mapping).
- S2: typed statistics state, explicit job states and a session-local Hessian device policy are still open.

## Prioritized Findings

| ID | Priority | Finding | Observed evidence |
| --- | --- | --- | --- |
| F1 | P1 | Tensor-returning blocks overwrite a batch with its first sample's output | Two distinct samples became identical; maximum activation error 12 |
| F2 | P1 | ReQuant accumulates CUDA-derived statistics into a CPU Hessian without a transfer | Actual statistics hook rejected fake CUDA inputs with a CPU/CUDA device mismatch |
| F3 | P1 | Tokenized-input caches ignore tokenizer content changes | Second tokenizer received `[1,2,3,4]` instead of `[9,8,7,6]` |
| F4 | P2 | ReQuant materializes all jobs before applying the solve width and retains completed workspaces | Five jobs materialized before the first width-2 chunk; 30 tensor attributes remained after a serial solve |
| F5 | P2 | Hybrid context capture materializes an entire decoder prefix | Blocks 0–3 remained materialized after context capture |
| F6 | P2 | Failure paths leave hooks, wrappers, progress, or cache settings active | Capture wrapper and statistics hooks remained; `use_cache` stayed false |
| F7 | P2 | Resume accepts missing required activation tensors | Missing quant or FP activations were accepted with matching sample indices |
| F8 | P2 | Data-parallel ranks allocate full calibration banks before sharding | A rank owning 2 of 8 windows retained banks for all 8 |
| F9 | P2 | Concurrent cache writers share one temporary filename | One of two coordinated writers raised `FileNotFoundError` |
| F10 | P2 | Activation retention does not enforce a reduced retention limit | Switching from keep-50 to keep-2 left 10 activation files |
| F11 | P2 | Expanded group scales erase int4 storage savings | A 512-byte BF16 matrix produced a 640-byte symmetric int4 tensor payload |
| F12 | P2 | Sampled teacher fingerprints miss some in-memory weight changes | Changing `weight[0,1]` left the checkpoint identity unchanged |

P1 findings can directly break supported execution or alter the data used to quantify model quality. P2 findings affect memory bounds, recovery, concurrency, storage, or API reliability under the stated conditions. No permanent leak across successfully completed invocations is claimed solely from a high live-tensor count inside an active phase.

## F1 — Normalize Block Outputs Before Updating Activation Banks

**Priority: P1. Category: numerical correctness / activation writes.**

Sources: [driver.py:604–635](../auto_quant/calibration/driver.py#L604-L635), [test_batch_size_and_seed.py](../tests/test_batch_size_and_seed.py), [test_hybrid_requant.py](../tests/test_hybrid_requant.py).

`_run_block()` unconditionally returns `layer(...)[0]`. That is appropriate for a tuple whose first entry is the hidden-state tensor. For a block returning a tensor shaped `[batch, sequence, hidden]`, it instead selects the first sample and produces `[sequence, hidden]`.

`_forward_calibration_batches(update=True)` assigns that result to `activations[indices]`. Broadcasting silently duplicates the first sample's output across the batch. The same replay helper advances both quantized activations and the FP reference path, so the damage propagates into subsequent layers' calibration inputs.

**Reproduction:** use `arange(24).reshape(2, 3, 4)` as the activation bank and a block returning `hidden + 1` as a tensor. After one batch update, both samples are identical and the maximum absolute error is **12.0**. A control block returning `(hidden + 1,)` produces the correct result.

The existing batching regression uses a tuple-returning identity block. The repository's hybrid-model fixture returns a tensor, illustrating why the output contract must support both forms.

**Recommended change:** normalize the block result once at a shared replay boundary. Accept supported tensor/tuple/model-output forms, extract the hidden states, and validate their rank and exact batch/sequence shape before assignment. Reject a mismatched result instead of allowing broadcasting.

**Acceptance:** tensor and tuple blocks preserve every sample for batch sizes 1 and greater than 1, including an incomplete final batch. Compare an unquantized multi-layer replay against the normal model forward before evaluating quantization differences.

**Resolution (2026-10-19): resolved.** Every block forward reads its hidden states through `block_hidden_states()`. The result must have exactly the input's `[batch, seq, hidden]` shape, so a mis-shaped block now raises before the activation bank is touched. The finding is production-relevant: in transformers 5.20.1, decoder layers such as `Qwen3MoeDecoderLayer` return a bare tensor. Calibration with `batch_size > 1` therefore fed every window of a batch the first window's activations, and runs with that setting change, now correctly. Batch size 1 and tuple-returning blocks are bit-identical to the pre-fix tree. Tests cover tensor, tuple and output forms at batch sizes 1, 2 and an uneven 5/2 split; rejection of a mis-shaped output; four-layer replay equal to the model forward for batch sizes 1, 2 and 3; and batch-size-invariant Hessians through `run_gptq_family`.

## F2 — Honor the Hessian Storage Device Inside ReQuant Hooks

**Priority: P1. Category: device policy / CPU offload.**

Sources: [requant.py:1399–1479](../auto_quant/kernels/requant.py#L1399-L1479), [hessian.py](../auto_quant/kernels/hessian.py), [gptq.py](../auto_quant/kernels/gptq.py).

`requant_layer()` allocates `H` and optional `dXXT` using `hessian_storage_device()`. Inside its statistics hook, however, `x` remains on the module-input device. It computes `x.matmul(x.t())` there and adds the result directly to `H`.

When computation uses CUDA and `hessian_device=cpu` selects a CPU accumulator, the add mixes devices. The size heuristic can also select CPU storage for sufficiently wide matrices. The GPTQ accumulator already moves its inputs to the Hessian device; the standalone ReQuant hook does not follow that policy.

**Device-contract reproduction:** feed fake CUDA activations into the actual registered ReQuant statistics hook while selecting CPU Hessian storage. PyTorch raises `FakeTensorDeviceMismatchError` identifying `cpu` and `cuda:0`. This exercises the hook's device semantics without executing a physical CUDA kernel. The probe uses CPU transport outside the hook because this macOS PyTorch build has no CUDA backend.

**Recommended change:** compute/transfer accumulation inputs according to the actual accumulator device and dtype. Apply the same policy to the FP reference input and the cross term. Share a tested accumulation helper across GPTQ, GPTAQ, and ReQuant so normalization and placement remain consistent.

**Acceptance:** run CUDA block computation with CPU and CUDA Hessian storage and compare statistics/quantized results within justified tolerances. Include nonzero `dXXT`, uneven batches, and a policy selected through the size heuristic. Retain a hardware-independent device-contract test, while treating real CUDA validation as a separate requirement.

**Resolution (2026-10-19): resolved for the device contract; physical CUDA is untested.** `accumulate_hessian_()` is the single implementation of the token-normalized `H` / `dXXT` update. It moves inputs, and FP inputs for `dXXT`, to the accumulator's device and fp32 before the products. `GPTQ`, `GPTAQ`, `GPTQReQuant` and the hook registered by `requant_layer` (now the class `_GroupStatsHook`) all call it, and it is bit-exact with the historical formula. A test captures the hook that `requant_layer` actually registers and calls it with FakeTensor `cuda:0` inputs while CPU Hessians are selected, both explicitly and by the size heuristic, with and without `dXXT`. It passes now; the pre-fix hook raises `FakeTensorDeviceMismatchError` (cpu vs cuda:0) in all four cases. CPU-vs-CUDA numerical parity and uneven GPU batches still need CUDA-marked tests.

## F3 — Validate Token-Encoding Cache Identity Before Reuse

**Priority: P1. Category: cache correctness / evaluation inputs.**

Sources: [eval/data.py:28–112](../eval/data.py#L28-L112), [eval/kl.py:102–118](../eval/kl.py#L102-L118).

The reference-hidden cache now has stronger identity metadata, but `get_test_encoding()` still selects raw token caches using the tokenizer path basename plus a chat-template hash. It neither uses the new content fingerprint in that cache key nor validates tokenizer/dataset metadata when loading the tensor.

**Reproduction:** construct two tokenizers with the same basename and chat template but different vocabularies and encodings. Their content fingerprints differ. After caching the first tokenizer's `[1,2,3,4]`, the second tokenizer also receives `[1,2,3,4]`; disabling the cache correctly returns `[9,8,7,6]`.

A later hash of those cached IDs cannot repair the input selection: it can faithfully fingerprint the wrong token stream. This issue therefore remains relevant despite the reference-cache improvements.

**Recommended change:** introduce a versioned token-cache payload containing validated tokenizer identity, dataset identity/revision, split, and tokenization settings. Use a shared identity service for encoding and hidden-state caches. Include tokenizer backend configuration, normalization, special tokens, and merge rules where they affect encoding. Rebuild legacy entries when their identity cannot be established reliably.

**Acceptance:** changing vocabulary or tokenization behavior invalidates the encoding cache even if path names, lengths, and chat templates are unchanged. Changing dataset contents/revision must also have defined invalidation behavior. Identical tokenizer copies should still be able to share valid cache entries.

**Resolution (2026-10-19): resolved.**
- **Encoding cache.** It now stores versioned `{format, meta, input_ids}` entries keyed and validated by the tokenizer content fingerprint and a dataset identity:
  - The fingerprint covers the vocabulary, added and special tokens, chat template, init settings (excluding path-like keys), a digest of the fast-backend serialization (normalizer, pre-tokenizer, merges, post-processor) and the ids of fixed probe strings.
  - The dataset identity is the local mirror's file manifest (path, size, mtime) or the hub id / config, together with the split and the join format.
- **Rebuilds and sharing.** Legacy raw-tensor entries, unreadable entries and mismatched entries are rebuilt with a warning. Identical tokenizer copies at different paths still share entries.
- **Shared fingerprint.** The same fingerprint keys the reference-hidden caches.
- **Real-tokenizer check.** With transformers fast tokenizers, saved copies fingerprint equal, while a normalizer change with an identical vocabulary is detected.
- **Remaining (first pass).** A hub revision change for a non-mirrored dataset was not detected.
- **Second pass.** Hub revisions are pinned (`AUTOQUANT_DATASET_REVISIONS`) and resolved to a commit that keys the entry and the load; unresolvable revisions are validated by text content.

## F4 — Bound Device Residency, Not Just Solve Chunk Width

**Priority: P2. Category: live workspaces / memory peaks.**

Sources: [requant.py:130–161](../auto_quant/kernels/requant.py#L130-L161), [requant.py:183–291](../auto_quant/kernels/requant.py#L183-L291).

`_execute_requant_jobs()` transfers every job to the compute device before grouping jobs and applying `workers` as a chunk width. `_run_requant_jobs_batched()` then stacks those already-resident inputs into additional batch buffers.

The serial path also leaves materialized input tensors attached to completed job objects. The caller's job list therefore continues to own workspaces after their solve has finished. These objects are eventually reclaimable when their owners disappear; that eventual reclamation does not bound the peak during the active phase.

**Observed evidence:** an instrumented five-job execution with width 2 materialized all five jobs before solving chunks of sizes `[2,2,1]`. A separate real CPU serial execution left all **30** non-null tensor attributes attached to those five jobs afterward. The scheduling probe substitutes the device-transfer and solve callbacks; it does not measure CUDA allocation.

**Recommended change:** group using descriptors before transferring data, materialize only the active chunk, and release each completed chunk's temporary tensors explicitly. Avoid retaining obsolete `Q_w`, integer-code workspaces, and duplicated inputs after publishing final weights. Keep shared read-only statistics under an explicit owner rather than copying or clearing them ambiguously. Add a byte budget in addition to a job-count width.

**Acceptance:** verify materialization order and object lifetime on CPU. On CUDA, compare fixed-width runs with increasing total job counts, accounting separately for final model weights and necessary retained statistics. Peak solve-workspace residency should track the active chunk and declared byte budget. Test serial execution and fallback paths too.

**Resolution (2026-10-19): resolved for ownership and order; CUDA allocation is unmeasured.**
- **Grouping and chunks.** `_execute_requant_jobs()` groups jobs by a descriptor keyed on the target device while they are still parked. `_run_requant_jobs_batched()` materializes only its chunk.
- **Release.** Each job's inputs and workspaces (`W_orig`, `Q_w`, `W_int`, `scale`, `zero`, `H_orig`, `dXXT`, `invperm`) are released once its weight is published. This covers the serial path, the batched path (released as soon as the stacked solve inputs exist), and the early-stop / act-order fallback.
- **Byte budget.** `AUTOQUANT_REQUANT_CHUNK_BYTES` optionally caps one chunk's materialized input bytes. Chunking does not change results.
- **Tests.**
  - Five jobs at width 2 are materialized as chunks of 2, 2 and 1, each just before its solve; the old code materialized all five first.
  - After the solves, 0 of the 30 tensor attributes stay attached; the old code kept all 30.
  - Byte-budgeted and unbounded runs produce identical weights.
- **Remaining (first pass).** Stacked solve buffers duplicated the chunk's inputs, and a group's shared `H_orig` was duplicated per stacked job.
- **Second pass.** Jobs are copied (or lazily built) straight into the stacks, equal statistics are stacked once, initialization workspaces are freed before the sweeps, and the byte budget covers the estimated peak. CPU-measured peaks fell from 128 to 80 MiB (`requant_layer`) and from 104 to 88 MiB (batched chunk).

## F5 — Release Context-Capture Prefixes and Preserve Placement

**Priority: P2. Category: disk-layerwise residency / initialization peaks.**

Sources: [driver.py:256–311](../auto_quant/calibration/driver.py#L256-L311), [driver.py:375–418](../auto_quant/calibration/driver.py#L375-L418), [driver.py:1053–1085](../auto_quant/calibration/driver.py#L1053-L1085), [eval/layerwise.py:158–180](../eval/layerwise.py#L158-L180).

Hybrid context capture loads all blocks through the first occurrence of every layer type. With the first full-attention block at index 3, this materializes blocks 0–3 together. The helper restores the prefix to the device of the model's first parameter rather than restoring individual placements or returning unprocessed blocks to `meta`.

**Reproduction:** start with four meta decoder blocks and use an instrumented disk loader that hydrates their real CPU weights. After `_build_block_context()`, all four blocks remain materialized. The test validates residency/lifetime on CPU; it does not measure GPU memory or disk throughput.

For disk-layerwise calibration, persistent residency can be on CPU after restoration, while all prefix blocks are placed on the compute device during capture. This creates both a transient compute-device peak and a possible host-memory footprint larger than the intended streamed block. Reusing the helper in evaluation also introduces the prefix peak into otherwise layerwise forwarding.

**Recommended change:** stage prefix execution with bounded block residency. After capture, release unprocessed streamed blocks to `meta`; preserve each original device for non-streamed models. Make ownership of blocks hydrated solely for context discovery explicit. A fresh run needs cleanup just as a resumed run does.

**Acceptance:** assert materialized-block counts before, during, and after hybrid setup. Test fresh and resumed runs, CPU offload, and distinct block home devices. On CUDA, measure initialization peak separately from quantization peak.

**Resolution (2026-10-19): resolved.** `capture_per_type_kwargs()` replaces decoder blocks `0..last` with `_KwargsProbe` stand-ins for one forward:
- A stand-in records the kwargs the model passes and forwards its input unchanged. Attribute lookups (`layer_type`, `attention_type`, ...) fall through to the wrapped block.
- No block is hydrated, moved or executed, and the probes are removed in `finally`.
- This is valid because the model computes every mask before its decoder loop. This was verified for Qwen3.5-MoE / Qwen3-Next in transformers 5.20.1 and by the hybrid replay tests.

The other parts of the fix:
- `_build_block_context()` no longer hydrates prefix blocks under disk-layerwise.
- `ModulePlacement` restores the pre-block modules and block 0 to their own recorded devices, instead of the first parameter's device.
- The disk-layerwise integration test hydrates the real `DiskLayerwiseContext` from a safetensors checkpoint. At most one decoder block is materialized at any time (the old code had blocks 0–3 together after context capture), and the streamed result equals the in-memory run bit for bit.

Evaluation reuses the helper and therefore no longer adds a prefix peak. Distinct per-block home devices could not be exercised on a single CPU.

## F6 — Make Capture and Statistics Collection Exception-Safe

**Priority: P2. Category: reachable resources / retry behavior.**

Sources: [driver.py:559–601](../auto_quant/calibration/driver.py#L559-L601), [driver.py:1147–1194](../auto_quant/calibration/driver.py#L1147-L1194), [requant.py:1427–1479](../auto_quant/kernels/requant.py#L1427-L1479), [eval/layerwise.py:87–98](../eval/layerwise.py#L87-L98).

Several cleanup operations run only after a successful forward. `_capture_block_inputs()` can leave its catcher installed; GPTQ/ReQuant collection can leave hooks attached; and the drivers restore `use_cache` and stop progress only on the success path.

Evaluation now restores its block-0 capture wrapper in a `finally` block, which is useful. That narrow guard does not cover earlier validation failures or the entire evaluation operation's state changes.

**Fault-injection evidence:**

| Failure location | State observed after the exception |
| --- | --- |
| Initial calibration capture | `_Catcher` remained in the model and retained a 64-element activation buffer |
| GPTQ statistics collection | One forward hook remained; `use_cache` stayed false; progress remained active |
| Standalone ReQuant forward | One statistics hook remained attached |
| Evaluation input shorter than `seq_len` | An original `use_cache=True` became false before validation raised |

An attached statistics hook can retain the wrapper/group state and its tensors through the externally owned model. This is stronger evidence of retention than a high allocator-reserved-memory reading alone.

**Recommended change:** use scoped hook registration, capture-wrapper replacement, progress, and model-state guards. Restore saved settings in `finally`, validate inputs before mutating placement/settings, and release block-local resources on both outcomes. Preserve the original exception if cleanup also fails, while surfacing useful cleanup diagnostics.

**Acceptance:** inject failures before capture, during collection, during solving, and during checkpoint writes. Compare hook counts, wrapper identity, `use_cache`, and owned tensor references before/after. Verify that a subsequent operation on the same model succeeds without duplicate hooks or stale state.

**Resolution (2026-10-19): resolved for capture, statistics collection, the ReQuant forward and evaluation.**
- **Session state.** `run_gptq_family()` and `run_rtn()` run inside `_calibration_session()`, which disables `use_cache`, owns the progress bar, and restores or stops both on every exit.
- **Hooks.** Statistics hooks are scoped by `_removing_hooks()` (GPTQ family) and `try` / `finally` (`requant_layer`).
- **Block-0 capture.** The capture wrapper and module placement are restored in `finally`.
- **Evaluation.** `get_hidden_states()` validates its input before touching `use_cache` and restores `use_cache`, block 0 and placement on failure.

Fault-injection tests (failure at capture, during statistics collection, inside the ReQuant forward, at evaluation validation and in an evaluation block) show no remaining hooks or wrappers, `use_cache` restored and the progress bar stopped. A retry on the same model after a pre-solve failure matches a fresh run. All six tests fail on the pre-fix tree.

Weight rollback is intentionally out of scope: after a solve, the block may be partly quantized, and a retry reloads the model or resumes a committed boundary (documented on `_calibration_session`).

## F7 — Validate Complete Activation Checkpoints Before Restoring Them

**Priority: P2. Category: activation persistence / resume correctness.**

Sources: [driver.py:940–958](../auto_quant/calibration/driver.py#L940-L958), [disk_layerwise.py:378–427](../auto_quant/modeling/disk_layerwise.py#L378-L427), [run_quantization.py](../scripts/run_quantization.py).

The exact sample-index comparison in `_restore_inps()` is already present and correctly rejects different index lists. The remaining gap is validation of required tensor payloads. A missing quantized activation tensor is silently skipped. A missing FP activation tensor is also skipped even when the current driver has an FP bank to restore.

**Reproduction:** with matching sample indices, a checkpoint providing quantized activations but `saved_fp=None` updates the quantized bank and leaves the freshly captured FP bank unchanged. Conversely, `saved_inps=None` is accepted while the FP bank is restored. No exception reports the incompatible layer boundary.

The checkpoint payload also lacks a run-compatibility fingerprint. Matching sample indices alone cannot establish matching calibration tokens, seed, model revision, rotation, or quantization settings. The existing resolved run configuration is useful, but the inspected resume path does not compare a saved activation-generation identity with the requested run.

**Recommended change:** validate the entire checkpoint before modifying either bank. Require tensors according to the algorithm's actual needs; validate shape, dtype policy, layer boundary, rank/global sample mapping, and a versioned run identity. Use a manifest linking the layer checkpoint and every rank's activation checkpoint to one committed generation. Distinguish a missing optional FP bank from a missing required one.

**Acceptance:** missing required tensors, wrong boundaries, incompatible settings, or malformed shapes fail before any bank changes. Valid resume retains numerical agreement with uninterrupted execution. Preserve the existing exact-index check and improve its error message so mismatched identities are understandable even when sample counts are equal.

**Resolution (2026-10-19): resolved for validation and run identity; the cross-rank generation manifest is not implemented.**
- **Validation before mutation.** `_restore_inps()` validates the whole checkpoint before either bank changes: boundary (`layer_index`), rank, exact global sample ids (with readable ranges in the error), presence, floating dtype and shape of the quantized activations and, when this run keeps an FP bank, of the FP activations.
- **Optional FP tensor.** A saved FP tensor is ignored when the run keeps no FP bank.
- **Run identity.** Every activation checkpoint now stores an identity: calibration-token digest, model source / revision, a config fingerprint (quantization and rotation settings), `seqlen`, world size and sample count. A mismatch names the changed fields.
- **Legacy checkpoints.** Checkpoints without an identity resume with a warning.
- **Tests.** Six incompatible payloads are rejected with unchanged banks, identity mismatch and legacy handling are covered, and a crash at block 2 followed by a resume restarts at block 2 and reproduces the uninterrupted run bit for bit. Resuming with different calibration tokens is rejected.
- **Remaining (first pass).** Activation and layer files were linked by filename plus identity.
- **Second pass.** Resume uses committed generations recorded only after every rank published its files, agrees across ranks on the newest valid one, and prunes only afterwards.

## F8 — Store Rank-Local Activations and Budget Checkpoint Copies

**Priority: P2. Category: host/device memory scaling / activation I/O.**

Sources: [driver.py:559–601](../auto_quant/calibration/driver.py#L559-L601), [driver.py:1053–1077](../auto_quant/calibration/driver.py#L1053-L1077), [driver.py:1508–1526](../auto_quant/calibration/driver.py#L1508-L1526), [disk_layerwise.py:399–418](../auto_quant/modeling/disk_layerwise.py#L399-L418).

Both drivers allocate/capture the global activation bank before computing `local_js`. FP-enabled paths clone that entire bank. Each rank subsequently updates and persists only its own subset, while retaining storage for the unused global rows.

**CPU evidence:** the capture helper allocated 8 windows while an illustrative rank in a four-rank partition owned only 2. The two full banks occupied 4,096 bytes in the small test, versus 1,024 bytes for the owned rows. This checks allocation geometry; it is not a launched distributed-memory benchmark.

`save_activations()` additionally selects each local shard with advanced indexing and stages quantized and FP tensors on CPU before serialization. Those checkpoint payloads coexist with the activation banks. Atomic publication protects file visibility, but it does not make staging memory free. Retention limits also control saved files, not how much activation data is written over the run.

**Recommended change:** introduce a rank-local activation bank with explicit global sample IDs. Capture only owned windows, using a small separate sample for context discovery if needed. Make checkpoint staging bounded by chunks, and expose a checkpoint cadence independently of retention. Record actual bytes staged/written and time spent in activation I/O.

**Acceptance:** varying world size reduces the per-rank activation-bank footprint approximately with owned sample count, including uneven and empty shards. Save/load preserves global sample identity. Measure checkpoint staging separately from steady-state banks, and verify resume at the configured checkpoint cadence.

**Resolution (2026-10-19): partially resolved.** The parts that are done:
- **Rank-local banks.** Both drivers compute the rank's contiguous shard before capture. `_capture_block_inputs(..., sample_ids=...)` allocates and fills only the owned windows, and runs the first batch even for an empty shard so every rank captures the same context.
- **Indexing.** Block forwards iterate over local rows; the global ids travel with the checkpoint.
- **Checkpoint save.** Checkpoints save the banks whole, with no advanced-index gather, so a CPU bank is serialized without a staging copy.
- **Cadence and I/O stats.** `AUTOQUANT_ACT_EVERY` sets a checkpoint cadence independent of retention. Saved bytes and seconds are logged and accumulated on the context.
- **Tests.** A 2-of-8 shard holds exactly rows 2–3 of the global capture, and an empty shard holds none.

**Remaining (first pass):**
- A GPU-resident bank was copied to CPU in one piece per checkpoint.
- The per-rank memory reduction has not been measured in a launched distributed run (still unverified).

**Second pass:** banks are written and restored through one `AUTOQUANT_ACT_STAGE_BYTES` host buffer; with an 8 MiB buffer, a 128 MiB pair of banks that cannot be serialized in place staged 8 MiB instead of 128 MiB, and restore staged 8 MiB instead of materializing 128 MiB.

## F9 — Use Unique Temporary Files for Concurrent Cache Writers

**Priority: P2. Category: cache publication / concurrent evaluation.**

Sources: [eval/kl.py:174–180](../eval/kl.py#L174-L180), [eval/data.py:108–112](../eval/data.py#L108-L112).

Reference-cache publication uses atomic replacement, but every writer selects the same `path + '.tmp'`. Two evaluations sharing a reference key can overwrite or remove each other's temporary file. The token-encoding writer also writes directly to the final cache path, so a reader can encounter a partial file.

**Controlled concurrency reproduction:** two threads serialize valid identical reference entries to the shared temporary name, with a barrier before publication. One succeeds; the other raises **`FileNotFoundError`** when replacing a temporary file already consumed by the first writer. The probe serializes the writes themselves to isolate the shared-name race from possible concurrent serialization corruption.

**Recommended change:** allocate a unique temporary file in the destination directory, publish with atomic replacement, and clean up only that writer's temporary file. Add locking or a coordinated build-if-absent protocol if avoiding duplicate reference computation matters. Apply the publication/read-validation policy to token caches too. Rebuild unreadable derived caches with an informative diagnostic.

**Acceptance:** concurrent processes writing the same cache both complete safely or follow a documented cache-build coordination outcome; readers observe a complete valid entry. Add interrupted-write and unreadable-cache tests. Preserve the atomic layer-checkpoint behavior that already passes the control probe.

**Resolution (2026-10-19): resolved.** `atomic_torch_save()` writes each payload to its own `mkstemp` file in the destination directory. It applies the umask-derived mode, publishes with `os.replace`, and removes the temporary file when serialization fails. Reference-hidden, `lm_head` and token-encoding caches all use it, through `eval/cache_store.py`, as do activation and layer checkpoints. Unreadable derived entries are rebuilt with a warning.

Tests:
- Two writers of one key, held at a barrier before publication, both succeed and leave one valid entry. The pre-fix code raises `FileNotFoundError`, as the review reported.
- An interrupted write publishes nothing and leaves no temporary file.

Remaining (first pass): there was no build-if-absent lock. Second pass: `load_or_build()` serializes builders with a per-entry `flock`; three spawned processes and four threads compute an entry once.

## F10 — Enforce Retention Across Restarts and Policy Changes

**Priority: P2. Category: activation-cache disk lifecycle.**

Source: [disk_layerwise.py:399–418](../auto_quant/modeling/disk_layerwise.py#L399-L418).

The activation writer removes only the file at `current_layer - keep`. That maintains a rolling window during a clean sequential run with a constant policy. It does not prune older files left by a previous, larger retention policy or by some resumed histories.

**Reproduction:** save layers 0–9 with keep-50, switch to keep-2, then save layer 10. Ten files remain: layers `[0,1,2,3,4,5,6,7,9,10]`. The configured limit of 2 is therefore not an enforced directory bound.

**Recommended change:** reconcile existing activation files against a retention policy when resuming and after publishing a committed boundary. Parse layer/rank/generation explicitly. Prune only checkpoints outside the retained committed boundaries, respecting the common resume point across ranks. Validate retention values and define whether zero disables checkpointing or is rejected.

**Acceptance:** reducing retention after a restart converges to the documented bound, and pruning does not delete the only mutually usable resume generation. Cover interrupted runs, changed limits, uneven rank progress, and unrelated files in the directory.

**Resolution (2026-10-19): resolved.** Retention is now an instance policy:
- **Settings.** `act_keep` (env `AUTOQUANT_ACT_KEEP`, default 2) and `act_every` (env `AUTOQUANT_ACT_EVERY`, default 1) must be integers of at least 1; zero is rejected because resume needs a boundary. Under data parallelism `act_keep` is raised to 2, so ranks that crashed one save apart still share a boundary.
- **Pruning.** `prune_activations()` runs after every save and after `plan_resume()`. It keeps the newest `act_keep` boundaries no later than the current one, and removes later boundaries left by an interrupted run plus this rank's leftover temporary files. Other ranks' files and unrelated files are never touched.
- **Tests.**
  - The keep-50 → keep-2 scenario converges to layers `[9, 10]`.
  - Stale later boundaries are pruned.
  - A resume prunes around the agreed boundary while keeping the file it needs.
  - The cadence skips off-cadence boundaries, and invalid values are rejected.

## F11 — Compact Group Metadata Before Accumulating or Packing It

**Priority: P2. Category: metadata residency / deployment size.**

Sources: [quant_primitives.py:423–450](../auto_quant/kernels/quant_primitives.py#L423-L450), [int4_pack.py:142–163](../auto_quant/export/int4_pack.py#L142-L163), [driver.py:1389–1427](../auto_quant/calibration/driver.py#L1389-L1427).

The grouped GPTQ fix preserves the correct grid by retaining weight-sized scale and zero tensors. That correctness improvement should be preserved. Its representation, however, repeats group parameters for every column. The packer stores the full scale tensor in BF16.

**Reproduction:** a symmetric grouped-GPTQ matrix shaped `[2,128]`, group size 64:

| Tensor payload | Bytes |
| --- | ---: |
| Original BF16 weight | 512 |
| Packed int4 codes | 128 |
| Packed BF16 scale tensor | 512 |
| Total packed tensor payload | **640** |
| Retained FP32 quantizer scale + zero | **2,048** |

The packed payload is **1.25 times** the BF16 weight size, before serialization overhead. The quantizer's two FP32 metadata matrices occupy four times the BF16 weight storage. Asymmetric zero metadata can increase the packed payload further.

There is also a run-level ownership consequence: the drivers keep quantizers from previous layers in the returned dictionary. Moving full per-element metadata to CPU therefore still permits host memory to grow with the total number of quantized weights, even when decoder weights themselves are streamed. In the grouped GPTQ representation, two FP32 matrices require roughly `8 * M_total` bytes for `M_total` quantized weight elements. This estimate is conditional on that representation/dtype; native-dtype RTN metadata must be budgeted using its actual dtype.

**Recommended change:** retain compact per-group parameters plus an explicit column-to-group map where activation ordering requires one. Omit redundant symmetric zero tensors in serialized form. Teach broadcast planning, packing, and loading to consume the same representation. For disk-layerwise runs, persist completed layer metadata and expose an index/lazy mapping when compatible with the public result contract, rather than necessarily keeping every tensor in memory.

**Acceptance:** grouped packed payloads achieve a stated compression ratio against BF16 while preserving the numerical guarantees from R2/R3. Track metadata RAM across increasing layer counts. Cover static/dynamic groups, activation ordering, asymmetric zero ranges, distributed metadata layout, and compatible loading of existing per-element checkpoints.

**Resolution (2026-10-19): resolved for in-memory metadata, checkpoints, EP sync and int4 packs.** The core change:
- **Layout.** Group-wise quantizers store one `(scale, zero)` per column group (`[out, n_groups]`), plus a `g_idx` column → group buffer for dynamic act-order groups (`invperm // groupsize`).
- **Compute.** `expanded_params()` gathers per-column views where math needs them: fake-quant, code recovery, ReQuant jobs and the pack-time grid check.
- **Grouped RTN.** It is compacted after its unchanged clip search.
- **EP sync.** Sync plans use the compact shape. Receivers of act-order groups carry a `g_idx` placeholder, so every rank builds the same plan.
- **Int4 packs.** Entries gain `group_size` and an optional `int32` `g_idx`, and symmetric packs store no zero points.

Compatibility:
- Older per-element quantizers still compute, and pack in compact form when their groups are contiguous. Act-order per-element metadata, whose groups cannot be recovered, is stored per element.
- Older int4 packs dequantize unchanged.

Results for the review's `[2,128]`, group-size-64 example:

| | Before | After |
| --- | ---: | ---: |
| Packed payload | 640 B (1.25× BF16) | 136 B (3.76× smaller than the 512 B BF16 weight) |
| In-memory quantizer metadata | 2,048 B | 32 B |

Weights and expanded parameters are bit-identical to the per-element implementation across the grouped GPTQ, GPTAQ, GPTQ+ReQuant and RTN configurations in the 33-case comparison. Two-rank gloo EP parity, including `g_idx` sync, passes.

Remaining (first pass):
- The run-level `quantizers` dictionary was held in memory.

Second pass: disk-layerwise runs serve committed blocks' quantizers from their layer files (`QuantizerStore`); after an 8-block run no quantizer is live. Assembly still merges all layers into `quantizers.pt`.

## F12 — Treat Sampled Parameter Digests as Approximate Identities

**Priority: P2. Category: reference-cache validity for mutable models.**

Source: [eval/kl.py:58–99](../eval/kl.py#L58-L99).

The teacher fingerprint hashes at most 64 strided elements from each parameter. It consequently cannot establish that every parameter value is unchanged.

**Reproduction:** obtain `checkpoint_identity()` for an in-memory bias-free `Linear(128,1)`, change `weight[0,1]` by 10, and compute the identity again. The identities are identical because the sampled positions omit that element.

The scope matters: a changed checkpoint path, revision, or local file manifest can independently invalidate a disk-backed model. This finding concerns an in-memory teacher or mutation whose other identity fields remain unchanged. Identity equality was reproduced; full-model KL corruption was not benchmarked.

**Recommended change:** define a strict cache identity contract. Prefer immutable checkpoint revisions/content identities computed once on load; require an explicit caller-managed generation for mutable in-memory teachers, or use complete content hashing when strict validation is requested. Document sampled hashes as an optional approximation. Avoid flattening an entire noncontiguous large tensor into a temporary contiguous copy merely to obtain a small sample.

**Acceptance:** changing an unsampled parameter value invalidates strict-mode caches or requires a changed explicit model generation. Unchanged immutable teachers continue to share valid caches without repeated full-model hashing for every dataset.

**Resolution (2026-10-19): resolved.** `checkpoint_identity()` takes `identity="auto" | "strict" | "sampled"` and an optional caller-managed `generation`:
- **`strict`** hashes every parameter and buffer in bounded chunks (`model_content_digest()`).
- **`sampled`** is the documented approximation. Its samples are gathered by index, so a non-contiguous parameter is not copied, and the digest equals the previous one.
- **`auto`** uses `sampled` when a local file manifest or hub revision identifies the checkpoint, and `strict` otherwise.

`run_kl_ppl()` and `eval_ppl_datasets()` compute the identity once per run, and the eval CLI exposes `--ref-cache-identity`. Tests:
- The review's `Linear(128,1)` / `weight[0,1]` mutation now changes the `auto` and `strict` identities, while `sampled` stays equal by design.
- A generation label invalidates the identity.
- A disk-backed teacher defaults to `sampled`.
- Two datasets hash an in-memory teacher once.

Remaining (first pass): a disk-backed teacher mutated in memory after loading needed `strict` or a `generation`. Second pass: the contract is explicit — API `auto` is `strict` unless a generation label is given, `sampled` is an assertion that the teacher is unmodified (the eval runner makes it for the teacher it loads), and the chosen contract is part of the identity.

## Memory and Activation-I/O Budget

Let `A = N * S * H * b`, where `N` is the global number of calibration windows, `S` the sequence length, `H` the hidden width, and `b` the activation bytes per element. In an FP-enabled path:

| Resource | Current scale | Intended budgeting question |
| --- | --- | --- |
| Quantized + FP activation banks per rank | Approximately `2A` | Can this become approximately `2A / W` for `W` balanced ranks? |
| Local activation checkpoint payload | Approximately `2A / W` | Can staging use bounded chunks instead of full copied shards? |
| Aggregate activation writes over `L` saved boundaries | Approximately `2A * L` | What checkpoint cadence is worth its I/O cost? |
| Grouped GPTQ scale + zero metadata | Approximately `8 * M_total` bytes in the observed FP32 layout | Can compact groups and lazy layer results avoid model-sized host metadata? |
| ReQuant workspaces | All materialized jobs plus active stacked buffers | Can device residency follow a byte-limited active chunk? |
| Context discovery | A materialized prefix through the last required attention type | Can the prefix be executed with one streamed block at a time? |

For illustration, `N=128`, `S=2048`, `H=4096`, and BF16 activations give `A=2 GiB`. Two global banks consume approximately **4 GiB per rank** before FP sublayer caches, model blocks, or solve workspaces. With eight balanced ranks, rank-local banks would instead be approximately **0.5 GiB per rank**. Saving both banks at 40 boundaries writes approximately **160 GiB in aggregate across ranks**, excluding layer-weight checkpoints and file headers. These are size estimates, not measured throughput or peak-RSS results.

Evaluation has an additional peak worth profiling: `get_hidden_states()` holds input/output activation banks, accumulates normalized CPU hidden tensors in a list, and concatenates that list into another full hidden tensor. Consider writing normalized outputs into a preallocated CPU bank or consuming windows incrementally where the cache/metric API allows it. This is a source-level optimization opportunity; no allocator-peak measurement is claimed for it.

## Resource Ownership and Release Boundaries

| Resource | Current owner to inspect | Recommended release boundary |
| --- | --- | --- |
| Registered statistics hooks | Decoder modules through hook registries | Always detach at collection-scope exit, including exceptions |
| Capture wrapper and captured bank | Model block list / wrapper state | Restore the original block on every exit |
| FP sublayer inputs | `FPInputsCache` lists and wrapper references | Consume/release after the final actual group consumer |
| ReQuant input/workspace tensors | `_RequantJob` objects and job lists | Clear temporary ownership after the active chunk publishes its result |
| Hydrated setup blocks | Decoder block list | Return unused streamed blocks to `meta` after context discovery |
| Completed quantizer metadata | Run-level `quantizers` dictionary | Compact and persist; load completed layer metadata on demand where supported |
| Activation files | Per-rank activation directory | Prune committed generations according to an explicit retention policy |
| Token/reference cache temporary files | Individual cache writer | Unique writer ownership, atomic publication, scoped temporary cleanup |

`del layer` removes one Python reference; it does not remove other references held by the model, hooks, jobs, or dictionaries. Likewise, allocator-cache clearing releases unused cached memory, while live tensors retain their storage. The appropriate first step is to shorten ownership lifetimes, then measure allocated versus reserved memory. [PyTorch memory-management documentation](https://docs.pytorch.org/docs/2.14/notes/cuda.html#memory-management)

## Structural and Readability Recommendations

These are design recommendations supported by the ownership issues above. They are not six additional claims of reproduced numerical defects.

### S1 — Define One Public Block-Replay Contract

Extract model-independent capture/replay support from the large calibration driver into a shared modeling component. Evaluation currently imports private driver helpers to obtain block contexts; ReQuant also contains a separate batch-context resizing helper.

Give the shared component explicit responsibilities: normalize block output forms, validate activation shape, select per-type kwargs, and describe which dimension is a batch dimension for each context field. A generic rule based only on a dimension equaling the batch size is difficult to reason about for architecture-specific positional tensors.

Use names that distinguish `n_windows`, `n_tokens`, `batch_size`, and `global_sample_ids`. The Hessian accumulators count tokens while activation banks count windows. Explicit terminology would make normalization and sharding invariants easier to review.

**Success criterion:** calibration and evaluation use one tested replay contract; supported output types and context shapes have tests at that boundary. No caller must infer whether indexing `[0]` selects a hidden-state tensor or a sample.

**Status (2026-10-19): implemented.** [`auto_quant/modeling/block_replay.py`](../auto_quant/modeling/block_replay.py) owns the replay contract:
- output normalization and shape validation;
- `BlockContext` and batch resizing;
- hybrid detection;
- stand-in per-type kwarg capture;
- per-module placement.

Evaluation no longer imports private driver helpers, and ReQuant's duplicate resize helper was removed. The driver keeps private aliases for compatibility. Not done: a per-field schema for which context dimension is the batch dimension; resizing still matches the leading dimension against the captured batch size.

### S2 — Scope Resources Around a Session, Layer, and Collection Pass

The GPTQ-family driver currently spans more than 450 lines and mixes placement, FP capture, wrapper creation, Hessian collection/merge, solving, synchronization, persistence, and progress. Nested functions implicitly capture the layer index, module dictionary, cache, and policy, making both ownership and failure behavior difficult to see.

Introduce small lifecycle components such as `QuantizationSession`, `BlockWorkspace`, and a scoped hook collection, or equivalent context managers. A per-layer function can give temporary references a natural end-of-scope boundary before the next block is hydrated.

Use typed statistics state rather than string-keyed dictionaries for `H`, `dXXT`, token counts, cache cursors, and consumers. Represent parked, materialized, solved, and released job states explicitly enough to enforce valid transitions. Keep runtime device policy local to the session rather than relying on a process-wide preference for independent concurrent callers.

Restore temporary execution state after failure, but define weight recovery separately. A solve may already have modified a block: retry should reload the required FP block or resume a valid committed boundary, rather than promising a full-model in-memory rollback.

**Success criterion:** resources are owned by identifiable scopes, failures have a documented retry contract, and device changes can be inspected without following closure captures across hundreds of lines.

**Status (2026-10-19): partial.** Session, hook and capture scopes now exist (`_calibration_session`, `_removing_hooks`, `ModulePlacement`), and the drivers moved into session-scoped implementations behind unchanged public signatures. Second pass: the GPTQ-family driver is split into lifecycle stages with explicit `_Session` / `_Block` / `_GPTQPolicy` state (no closures), shared with RTN; results are bit-identical in 100 cases. Not done: typed statistics state, explicit job states, and a session-local Hessian device policy, which is still process-wide.

### S3 — Make Activation Ownership and Actual Consumers Explicit

Introduce an activation-bank abstraction that owns local windows and their global IDs, an optional FP bank, and checkpoint staging. Make required FP state depend on the chosen objective rather than on loosely coupled booleans.

Also narrow FP sublayer caching to actual consumers. [The cache-name selector](../auto_quant/calibration/driver.py#L453-L498) includes every non-routed group member, while [shared GPTAQ/ReQuant wrapper setup](../auto_quant/calibration/driver.py#L1126-L1145) attaches FP inputs only to the group's first wrapper. Some cached lists therefore survive until the layer-level clear without being consumed.

When collection runs on GPU and caching on CPU, independently caching q/k/v inputs can also repeat transfers/storage of a shared input. On CPU, views may share storage, so summing logical tensor sizes would overstate unique allocation; measure storage identity when evaluating this opportunity.

Resolve filtered consumer groups before choosing cache names. Expose consumption through a clear API, release entries after the final consumer, and use a queue/cursor with explicit ownership rather than relying on shared lists and `pop(0)` behavior. Preserve the intentional H-only treatment of routed experts whose FP and quantized token subsets may differ.

**Success criterion:** every retained FP input has a known consumer and release point; rank-local activation/checkpoint state has explicit global identity.

**Status (2026-10-19): partial.** Done:
- FP sublayer inputs are cached only for the first linear of each filtered consumer group (`_fp_cache_names`). The other members' lists were never read; results are unchanged.
- `requant_layer` releases each FP entry after its single consumer.
- Activation banks are rank-local with global ids.

Not done: an activation-bank abstraction, and replacing the `pop(0)` FP lists in GPTAQ / GPTQ+ReQuant.

### S4 — Separate Mathematical Quantization State From Its Storage Layout

Use one quantization-state representation for scales, zero points, group mappings, symmetry, bit width, and column ordering. Let compute materialize temporary broadcast views as needed, while checkpoints and int4 deployment retain compact metadata.

Centralize weight publication and quantizer recording. Make tensor replacement, shared storage, and CPU parking explicit in function contracts; a helper that appears to retrieve a quantizer should clearly disclose a device mutation. Preserve tied parameters and supported wrapper layouts where relevant.

Define a compatible serialization transition instead of silently changing tensor interpretation. Keep a loader for existing per-element metadata and test the new compact representation through all readers, including EP synchronization.

**Success criterion:** the same metadata describes the same grid in compute, checkpoint, synchronization, and deployment paths without repeated ad hoc expansion rules.

**Status (2026-10-19): implemented for group metadata.** One compact representation describes the grid in compute (`expanded_params()`), checkpoints, EP sync and int4 packs, and legacy per-element readers still work. Not done: centralizing weight publication and quantizer recording.

### S5 — Consolidate Derived Caches and Resume Checkpoints Behind Clear Contracts

Use a cache service for token encodings, reference hidden states, and reference heads: versioned metadata, shared identity rules, unique temporary files, atomic publication, and a defined recovery policy for unreadable derived entries.

Keep resume checkpoints under a separate, stronger contract. They describe a committed computational boundary and must validate algorithm/run compatibility; silently rebuilding an arbitrary missing activation tensor is not equivalent to rebuilding a derived token cache.

For disk resume, coordinate a generation manifest linking quantized layers and rank activation shards. Retention should act on committed generations, not merely filenames that happen to exist. Preserve the useful existing per-file atomic replacements and exact-index checks.

**Success criterion:** callers can distinguish a reusable derived artifact, a rebuildable cache miss, and an incompatible resume checkpoint without interpreting incidental loader behavior.

**Status (2026-10-19): implemented.** `eval/cache_store.py` gives derived caches a versioned, validated contract with atomic publication, rebuild-on-miss and (second pass) a per-entry build lock. Resume checkpoints keep the stricter validation of F7 and, since the second pass, a committed-generation manifest across ranks; retention acts on committed generations.

### S6 — Measure Cleanup and Keep Required Synchronization Explicit

There are multiple cleanup helpers with different behavior: [kernel cleanup](../auto_quant/kernels/hessian.py#L24-L41) can collect garbage and clear allocator caches; [evaluation cleanup](../eval/distribute.py#L50-L60) additionally synchronizes CUDA. Evaluation invokes cleanup inside window loops, while other paths do so at layer or phase boundaries.

Define cleanup scopes and profile them before changing frequency. Release owned workspaces first. Reserve expensive garbage collection/allocator operations for justified boundaries, and retain stream-completion guarantees when reducing global synchronization. An asynchronously submitted solve is not complete merely because its Python function returned.

Record phase duration, CPU RSS, tensor bytes by owner, CUDA allocated/reserved/peak bytes, and activation checkpoint bytes/time. On GPU, distinguish model weights, activation banks, metadata, and solve workspaces. Use events or suitable synchronization for valid timing, with detailed profiling kept separate from normal execution.

Replace broad silent catches around state transfers with narrow, actionable handling. Keep docstrings aligned with the actual algorithm-specific execution: for example, ReQuant uses shape batching while the RTN driver's parallelism description still refers to threads/streams. Treat a solve width and a memory budget as separate settings.

**Success criterion:** cleanup behavior has a documented purpose, memory trends are attributed to owners, and performance claims come from measurements with the correct synchronization.

**Status (2026-10-19): partial.** Done:
- Driver docstrings now describe the shape-batched `solve_intra_parallel` behavior.
- The silent `except Exception: pass` around quantizer CPU moves was removed (driver and layer checkpoint).
- Activation I/O bytes and seconds are recorded.

Not done:
- A unified cleanup policy.
- Profiling with CUDA allocated / reserved / peak bytes (CUDA-marked tests exist but are skipped here).

Second pass: CPU allocation peaks are measured with a dispatch-mode tracker for ReQuant chunks, `requant_layer` and activation staging; the solve width and the memory budget are separate settings (`solve_intra_parallel`, `AUTOQUANT_REQUANT_CHUNK_BYTES`).

## Implementation Plan and Acceptance Matrix

| Stage | Work | Acceptance evidence |
| --- | --- | --- |
| 1: Correct inputs and device contracts | F1–F3 | Tensor/tuple replay equivalence, preserved distinct windows, CPU/CUDA statistics placement, tokenizer/dataset invalidation |
| 2: Bound live state | F4–F6, F8 | Active-chunk materialization, completed-workspace release, bounded streamed-block residency, fault-safe hooks/settings, rank-local banks |
| 3: Reliable persistence | F7, F9, F10 | Required activation validation before mutation, safe concurrent cache publication, compatible committed generations, retention across restarts |
| 4: Compact and trustworthy metadata | F11, F12 | Documented compression ratio, bounded/lazy host metadata, strict teacher identity or explicit mutable-model generation |
| 5: Consolidate contracts incrementally | S1–S6 | Shared replay/cache/state interfaces, clear ownership scopes, parity tests preserving established numerics |

Recommended test cases:

| Area | Cases that should become regression tests |
| --- | --- |
| Activation writes | Tensor and tuple blocks; batch 1, batch 2, and uneven final batches; compare full FP propagation across multiple layers |
| Hessian placement | CPU/CUDA accumulation for GPU compute; nonzero cross terms; explicit and heuristic CPU policies |
| Workspace lifetime | Serial, width-limited batching, early-stop fallback, and activation-order fallback; inspect temporary owners separately from final weights |
| Streamed setup | Fresh/resumed hybrid stacks; count materialized blocks and verify individual device restoration |
| Failure cleanup | Errors before/during capture, collection, solve, and writes; verify hooks, wrappers, settings, and the documented recovery path |
| Resume | Missing FP/quant tensors, wrong boundary, wrong shape, changed calibration/run identity, and unchanged valid execution |
| Cache publication | Two writers, readers during publication, interrupted writes, unreadable derived entries, and complete metadata validation |
| Cache identity | Same path names with different tokenizers, changed tokenization/dataset revisions, unsampled teacher changes, and immutable teacher reuse |
| Storage | Grouped symmetric/asymmetric metadata, original column ordering, legacy loading, and payload size versus BF16 |
| Retention | Constant/reduced limits, old files from prior runs, interrupted histories, and a mutually valid distributed resume boundary |

Use CPU/fault-injection tests for ownership and contract checks. Use CUDA-marked tests for actual peak allocation, stream completion, and CPU/GPU transfer behavior; use distributed-marked tests for cross-rank consistency and checkpoint generation agreement. Report unsupported hardware as skipped/unexecuted rather than treating CPU checks as proof of GPU parity.

## Validation of the Fixes

| Item | Result / scope |
| --- | --- |
| Runtime | Python 3.11.17, PyTorch 2.14.1, transformers 5.20.1, `autoquant` Conda environment, macOS ARM64 (no CUDA) |
| Full suite (`tests/`) | **225 passed**, 6 warnings, 23.0 s; 142 before this work plus 83 new tests |
| Review's selected command (below) | **92 passed in 10.27 s** |
| New test files vs pre-fix snapshot | Defect-targeting tests fail and controls pass. `test_block_replay` 12 of 17 fail. `test_hessian_device_contract`: the 4 hook cases fail with `FakeTensorDeviceMismatchError`; the 6 wrapper controls pass; the 2 structural tests need the new API. `test_eval_cache_identity` 11 of 14 fail. `test_calibration_failure_cleanup` 6 of 6 fail. `test_disk_layerwise_resume` 19 of 20 fail; behavioral failures include 4 materialized blocks and `DID NOT RAISE` for missing tensors, while the retention tests also use the new constructor API. `test_requant_job_residency` 3 of 3 fail (5 jobs materialized before the first chunk; 30 retained tensors). `test_group_metadata_compact` 10 of 10 fail |
| Bit-exact comparison with the pre-fix tree | 33 configurations × weights and expanded quantizer parameters: all identical. Configurations: GPTQ, GPTAQ, GPTQ+ReQuant, GPTAQ+ReQuant, RTN and RTN+ReQuant; per-channel, group-size 4, act-order, static groups and clip search; 4-layer hybrid toy model; tensor-returning blocks at batch size 1; tuple-returning blocks at batch sizes 1 and 2. Tensor-returning blocks at batch size > 1 change by design (F1) |
| Disk-layerwise integration | Real `DiskLayerwiseContext` on a safetensors toy checkpoint: streamed result equals the in-memory run; crash at block 2 + resume equals the uninterrupted run |
| Distributed | Two-rank gloo/CPU EP parity for GPTQ / GPTAQ / GPTQ+ReQuant, including grouped act-order `g_idx` sync and compact layouts on every rank |
| Tokenizer fingerprint | Real transformers fast tokenizers: identical saved copies match, and a normalizer change with an identical vocabulary is detected |
| Not executed | Physical CUDA, NCCL, multi-GPU placement, CUDA memory peaks, production PPL / throughput, distributed memory scaling. The CUDA- and NCCL-gated tests returned early in this pass; they are explicit skips since the [second pass](#second-pass-remaining-limitations-2026-10-19), which also has its own validation table |

Full-suite command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
python -m pytest -q -p no:cacheprovider tests/
```

## Validation Performed in This Review

| Item | Result / scope |
| --- | --- |
| Runtime | Python 3.11.17, PyTorch 2.14.1, `autoquant` Conda environment |
| Source baseline | Current uncommitted working tree over commit `51f6914`; 125 source/config/test files fingerprinted |
| Existing selected tests | **92 passed in 10.17 seconds** |
| Targeted review probes | **13 completed**, covering the 12 findings and an atomic-write control |
| F2 | Actual registered statistics hook with FakeTensor CUDA inputs; no physical CUDA kernel execution |
| F4 | Instrumented materialization/solve ordering plus a real CPU solve and retained-object inspection |
| F5 | Actual context helper with an instrumented CPU/meta disk loader |
| F6 | Controlled forward/collection faults; state and hook ownership inspected afterward |
| F7 | Controlled checkpoint payloads; existing exact-index rejection confirmed as a positive control |
| F9 | Coordinated threads with serialized writes and a publication barrier; shared-temp-name race isolated |
| Atomic layer publication | Interrupted temporary write did not publish a final layer file; a subsequent valid write succeeded |
| Real GPU / production runs | Not executed; no measured CUDA peak, NCCL parity, production PPL, or throughput claim |

The diagnostic probes intentionally assert the presence of the observed behavior. They are evidence-gathering checks, not a replacement for regression tests that assert the corrected behavior.

Existing-test command:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 python -m pytest -q \
  tests/test_eval_config.py \
  tests/test_eval_layerwise_hybrid.py \
  tests/test_eval_ref_cache.py \
  tests/test_expert_stage_batching.py \
  tests/test_gptq_group_export.py \
  tests/test_int4_pack.py \
  tests/test_batch_size_and_seed.py \
  tests/test_io_optimizations.py
```

The recorded source-manifest SHA256 is `7367f04a534852e45c0dca36383976331653fd9ea4135883c69a9f467a58d417`. Source fingerprints were used to distinguish this review's baseline from the earlier commit-only report. Implementation changes remain proposed; this review adds documentation and preserves the pre-existing working-tree code.
