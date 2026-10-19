# AutoQuant Code Review and Modification Suggestions

> Historical baseline review. Subsequent working-tree implementation changes are examined in the [activation, cache, memory, and structural follow-up](code_review_memory_structure.md). The reproduction results below describe the original baseline.

Review date: 2026-10-18\
Branch: `experimental/expert-parallel-solve-verified`\
Reviewed commit: `51f6914921fd6044a32d6cdad94782932e16af31`

## Assessment

The highest-priority fixes concern evaluation correctness and preservation of quantization metadata. Hybrid evaluation can replay the wrong attention mask, grouped GPTQ export can lose the scales used for earlier groups, and asymmetric int4 export can wrap negative zero points into large positive values.

Seven findings were reproduced with focused CPU checks. The checks used small local tensors and the repository's toy model; they required no model or dataset downloads. A separate selection of existing tests passed: **24 passed in 22.28 seconds**. Passing those tests does not cover the failing cases described below.

This review covers the current quantization drivers, expert batching, int4 export, and evaluation configuration/cache paths. It is a focused correctness review, rather than a claim that every repository path has been audited. Implementation fixes have not been applied; the working-tree changes consist of documentation translations and this report.

| ID | Priority | Finding | Validation |
| --- | --- | --- | --- |
| R1 | P1 | Hybrid evaluation reuses the first block's attention context | CPU forward mismatch reproduced |
| R2 | P1 | Grouped GPTQ metadata loses earlier groups' scales during export | Int4 round-trip corruption reproduced |
| R3 | P1 | Asymmetric zero points are truncated to `uint8` | Negative zero-point wrapping reproduced |
| R4 | P2 | Expert batching changes sequential calibration even in serial mode | Different down-projection weights reproduced |
| R5 | P2 | Local dataset resolution runs before checkpoint configuration | Premature failure reproduced with controlled dependencies |
| R6 | P2 | A configured zero batch limit becomes the default of 16 | Actual YAML load reproduced |
| R7 | P2 | Reference cache keys collide for different checkpoints | Hidden-state and head cache collisions reproduced |

P1 identifies issues that can directly produce incorrect exported weights or evaluation results. P2 identifies configuration, cache, or behavioral issues that need correction or an explicit design decision. No P0 issue was established.

## R1 — Preserve Per-Type Attention Context During Hybrid Evaluation

**Priority: P1**

Sources: [eval/layerwise.py:115–164](../eval/layerwise.py#L115-L164), [tests/test_hybrid_requant.py:3–19](../tests/test_hybrid_requant.py#L3-L19).

`get_hidden_states()` captures kwargs at block 0 and builds one `layer_kwargs` dictionary. It reuses that dictionary for every decoder block. For a hybrid stack whose first block uses linear attention, the captured mask can be `None`, while later full-attention blocks require a causal mask.

The calibration driver already handles this distinction. The existing hybrid test explicitly documents why replaying block 0's mask across all block types is incorrect. The evaluation implementation reintroduces the same problem.

**Observed reproduction:** on the repository's unquantized toy model with four layers, sequence length 6, model seed 19, and input seed 9, the maximum absolute difference between a normal forward and `get_hidden_states()` was **0.51297164**. Both executions used identical model weights on CPU.

**Impact:** layerwise hidden states can differ from the actual model forward. PPL and KL computed from those states therefore evaluate altered attention behavior, which can invalidate comparisons of quantization quality.

**Suggested change:** share the per-layer/per-type context handling used by calibration with evaluation. Preserve each attention type's mask, positional inputs, and required arguments when replaying decoder blocks.

**Regression test:** compare layerwise hidden states against a normal unquantized forward on a stack containing both linear and full attention. Include cases where block 0 is linear attention and where it is full attention. Require agreement within a documented floating-point tolerance before testing quantized models.

## R2 — Retain All Group Scales and Zero Points for GPTQ Export

**Priority: P1**

Sources: [auto_quant/kernels/gptq.py:124–164](../auto_quant/kernels/gptq.py#L124-L164), [auto_quant/calibration/driver.py:1146–1155](../auto_quant/calibration/driver.py#L1146-L1155), [auto_quant/kernels/requant.py:1286–1296](../auto_quant/kernels/requant.py#L1286-L1296), [auto_quant/export/int4_pack.py:94–114](../auto_quant/export/int4_pack.py#L94-L114).

For a positive `groupsize`, GPTQ repeatedly fits `self.quantizer` to successive column groups. After the solve, the quantizer retains the parameters for its final group. Although the kernel accumulates a full `Scale` tensor, that tensor is attached to the layer only when `export_to_et=True`; the standard driver does not enable that path.

The int4 packer later reconstructs integer codes using the retained quantizer's scale and zero point. Earlier groups are consequently interpreted using the final group's parameters.

There is a related ownership issue with `static_groups=True`: the driver stores the quantizer object before the solve, while the kernel can replace `self.quantizer` with a group-specific object. The stored dictionary entry can then refer to the original object.

**Observed reproduction:** use one linear row `[0.1, 0.2, 8.0, 16.0]`, 4-bit symmetric GPTQ, `groupsize=2`, an identity Hessian, and disabled clip search.

| Stage | Weight values |
| --- | --- |
| After GPTQ fake quantization | `[0.1142857, 0.2, 6.8571434, 16.0]` |
| After int4 packing and dequantization | `[0.0, 0.0, 6.84375, 15.96875]` |

The retained scale shape was `[1, 1]`. The first group became zero, and the maximum absolute weight difference was **0.2**.

**Suggested change:** define complete group metadata, including scales, zero points, and any column-to-group mapping required by activation ordering. Use that representation consistently for checkpoint saving, expert-parallel synchronization, and int4 packing. Refresh the driver's quantizer reference after any solve that replaces the quantizer object. As an interim safeguard, reject grouped GPTQ packing when complete group metadata is unavailable.

**Regression test:** round-trip grouped GPTQ weights through packing and loading using groups with substantially different ranges. Cover dynamic/static groups, symmetric/asymmetric quantization, activation ordering, and expert-parallel metadata synchronization.

## R3 — Preserve the Range of Asymmetric Zero Points

**Priority: P1**

Sources: [auto_quant/kernels/quant_primitives.py:180–201](../auto_quant/kernels/quant_primitives.py#L180-L201), [auto_quant/export/int4_pack.py:102–106](../auto_quant/export/int4_pack.py#L102-L106).

The groupwise asymmetric fitter computes `zero = round(-xmin / scale)` without requiring zero to lie inside the group's observed range. An entirely positive group can therefore have a negative zero point; an entirely negative group can require a zero point above the unsigned code range.

`pack_linear_weight()` casts every asymmetric zero point to `torch.uint8`. Values outside `[0, 255]` wrap, changing the meaning of the packed weights.

**Observed reproduction:** a 4-bit asymmetric group `[1.0, 2.0]`, group size 2, with clip search disabled:

| Quantity | Result |
| --- | --- |
| Fitted zero point | `-15` |
| Stored zero point after `uint8` conversion | `241` |
| Fake-quantized weights | `[1.0, 2.0]` |
| Packed/dequantized weights | `[-16.121582, -15.118164]` |
| Maximum absolute weight difference | `17.121582` |

**Suggested change:** store zero points in a representation that preserves their actual range, such as float32 or a validated signed integer type. Keep the loader and serialized format consistent. If the intended format requires bounded unsigned zero points, impose that constraint during parameter fitting and assess the resulting change to quantization behavior. Clamping or casting only at export cannot preserve the existing weights.

**Regression test:** pack and reload all-positive, all-negative, mixed-sign, and constant groups. Check zero-point preservation and weight round-trip error separately from scale compression error.

## R4 — Respect Dependencies When Batching Expert Groups

**Priority: P2**

Sources: [auto_quant/calibration/driver.py:698–715](../auto_quant/calibration/driver.py#L698-L715), [auto_quant/calibration/driver.py:1200–1213](../auto_quant/calibration/driver.py#L1200-L1213), [auto_quant/modeling/analyzer.py:389–409](../auto_quant/modeling/analyzer.py#L389-L409).

`_partition_sequential_groups()` puts consecutive routed-expert groups into one `expert_batch`, including an expert's input projections and its dependent down projection. The driver collects every group's Hessian in one forward before solving any of those groups.

As a result, down-projection statistics are captured before quantization of the upstream gate/up projections. A sequential GPTQ execution instead captures those statistics after the preceding group has been quantized. This batching occurs even when `solve_intra_parallel=1` and `expert_parallel_solve="false"`.

**Observed reproduction:** on the local one-layer toy MoE, with model seed 23 and calibration seed 29, compare the default path against the same driver forced to process each sequential group individually. Expert down-projection weights differed by up to **0.02476842**, despite both runs selecting serial solve width and disabling expert parallelism.

This establishes a change in calibration semantics. Its effect on real-model PPL and runtime was not measured in this review.

**Suggested change:** batch independent groups at the same dependency stage. Solve and synchronize gate/up projections before collecting down-projection statistics. If collecting all expert statistics in one pass is an intentional approximation, expose it as a separate documented option and measure its accuracy/runtime tradeoff against the sequential reference.

**Regression test:** compare the optimized path with an explicitly sequential reference. Comparing EP on versus off within the same optimized path cannot detect a shared change in calibration semantics.

## R5 — Apply Checkpoint Defaults Before Resolving Local Datasets

**Priority: P2**

Source: [eval/runner.py:59–70](../eval/runner.py#L59-L70).

`run_benchmark()` calls `resolve_eval_datasets()` before loading checkpoint configuration. When the caller omits `dataset_root`, the resolver receives `None` even if the checkpoint's `config.yaml` supplies the correct local mirror path.

With hub fallback disabled, dataset resolution can raise before checkpoint defaults are read. With fallback enabled, diagnostics can describe the wrong root.

**Observed reproduction:** an isolated call with controlled resolver/config-loader dependencies recorded only `resolve(dataset_root=None)`. The resolver raised, and the checkpoint loader was never called. This check verifies call ordering; it does not load an actual evaluation corpus.

**Suggested change:** load checkpoint configuration, merge explicit arguments with checkpoint defaults, and then resolve datasets using the effective root. Keep explicitly supplied arguments authoritative.

**Regression test:** omit the CLI root, set a valid root only in checkpoint configuration, disable hub fallback, and verify successful local resolution. Also verify that an explicit CLI root overrides the checkpoint value.

## R6 — Preserve an Explicit Zero Evaluation Batch Limit

**Priority: P2**

Sources: [eval/checkpoint.py:75–78](../eval/checkpoint.py#L75-L78), [eval/runner.py:79–81](../eval/runner.py#L79-L81).

The checkpoint loader uses `raw.get("eval_max_batches", cfg.eval_max_batches) or cfg.eval_max_batches`. Because zero is falsy, a configured value of `0` becomes the default `16`.

The runner explicitly treats non-positive limits as full-set evaluation, so the loader prevents that intended interpretation from reaching the runner.

**Observed reproduction:** loading an actual temporary `config.yaml` containing `eval_max_batches: 0` returned `eval_max_batches == 16`.

**Suggested change:** distinguish a missing/null value from zero. Preserve zero through configuration loading, or normalize it explicitly to the representation used for unlimited evaluation. Avoid boolean fallback for numeric fields whose zero value has meaning.

**Regression test:** cover missing, null, zero, negative, and positive limits, including the distinction between checkpoint defaults and explicit CLI overrides.

## R7 — Include Checkpoint and Input Identity in Reference Cache Keys

**Priority: P2**

Sources: [eval/kl.py:34–65](../eval/kl.py#L34-L65), [eval/kl.py:96–124](../eval/kl.py#L96-L124).

`_model_cache_tag()` uses only the final component of the model path, sanitizes it, and truncates it to 80 characters. Reference hidden states and the copied language-model head are then loaded based on file existence, without checking checkpoint or input identity.

**Observed reproduction:** `/models/original/Model` and `/models/finetuned/Model` both produced the tag `Model` and identical hidden-state and head cache paths under the same dataset root.

**Impact:** an evaluation of a different checkpoint can reuse an earlier teacher's cached states or head. Changes to tokenizer or dataset content can also leave existing cache entries incompatible. Cache-key collisions were reproduced; the resulting change in full-model KL was not benchmarked.

**Suggested change:** include a stable checkpoint identity/revision and fingerprints of the tokenizer and evaluated token stream in cache metadata. Include relevant evaluation settings, validate metadata before loading, and use the same identity for hidden states and the head. Rebuild caches on any mismatch.

**Regression test:** use distinct checkpoints with the same directory name and verify different cache identities. Also verify invalidation when tokenized input or tokenizer identity changes, even if tensor shapes remain compatible.

## Suggested Implementation Order

Address the P1 findings first, followed by the expert-calibration behavior and evaluation configuration/cache changes. Each item below can be reviewed as a separate change with a specific acceptance criterion.

| Priority | ID | Proposed modification | Acceptance criterion |
| --- | --- | --- | --- |
| P1 | R1 | Extract shared block-context handling for calibration and evaluation; select attention masks and positional arguments for each layer type. | Layerwise and normal unquantized forwards agree on mixed-attention stacks within a documented numerical tolerance. |
| P1 | R2 | Persist all group scales, zero points, and column mappings; refresh quantizer references after static-group solves; update synchronization and packing to consume the complete metadata. | Grouped GPTQ packing preserves each group's weights within the declared scale-storage tolerance, including static groups and activation ordering. |
| P1 | R3 | Replace unconditional `uint8` zero-point storage with a representation that preserves validated values; update serialization and loading together. | Positive, negative, mixed-sign, and constant groups round-trip without zero-point wrapping or unintended sign changes. |
| P2 | R4 | Batch expert solves by dependency stage; collect down-projection statistics after upstream projections have been solved and synchronized. | The exact path agrees with an explicit sequential reference; any approximate path requires an explicit option and measured accuracy/runtime results. |
| P2 | R5 | Apply checkpoint defaults and explicit argument overrides before resolving evaluation datasets. | A checkpoint-only dataset root works with hub fallback disabled, and an explicit caller-supplied root takes precedence. |
| P2 | R6 | Replace truthiness-based numeric fallback with explicit missing/null handling. | A configured limit of zero reaches the runner's unlimited-evaluation handling; missing, null, negative, and positive values have documented behavior. |
| P2 | R7 | Fingerprint checkpoint, tokenizer, tokenized inputs, and relevant evaluation settings; validate cache metadata before reuse. | Different checkpoints with identical directory names cannot share reference caches, and changed inputs invalidate stale entries. |

## Additional Maintenance Recommendations

- Update the expert-parallel roadmap in [todo_expert_parallel_solve.md](todo_expert_parallel_solve.md). It still lists GPTQ/GPTAQ integration and packed broadcasts as future work, although the current driver and distributed helpers implement these paths. Translation preserved the original implementation-status statements.
- Use a dedicated capture exception and `try/finally` in layerwise evaluation. The current bare `ValueError` catch can also swallow unrelated model errors, while exceptions can leave a capture wrapper or modified cache settings in place.
- Add the failing cases above to automated CPU checks, and maintain separate CUDA/NCCL parity checks for expert-parallel synchronization. Preserve exact dependency versions with benchmark results so numerical differences can be investigated across environments.

## Validation Performed

| Component | Environment / Result |
| --- | --- |
| Host | macOS 27.0.1, ARM64 |
| Conda | 26.9.3 |
| Environment | `autoquant` |
| Python | 3.11.17 |
| PyTorch | 2.14.1 |
| Transformers | 5.20.1 |
| Focused review checks | All seven findings reproduced on CPU; R5 used controlled dependency substitutes |
| Selected existing tests | 24 passed in 22.28 seconds |
| GPU/distributed validation | CUDA/NCCL and MPS execution were not tested |

The existing-test selection was:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q \
  tests/test_expert_parallel_solve.py \
  tests/test_int4_pack.py \
  tests/test_clip_scale_search_chunk.py \
  tests/test_batch_size_and_seed.py \
  tests/test_requant_batch_parallel.py
```

The focused reproductions additionally exercised an unquantized hybrid forward, grouped GPTQ packing, asymmetric packing, a sequential expert reference, checkpoint YAML loading, runner call ordering, and reference-cache path generation. Their observed values are recorded in the corresponding findings above.

Real-model quality, throughput, CUDA stream behavior, NCCL collectives, and multi-GPU resume were outside the executed checks. No claim of end-to-end GPU parity or performance improvement follows from the CPU results.
