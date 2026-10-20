# Follow-up Review: Resume Identity, Export, and Quantizer Edge Cases

Date: 2026-10-19  
Branch: `experimental/expert-parallel-solve-verified`  
Base commit: `51f6914921fd6044a32d6cdad94782932e16af31`  
Target: the current working tree, including both implementation passes described in `code_review_memory_structure.md`.

Five additional defects were reproduced on CPU. This review preserves the existing staged and unstaged implementation changes. The findings below describe behavior still present after the previous fixes; they do not repeat the original F1–F12 findings as though those fixes were absent.

| ID | Priority | Remaining defect | Reproduced result | Status |
| --- | --- | --- | --- | --- |
| N1 | P1 | Resume identity does not identify local source weight contents | Replacing the source checkpoint leaves the identity unchanged; resume skips old layers | Resolved |
| N2 | P1 | Strict teacher-cache identity omits computation-relevant model configuration | Identical weights with SiLU versus ReLU share cached hidden states | Resolved |
| N3 | P1 | HF assembly bypasses the committed-generation contract | Uncommitted layers are exported; missing decoder layers are copied from the FP source | Resolved |
| N4 | P2 | Legacy adoption writes an attempt token its activation files do not contain | The first resume starts at block 2; a second resume starts at block 0 | Resolved |
| N5 | P2 | Group-size-one activation-order metadata is mistaken for legacy per-element metadata | Expanded scales are wrong; int4 packing rejects all 24 weights in the example | Resolved |

**Status (2026-10-19, later the same day):** all five are resolved in the working tree (uncommitted); see [Resolution](#resolution). GPU and NCCL variants remain unverified.

P1 denotes incorrect model/reference selection or an export that can silently mix incompatible state. P2 denotes a reproducible recovery or supported-configuration failure. GPU memory peaks, production-model accuracy, and NCCL behavior were not measured in this review.

## N1 — Identify the Actual Source Weights Before Resuming

Source: [`_checkpoint_run_identity`](../auto_quant/calibration/driver.py#L818-L841), [`_resume_session`](../auto_quant/calibration/driver.py#L1127-L1168).

The run identity includes calibration tokens and a fingerprint of the quantization configuration. Its model-source fields are only `model.config._name_or_path` and `_commit_hash`. It does not identify the local safetensors contents, the model configuration, or the disk context's actual source files. A checkpoint replaced or fine-tuned in the same directory can therefore match an earlier run's identity.

**Reproduction:** interrupt a real toy disk-layerwise run before block 2. Modify weights in blocks 0 and 2, overwrite the same source `model.safetensors`, and resume with the updated reference model and unchanged quantization/calibration settings. The old and new run identities are equal. Resume accepts the old boundary and sets `start_layer=2`. Block 0 in the resulting checkpoint differs from a fresh run on the updated source, including `mlp.experts.0.gate_proj.weight` and `mlp.experts.0.down_proj.weight`.

This can combine old solved blocks and activations with newly loaded source blocks. The generation protocol correctly recognizes its own saved files, but it cannot establish that those files belong to the source now requested.

**Recommended fix:** establish a source identity once per session from an immutable revision or a content identity of the actual checkpoint and its index/configuration. Bind it to the manifest and activation headers. Include relevant model configuration and execution dtype in the compatibility contract, bump the identity version, and define legacy handling explicitly. Avoid reading the full checkpoint again for every layer.

**Regression:** replacing source weights at the same path must fail before adopting/pruning a resume boundary. An unchanged source must resume with the same weights as uninterrupted execution.

## N2 — Include Model Semantics in Strict Reference-Cache Identity

Source: [`model_content_digest`](../eval/kl.py#L120-L143), [`checkpoint_identity`](../eval/kl.py#L146-L206), [`get_or_build_ref_cache`](../eval/kl.py#L305-L387).

Strict identity hashes parameter and buffer values but does not fingerprint the effective model configuration or model implementation/class. Equal tensors do not imply equal forward computation. Configuration can select activation functions and other behavior without changing tensor shapes or values.

**Reproduction:** construct two tiny, real `LlamaForCausalLM` instances without downloading a checkpoint. Set `hidden_act="silu"` for one and `hidden_act="relu"` for the other; copy the first model's state dict into the second. Both models produce identical `checkpoint_identity(identity="strict")` values. Build the reference cache for the first, then request the second on the same token IDs. The second receives the first model's cached hidden states. Against the second model's fresh layerwise forward, the maximum absolute hidden-state error was **0.03719507157802582** with the recorded seed.

The new explicit mutable-teacher contract catches weight mutations, but this example violates cache validity even when every parameter and buffer is covered by the full hash.

**Recommended fix:** include a canonical fingerprint of the effective model configuration and model type/class in the reference identity. Document execution-affecting overrides that cannot be inferred from configuration and require a generation label for them. Version the cache identity so previously built entries are invalidated when needed.

**Regression:** identical state dicts with different effective activation functions must rebuild hidden caches. Equivalent model copies should still reuse valid entries. Compare cached results with a fresh forward for each configuration.

## N3 — Make Export Honor Committed Generations

Source: [`assemble_hf_checkpoint`](../auto_quant/modeling/disk_layerwise.py#L1020-L1093).

Assembly globs every `layer_*.pt` file. It warns if the manifest is incomplete or unreadable, then continues. It does not select and validate layer files through the manifest's committed records. Any source tensor not emitted from a saved layer is subsequently copied from the original source checkpoint, including tensors belonging to missing decoder blocks.

**Reproduction:** use a two-layer safetensors source whose layer weights contain values 1 and 2. Commit only layer 0, with quantized value 10, in the manifest. Leave an uncommitted layer-1 file with value 99. Assembly succeeds and exports layer 1 as 99. Remove that uncommitted file and assemble again: assembly succeeds with layer 0 equal to 10 and layer 1 equal to its original FP source value 2.

Both cases produce apparently usable HF exports despite the manifest recording no completed run. The resume protocol's validation is therefore bypassed at the final publication step.

**Recommended fix:** validate a completed, compatible generation and the complete expected decoder-layer set before writing a normal export. Resolve layers from committed records and validate their attempt/integrity metadata. Restrict copying source tensors to the intended non-block or deliberately unquantized state. If partial export is a desired feature, require an explicit mode and identify its mixed state in the output metadata. Validate before publishing output files.

**Regression:** default assembly rejects incomplete, missing, stale, and uncommitted layer sets without publishing a final checkpoint. A valid completed run must export and reload with unchanged weights. Keep backward compatibility deliberate for directories that predate manifests.

## N4 — Make Legacy Adoption Safe Across Repeated Interruptions

Source: [legacy generation creation](../auto_quant/modeling/disk_layerwise.py#L749-L789), [attempt validation](../auto_quant/modeling/disk_layerwise.py#L695-L710).

When adopting pre-manifest activation files, `_adopt()` records `Generation(..., attempt="legacy", ...)`. Those legacy activation payloads have no `attempt` field. On the next resume, `_validate_activations()` requires `ckpt.get("attempt") == gen.attempt`, so `None != "legacy"` invalidates every adopted generation.

**Reproduction:** interrupt a toy run before block 2 and convert its activation files to the supported pre-manifest layout. The first `plan_resume()` returns **2** and writes the adopted manifest. Simulate another interruption immediately after adoption, before any new layer commits. A second `plan_resume()` returns **0**, rejecting both previously usable boundaries and discarding their activation references.

The current legacy regression resumes all the way to completion in one attempt, so it does not exercise this migration window.

**Recommended fix:** represent legacy provenance explicitly and validate it consistently, or atomically migrate the activation files and manifest to matching generation metadata. Preserve the attempt check for newly written files. Repeated adoption/resume must be idempotent.

**Regression:** resume an adopted legacy directory, interrupt before the next commit, and resume again. Both attempts must choose the same usable boundary, including distributed variants when available.

## N5 — Honor Explicit Group Maps Even When Metadata Width Equals Input Width

Source: [`WeightQuantizer.group_index`](../auto_quant/kernels/quant_primitives.py#L383-L397), [`group_param_quantizer`](../auto_quant/kernels/quant_primitives.py#L486-L541), [packed-entry group interpretation](../auto_quant/export/int4_pack.py#L90-L96).

`group_index()` assumes a scale width equal to the input width means legacy per-element metadata and returns `None` before inspecting `g_idx`. With `group_size=1`, compact group metadata has exactly that width. Dynamic activation ordering still requires the explicit column-to-group map; the shape shortcut ignores it.

**Reproduction:** quantize a `[3,8]` matrix with GPTQ, `groupsize=1`, and `actorder=True`. The resulting `g_idx` is `[7,6,5,4,3,2,1,0]`. `expanded_params(8)` returns scales in group order instead of original column order. The maximum scale error against `scale[:, g_idx]` is **0.246712327003479**. Packing the solved weights raises an off-grid error for **24/24** elements, with maximum weight error **1.661**.

**Recommended fix:** use an explicit representation/layout contract, or give a present valid `g_idx` precedence over shape-based legacy detection. Apply the same rule to compute, code recovery, synchronization, and packed-entry dequantization. Preserve genuine legacy per-element quantizers without a group map.

**Regression:** cover group sizes 1, an intermediate size, and the full input width; dynamic/static activation ordering; symmetry/asymmetry; code recovery; and pack/dequantization round trips. A supported configuration must either produce consistent metadata or be rejected before solving with a clear validation error.

## Validation

- Five focused CPU diagnostic cases reproduced all five findings. They were executed from a temporary harness, without changing implementation or regression-test files.
- The existing suite produced **253 passed, 14 skipped**, plus six distributed tests blocked before execution by sandbox restrictions on local socket binding.
- Re-running those six tests with permitted local loopback access produced **6 passed in 8.46 seconds**. Across the two runs, all **259 executable existing tests passed**; 14 hardware/checkout-gated cases remained skipped.
- Passing existing tests does not cover the new cases: repeated legacy interruption, changed source contents at the same path, effective-model configuration changes under strict identity, incomplete assembly, or group-size-one dynamic ordering.
- Physical CUDA peaks, NCCL, production-model PPL, and throughput remain unverified. CPU results are not presented as GPU parity evidence.

## Resolution

Each finding was reproduced first on CPU with the scenario described above. The same reproductions now report the corrected behavior. Valid runs are numerically unchanged: an unchanged source still resumes bit for bit, complete runs export the same tensors, and quantizers of every other group size compute as before.

| ID | Fix | Reproduction after the fix |
| --- | --- | --- |
| N1 | The run identity is now version 2. **`source`** is the content identity of the checkpoint the blocks are hydrated from (`ShardedSafetensorsLoader.content_identity`, computed once per `DiskLayerwiseContext` and cached): for each shard its size, its whole safetensors header and a strided data sample (16 × 64 KiB; the whole data region when it is ≤ 1 MiB), plus whole-file digests of `config.json` and the shard index. Paths and modification times are left out, so ranks reading node-local copies agree. **`model_semantics`** is the model class plus a digest of its configuration without provenance keys. **`dtype`** is the hydration dtype. The identity goes into the manifest and every activation header as before, and `_check_manifest` rejects a mismatch before anything is adopted or pruned. Legacy handling is explicit: a version-1 identity is compared on the fields it records, with a warning naming the unverified ones, and a newer identity is compared in full. | Resume refused: `changed: ['source']`; the run directory is byte-identical afterwards |
| N2 | `checkpoint_identity(model, …)` adds `model = model_semantics(model)` in every identity mode. This is the class plus a digest of `config.to_dict()` (or a namespace), without `_name_or_path`, `_commit_hash`, `transformers_version` and `use_cache`, plus `_attn_implementation`. It is shared with the resume identity through `auto_quant/utils/fingerprint.py`. `_REF_CACHE_FORMAT` is now `autoquant-ref-cache-v4`, so entries built under the old identity are rebuilt. The docstring and `eval/README.md` state that behavior outside the configuration (hooks, patched `forward`, backend flags) needs a generation label. | SiLU / ReLU identities differ |
| N3 | `committed_layer_files()` runs before the output directory is created. It requires a readable manifest whose newest generation is final and covers the source's `num_hidden_layers` (with a `text_config` fallback). Every layer must be recorded, present, unchanged in size, and carry the recorded `layer_index` and attempt token; the attempt is checked again when each file is loaded. Layer files outside the run are ignored with a warning. Directories that predate manifests export only with a complete contiguous layer set, and with a warning. There is no partial-export mode: an incomplete run must be resumed first. | Both cases (uncommitted layer 1 present, layer 1 missing) refused; nothing published |
| N4 | Adopted legacy generations use an explicit `LEGACY_ATTEMPT` marker. `Generation.file_attempt` is `None` for them, so their activation files must carry no attempt token, while new generations keep the exact attempt check. Repeated adoption is idempotent: the manifest is unchanged by a second adoption. | Second resume starts at block 2 |
| N5 | `WeightQuantizer.group_index` and the packed-entry `_entry_column_index` give a present `g_idx` precedence over the shape rule, so the legacy per-element reading applies only without a column map. `group_index` rejects a `g_idx` whose width differs from the weight. Compute (`expanded_params`, `quantize`, `fake_quantize`), code recovery (`_recover_w_int`), int4 packing (`_compact_group_metadata`) and packed dequantization follow the same rule. Expert-parallel sync already carried `g_idx`, and its receivers use this rule. | Scale error 0; packing succeeds |

### Regression tests

| Test file | New cases | Covers |
| --- | --- | --- |
| `tests/test_checkpoint_generations.py` | 17 (+1 NCCL skip) | **N1:** source replaced in place, with a new or a preserved mtime, is refused with no file changed. A byte-identical copy at another path resumes, and the source is fingerprinted once per run. Version-1 identities resume with a warning but still check their own fields. Comparison rules across versions. The fields recorded. **N4:** adopt, interrupt and resume twice, single process and two gloo ranks, ending bit-identical to an uninterrupted run. A legacy generation rejects a file with an attempt token. **N3:** a completed run exports and reloads with unchanged tensors. Incomplete, uncommitted-files, missing, stale and short layer sets are refused without publishing. Pre-manifest directories export only complete layer sets. |
| `tests/test_eval_ref_cache.py` | 3 | **N2:** SiLU / ReLU with identical tensors build separate caches under `strict` and `sampled`, each equal to a fresh forward, while an equivalent copy reuses the entry. Class, epsilon and namespace-config changes alter the fingerprint. |
| `tests/test_gptq_group_export.py` | 56 | **N5:** group sizes 1, 4 and 16 (full width) × dynamic act-order / static act-order / no act-order × symmetric / asymmetric × GPTQ / GPTAQ / GPTQ+ReQuant. Each case checks the column map, expanded parameters, code recovery, `quantize`, and the pack → serialize → dequantize round trip. Also a mismatched `g_idx` width, and genuine legacy per-element metadata. |

Mutation checks reverted each fix and ran the new tests:

| Finding | Mutation | Result |
| --- | --- | --- |
| N1 | Source omitted from the identity | 3 failed |
| N2 | Model semantics omitted | 2 failed |
| N3 | Glob-based assembly | 6 of 7 failed; the valid-export test passes either way |
| N4 | Attempt compared with the marker | 3 failed |
| N5 | Shape rule first | 7 failed |

### Validation

- Full suite: **441 passed, 20 skipped, 6 warnings in 87.49 seconds** (command in the [speed review](code_review_speed_2026-10-19.md#validation-and-scope)). Before this pass: 338 passed, 19 skipped.
- The six warnings are the pre-existing `PytestReturnNotNoneWarning`s.
- The two-rank gloo scenarios, including the new repeated legacy resume, ran with loopback sockets. Their NCCL variants are skipped ("needs 2 CUDA devices with NCCL").
- Relevant existing suites all pass:
  - resume / generations;
  - disk-layerwise resume;
  - group export, metadata compaction and int4 pack;
  - eval cache identity and reference cache;
  - expert-parallel (gloo).

### Remaining limitations

- The source content identity is sampled for shards with more than 1 MiB of data. An in-place edit confined to unsampled bytes that keeps the shard's size and header goes undetected, for example a few weights changed with the modification time forged. Full hashing was not made the default because it would re-read the whole checkpoint (hundreds of GB for large MoE models) at every start. The hub `_commit_hash` remains part of the identity when known.
- Runs started by the previous release (identity v1) still resume, by deliberate compatibility. For them, a replaced source can only be reported as unverified, not detected.
- A failure during assembly (for example, a full disk) can leave `.tmp_shard_*` files in the output directory. Final shard names are published only after every layer has been written.
- **Untested here:** NCCL variants of the generation protocol, GPU-resident expert-parallel sync of `g_idx` with `group_size=1`, and production-model PPL / accuracy after these fixes.

## Prompt for Claude

```text
Read docs/code_review_followup_2026-10-19.md and fix N1-N5 in the current working tree.

Prioritize source-content identity for resume, configuration-aware strict teacher caches, and export validation against a complete committed generation. Then fix repeated legacy resumes and group_size=1 activation-order metadata across compute and int4 export.

Reproduce each defect first. Add regression tests for the exact failure cases, implement focused fixes, and preserve existing uncommitted work, valid-run numerics, and deliberate legacy compatibility. Run the relevant existing tests, including CPU distributed checks where supported. Mark unavailable GPU/NCCL checks explicitly as unverified.

Update the review with resolution status, validation commands/results, and any remaining limitations.
```
