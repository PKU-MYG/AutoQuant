# Review of Integrated PPL, Accuracy, and Speed Evaluation

Date: 2026-10-19  
Branch: `experimental/expert-parallel-solve-verified`  
Base commit: `8fd37fb`  
Scope: the current working tree, including the new `eval/speed.py`, `eval/speed_worker.py`, and evaluation-runner integration.

Five additional defects were reproduced. The five findings N1–N5 in the [previous follow-up review](code_review_followup_2026-10-19.md) were also re-executed and remain reproducible. Existing implementation and test files were preserved during this review.

**Status (2026-10-19, later the same day):** E1–E5 and N1–N5 are resolved in the working tree (uncommitted). See [Resolution](#resolution) below and the follow-up review's resolution section. GPU, NCCL and vLLM paths remain unverified.

## Additional Findings

| ID | Priority | Finding | Evidence | Status |
| --- | --- | --- | --- | --- |
| E1 | P1 | The public speed API can omit required inference transforms under tensor parallelism | The same checkpoint restored two Hadamard wrappers in single-device mode and zero under TP | Resolved |
| E2 | P2 | Relative worker paths break when the caller's working directory differs from the repository | A real CPU worker failed to open `relative_output/replica0_rank0.json` | Resolved |
| E3 | P2 | Aggregate throughput includes output checksum and transfer overhead | An instrumented 1-second generation plus 2-second diagnostic produced a 3-second throughput window | Resolved |
| E4 | P2 | Partial launch failure bypasses cleanup of workers already started | Injecting a second-process launch failure left the first process handle unterminated | Resolved |
| E5 | P2 | `--eval-fp` omits FP accuracy when evaluating a quantized model | QA-only execution loaded FP and quant models, measured only quant accuracy, and wrote empty FP results | Resolved |

P1 here concerns measuring a different effective model. P2 findings affect execution, measurement validity, resource cleanup, or requested report completeness under the stated conditions.

## E1 — Resolve Effective Checkpoint Settings Before Selecting a Backend

Sources: [support checks and optional settings](../eval/speed.py#L538-L587), [benchmark entry point](../eval/speed.py#L686-L736), [TP versus normal model loading](../eval/speed_worker.py#L47-L100).

`run_speed_benchmark()` accepts `ckpt_cfg=None`. It passes this directly to `check_speed_support()`, where it is interpreted as requiring no inference wrappers. The ordinary HF worker then calls `load_eval_model()`, which discovers checkpoint settings itself. The TP worker instead calls `AutoModelForCausalLM.from_pretrained()` and initializes its wrapper count to zero.

Consequently, omitting the optional configuration can bypass the rejection of TP for checkpoints requiring whole-input Hadamard transforms. The two execution modes interpret the same checkpoint differently.

**Reproduction:** create a tiny saved Llama checkpoint with `config.yaml` requesting QuaRot online compensation. Invoke the public speed API with its default `ckpt_cfg=None`. Real CPU workers report **two** online Hadamard wrappers for one unsharded replica and **zero** for a two-rank gloo TP replica. Both runs complete. As a positive control, explicitly passing `load_eval_checkpoint_config(checkpoint)` causes the TP support check to reject the same workload, as intended.

**Scope:** the integrated CLI normally supplies resolved settings, so this is an independently reproduced public-API failure, not a claim that every CLI TP run ignores rotation. No CUDA or vLLM execution was needed for this reproduction.

**Recommendation:** resolve one effective checkpoint configuration inside the public entry point, apply explicit overrides there, then use that configuration for support checks and every worker. Enforce the same contract in worker-side checks. Continue rejecting unsupported transforms for TP/vLLM unless the backend actually implements them.

**Regression:** omit `ckpt_cfg` for a checkpoint with required transforms and verify that supported modes restore them while unsupported modes fail before launching. Cover explicit rotation overrides, direct API usage, and CLI usage.

## E2 — Canonicalize Paths Before Changing Child Working Directories

Sources: [worker spec and launch command](../eval/speed.py#L642-L670), [work directory and serialized paths](../eval/speed.py#L715-L736), [worker spec loading](../eval/speed_worker.py#L389-L397).

The parent writes `work_dir/replicaN_rankM.json` relative to its own current directory. `_launch()` passes that relative path to Python but sets the child's working directory to `_REPO_ROOT`. Prompt-file and model paths are also serialized without establishing a common absolute-path contract.

**Reproduction:** call the API from a temporary directory outside the repository, using an absolute model checkpoint and `work_dir=Path("relative_output")`. The real CPU child exits with:

```text
FileNotFoundError: [Errno 2] No such file or directory: 'relative_output/replica0_rank0.json'
```

The spec exists in the caller's temporary directory. The child attempts to read it relative to the repository. The runner similarly preserves a relative `--output-dir`, so the entry-point usage can reach this path when run from outside the repository.

**Recommendation:** resolve local model paths, the work directory, spec paths, and prompt paths before launching. If hub model identifiers are supported, preserve them under an explicit source-type contract instead of converting them indiscriminately into filesystem paths.

**Regression:** run the API and CLI from a directory outside the repository, with relative output/work directories and both absolute and relative local checkpoint paths. A CPU worker is sufficient to exercise this behavior.

## E3 — Keep Diagnostic Hashing Outside Inference Throughput Timing

Sources: [`_digest` and CPU transfer](../eval/speed_worker.py#L33-L34), [timed pass](../eval/speed_worker.py#L283-L304), [aggregate throughput](../eval/speed.py#L373-L394).

Each batch's latency ends immediately after synchronized generation. The subsequent `_digest(tokens)` transfers generated tokens to CPU and hashes their bytes. That work occurs before the next batch and before the replica's overall `end` timestamp. Aggregate throughput therefore includes validation/transfer work that batch latency excludes.

For small models and short runs, diagnostics can materially affect the reported speed; the magnitude needs measurement on the actual hardware. The current numbers also compare backend paths with different output placement and validation costs.

**Controlled timing reproduction:** use the actual timed-pass function with a deterministic clock. Advance the clock by 1 second for generation and by 2 seconds for the checksum diagnostic. Eight output tokens produce a 1-second batch latency, a 3-second aggregate window, and **2.67 tokens/s** instead of the generation-only **8 tokens/s**. These delays are injected to demonstrate the timing boundary; they are not measured GPU costs.

**Recommendation:** perform checksum validation in an untimed validation pass, or make it optional with a clearly separate metric. Keep the multi-replica common-window calculation, synchronized completion, and actual token counts. Use a consistent monotonic clock for cross-process timestamps on this single host. Document whether any output transfer is part of the intended inference boundary.

**Regression:** inject a slow checksum and confirm that inference throughput is unaffected, while output verification still occurs when requested. Validate aggregate windows and batch latencies independently.

## E4 — Clean Up Successfully Started Workers After a Later Launch Failure

Sources: [`_launch`](../eval/speed.py#L642-L670), [cleanup begins after launch returns](../eval/speed.py#L747-L767).

`_launch()` accumulates successfully started processes in a local list. If writing a later spec/log or calling `Popen()` fails, it raises without stopping earlier children. Its caller enters the `try/finally` cleanup only after `_launch()` returns, so that guard cannot handle a partial launch.

**Fault-injection reproduction:** make the first `Popen` return an active process handle and the second raise `OSError`. The first handle's termination method is never called. This is a controlled ownership test; it does not claim an observed permanent GPU leak.

Earlier workers can remain alive while waiting for coordination or their own timeout. Resource cleanup should be owned by the scope that starts each worker, including failures before the launch list can be returned.

**Recommendation:** guard partial process creation inside `_launch()`, or register children into a caller-owned cleanup scope as they start. Preserve the original launch exception and ensure that every already-started child is reaped. Include failures during spec/log creation and coordinator construction, not only worker-runtime exceptions.

**Regression:** fail each launch position in a multi-worker layout and assert that all earlier processes are terminated and reaped. Cover an exception immediately after launch as well.

## E5 — Execute the Requested FP Accuracy Baseline

Sources: [optional FP baseline](../eval/runner.py#L397-L421), [CLI meaning of `--eval-fp`](../eval/__main__.py#L64-L69).

In a quantized evaluation with `eval_fp=True`, the optional FP-baseline block is entered for either PPL or QA. It only calls `eval_ppl_datasets()` when PPL is selected. It never calls `run_qa_eval()` for the FP model, then writes the results and releases the model.

**Control-flow reproduction:** invoke `run_benchmark()` with FP and quant paths, `eval_mode="qa"`, and `eval_fp=True`, using recorder substitutes for loading and QA. Both models are loaded, but QA is invoked only for the quantized model. `summary["fp"]` and `fp_results.json` are empty dictionaries. This verifies missing dispatch, not an accuracy score on a production model.

**Recommendation:** run the selected FP accuracy phase when the baseline is requested, using appropriate placement and the same tasks/batch settings. Include its result and phase duration in the report. Keep teacher-only evaluation behavior separate from explicitly requested baseline metrics.

**Regression:** cover QA-only and all-metrics invocations with FP+quant and `eval_fp=True`, checking that both models receive the selected baseline metrics. Also check the flag-disabled and FP-only paths.

## Previously Reported Findings Still Present

The [N1–N5 follow-up findings](code_review_followup_2026-10-19.md) were re-executed against this working tree:

| ID | Current verification | Status after the fix pass |
| --- | --- | --- |
| N1 | Replacing source weights at the same path still preserves the resume identity and accepts the old boundary | Resolved: resume refused (`changed: ['source']`) before adoption |
| N2 | SiLU and ReLU Llama models with identical tensors still share strict reference caches; fresh hidden-state error remains approximately 0.0372 | Resolved: identities differ; each cache equals a fresh forward |
| N3 | HF assembly still exports uncommitted layer files and copies missing block weights from the FP source | Resolved: both cases refused, nothing published |
| N4 | First legacy adoption resumes at block 2; a second interruption/resume falls back to block 0 | Resolved: both resumes start at block 2 |
| N5 | `group_size=1` with dynamic activation ordering still ignores the group map and fails int4 packing | Resolved: scale error 0; packing succeeds |

These findings have separate source references, reproductions, and acceptance criteria in that document. Their resolution, regressions and remaining limitations are recorded in its resolution section.

## Validation and Scope

- Current full suite: **338 passed, 19 skipped, 6 warnings in 54.92 seconds**.
- Five new focused probes: all confirmed. Two use real CPU worker processes; the TP case uses gloo. Timing placement, partial-launch cleanup, and FP dispatch use controlled instrumentation.
- Five previous probes: all confirmed again.
- The suite was run with local loopback access because CPU speed workers use `TCPStore`, and distributed checks require local sockets. No external model or dataset download was needed.
- Physical GPU throughput, CUDA peak allocation, NCCL, and vLLM execution were not validated. Passing CPU worker tests does not establish those results.
- A fingerprint of **138 source/test/script files** was unchanged during the review. Its aggregate SHA256 is `b00f3c06da0b1585255c8577f7c48a20932cf56acc081e741a2d40343f21e9c6`.
- This review changes documentation only and preserves the implementation under review.

Existing-suite command:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo0 \
python -m pytest -q -p no:cacheprovider --tb=short tests/
```

Use the appropriate loopback interface on other platforms when `GLOO_SOCKET_IFNAME` is needed. The probes establish current behavior; regression tests added during the fixes should assert the corrected behavior.

## Resolution

Each defect was reproduced first with the probe described above, using the same tiny CPU checkpoint and the same instrumentation. The fixes are focused and preserve valid-run numbers: the timed region, token counts, window aggregation and checksums of a valid run are unchanged except that checksums no longer fall inside the window.

| ID | Fix | Probe after the fix |
| --- | --- | --- |
| E1 | `run_speed_benchmark` resolves one restore configuration with `effective_checkpoint_config(model, ckpt_cfg, rotate)`: a copy of the given config, or the checkpoint's own `config.yaml` / sidecars when none is given, with an explicit `rotate` applied, as in `load_eval_model`. That configuration drives `check_speed_support` (which also resolves when called with `None`) and is the only one sent to workers; the spec no longer carries a separate `rotate`. `needs_online_wrappers` also counts the loader's `quant_config.json` activation-quantization fallback, through the shared `model_loader.effective_act_quant_config`. Tensor-parallel and vLLM workers refuse wrapper-needing configurations themselves (the worker-side contract). The runner passes its raw settings and override. The report records the resolved settings under `checkpoint.restore`. | `ckpt_cfg=None`: 2 wrappers unsharded; TP refused with `ValueError` before any worker starts |
| E2 | `checkpoint_source()` turns an existing directory, relative to the caller, into an absolute path, and passes anything else on verbatim as a hub id (`checkpoint.source` = `local` / `hub`). The work directory, spec, prompt and log paths are absolute. Workers run with the work directory as their working directory: it holds no Python files, and no repository directory can shadow a hub id there. | Absolute and relative model paths with `work_dir=Path("relative_output")` both succeed |
| E3 | `_timed_pass` keeps each output where the backend returned it, closes the window, and only then counts and checksums the tokens. Backends gained `tokens()`, which also moves vLLM's list-to-tensor conversion out of the window. Window timestamps use `time.monotonic` (host-wide); batch latencies use `perf_counter`. The report's `timing` section states the clock, the output placement and the excluded work. | 1.0 s latency, 1.0 s window, 8.00 tok/s |
| E4 | `_launch` stops and reaps every started worker on any failure (spec write, log open, `Popen`) and re-raises the original exception. In `run_speed_benchmark`, the `try` / `finally` now covers launch, coordinator construction and coordination. `_stop` tolerates workers that have already exited, and kills a worker that ignores `terminate` once the grace period ends. | First process terminated and reaped; original `OSError` raised |
| E5 | With `eval_fp`, the FP baseline runs every selected metric phase: PPL and lm-eval accuracy, using the same placement, tasks and batch size. An OOM is recorded as `{"skipped": "oom"}`, as for the quantized model. Results go to `fp_results.json`, `summary["fp"]` and the structured `summary["fp_metrics"]`, with `phases.fp_ppl` / `phases.fp_qa` durations. One `_run_qa_phase` helper serves both models. The KL teacher is still loaded separately for the KL phase. | QA runs for FP, then quant; `fp_results.json` holds `qa` |

### Regression tests

| Test file | New cases | Covers |
| --- | --- | --- |
| `tests/test_eval_speed.py` | 13 | Settings resolution and override without mutating the caller's config; the `quant_config.json` act-quant fallback; support checks without a config; the local versus hub source contract; checksums outside the window with a deterministic clock (slow transfer + slow digest); the window independent of batch latencies; worker cleanup when `Popen` fails at positions 0, 1 and 2 or a spec / log cannot be created; failure right after launch; kill after an ignored `terminate` |
| `tests/test_eval_speed_workers.py` | 8 | Real CPU workers: the checkpoint's own transforms with `ckpt_cfg=None`; TP refused before launch; an explicit `rotate=False` applied unsharded and under gloo TP; an explicit config used as given; workers refusing on their own when the parent check is bypassed; relative and absolute model paths with a relative work directory from another working directory |
| `tests/test_eval_runner_phases.py` | 6 | FP accuracy with `qa` and with `all` (exact phase order, files, `fp_metrics`, durations); no FP baseline without the flag; an FP accuracy OOM recorded while quant accuracy still runs; CLI speed applying the checkpoint transforms, refusing TP and honoring `--no-rotate`; CLI with a relative `--quant-model` / `--output-dir` from another directory |

Mutation checks reverted each fix in isolation and ran its regression tests. All 8 were caught: E1 parent resolution, E1 worker contract, E2 work directory, E2 model path, E3 checksum inside the window, E4 partial launch, E4 failure after launch, and E5 FP accuracy.

### Validation

- Full suite (same command as above): **441 passed, 20 skipped, 6 warnings in 87.49 seconds**. Before this pass: 338 passed, 19 skipped. The 103 new cases cover E1–E5 (27) and N1–N5 (76). The extra skip is the NCCL variant of the new two-rank resume scenario.
- The six warnings are pre-existing `PytestReturnNotNoneWarning`s from `test_hybrid_requant.py` and `test_qwen35_rotation.py`; none comes from the new tests.
- Every skip is hardware- or checkout-gated, with the reason reported by pytest: "needs a CUDA device", "needs 2 / 4 CUDA devices with NCCL", "needs the vllm package", or the historical-checkout comparison.
- The speed GPU file `tests/test_eval_speed_gpu.py` is skipped entirely on this machine. Its five cases are one GPU; two GPUs as replicas, as NCCL tensor parallelism and as a layer split; and vLLM.
- The CPU worker tests use real subprocesses, a `TCPStore` and gloo for tensor parallelism. They need loopback sockets (`GLOO_SOCKET_IFNAME=lo0` on macOS).

### Remaining limitations

- **Untested here (no CUDA, no vLLM, no lm-eval):**
  - physical GPU throughput and CUDA peak memory;
  - NCCL tensor parallelism and the accelerate layer split on GPUs;
  - the vLLM backend, including its new worker-side refusal and `tokens()` conversion;
  - lm-eval itself. Accuracy dispatch was verified with recorders, not real task scores.
- vLLM's detokenization inside `LLM.generate` stays in the timed region, as part of the backend's generate call. HF `generate` does not detokenize, so cross-backend comparisons include that difference.
- Generated tokens stay in device memory until the window closes, adding batch × (input + generated) × 8 bytes per batch to the reported peak memory. This is negligible for the default workload; it matters only for very many large batches per replica.
- The window clock is host-wide on Linux and macOS; replicas remain single-host.
- `--no-auto-config` still lets `load_eval_model` read the checkpoint's `config.yaml`. This is pre-existing loader behavior, now applied identically to the speed phase.

## Prompt for Claude

```text
Read docs/code_review_speed_2026-10-19.md and fix E1-E5. Reproduce each defect, add targeted regression tests, and implement focused fixes:

- Resolve effective checkpoint settings before backend checks and worker loading, including direct API calls and explicit overrides.
- Normalize local worker/model/prompt paths before changing subprocess working directories.
- Keep diagnostic checksums outside inference throughput timing.
- Clean up all started workers when any launch/setup step fails.
- Execute and report FP accuracy when --eval-fp requests it.

Also address the still-reproducible N1-N5 in docs/code_review_followup_2026-10-19.md.

Preserve existing uncommitted changes and valid evaluation behavior. Run the relevant CPU and distributed tests, explicitly report unavailable GPU/vLLM checks, and update both reports with resolution status and validation evidence.
```
