# vLLM Accuracy Evaluation and Throughput: Gap Analysis

Review date: 2026-10-19  
Commit: `ec37dd94807ff85d13f2cacd65602574b38b964b`  
Scope: identify the work needed to accelerate accuracy evaluation with vLLM and measure the throughput of that evaluation. No implementation changes are made by this document.

## Current Behavior

The project already has a vLLM backend for its separate generation-speed benchmark. Accuracy still uses a preloaded Hugging Face model through `HFLM`. Selecting `--speed-backend vllm` therefore changes the speed phase, not the accuracy phase.

| Component | Current implementation | Missing for the requested behavior |
| --- | --- | --- |
| Accuracy adapter | [`run_qa_eval`](../eval/qa.py#L40-L101) always constructs `HFLM` | Selectable HF/vLLM accuracy adapter |
| Accuracy orchestration | [`_run_qa_phase`](../eval/runner.py#L213-L234) moves an existing torch model to GPUs | A checkpoint-based vLLM path with its own engine lifecycle |
| CLI | [`--lm-eval-batch-size`](../eval/__main__.py#L100-L106) accepts an integer; vLLM options belong to the speed group | Accuracy backend, GPU allocation, TP/DP, automatic batching, and engine settings |
| Existing vLLM worker | [`_VLLMRunner`](../eval/speed_worker.py#L235-L272) generates a fixed number of tokens | Likelihood scoring and task-specific generation for accuracy requests |
| Throughput | A synthetic/corpus generation workload in the speed phase | Measurements of the actual accuracy workload |
| Dependencies/tests | Optional `lm-eval`; tests substitute accuracy results | Tested optional vLLM dependencies and real backend parity tests |

The upstream harness already provides a vLLM adapter and documents `tensor_parallel_size` and `data_parallel_size`. Reusing that adapter is the appropriate starting point. [Official lm-evaluation-harness documentation](https://github.com/EleutherAI/lm-evaluation-harness#tensor--data-parallel-and-optimized-inference-with-vllm)

## 1. Add an Accuracy Backend Contract

Introduce a shared accuracy configuration and a backend factory. The HF implementation can consume the existing model/tokenizer. The vLLM implementation should load the checkpoint using the harness's vLLM adapter, with explicit tokenizer and revision settings.

Accuracy tasks need their original evaluation semantics. PIQA, for example, is a multiple-choice task. Comparing candidate continuations requires likelihood scoring, while generative tasks need `generate_until`. The current speed worker's fixed-length `generate()` operation is insufficient. [Official PIQA task definition](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/piqa/piqa.yaml), [official model interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md#interface)

Preserve task definitions, few-shot settings, tokenization, BOS handling, chat templates, stopping rules, and score normalization when comparing backends. Keep the existing PPL/KL definition explicit; introducing vLLM accuracy does not require silently replacing its numerical protocol.

## 2. Refactor Model Ownership in the Runner

The runner currently loads the HF model whenever either PPL or QA is requested. A vLLM QA-only run should be able to construct its backend from the checkpoint directly. When PPL/KL precedes vLLM accuracy, finish and release the metric models before starting the vLLM engine.

Own the accuracy engine and all child workers in an explicit scope. Reuse the backend across tasks where supported, and clean up on success, OOM, backend initialization failure, and task failure. Apply GPU visibility before engine initialization. Maintain separate timings for setup, task preparation, inference requests, and full task execution.

## 3. Expose Accuracy-Specific Resource Settings

The following are proposed settings, not currently implemented flags:

| Proposed setting | Purpose |
| --- | --- |
| `--qa-backend hf\|vllm` | Select the accuracy inference engine |
| `--qa-gpus` or a shared explicit device selection | Choose the GPUs used by accuracy workers |
| `--qa-tp-size` | GPUs used to shard one model replica |
| `--qa-dp-size` | Independent replicas processing different requests |
| Accuracy batch size accepting `auto` | Permit automatic request batching |
| `max_num_seqs`, `max_num_batched_tokens` | Bound concurrent engine work |
| GPU memory utilization, maximum context length, dtype | Control engine residency and workload limits |
| Few-shot count, sample limit, seeds, template policy | Make accuracy comparisons reproducible |

For a small model, four GPUs can run four replicas with `TP=1, DP=4`; a larger model can use `TP=2, DP=2`. Validate that the requested topology fits the selected GPU set and that requests are neither duplicated nor dropped.

Pin and test the harness/backend versions. In the current upstream adapter, DP uses Ray, and DP forces automatic batching; a manually specified fixed batch size is not preserved in that mode. Report effective settings rather than only the user's requested settings. [Official vLLM adapter implementation](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/models/vllm_causallms.py)

## 4. Measure Accuracy Throughput Separately From Generation Speed

The existing speed phase remains useful as a controlled generation benchmark. Add a distinct accuracy-performance section to the report:

| Measurement | Definition to record |
| --- | --- |
| Evaluated examples/second | Completed dataset questions divided by the declared task wall time |
| Scoring requests/second | Actual candidate-continuation scoring requests divided by inference time |
| Scored tokens/second | Actual continuation tokens scored, with the counting rule stated |
| Generated output tokens/second | Actual returned generated tokens for generative tasks |
| Setup/preparation/inference/total durations | Separate model loading and task construction from inference |
| Completed/failed/skipped samples and tasks | Coverage of the requested evaluation |

A four-choice question may create several scoring requests; request counts and question counts must remain separate. A likelihood task does not have the fixed generated-output-token workload of the existing speed benchmark. If exact token counts are unavailable, record that limitation instead of deriving token throughput from configured batch or generation lengths.

Record the cache policy, warmup policy, effective GPU topology, backend versions, actual precision/quantization format, and work distribution. Aggregate DP workers against a common wall-time boundary and avoid counting TP ranks as independent replicas.

Use a schema such as `metrics.accuracy`, `accuracy_performance`, `speed`, and `backend_config`. This allows one invocation to report accuracy, accuracy-workload throughput, and the independent generation benchmark without conflating them.

## 5. Reuse Model-Compatibility Checks

The speed path already has [effective checkpoint settings and wrapper detection](../eval/speed.py#L558-L623). Move the reusable parts behind a backend-neutral contract and apply them to accuracy before launching engines.

Online Hadamard compensation, SpinQuant hooks, and activation quantization require actual runtime support. A backend that cannot execute them must reject the configuration or use an explicitly reported compatible fallback. Disabling a required transform changes the evaluated model.

Also distinguish AutoQuant fake-quant weights stored densely from a deployment format consumed by low-bit kernels. A dense fake-quant checkpoint can benefit from engine batching, but a W4 grid alone does not establish that the engine executes int4 kernels. Report the actual runtime format, as the speed path already attempts to do.

## 6. Repair Accuracy Result Handling Before Extending It

Three current behaviors were reproduced by invoking `run_qa_eval()` with controlled harness substitutes. They verify local result handling; they are not real GPU or installed-harness runs.

1. **Normalized-accuracy-only results crash.** At [qa.py:146](../eval/qa.py#L145-L147), `out.get("acc_norm,none", out["acc,none"])` evaluates the fallback before calling `get`. A valid result containing only `acc_norm,none` raises `KeyError('acc,none')`. Select the metric explicitly.
2. **Failures disappear from the returned report.** With one successful task at 80% and a second task raising an injected backend error, the return value is only `{"ok": 80.0, "acc_avg": 80.0}`. [Exception handling](../eval/qa.py#L103-L144) logs and skips the failure without recording coverage. Preserve failure reasons and report the averaging denominator.
3. **Generative-task metrics are discarded.** A result containing `exact_match,none` returns no score because the [parser](../eval/qa.py#L145-L150) accepts only accuracy keys. Retain task-specific primary metrics and raw results instead of treating every task as the same accuracy scalar.

The extended backend must also preserve task/group metadata and sample counts, so aggregate comparisons use the same completed workload.

## 7. Add Dependency and Integration Coverage

The inspected `autoquant` environment has neither `lm_eval` nor `vllm` installed. The project's eval extra currently declares `lm-eval>=0.4.4`, and the existing phase tests replace `run_qa_eval()` with recorders. A vLLM speed test does not cover vLLM accuracy.

Add an optional, tested evaluation dependency set for the vLLM adapter and its DP requirements. Keep CPU tests independent of optional GPU packages through lazy imports and explicit errors.

Required regression cases:

- HF/vLLM dispatch, configuration forwarding, and QA-only operation without an unnecessary HF model load.
- Multiple-choice likelihood scoring and a generative exact-match task.
- Normalized-only metrics, task failures, coverage, and group/sample metadata.
- One GPU, multiple replicas, TP, and combined TP/DP allocation/counting.
- Unsupported transforms and actual runtime-format reporting.
- HF versus vLLM on the same small checkpoint, examples, prompts, and precision: compare log probabilities within justified tolerances and inspect changed predictions.
- Throughput counters and timing boundaries, including cache behavior and worker cleanup.

GPU tests must be explicitly skipped when unavailable. No vLLM accuracy improvement, CUDA throughput, or backend numerical parity has been measured in this gap analysis.

## Suggested Implementation Order

First repair result handling and add a backend configuration. Then integrate the official vLLM accuracy adapter with lifecycle and compatibility checks. Add GPU/batching controls and request-level counters, followed by structured reporting and GPU parity/performance validation.

## Prompt for Claude

```text
Read docs/vllm_accuracy_gap_analysis.md. Implement vLLM-accelerated accuracy evaluation through the official lm-evaluation-harness adapter, selectable with a QA backend option.

Support GPU selection, TP/DP replicas, automatic batching, memory/context settings, and reproducible task configuration. Refactor the runner so QA-only vLLM evaluation loads the engine directly and releases preceding PPL/KL models before starting it.

Measure the actual accuracy workload: examples/s, scoring requests/s, scored tokens/s where available, and generated tokens/s for generative tasks. Report these separately from the existing generation-speed benchmark, with explicit timing and cache policies.

Preserve model transforms and actual quantization semantics. Fix normalized-only metric handling, missing generative metrics, and silent task failures. Add structured coverage/error reporting, regression tests, optional dependencies, and documentation. Validate HF/vLLM parity and performance on available GPUs; explicitly mark unexecuted hardware checks.
```

## Implementation Status (2026-10-19, updated 2026-10-20)

Implemented on top of `ec37dd9` (uncommitted). The analysis above is unchanged; this section records what was built, how it was validated and what remains unverified.

| Section | Status | Implementation |
| --- | --- | --- |
| 1. Backend contract | Done | `QAConfig` ([eval/qa.py](../eval/qa.py)) holds the shared task configuration (`harness_kwargs`: few-shot, limit, seeds, chat template, multi-turn few-shot, samples) and the vLLM engine settings; `--qa-backend hf\|vllm` selects `run_qa_eval` (HFLM) or `run_vllm_qa` ([eval/qa_vllm.py](../eval/qa_vllm.py)), which loads lm-eval's official `VLLM` adapter from the checkpoint with an explicit tokenizer (the one the HF backend uses) and `--qa-revision`. |
| 2. Model ownership | Done | The runner loads an HF model only for PPL or HF accuracy; a vLLM accuracy-only run loads none. PPL / KL models are released before the vLLM phase; the engines live in worker processes with their own sessions, stopped (process group SIGTERM, then SIGKILL) and reaped on success (after a 120 s exit grace), error, timeout and interrupt; on Linux they also die with the eval process. `CUDA_VISIBLE_DEVICES` is set per worker before the engine starts. Setup, per-task evaluation and inference are timed separately. |
| 3. Resource settings | Done | `--qa-gpus` / `--qa-num-gpus`, `--qa-tp-size`, `--qa-dp-size`, `--qa-dp-mode replicas\|harness`, `--qa-batch-size` (integer or `auto`), `--qa-max-batch-size`, `--qa-max-num-seqs`, `--qa-max-num-batched-tokens`, `--qa-gpu-memory-utilization`, `--qa-max-length`, `--qa-dtype`, `--qa-enforce-eager`, `--qa-vllm-arg`, `--qa-vllm-env`, `--qa-vllm-python`, `--qa-limit`, `--qa-num-fewshot`, `--qa-seed`, `--qa-apply-chat-template`, `--[no-]qa-fewshot-as-multiturn`. The topology must equal tp × dp GPUs. Default (2026-10-20): every visible GPU, one engine tensor-parallel over all of them; a tensor-parallel size that does not divide a local checkpoint's attention / key-value heads is refused before any phase. With `--qa-dp-size` / `--qa-tp-size` the `replicas` mode runs one engine per GPU group, every replica builds the single-process request list and runs an interleaved share of each request call through the adapter's own methods; the merge proves each request ran once. `harness` uses the adapter's Ray DP; its forced automatic batching and per-call engine construction are reported as effective settings. |
| Worker interpreter (2026-10-20) | Done | `resolve_worker_python`: `--qa-vllm-python` / `$AUTOQUANT_VLLM_PYTHON`, else the eval interpreter when it can import vLLM, else `bin/python` of the conda env named `vllm` (found without activation). A subprocess probe, run before any phase, must import `vllm`, `lm_eval` and `eval.qa_vllm_worker`; otherwise the run stops with each candidate's import error. Workers get the env's `bin` on `PATH`, `CONDA_PREFIX` and its `conda env config vars`; `VLLM_USE_FLASHINFER_SAMPLER=0` is always set (only `--qa-vllm-env` overrides it). `accuracy.worker_python` records the path and how it was chosen. |
| 4. Accuracy throughput | Done | `accuracy_performance` (and `qa_results.json`): examples/s over task wall time, requests/s, scored tokens/s and (vLLM) generated tokens/s over inference time, per task and per run, with counting rules, per-replica executed requests, `distribution_exact`, cache and warmup policy, effective engine settings, GPU allocation, versions and runtime format. Separate from `speed`. Replicas are aggregated over one host-wide monotonic boundary; TP ranks are not replicas. HF generated tokens are reported as unavailable rather than derived. |
| 5. Compatibility | Done | The resolved restore settings decide (`eval/vllm_serving.py`): QuaRot's online Hadamard transforms and the quantizers of activations and of the K cache are applied inside the engine (since 26 December 2026; local rotations, for Qwen4 on vLLM 0.36, since 30 December 2026), SpinQuant is refused before any phase or worker starts. `runtime_format` distinguishes dense fake-quant weights from vLLM low-bit kernels. The checkpoint's file manifest is pinned at run start. |
| 6. Result handling | Done | Reproduced with the real lm-eval 0.4.13 on CPU before the fix: a normalized-only task raised `KeyError('acc,none')`, an `exact_match` task returned `{}`, an injected failure, a missing dataset and an unknown task name vanished (`{"aq_mc": 41.67, "acc_avg": 41.67}`). Now: per-task primary metric (`acc_norm` > `acc` > `exact_match` > first), all metrics, group subtasks, sample counts, `completed` / `failed` / `skipped` / `unmatched` coverage with reasons, and the `acc_avg` denominator; the flat historical mapping is kept. |
| 7. Dependencies and tests | Done (CPU) | Extras `eval-vllm` (`lm-eval[vllm]>=0.4.9,<0.5`) and `eval-vllm-ray`. Tests: `test_eval_qa_results.py` (26), `test_eval_qa_vllm.py` (32), `test_eval_qa_harness.py` (5, needs lm-eval), `test_eval_qa_vllm_gpu.py` (4, needs CUDA + vLLM + lm-eval). |

### Validation

- `pytest tests` in the `autoquant` environment (no lm-eval, vLLM, Ray or GPU): 516 passed, 22 skipped (6 pre-existing `PytestReturnNotNoneWarning`s). Every skip needs CUDA, NCCL, vLLM, lm-eval or a historical checkout.
- With lm-eval 0.4.13 importable (an isolated copy on `PYTHONPATH`; the environment is unchanged), `tests/test_eval*.py`: 243 passed, 6 skipped (the vLLM GPU module and the speed GPU tests). The interpreter probe ran for real there, against the vLLM test double. The harness tests run the official adapter and evaluator against a CPU test double of the vLLM engine (`tests/_fake_vllm`): HF and vLLM-adapter per-request log-likelihoods agree within 1e-4 with identical generations, request and scored-token counts; two replicas reproduce one replica's metrics and samples, each request runs once, each engine is built once and no worker survives; a failing request, a missing dataset and an unknown name are covered.
- Mutation checks: reverting each fix (normalized-only crash, discarded generative metrics, dropped failures, dropped unmatched names, token counting, the common wall-clock boundary, request distribution, failure propagation between replicas, process-group cleanup, worker and runner refusals, the HF load and the model release before vLLM) makes its tests fail (13 of 13). On 2026-10-20, the same for the default topology, the forced FlashInfer setting, the conda-env and in-process interpreter choices, the preflight interpreter check, the head-count check, the conda environment variables and the probe's import check (8 of 8).

### Not executed (no GPU, vLLM or Ray here)

- Real vLLM: engine construction, bf16 HF / vLLM log-likelihood parity and changed predictions, tensor parallelism (NCCL), replicas on several GPUs, `--qa-dp-mode harness` (Ray), `limit_mm_per_prompt` on Qwen3.5, a GPTQ checkpoint reported with `low_bit_kernels: true`, and every throughput number. (Since 26 December 2026 `tests/test_eval_qa_vllm_gpu.py` has run on two GPUs: parity, replicas and TP pass, harness DP was skipped without Ray. See `eval/README.md`, "Serving with vLLM", for the numbers.)
- lm-eval with the default task set (piqa ... ceval-valid) on real models; only local tasks were run. Their lm-eval configs were checked: nine are `multiple_choice` or `loglikelihood` and ceval-valid groups 52 `multiple_choice` subtasks, so the adapter issues log-likelihood requests only.
- A real `vllm` conda env: its discovery, the probe importing real vLLM, and activation scripts beyond `conda env config vars` (not applied; set them with `--qa-vllm-env`). Default tensor parallelism over all visible GPUs on a real multi-GPU host.
- Worker cleanup of vLLM's own engine-core / TP processes is by process group; processes that leave the group (e.g. Ray daemons in `harness` mode) are not covered, and `PR_SET_PDEATHSIG` exists only on Linux.

### Remaining limitations

- Replica mode duplicates request building and metric computation on every replica (CPU work, small next to inference); requests are balanced by count, not by length.
- vLLM batch-invariance is not guaranteed: log-likelihoods may differ slightly between replica counts or batch sizes on GPUs (exact on the CPU test double).
- `acc_avg` now also averages completed `exact_match` tasks; the default task set has none, so its value is unchanged there.
- `--speed-backend vllm` still imports vLLM in the eval process; only the accuracy backend can use another interpreter.
