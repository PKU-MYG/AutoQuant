# AutoQuant-MoE evaluation

Ported from AutoQuant-v2 / FlexRound-style layerwise PPL+KL. Designed for
large MoE (e.g. Qwen3.5-35B) so PPL/KL never need the full model on one GPU.

## Flow

```
load FP (CPU) + quant (CPU)
    │
    ▼
for each dataset:          # run_kl_ppl
    ref_logits cache (FP layerwise) + lm_head copy
    quant hidden (layerwise)
    PPL + top-20 KL  →  report quant metrics only
    del per-dataset tensors
    │
    ▼
del FP
    │
    ▼
quant → GPU → lm-eval Acc   # --qa-backend hf: only step that needs full-model VRAM
  (or: del quant → vLLM engines load the checkpoint → lm-eval Acc   # --qa-backend vllm)
```

| Step | GPU residency |
|------|----------------|
| PPL / KL | one decoder block (+ act buffer if VRAM allows) |
| Acc (hf) | full quantized model |
| Acc (vllm) | one engine per replica, in worker processes; nothing in the eval process |

## Offline data

```bash
export AUTOQUANT_DATA_ROOT=/home/mayongge/dataset
bash scripts/cache_eval_datasets.sh
```

```
${AUTOQUANT_DATA_ROOT}/
  datasets/wikitext|ultrachat_2k|NuminaMath-1.5/
  cache/eval_encodings/
  cache/ref_logits/
```

Both caches hold versioned entries published atomically through a unique
temporary file, so readers never see a partial file. A missing, unreadable,
legacy or mismatched entry is rebuilt with a warning. Builders of one entry
are serialized by an advisory `flock` on `.<entry>.lock` beside it: concurrent
evaluations compute an entry once and the others load it (the lock dies with
its holder; where `flock` is unavailable builders proceed unlocked and the
last complete write wins).

`eval_encodings/` entries are keyed and validated by the tokenizer content
fingerprint (vocabulary, added / special tokens, chat template, encoding
settings, fast-backend serialization, probe encodings) and the dataset source:
a local mirror's file manifest, or the hub id / config plus the **commit** the
requested revision resolves to. Hub texts are loaded at that commit. Pin a
revision per corpus with `AUTOQUANT_DATASET_REVISIONS="wikitext2=<rev>,..."`
(branch, tag or commit; default `main`); a moved branch rebuilds the entry.
When no commit can be resolved (offline without a cached ref), the texts are
loaded on every call and the entry is validated by their content. Identical
tokenizer copies share entries.

`ref_logits/` entries (FP hidden states and the `lm_head` copy) are keyed and
validated by the FP checkpoint identity (resolved path, hub revision, file
manifest, parameter digest and the identity contract); hidden states
additionally by the tokenizer fingerprint, the evaluated token windows,
`seq_len` and the window count. How the teacher's weights are identified is
explicit:

| `--ref-cache-identity` | Contract |
| --- | --- |
| `strict` | Full content hash of every weight (once per run); correct for any teacher |
| `sampled` | Checkpoint files / revision plus strided weight samples: the teacher is unmodified since it was loaded |
| `generation` | `--fp-model-generation LABEL` identifies the teacher's state (bump it when the teacher changes) |
| `auto` (default) | `python -m eval` loads the teacher itself, unmodified: `sampled` (or `generation` with a label) |

Through the Python API (`run_kl_ppl`, `get_or_build_ref_cache`,
`checkpoint_identity`), `auto` never assumes an unmodified teacher: it means
`strict` unless a generation label is given.

## Commands

```bash
cd /home/mayongge/AutoQuant-MoE

# Quant-only PPL (layerwise; no FP)
bash scripts/eval_quant_model.sh outputs/qwen35-35b-gptq-rq-norotate

# PPL + KL + Acc (FP is KL teacher only)
FP_MODEL=/share/models/Qwen3.5-35B-A3B \
EVAL_MODE=both \
bash scripts/eval_ppl_kl_acc.sh outputs/qwen35-35b-gptq-rq-norotate

# Or directly:
python -m eval \
  --quant-model outputs/qwen35-35b-gptq-rq-norotate \
  --fp-model /share/models/Qwen3.5-35B-A3B \
  --dataset-root /home/mayongge/dataset \
  --eval-mode ppl \
  --eval-datasets wikitext2 \
  --max-batches 16 \
  --output-dir outputs/qwen35-35b-gptq-rq-norotate/eval
```

`--fp-model` is the KL teacher only (no FP metrics unless `--eval-fp`).
`--eval-fp` runs each selected metric phase on the FP model too, before the
quantized model: FP PPL with `ppl`, FP lm-eval accuracy with `qa` (same tasks
and batch size; an OOM is recorded as `{"skipped": "oom"}`). The results go to
`fp_results.json`, `summary["fp"]` and the structured `summary["fp_metrics"]`,
with `phases.fp_ppl` / `phases.fp_qa` durations. This baseline is separate
from the KL teacher, which is loaded again for the KL phase.
`config.yaml` beside the quant checkpoint auto-fills dataset_root / eval_seqlen
when present. What the model needs besides its weights (rotation, quantizers of
activations and of the K cache) is read from `quant_config.json` and `config.json`,
which are written with the weights; `config.yaml` and `run_summary.json` fill in what
checkpoints of earlier releases do not record there. Files that contradict each other
or cannot be read are an error that names them.

Teacher identities of in-memory models (all `--ref-cache-identity` modes)
include the model class and a digest of its effective configuration, without
provenance fields such as `_name_or_path` or `transformers_version`: equal
weights with a different activation function, normalization epsilon or
attention implementation get different reference caches. Behavior outside the
config (forward hooks, patched `forward` methods, process-wide backend flags)
is not visible to any mode; such a teacher needs `generation` with a label
that names the change.

## Phases: PPL, accuracy and speed in one command

`--eval-mode` takes a comma list of `ppl` (PPL / KL), `qa` (lm-eval accuracy;
alias `acc`) and `speed` (inference speed); `both` = `ppl,qa` (the historical
meaning) and `all` = `ppl,qa,speed`. The selected phases run in that order in
one invocation:

1. `ppl`: layer-wise PPL / KL as above (one decoder block on GPU at a time).
2. `qa`: lm-eval accuracy, through the quantized model on GPU (`--qa-backend
   hf`) or through lm-eval's vLLM adapter in fresh worker processes after the
   metric models are freed (`--qa-backend vllm`, see below).
3. `speed`: after the metric models are freed, fresh worker processes load the
   **same checkpoint** with the same restore settings (rotation /
   activation-quantization wrappers) and time it. The checkpoint's file
   manifest is pinned when the run starts; a worker refuses to time files
   that changed in between.

The speed entry point (`eval.speed.run_speed_benchmark`, also used directly
from Python) resolves the restore settings itself, exactly like the eval
loader: the given checkpoint config, or the checkpoint's own records when
none is given, with an explicit `rotate` / `--[no-]rotate`
override applied. That one resolved configuration drives the support checks
and every worker; workers re-check it before loading. The report records it
under `checkpoint.restore`. Local model paths and `--output-dir` may be
relative to the caller's working directory: they are resolved to absolute
paths before any worker starts (`checkpoint.source` is `local`); anything
that is not an existing directory is a hub id and is passed on verbatim
(`hub`).

`summary.json` (schema `autoquant-eval-report-v1`) holds the resolved
configuration (`config`, including `config.speed` and `config.qa`), structured
metrics (`metrics.ppl`, `metrics.kl`, `metrics.accuracy`), the accuracy report
(`accuracy`) and its workload throughput (`accuracy_performance`, both also in
`qa_results.json`), the speed report (`speed`, also written to
`speed_results.json`), per-phase durations (`phases`) and the software / GPU
environment. The historical keys and `quant_results.json` /
`fp_results.json` are unchanged. A failed speed phase still leaves the metrics
in `summary.json`, with `speed.error`. In an FP-only run (`--fp-model` without
`--quant-model`) the speed phase times the FP checkpoint.

## Accuracy (`--eval-mode qa`)

Two backends run the same lm-eval tasks (default: piqa, hellaswag, arc_easy,
arc_challenge, winogrande, openbookqa, social_iqa, boolq, lambada_openai,
ceval-valid) with the same task configuration:

| `--qa-backend` | Engine | Model |
| --- | --- | --- |
| `hf` (default) | lm-eval `HFLM` | the model the runner loaded (rotation / activation-quantization wrappers restored), placed by `--placement`; one task per `simple_evaluate` call, a fixed batch size halved on OOM |
| `vllm` | lm-eval's official vLLM adapter (`lm_eval.models.vllm_causallms.VLLM`) | loaded by vLLM straight from the checkpoint in fresh worker processes, after the PPL / KL models are freed; a vLLM-only accuracy run loads no HF model |

Task semantics come from lm-eval in both cases: multiple-choice tasks are
scored by continuation log-likelihoods (`loglikelihood` requests, one per
choice), generative tasks generate with each task's `generation_kwargs` and stop
strings (`generate_until`), perplexity tasks use `loglikelihood_rolling`. Task
options shared by both backends: `--tasks`, `--qa-limit` (documents per task: a
count, or a fraction < 1), `--qa-num-fewshot`, `--qa-seed` (lm-eval's python /
numpy / torch / few-shot seeds; default lm-eval's), `--qa-apply-chat-template`,
`--[no-]qa-fewshot-as-multiturn`, `--lm-eval-batch-size` / `--qa-batch-size`
(an integer or `auto`; default 4 for hf, `auto` for vllm, where the engine
schedules the batches), `--qa-max-batch-size`, `--qa-max-length` (context
length: HF `max_length`, default the model's; vLLM `max_model_len`, default
4096) and `--qa-log-samples` (per-document samples next to lm-eval's raw
output under `<output-dir>/lm_eval/<role>/`).

**Results.** Each task keeps its own primary metric: `acc_norm` when the task
defines it, else `acc` (the historical choice), else `exact_match` (generative
tasks; filter `none`, else `strict-match`, else the first), else the task's first
metric. All numeric metrics, subtask results of groups and lm-eval's sample
counts (`examples.original` / `examples.effective`) are kept. `acc_avg` is the
mean, in percent, of the completed tasks whose primary metric is a fraction
(accuracy, exact match); `accuracy.average` lists the averaged tasks and why
each other task is excluded. Coverage (`accuracy.coverage`) lists the
requested names, the resolved tasks, names matching no task, and the
`completed`, `failed` (backend error, out of memory at batch size 1, ...) and
`skipped` (dataset could not be loaded) tasks with their reasons; failures are
logged as errors instead of disappearing. `metrics.accuracy` and
`quant_results.json["qa"]` keep the historical flat mapping
(`{task: percent, ..., "acc_avg"}`).

### vLLM backend

```bash
# default: one engine, tensor-parallel over every visible GPU, bfloat16
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m eval --quant-model outputs/qwen35-35b-gptq-rq-norotate \
  --eval-mode ppl,qa --qa-backend vllm --output-dir outputs/qwen35-35b-gptq-rq-norotate/eval

# 4 replicas (one engine per GPU) on a model that fits one GPU
python -m eval --quant-model outputs/llama2-7b-gptq-requant --eval-mode qa \
  --qa-backend vllm --qa-gpus 0,1,2,3 --qa-tp-size 1 --output-dir outputs/llama2-7b-gptq-requant/eval

# a checkpoint with the default rotation: its online Hadamard transforms run inside the engines
python -m eval --quant-model outputs/qwen3-8b-gptq-rotate-requant --eval-mode qa \
  --qa-backend vllm --qa-gpus 0,1 --qa-tp-size 1 --qa-enforce-eager \
  --output-dir outputs/qwen3-8b-gptq-rotate-requant/eval

# 2 replicas x tensor parallelism over 2 GPUs each, an explicit worker interpreter
python -m eval --quant-model outputs/qwen35-35b-rtn-rq-norotate --eval-mode qa \
  --qa-backend vllm --qa-num-gpus 4 --qa-tp-size 2 --qa-gpu-memory-utilization 0.92 \
  --qa-vllm-python ~/miniconda3/envs/vllm/bin/python \
  --output-dir outputs/qwen35-35b-rtn-rq-norotate/eval
```

| Option | Meaning |
| --- | --- |
| `--qa-gpus` / `--qa-num-gpus` | GPUs (indices of the visible GPUs, as `cuda:N`); default: `tp_size x dp_size` when both are given, else every visible GPU |
| `--qa-tp-size N` | GPUs one engine is sharded over (vLLM tensor parallelism; its ranks are one replica); default: all the GPUs / dp_size, i.e. one engine over all of them |
| `--qa-dp-size N` | Replicas (default: GPUs / tp_size, or 1); GPUs must equal tp_size x dp_size |
| `--qa-dp-mode replicas\|harness` | `replicas` (default): one worker process and engine per GPU group; `harness`: the adapter's own `data_parallel_size` (Ray) |
| `--qa-dtype` | Engine dtype (default `bfloat16`, like the HF eval model) |
| `--qa-gpu-memory-utilization`, `--qa-max-num-seqs`, `--qa-max-num-batched-tokens`, `--qa-enforce-eager` | Engine residency and concurrency; a checkpoint with the default rotation needs `--qa-enforce-eager` (see Compatibility) |
| `--qa-vllm-arg KEY=VALUE` | Any other `vllm.LLM` argument (repeatable; JSON values) |
| `--qa-vllm-env KEY=VALUE` | Extra worker environment (repeatable; overrides the defaults below) |
| `--qa-vllm-python PATH` | Interpreter of the workers (default: `$AUTOQUANT_VLLM_PYTHON`, else the eval interpreter if it imports vLLM, else the `vllm` conda env's python; see below) |
| `--qa-revision` | Hub revision of the checkpoint and its tokenizer |
| `--qa-timeout` | Seconds for one accuracy phase |
| `--qa-device cpu` | Run the protocol without GPUs (a CPU vLLM build, or the tests' test double) |

**Worker interpreter.** vLLM usually lives in its own conda env. The workers
run `--qa-vllm-python` or `$AUTOQUANT_VLLM_PYTHON` when given; otherwise the
eval interpreter when it can import vLLM, else `bin/python` of the conda env
named `vllm` (looked up under `$CONDA_ENVS_PATH`, the conda base of
`$CONDA_EXE`, the base of the running env and `~/.conda/envs`, then `conda env
list`). Before any phase runs, a subprocess probe checks that the chosen
interpreter imports `vllm`, `lm_eval` and this repository's worker module; if
none does, the run stops with each candidate's import error (install lm-eval
next to vLLM: `pip install "lm-eval[vllm]"`). The env is not activated: the
workers get its `bin` first on `PATH`, `CONDA_PREFIX` and its `conda env config
vars`; set anything its activation scripts add with `--qa-vllm-env`. The choice
is recorded in `accuracy.worker_python` (`path`, `selected_by`).

Each worker gets `CUDA_VISIBLE_DEVICES` for its GPU group before it starts and
`VLLM_USE_FLASHINFER_SAMPLER=0` (always, unless `--qa-vllm-env` sets it:
FlashInfer's sampler JIT-compiles with nvcc; greedy decoding and prompt
log-probabilities never use it), plus `TOKENIZERS_PARALLELISM=false` and
`HF_DATASETS_TRUST_REMOTE_CODE=1` unless the environment already sets them.
The tokenizer is the one the HF backend uses (the quantized checkpoint's, also
for the FP baseline); a local multimodal checkpoint (a `vision_config` in
`config.json`, e.g. Qwen3.5) gets `limit_mm_per_prompt` of zero images /
videos, the text-only limits of the vLLM speed benchmark. A tensor-parallel
size that does not divide a local checkpoint's attention / key-value heads is
refused before any phase runs.

**Replicas.** Every replica builds the same requests as a single-process run
(same tasks, documents, few-shot contexts and order), runs the interleaved
share `rank, rank + replicas, ...` of each request call through the adapter's
own `loglikelihood` / `loglikelihood_rolling` / `generate_until` and exchanges
the results over a `TCPStore` of the eval process. The merge checks that each
request ran exactly once, and the replicas check that they built identical
request lists. Each engine is built once, before a common start signal; a task
that fails on one replica is aborted on all of them, recorded, and the next
task runs. `--qa-dp-mode harness` uses the adapter's upstream data
parallelism instead: lm-eval then forces automatic batching and builds the
engines (Ray actors) inside every request-type call, so engine construction
is part of the measured inference time (`backend_config.effective` says so).

**Compatibility.** vLLM loads the stored weights as they are. What the eval loader restores around them is
applied inside the engine by AutoQuant's vLLM plugin (`auto_quant/serving/`, see
[Serving with vLLM](#serving-with-vllm)), in every engine mode the backend offers: eager or compiled with CUDA graphs,
one GPU or tensor parallel, replicas.

* *Applied:* QuaRot's online Hadamard transforms (R4 in front of every `down_proj`, experts included, and across the
  heads in front of every attention output projection, linear attention included), the fake quantizers of activations
  (`a_bits`) and those of the K cache with R3 (`k_bits`).
* *Refused* before any phase starts: SpinQuant's rotations, the transforms of a local rotation
  (`online_rotation.safetensors`), a number of GPUs over which the transforms cannot be split, engine arguments that
  would change the model behind the plan (another `quantization`, LoRA, speculative decoding), and
  `--qa-dp-mode harness` with several engines, whose actors cannot be asked for evidence. Use `--qa-backend hf`.
* *Proven:* before the tasks every rank confirms that its model has a place for all of the plan, and after them that
  every operation processed the same positive number of rows. Otherwise the phase fails. `accuracy.serving_plan` holds
  the plan and what each rank of each replica applied.
* `--no-rotate` evaluates the stored weights without their transforms, as the HF backend does. The transforms of a
  local rotation cannot be switched off.

The environment of the workers has to import `auto_quant` (its dependencies; the repository itself is put on the path).
`--speed-backend vllm` works the same way.
A dense fake-quant checkpoint runs
as dense weights: `accuracy.runtime_format` states the actual weights and
kernels and `low_bit_kernels` is true only when vLLM itself loaded a low-bit
format (e.g. a GPTQ export). The checkpoint's file manifest is pinned when the
run starts: the phase refuses files that changed in between, and
`accuracy.checkpoint.files_unchanged_during_qa` records whether they changed
while it ran.

**Lifecycle.** Each worker starts its own process session, which vLLM's engine
and tensor-parallel processes inherit. On success (after the results are
written, workers get 120 s to exit on their own), error, timeout or interrupt
the eval process terminates and then kills every worker's process group and
reaps the workers; on Linux a worker also receives SIGTERM if the
eval process dies. Worker specs, logs and per-replica records stay under
`<output-dir>/qa_workers/<role>/`.

### Accuracy throughput (`accuracy_performance`)

Measured on the actual accuracy workload, separately from the generation-speed
benchmark (`speed`), for both backends:

| Field | Definition |
| --- | --- |
| `durations.setup_s` | hf: `HFLM` wrapping and task indexing; vllm: worker start to the last replica's ready signal (engine construction, weight load, KV-cache profiling, CUDA graph capture, task indexing) |
| `tasks.<t>.task_s` | Earliest replica start to latest replica end of the task's `simple_evaluate` call (request building, inference, metric computation) |
| `tasks.<t>.inference_s` | Earliest start to latest end of the request-method calls over all replicas |
| `examples_per_s` | Completed documents (lm-eval's effective sample count) / `task_s` |
| `requests_per_s` | Evaluator requests (one per answer choice; repeats included) / `inference_s` |
| `scored_tokens_per_s` | Continuation tokens whose log-probabilities are summed (rolling windows included; before truncation to the context length) / `inference_s` |
| `generated_tokens_per_s` | Token ids vLLM returned for `generate_until` requests / their `inference_s`; `null` for hf, whose batched generate does not expose exact counts |
| `executed_per_replica`, `distribution_exact` | Requests each replica ran; whether they add up to the requests issued |

Run totals sum the completed tasks; failed tasks' time is listed separately.
Replicas share one host-wide monotonic clock; tensor-parallel ranks are not
counted as replicas. There is no warmup (every request is measured); the
lm-eval request / response caches are off and vLLM's effective prefix-caching
setting is reported (`cache_policy`). The effective engine settings (dtype,
context length, batch size, `max_num_seqs`, tensor parallelism, adapter
arguments), the GPU allocation per replica, the task configuration (few-shot,
limit, seeds, chat template) and the lm-eval / vLLM versions are in
`accuracy.backend_config`, `accuracy.parallelism`, `accuracy.task_config` and
`accuracy.versions`.

**Dependencies.** `pip install -e ".[eval-vllm]"` (lm-eval with its vLLM
extra) in the environment that runs the workers; `[eval-vllm-ray]` adds Ray for
`--qa-dp-mode harness`. Validated on CPU with lm-eval 0.4.13 and the
vLLM test double of `tests/_fake_vllm` (real adapter and evaluator, CPU
engine): HF / vLLM-adapter parity of per-request log-likelihoods and
generations, replica distribution, coverage, counters, cleanup. Real vLLM on
GPUs is covered by `tests/test_eval_qa_vllm_gpu.py`. They passed with
vLLM 0.35.0 on two RTX 5090 on 26 December 2026: one GPU, tensor parallelism over
two, two replicas, eager and compiled engines, and the speed backend. The test of
`--qa-dp-mode harness` was skipped, as Ray was not installed.

What the plugin applies is tested at four levels: the plan against the inputs that the eval loader's wrappers produce, bit
for bit (`tests/test_serving_plan.py`); the operations and kernels against those wrappers, on 1 to 8 ranks
(`tests/test_serving_rows.py`); vLLM's own layers with their weight loaders and collectives, in 1 to 8 processes on the CPU
(`tests/test_serving_vllm_layers.py`); the worker path through lm-eval, with an engine that leaves a transform out
(`tests/test_eval_vllm_serving_harness.py`). Real engines: `tests/test_eval_qa_vllm_gpu.py`
(`AUTOQUANT_TEST_VLLM_ARGS='{"attention_config": {"backend": "TRITON_ATTN"}}'` where vLLM's flash attention does not run).

## Serving with vLLM

`auto_quant/serving` is a plugin for vLLM (written for and tested with 0.35.0). Install AutoQuant in vLLM's environment
(`pip install -e .`) and give vLLM the checkpoint directory:

```bash
vllm serve outputs/qwen3-8b-w4 --tensor-parallel-size 2
```

Nothing about the rotation or the quantizers has to be configured. The checkpoint names its method in `config.json`; the
plugin restores the eval loader's wrappers on a model without weights, reads back what they do to the input of every
linear and to the keys, and builds vLLM's model with exactly that. A vLLM without the plugin refuses the checkpoint.

This is **fake quantization**: weights, activations and the K cache hold quantized values in bf16. It reproduces the
evaluated model, and needs the memory of the unquantized one and slightly more time. It is no low-bit acceleration.

How it works:

* *One kernel per place.* SwiGLU, the Hadamard transform, the cast and the fake quantizer run in one Triton kernel, for
  the experts between vLLM's two grouped matrix products. vLLM's own kernels do everything else.
* *Tensor parallelism.* `H = M ⊗ H_run`: every rank transforms its own runs of features, one all-to-all exchanges float32
  shares of the runs, and `M` is applied to what arrives. The result stays in the exchanged order; the columns of the
  weight behind it are put into the same order when they are loaded, so there is no second exchange. R3 acts within a head
  and needs none. The range of a token is the maximum over the ranks.
* *torch.compile and CUDA graphs.* Each operation is one opaque custom op; the kernels and the NCCL calls are captured.
* *Checks.* While it loads, every kind of operation is compared with the tensor operations on the CPU, collectives
  included. A planned place the model does not have stops the engine. With
  `worker_extension_cls="auto_quant.serving.vllm_plugin.WorkerExtension"`, `llm.collective_rpc("auto_quant_report")` returns
  what every rank applied and to how many rows.

Refused with an error: SpinQuant and local rotations, LoRA, speculative decoding and MTP drafts, experts with another
activation than SiLU, activation groups (`a_groupsize`) wider than what a rank holds of a run, numbers of ranks that do not
divide the transforms, and checkpoints that are not local directories.

Agreement with the HF loader on the same checkpoint (8 × 512 tokens of WikiText-2, bf16, RTX 5090, 26 December 2026). KL is
the mean per token; "HF" compares two attention kernels of transformers with each other, as a measure of rounding:

| Model | Checkpoint | Engine | KL to HF | PPL HF / vLLM |
| --- | --- | --- | --- | --- |
| Qwen3-8B | W4 | 2 GPUs, compiled | 0.0013 | 14.61 / 14.57 |
| Qwen3-8B | W4A8 | 2 GPUs, compiled | 0.0025 | 14.63 / 14.62 |
| Qwen3-8B | W4K8 with R3 | 2 GPUs, compiled | 0.0016 | 14.60 / 14.57 |
| Qwen3-8B | W4A4K4 with R3 | 2 GPUs, compiled | 0.245 (HF: 0.219) | 16.51 / 16.66 (HF: 16.79) |
| Qwen3.5-35B-A3B | W4 | 2 GPUs, eager, weights partly in CPU memory | 0.0048 | 9.21 / 9.17 |
| Qwen3.5-35B-A3B | W4A8K8 with R3 | 2 GPUs, eager, weights partly in CPU memory | 0.0061 | 9.25 / 9.22 |
| its first 4 layers | W4 / W4A8K8 | 1 and 2 GPUs, compiled | 0.0002 / 0.0003 | |

These engines loaded the checkpoint directly. The accuracy backend was compared with `--qa-backend hf` on 300 questions
(100 each of ARC-easy, PIQA and WinoGrande), as the mean difference of the answers' log-likelihoods and the number of
other answers chosen. "HF" again compares two attention kernels of transformers, "original" is the unquantized model:

| Model | Engine | Relative difference | Other answers | Accuracy HF / vLLM |
| --- | --- | --- | --- | --- |
| Qwen3-8B, original | 2 GPUs | 0.6 % | 0 | 81.7 / 81.3 |
| Qwen3-8B W4 | 1 GPU | 0.7 % (HF: 0.6 %) | 6 (HF: 3) | 80.3 / 80.0 |
| Qwen3-8B W4 | 2 GPUs | 0.7 % (HF: 0.6 %) | 3 (HF: 3) | 80.3 / 80.7 |
| Qwen3-8B W4A4K4 with R3 | 2 GPUs | 12.4 % (HF: 11.9 %) | 64 (HF: 68) | 72.0 / 71.0 |
| first 4 layers of Qwen3.5-35B-A3B, W4A8K8 with R3 | 2 GPUs | 0.2 % (HF: 0.1 %) | 9 (HF: 5) | 42.7 / 42.0 |

Against a float32 run of transformers, W4 in vLLM is off by 0.6 % and in transformers' own bf16 by 0.7 %: what is left
is the rounding of bf16.

At 4 bits a rounding difference moves many activations to the next level, also between two runs of transformers: compare
W4A4 results over whole datasets, not token by token.

Speed and memory on one RTX 5090 (compiled, CUDA graphs, 3 GB of K/V cache; prompts of 1024 tokens; decoding 64 sequences):

| Qwen3-8B | Prefill, tokens/s | Decode, tokens/s | Decode, one sequence | GPU memory |
| --- | --- | --- | --- | --- |
| original model, vLLM without the plugin | 14 170 | 4 589 | 100.9 | 20.96 GiB |
| W4 | 13 810 | 4 450 | 97.6 | 20.97 GiB |
| W4A8 | 13 650 | 4 297 | 93.0 | 20.63 GiB |
| W4A4K4 | 13 610 | 4 219 | 90.8 | 20.85 GiB |

Not tested: engines with 4 or 8 GPUs (their arithmetic and vLLM's layers are, see above), pipeline and data parallelism,
other architectures than those above. vLLM 0.35 cannot capture CUDA graphs together with its prefetch offload of weights,
with this plugin or without: add `--enforce-eager` there.

## Inference speed (`--eval-mode speed`)

Two independent parallelism axes:

| Axis | Option | Meaning |
| --- | --- | --- |
| Replicas (data parallel) | `--speed-gpus` / `--speed-num-gpus` | Full copies of the model, one per GPU group. The batches are split across replicas and run concurrently: aggregate throughput grows with the replica count, the latency of one batch stays that of one replica. |
| Model sharding | `--speed-gpus-per-replica N` (alias `--speed-tp-size`), `--speed-sharding tensor\|layers` | One copy of the model split over N GPUs because it does not fit on one. `tensor` = tensor parallelism (every layer split, collectives per layer; transformers `tp_plan` or vLLM); `layers` = whole decoder layers on different GPUs, run one after another. |

GPUs used = replicas × GPUs per replica. GPU indices are positions in
`CUDA_VISIBLE_DEVICES` (the `cuda:N` numbering of the eval process); the
default is one GPU (`cuda:0`).

Workload: `--speed-batch-size` sequences per batch, `--speed-num-batches`
batches per repeat (split across replicas), `--speed-input-len` prompt tokens
(consecutive wikitext-2 test windows, or `--speed-prompts random`),
`--speed-gen-tokens` generated tokens (greedy, EOS ignored, so every sequence
generates exactly that many), `--speed-warmup` untimed generate calls per
replica and `--speed-repeats` timed passes. `--speed-backend hf` (default) uses
transformers `generate`; `--speed-backend vllm` uses the vLLM offline engine
(prefix caching off) when vLLM is installed. `--speed-vllm-arg KEY=VALUE` passes
any other `vllm.LLM` argument, like `--qa-vllm-arg` does for accuracy.

**Benchmark boundaries.** Each replica loads and warms up untimed, then waits
for a common start signal. Per repeat it synchronizes its GPUs, starts its
clock, runs each assigned batch between two device synchronizations (per-batch
latency) and stops its clock. Aggregate throughput of a repeat = generated
tokens of all replicas / (latest replica end − earliest replica start), with
window timestamps from `time.monotonic` (one host-wide clock; replicas run on
one host). TTFT comes from a separate pass with one new token after the
throughput repeats (`--no-speed-ttft` skips it). The generated tokens stay
where the backend returns them (GPU tensors for `hf`, host token lists for
`vllm`) until the window closes; counting them and the per-batch output
checksums (`tokens_sha256`, used to check that replicas and sharded models
generate the same tokens) run afterwards. Model loading, warmup, the prompt
host-to-device copy and the output checksums are never timed. Held outputs
(batch × (input + generated) token ids per batch) count toward the reported
peak memory.

**Report** (`speed_results.json`): output tokens/s and sequences/s (mean, min,
max, stdev and per repeat), batch latency (mean, p50, p90, p99, max), TTFT and
the derived decode-step time, per-replica throughput; the backend and its
versions, requested and actual parameter dtypes, the GPU allocation (replica →
GPU indices, physical ids, names, memory), replica count, GPUs per replica,
model sharding and the batch configuration.

**What is timed.** `runtime_format` states the actual weights and kernels. An
AutoQuant fake-quant checkpoint stores weights on the low-bit grid in a dense
dtype, so the timed GEMMs are dense bf16 (`"AutoQuant fake-quant W4 g128
values stored as bfloat16; dense bfloat16 GEMMs (no low-bit kernels)"`); restored
online transforms or activation-quantization wrappers are listed because they add
compute. The packed `int4/` shards are a storage format: no int4 inference
kernel in this repository consumes them, and the report says so. Only a
checkpoint whose transformers or vLLM integration supplies low-bit kernels
(e.g. a GPTQ-format export) is reported with `low_bit_kernels: true`.

Refusals (they would time a model different from the evaluated one):
tensor parallelism (transformers) or vLLM for checkpoints that need online
rotation / activation-quantization wrappers (from the resolved settings,
including the quantizers recorded with the checkpoint) or whose MoE
experts the eval loader unfuses (use `--speed-sharding layers`), architectures
without a transformers tensor-parallel plan, a layer split that would offload
to CPU. They are raised before any worker starts; if a launch or setup step
fails, every worker already started is stopped and reaped.

Single-GPU batching:

```bash
python -m eval --quant-model outputs/llama2-7b-gptq-requant \
  --eval-mode speed --speed-batch-size 16 --speed-num-batches 8 \
  --speed-input-len 512 --speed-gen-tokens 128 \
  --output-dir outputs/llama2-7b-gptq-requant/eval
```

Four replicas, one per GPU (the 32 batches are split 8 per replica):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m eval --quant-model outputs/llama2-7b-gptq-requant \
  --eval-mode speed --speed-gpus 0,1,2,3 --speed-batch-size 16 --speed-num-batches 32 \
  --output-dir outputs/llama2-7b-gptq-requant/eval
```

Tensor parallelism for a model that needs two GPUs (one replica of 2 GPUs), or
two such replicas on four GPUs:

```bash
python -m eval --quant-model outputs/qwen3-32b-rtn --eval-mode speed \
  --speed-num-gpus 2 --speed-tp-size 2 --output-dir outputs/qwen3-32b-rtn/eval
python -m eval --quant-model outputs/qwen3-32b-rtn --eval-mode speed \
  --speed-gpus 0,1,2,3 --speed-tp-size 2 --speed-num-batches 8 --output-dir outputs/qwen3-32b-rtn/eval
```

A layer split instead of tensor parallelism (e.g. a rotated checkpoint with
online Hadamard wrappers on 4 GPUs):

```bash
python -m eval --quant-model outputs/qwen35-35b-rtn-rot-rq --eval-mode speed \
  --speed-num-gpus 4 --speed-gpus-per-replica 4 --speed-sharding layers \
  --output-dir outputs/qwen35-35b-rtn-rot-rq/eval
```

All metrics together (PPL + KL, accuracy, then speed on 2 replicas):

```bash
python -m eval --quant-model outputs/llama2-7b-gptq-requant \
  --fp-model /share/models/Llama-2-7b-hf --dataset-root /home/mayongge/dataset \
  --eval-mode all --speed-gpus 0,1 --speed-batch-size 8 --speed-num-batches 16 \
  --output-dir outputs/llama2-7b-gptq-requant/eval

# Shell wrapper (SPEED_* variables map to the --speed-* options)
EVAL_MODE=all SPEED_GPUS=0,1 SPEED_BATCH_SIZE=8 SPEED_NUM_BATCHES=16 \
  bash scripts/eval_quant_model.sh outputs/llama2-7b-gptq-requant 0,1
```

`--speed-device cpu` runs the replicas as CPU processes (a dry run of the
protocol, used by the tests; not a speed measurement). Worker logs, specs and
the prompt tensor are kept under `<output-dir>/speed_workers/`. All replicas
run on the local host.

## Layout

```
eval/
  runner.py        # orchestration (phases, summary.json)
  qa.py            # lm-eval tasks, result parsing, coverage, request accounting, hf backend
  qa_vllm.py       # vllm accuracy backend: GPU plan, workers, report
  qa_vllm_worker.py  # one vllm accuracy replica (lm-eval's vLLM adapter)
  vllm_serving.py  # the plan of a checkpoint for vLLM engines, and the proof that they applied it
  speed.py         # speed config, GPU / batch planning, aggregation, report
  speed_worker.py  # one speed-benchmark process (per replica / TP rank)
  kl.py            # run_kl_ppl / get_or_build_ref_cache
  layerwise.py     # get_hidden_states (one layer on GPU)
  ppl.py data.py checkpoint.py model_loader.py ...
```
