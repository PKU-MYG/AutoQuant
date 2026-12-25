"""One vLLM accuracy replica (launched by :func:`eval.qa_vllm.run_vllm_qa`).

``python -m eval.qa_vllm_worker <spec.json>``. The parent sets
``CUDA_VISIBLE_DEVICES`` to the replica's GPUs. The worker builds lm-eval's
official vLLM adapter from the checkpoint and indexes the tasks (setup),
reports ``ready``, waits for the common ``go`` and evaluates the tasks one
``simple_evaluate`` call at a time. With several replicas every request call
is split: each replica runs the requests at positions ``rank, rank + world,
...`` through the adapter's own method and the results are exchanged through
the parent's ``TCPStore`` (:class:`ReplicaGroup`). Per-task records go to
``replica<r>.json`` in the work directory; replica 0 also writes lm-eval's
output per task. Any failure is posted to the store before exiting.

Imports only the standard library, ``torch.distributed`` (the store), lm-eval,
vLLM, :mod:`eval.qa` and :mod:`eval.vllm_online_hadamard`, so it runs under
another environment's interpreter.

Online Hadamard transforms (``spec["online_hadamard"]``, see
:mod:`eval.vllm_online_hadamard`): the worker registers the transform method
(:mod:`eval.vllm_online_hadamard_plugin`) before it builds the engine. Before
reporting ``ready`` it checks that the engine's transformed layers are exactly
the planned linears; after the tasks it checks that each of them transformed
the same positive number of tokens. A failed check fails the worker, so the
phase never scores a rotated checkpoint without its transforms.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

from eval.qa import (
    QAConfig,
    RequestMeter,
    classify_failure,
    describe_exception,
    match_tasks,
    package_version,
    quiet_harness,
    task_config_report,
    task_entry,
    write_task_output,
)


class TaskAborted(RuntimeError):
    """Another replica failed the current task; this replica stops it as well."""


class ReplicaGroup:
    """Result exchange and barriers between the replicas over the parent's ``TCPStore``.

    Keys are scoped by task index, so a task one replica abandons cannot be
    confused with the next one.
    """

    def __init__(self, store, rank: int, world: int, timeout_s: float, poll_s: float = 0.002):
        self.store = store
        self.rank = rank
        self.world = world
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.task: int | None = None
        self.seq = 0
        self._keys: list[str] = []

    def _wait(self, ready, *, abortable: bool) -> None:
        deadline = time.monotonic() + self.timeout_s
        while not ready():
            if abortable:
                reason = self.abort_reason()
                if reason is not None:
                    raise TaskAborted(reason)
            if time.monotonic() > deadline:
                raise TimeoutError(f"replica {self.rank}: timed out waiting for the other replicas")
            time.sleep(self.poll_s)

    def barrier(self, name: str) -> None:
        if self.world == 1:
            return
        key = f"barrier:{name}"
        self.store.add(key, 1)
        self._wait(lambda: self.store.add(key, 0) >= self.world, abortable=False)

    def begin_task(self, index: int) -> None:
        self.task, self.seq = index, 0
        self.barrier(f"begin:{index}")

    def end_task(self, index: int) -> None:
        self.barrier(f"end:{index}")
        for key in self._keys:
            self.store.delete_key(key)
        self._keys = []

    def abort(self, reason: str) -> None:
        if self.world > 1 and self.task is not None:
            self.store.set(f"abort:{self.task}", reason)

    def abort_reason(self) -> str | None:
        key = f"abort:{self.task}"
        if self.store.check([key]):
            return self.store.get(key).decode("utf-8", "replace")
        return None

    def exchange(self, digest: str, payload: list) -> list[list]:
        """Every replica's ``payload`` in rank order, after checking all ran the same request list."""
        if self.world == 1:
            return [payload]
        prefix = f"x:{self.task}:{self.seq}"
        self.seq += 1
        mine = f"{prefix}:{self.rank}"
        self.store.set(mine, pickle.dumps((digest, payload)))
        self._keys.append(mine)
        keys = [f"{prefix}:{r}" for r in range(self.world)]
        self._wait(lambda: self.store.check(keys), abortable=True)
        parts = [pickle.loads(self.store.get(key)) for key in keys]
        if any(d != digest for d, _ in parts):
            raise RuntimeError("the replicas built different request lists for the same call")
        return [p for _, p in parts]


def request_digest(method: str, requests) -> str:
    h = hashlib.sha256(method.encode())
    for r in requests:
        ident = (getattr(r, "task_name", None), getattr(r, "doc_id", None), getattr(r, "idx", None), r.args)
        h.update(repr(ident).encode("utf-8", "replace"))
    return h.hexdigest()


def merge_shares(parts: list[list], total: int) -> list:
    """Reassemble the results of the interleaved shares; every request exactly once."""
    world = len(parts)
    merged = [None] * total
    for rank, part in enumerate(parts):
        positions = range(rank, total, world)
        if len(part) != len(positions):
            raise RuntimeError(f"replica {rank} returned {len(part)} results for {len(positions)} requests")
        for position, value in zip(positions, part):
            merged[position] = value
    return merged


def make_adapter_class(base, group: ReplicaGroup, meter: RequestMeter):
    """lm-eval's vLLM adapter whose request calls are shared by the replicas and metered."""

    class ReplicaVLLM(base):
        def _model_generate(self, requests, *args, **kwargs):
            start = time.monotonic()
            outputs = super()._model_generate(requests, *args, **kwargs)
            meter.record_engine(time.monotonic() - start)
            if kwargs.get("generate", args[0] if args else False):
                meter.record_generated(outputs)
            return outputs

        def _loglikelihood_tokens(self, requests, *args, **kwargs):
            meter.record_scoring(requests)
            return super()._loglikelihood_tokens(requests, *args, **kwargs)

        def _shared(self, method: str, requests, disable_tqdm: bool):
            start = time.monotonic()
            share = list(requests[group.rank :: group.world])
            local = getattr(super(), method)(share, disable_tqdm=disable_tqdm) if share else []
            parts = group.exchange(request_digest(method, requests), list(local))
            merged = merge_shares(parts, len(requests))
            meter.record_call(method, len(requests), len(share), start, time.monotonic())
            return merged

        def loglikelihood(self, requests, disable_tqdm: bool = False):
            return self._shared("loglikelihood", requests, disable_tqdm)

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            return self._shared("loglikelihood_rolling", requests, disable_tqdm)

        def generate_until(self, requests, disable_tqdm: bool = False):
            return self._shared("generate_until", requests, disable_tqdm)

    return ReplicaVLLM


def _jsonable_args(args: dict) -> dict:
    return {k: v if isinstance(v, (str, int, float, bool, type(None), list, dict)) else repr(v) for k, v in args.items()}


def describe_engine(adapter) -> dict:
    """The engine and adapter settings in effect (``None`` where vLLM does not expose one)."""
    llm = getattr(adapter, "model", None)
    engine = getattr(llm, "llm_engine", None)
    vllm_config = getattr(engine, "vllm_config", None)

    def part(name):
        return getattr(vllm_config, name, None) or getattr(engine, name, None)

    model_config, cache, scheduler, parallel = (
        part("model_config"), part("cache_config"), part("scheduler_config"), part("parallel_config")
    )
    dtype = getattr(model_config, "dtype", None)
    return {
        "engine_in_worker": llm is not None,
        "quantization": getattr(model_config, "quantization", None),
        "dtype": str(dtype).removeprefix("torch.") if dtype is not None else None,
        "max_model_len": getattr(model_config, "max_model_len", None),
        "enable_prefix_caching": getattr(cache, "enable_prefix_caching", None),
        "max_num_seqs": getattr(scheduler, "max_num_seqs", None),
        "max_num_batched_tokens": getattr(scheduler, "max_num_batched_tokens", None),
        "tensor_parallel_size": getattr(parallel, "tensor_parallel_size", None),
        "batch_size": getattr(adapter, "batch_size", None),
        "data_parallel_size": getattr(adapter, "data_parallel_size", None),
        "max_length": getattr(adapter, "max_length", None),
        "max_gen_toks": getattr(adapter, "max_gen_toks", None),
        "add_bos_token": getattr(adapter, "add_bos_token", None),
        "model_args": _jsonable_args(getattr(adapter, "model_args", {}) or {}),
    }


def _die_with_parent(parent_pid: int) -> None:
    """On Linux, receive SIGTERM when the eval process dies; refuse to start if it already did."""
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            import signal

            ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
        except Exception:  # noqa: BLE001
            pass
    if os.getppid() != parent_pid:
        raise RuntimeError("the eval process exited before this worker started")


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


class OnlineHadamardEngine:
    """The worker side of :mod:`eval.vllm_online_hadamard`: engine arguments and the two checks."""

    #: Seconds to wait for the engine's counters to settle (it writes them once quiet).
    SETTLE_S = 3.0

    def __init__(self, settings: dict, record_prefix: Path):
        from eval.vllm_online_hadamard import OnlineHadamardPlan

        self.plan = OnlineHadamardPlan.from_json(settings["plan"])
        self.record_prefix = record_prefix
        self.inventory: dict | None = None
        self.before: dict | None = None
        self.record: dict = {}

    def engine_kwargs(self, adapter_kwargs: dict) -> dict:
        import eval.vllm_online_hadamard_plugin  # noqa: F401 - registers the vLLM quantization method
        from eval.vllm_online_hadamard import engine_kwargs, inventory_path, runtime_path

        for path in (inventory_path(self.record_prefix), runtime_path(self.record_prefix)):
            path.unlink(missing_ok=True)
        return engine_kwargs(adapter_kwargs, self.plan, self.record_prefix)

    def check_engine(self) -> dict:
        """Coverage of the planned linears (before the tasks); the engine's counters so far."""
        from eval.vllm_online_hadamard import check_coverage, inventory_path, read_json, runtime_path

        self.inventory = read_json(inventory_path(self.record_prefix))
        self.record = {"plan": self.plan.summary(), "coverage": check_coverage(self.plan, self.inventory)}
        time.sleep(self.SETTLE_S)
        self.before = read_json(runtime_path(self.record_prefix))
        return self.record

    def check_tasks(self) -> dict:
        """Every transformed layer transformed the same positive number of tokens during the tasks."""
        from eval.vllm_online_hadamard import check_runtime, read_json, runtime_path

        time.sleep(self.SETTLE_S)
        after = read_json(runtime_path(self.record_prefix))
        self.record["runtime"] = check_runtime(self.inventory, self.before, after)
        return self.record


def _short_overrides(engine: dict) -> dict:
    """``describe_engine`` with the transform plan in ``hf_overrides`` replaced by its digest."""
    from eval.vllm_online_hadamard import OVERRIDE_KEY

    args = engine.get("model_args") or {}
    overrides = args.get("hf_overrides")
    if isinstance(overrides, dict) and OVERRIDE_KEY in overrides:
        payload = json.dumps(overrides[OVERRIDE_KEY], sort_keys=True, default=str)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        args["hf_overrides"] = {**overrides, OVERRIDE_KEY: f"<plan, sha256 {digest}>"}
    return engine


def run_worker(spec: dict, store) -> None:
    rank, world = int(spec["replica"]), int(spec["world"])
    _die_with_parent(int(spec["parent_pid"]))
    cfg = QAConfig.from_json(spec["config"])
    quiet_harness(progress_bars=True)

    setup_start = time.monotonic()
    from lm_eval import utils as lm_eval_utils
    from lm_eval.evaluator import simple_evaluate
    from lm_eval.models.vllm_causallms import VLLM
    from lm_eval.tasks import TaskManager

    group = ReplicaGroup(store, rank, world, float(spec["timeout_s"]))
    meter = RequestMeter(counts_generated=True)
    adapter_kwargs = spec["adapter"]
    hadamard = None
    if spec.get("online_hadamard") is not None:
        hadamard = OnlineHadamardEngine(spec["online_hadamard"], Path.cwd() / f"replica{rank}.hadamard")
        adapter_kwargs = hadamard.engine_kwargs(adapter_kwargs)
    adapter = make_adapter_class(VLLM, group, meter)(**adapter_kwargs)
    engine_s = time.monotonic() - setup_start
    hadamard_record = hadamard.check_engine() if hadamard is not None else None

    tasks_start = time.monotonic()
    include = spec.get("include_path")
    task_manager = TaskManager(include_path=include, include_defaults=True) if include else TaskManager()
    names, unmatched = match_tasks(spec["tasks"], task_manager.all_tasks, lm_eval_utils.pattern_match)
    record: dict = {
        "replica": rank,
        "pid": os.getpid(),
        "setup": {"start": setup_start, "engine_s": engine_s, "tasks_s": time.monotonic() - tasks_start},
        "engine": _short_overrides(describe_engine(adapter)) if hadamard is not None else describe_engine(adapter),
        "versions": {name: package_version(name) for name in ("lm_eval", "vllm", "torch", "transformers")},
        "resolved": names,
        "unmatched": unmatched,
        "task_config": task_config_report(cfg, simple_evaluate, include),
        "tasks": [],
    }
    if hadamard is not None:
        record["online_hadamard"] = hadamard_record
    store.add("ready", 1)
    store.wait(["go"])

    harness = cfg.harness_kwargs()
    for index, name in enumerate(names):
        group.begin_task(index)
        before = meter.snapshot()
        start = time.monotonic()
        output, status, reason, error = None, "completed", None, None
        try:
            output = simple_evaluate(model=adapter, tasks=[name], task_manager=task_manager, **harness)
        except TaskAborted as exc:
            status, reason, error = "failed", "aborted", f"another replica failed: {exc}"
        except Exception as exc:  # noqa: BLE001 - recorded per task; the other tasks still run
            error = describe_exception(exc)
            group.abort(f"replica {rank}: {error}")
            status, reason = classify_failure(exc)
            print(f"[qa-worker {rank}] task {name} {status}: {error}", file=sys.stderr, flush=True)
            traceback.print_exc()
        end = time.monotonic()
        group.end_task(index)
        task = {"name": name, "status": status, "reason": reason, "error": error, "start": start, "end": end,
                "meter": meter.delta(before)}
        if rank == 0 and output is not None:
            write_task_output(spec["output_dir"], name, output)
            task["entry"] = task_entry(name, output)
        record["tasks"].append(task)

    if hadamard is not None:
        try:
            record["online_hadamard"] = hadamard.check_tasks()
        except RuntimeError as exc:
            if any(task["status"] == "completed" for task in record["tasks"]):
                raise  # results exist: they must not be reported without proof of the transform
            record["online_hadamard"] = {**hadamard.record, "runtime": {"error": str(exc)}}
    record["finished"] = time.monotonic()
    _write_json(Path.cwd() / f"replica{rank}.json", record)
    store.set(f"done:{rank}", "1")
    store.add("done", 1)
    del adapter
    gc.collect()
    if "ray" in sys.modules:
        sys.modules["ray"].shutdown()


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    from torch.distributed import TCPStore

    timeout = timedelta(seconds=float(spec["timeout_s"]))
    store = TCPStore("127.0.0.1", int(spec["store_port"]), is_master=False, timeout=timeout)
    try:
        run_worker(spec, store)
    except BaseException:
        store.set(f"error:{spec['replica']}", traceback.format_exc()[-6000:])
        raise


if __name__ == "__main__":
    main()
