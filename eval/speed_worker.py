"""One process of a speed-benchmark replica (launched by :func:`eval.speed.run_speed_benchmark`).

``python -m eval.speed_worker <spec.json>``. The parent sets
``CUDA_VISIBLE_DEVICES`` to the replica's GPUs (and the ``torch.distributed``
variables for a tensor-parallel replica, one process per GPU). The worker loads
the model, warms it up, reports ``ready`` and then runs each timed pass when the
parent releases it, so all replicas measure the same window. Results travel
through the parent's ``TCPStore``; any failure is posted there before exiting.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from collections import Counter
from datetime import timedelta
from pathlib import Path

import torch

from eval.speed import (
    SpeedConfig,
    autoquant_quant_metadata,
    checkpoint_fingerprint,
    describe_runtime_format,
    needs_online_wrappers,
)

from eval.vllm_serving import wrapper_counts


def _digest(tokens: torch.Tensor) -> str:
    return hashlib.sha256(tokens.to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes()).hexdigest()


def _checkpoint_config(spec: dict):
    """The resolved restore settings the parent sent (see ``effective_checkpoint_config``)."""
    from eval.checkpoint import EvalCheckpointConfig

    raw = spec.get("ckpt_cfg")
    if raw is None:
        raise RuntimeError("the worker spec carries no resolved checkpoint config")
    raw = dict(raw)
    raw["eval_datasets"] = tuple(raw.get("eval_datasets") or ())
    return EvalCheckpointConfig(**raw)


def _refuse_wrappers(ckpt_cfg, path: str) -> None:
    """Worker-side copy of the parent's check for tensor-parallel loading: no wrapper may be skipped silently."""
    wrappers = needs_online_wrappers(ckpt_cfg, path)
    if wrappers:
        raise RuntimeError(
            "tensor-parallel loading cannot apply the inference wrappers this checkpoint needs "
            f"({', '.join(wrappers)}); its timing would not be that of the evaluated model"
        )


class _HFRunner:
    """transformers ``generate`` on one GPU, a layer split, or a tensor-parallel group."""

    def __init__(self, spec: dict, cfg: SpeedConfig):
        self.spec = spec
        self.cfg = cfg
        self.world = int(spec["world"])
        self.rank = int(spec["rank"])
        self.tensor_parallel = self.world > 1

    def load(self) -> None:
        cfg = self.cfg
        dtype = getattr(torch, cfg.dtype)
        path = self.spec["model_path"]
        ckpt_cfg = _checkpoint_config(self.spec)
        if self.tensor_parallel:
            _refuse_wrappers(ckpt_cfg, path)
            local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
            if cfg.device_type == "cuda":
                torch.cuda.set_device(local_rank)
            if cfg.device_type == "cpu":
                # transformers picks the process accelerator for the mesh; on macOS that
                # is MPS, which it refuses for tensor parallelism. CPU runs use gloo.
                torch._C._get_accelerator = lambda: torch.device("cpu")
            from transformers import AutoModelForCausalLM
            from transformers.distributed import DistributedConfig

            model = AutoModelForCausalLM.from_pretrained(
                path,
                dtype=dtype,
                trust_remote_code=True,
                distributed_config=DistributedConfig(tp_plan="auto", tp_size=self.world),
            )
            if ckpt_cfg.rotate:
                from auto_quant.modeling.moe_unfuse import _has_fused_experts

                if _has_fused_experts(model):
                    raise RuntimeError(
                        "the eval loader unfuses the MoE experts of rotated checkpoints, while "
                        "tensor-parallel loading keeps them fused; timing would not match the "
                        "evaluated model (use --speed-sharding layers)"
                    )
            self.devices = (
                [torch.device("cuda", local_rank)] if cfg.device_type == "cuda" else [torch.device("cpu")]
            )
            self.wrappers = (0, 0, 0)
        else:
            from eval.model_loader import load_eval_model

            if cfg.device_type == "cpu":
                device_map = "cpu"
            elif cfg.gpus_per_replica > 1:
                device_map = "balanced"
            else:
                device_map = {"": 0}
            model, _ = load_eval_model(path, dtype=dtype, ckpt_cfg=ckpt_cfg, device_map=device_map)
            placement = getattr(model, "hf_device_map", None) or {}
            offloaded = sorted({str(d) for d in placement.values() if str(d) in ("cpu", "disk")})
            if cfg.device_type == "cuda" and offloaded:
                raise RuntimeError(
                    f"the model does not fit on the replica's {cfg.gpus_per_replica} GPU(s): "
                    f"modules were offloaded to {offloaded}"
                )
            if cfg.device_type == "cpu":
                self.devices = [torch.device("cpu")]
            elif cfg.gpus_per_replica == 1:
                # Restored wrappers / unfused experts may be created off-device.
                model.to(torch.device("cuda", 0))
                self.devices = [torch.device("cuda", 0)]
            else:
                stray = sorted({str(p.device) for p in model.parameters() if p.device.type != "cuda"})
                if stray:
                    raise RuntimeError(
                        f"layer split left parameters on {stray} after restoring inference wrappers; "
                        "timing them would not be a GPU measurement"
                    )
                used = {int(d) for d in placement.values() if isinstance(d, int) or str(d).isdigit()}
                self.devices = [torch.device("cuda", i) for i in sorted(used or {0})]
            self.wrappers = _count_wrappers(model)
        model.eval()
        self.model = model
        self.input_device = model.get_input_embeddings().weight.device
        if self.input_device.type == "meta":
            self.input_device = self.devices[0]
        gen = getattr(model, "generation_config", None)
        pad = getattr(gen, "pad_token_id", None)
        if pad is None:
            eos = getattr(gen, "eos_token_id", None)
            pad = (eos[0] if isinstance(eos, (list, tuple)) else eos) if eos is not None else 0
        self.pad_token_id = int(pad)

    def sync(self) -> None:
        for device in self.devices:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        if self.tensor_parallel:
            torch.distributed.barrier()

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, new_tokens: int) -> torch.Tensor:
        """The new tokens, left on the device (``tokens`` is the identity)."""
        out = self.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.pad_token_id,
        )
        return out[:, ids.shape[1] :]

    @staticmethod
    def tokens(output: torch.Tensor) -> torch.Tensor:
        return output

    def prepare(self, batches: torch.Tensor) -> list[torch.Tensor]:
        return [batch.to(self.input_device) for batch in batches]

    def reset_peak_memory(self) -> None:
        for device in self.devices:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

    def memory(self) -> list[dict]:
        out = []
        for device in self.devices:
            if device.type != "cuda":
                continue
            out.append(
                {
                    "device": str(device),
                    "allocated_gb": torch.cuda.memory_allocated(device) / 2**30,
                    "peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 2**30,
                    "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 2**30,
                }
            )
        return out

    def describe(self) -> dict:
        counts: Counter = Counter()
        for param in self.model.parameters():
            counts[str(param.dtype).removeprefix("torch.")] += param.numel()
        quant_cfg = getattr(self.model.config, "quantization_config", None)
        if quant_cfg is not None and not isinstance(quant_cfg, dict):
            quant_cfg = quant_cfg.to_dict() if hasattr(quant_cfg, "to_dict") else {"repr": repr(quant_cfg)}
        path = Path(self.spec["model_path"])
        hadamard, act_quant, key_cache = self.wrappers
        return describe_runtime_format(
            backend="hf",
            parameter_dtypes=dict(counts),
            hf_quantization=quant_cfg,
            autoquant=autoquant_quant_metadata(path),
            online_hadamard=hadamard,
            act_quant=act_quant,
            key_cache=key_cache,
            int4_pack_present=(path / "int4" / "int4_manifest.json").is_file(),
        )

    def close(self) -> None:
        del self.model
        if self.tensor_parallel and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def _count_wrappers(model) -> tuple[int, int, int]:
    """Linears behind an online Hadamard, linears with quantized activations, attentions with a quantized K cache."""
    from auto_quant.algorithms.quantization.key_cache import key_quantizers

    hadamard = act_quant = 0
    for module in model.modules():
        name = type(module).__name__
        if "OnlineHadamard" in name:
            hadamard += 1
        elif "ActQuant" in name:
            act_quant += 1
    return hadamard, act_quant, len(key_quantizers(model))


class _VLLMRunner:
    """vLLM offline ``LLM.generate``; its own engine handles tensor / pipeline parallelism."""

    def __init__(self, spec: dict, cfg: SpeedConfig):
        self.spec = spec
        self.cfg = cfg
        self.rank = 0
        self.tensor_parallel = False

    def load(self) -> None:
        from vllm import LLM, SamplingParams

        from eval.vllm_serving import EngineEvidence, engine_kwargs, plan_vllm

        cfg = self.cfg
        shards = cfg.gpus_per_replica
        self.plan = plan_vllm(self.spec["model_path"], _checkpoint_config(self.spec), option="--speed-backend")
        self.llm = LLM(**engine_kwargs(self.plan, dict(
            model=self.spec["model_path"],
            tensor_parallel_size=shards if cfg.sharding == "tensor" else 1,
            pipeline_parallel_size=shards if cfg.sharding == "layers" else 1,
            dtype=cfg.dtype,
            max_model_len=cfg.vllm_max_model_len or (cfg.input_len + cfg.gen_tokens),
            gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
            enforce_eager=cfg.vllm_enforce_eager,
            enable_prefix_caching=False,  # repeats must not reuse cached prefills
            max_num_seqs=max(cfg.batch_size, 1),
            seed=0,
            **{"trust_remote_code": True, **cfg.vllm_engine_args},
        )))
        self.evidence = None if self.plan is None else EngineEvidence(self.llm, self.plan)
        self.SamplingParams = SamplingParams
        self.devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]

    def sync(self) -> None:  # LLM.generate returns finished requests
        return None

    def generate(self, ids: torch.Tensor, new_tokens: int):
        """vLLM's finished request outputs (token ids are host lists)."""
        params = self.SamplingParams(temperature=0.0, max_tokens=new_tokens, min_tokens=new_tokens, ignore_eos=True)
        return self.llm.generate([{"prompt_token_ids": row} for row in ids.tolist()], params, use_tqdm=False)

    @staticmethod
    def tokens(outputs) -> torch.Tensor:
        return torch.tensor([list(o.outputs[0].token_ids) for o in outputs], dtype=torch.long)

    def prepare(self, batches: torch.Tensor) -> list[torch.Tensor]:
        return [batch.cpu() for batch in batches]

    def reset_peak_memory(self) -> None:
        return None

    def memory(self) -> list[dict]:
        out = []
        for device in self.devices:
            free, total = torch.cuda.mem_get_info(device)
            out.append({"device": str(device), "device_used_gb": (total - free) / 2**30})
        return out

    def describe(self) -> dict:
        model_config = getattr(getattr(self.llm, "llm_engine", None), "model_config", None)
        quantization = getattr(model_config, "quantization", None)
        dtype = str(getattr(model_config, "dtype", self.cfg.dtype)).removeprefix("torch.")
        path = Path(self.spec["model_path"])
        runtime = describe_runtime_format(
            backend="vllm",
            parameter_dtypes={dtype: 0},
            autoquant=autoquant_quant_metadata(path),
            int4_pack_present=(path / "int4" / "int4_manifest.json").is_file(),
            vllm_quantization=quantization,
            **wrapper_counts(self.plan),
        )
        if self.evidence is not None:
            runtime["serving_plan"] = self.evidence.finish()
        return runtime

    def close(self) -> None:
        del self.llm


def _timed_pass(runner, indices: list[int], inputs: list[torch.Tensor], new_tokens: int) -> dict:
    """Run every assigned batch once; device-synchronized latency per batch.

    The window (``start`` / ``end``, ``time.monotonic``: comparable across the
    replica processes of this host) covers generation only. The outputs stay
    where the backend returned them until the window closed; counting and
    checksumming them (a device-to-host copy for ``hf``) happens afterwards.
    """
    outputs, latencies = [], []
    runner.sync()
    start = time.monotonic()
    for ids in inputs:
        runner.sync()
        t0 = time.perf_counter()
        outputs.append(runner.generate(ids, new_tokens))
        runner.sync()
        latencies.append(time.perf_counter() - t0)
    end = time.monotonic()
    batches = []
    for index, ids, output, latency in zip(indices, inputs, outputs, latencies):
        tokens = runner.tokens(output)
        batches.append(
            {
                "batch": index,
                "latency_s": latency,
                "output_tokens": int(tokens.numel()),
                "sequences": int(ids.shape[0]),
                "tokens_sha256": _digest(tokens),
            }
        )
    return {"replica": None, "start": start, "end": end, "batches": batches}


def run_worker(spec: dict, store) -> None:
    cfg = SpeedConfig.from_json(spec["config"])
    replica, rank = int(spec["replica"]), int(spec["rank"])
    leader = rank == 0
    if cfg.device_type == "cpu":
        torch.set_num_threads(cfg.cpu_threads)

    fingerprint = checkpoint_fingerprint(spec["model_path"])
    if fingerprint["sha256"] != spec["fingerprint_sha256"]:
        raise RuntimeError(
            f"{spec['model_path']}: checkpoint files changed since the metric phases started "
            "(speed would not measure the evaluated checkpoint)"
        )

    runner = (_VLLMRunner if cfg.backend == "vllm" else _HFRunner)(spec, cfg)
    t0 = time.perf_counter()
    runner.load()
    load_s = time.perf_counter() - t0

    indices = list(spec["batches"][str(replica)])
    prompts = torch.load(spec["prompts_path"], weights_only=True)
    inputs = runner.prepare(prompts[indices])
    t0 = time.perf_counter()
    for _ in range(cfg.warmup):
        runner.generate(inputs[0], cfg.gen_tokens)
    runner.sync()
    warmup_s = time.perf_counter() - t0
    runner.reset_peak_memory()
    store.add("ready", 1)

    for repeat in range(cfg.repeats):
        store.wait([f"go:{repeat}"])
        record = _timed_pass(runner, indices, inputs, cfg.gen_tokens)
        if leader:
            store.set(f"result:{replica}:{repeat}", json.dumps({**record, "replica": replica}))
    if cfg.measure_ttft:
        store.wait(["go:ttft"])
        record = _timed_pass(runner, indices, inputs, 1)
        if leader:
            store.set(f"ttft:{replica}", json.dumps({**record, "replica": replica}))
    store.wait(["go:done"])

    versions = {"torch": torch.__version__}
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except ImportError:
        pass
    if cfg.backend == "vllm":
        import vllm

        versions["vllm"] = vllm.__version__
    devices = []
    if cfg.device_type == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        physical = [p for p in visible.split(",") if p]
        for device in runner.devices:
            props = torch.cuda.get_device_properties(device)
            devices.append(
                {
                    "device": str(device),
                    "physical_gpu": physical[device.index] if device.index < len(physical) else None,
                    "name": props.name,
                    "total_memory_gb": props.total_memory / 2**30,
                }
            )
    final = {
        "replica": replica,
        "rank": rank,
        "fingerprint_ok": True,
        "load_s": load_s,
        "warmup_s": warmup_s,
        "devices": devices,
        "memory": runner.memory(),
        "versions": versions,
        "runtime": runner.describe() if leader else None,
    }
    store.set(f"final:{replica}:{rank}", json.dumps(final))
    runner.close()


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    from torch.distributed import TCPStore

    timeout = timedelta(seconds=float(spec["config"]["timeout_s"]))
    store = TCPStore("127.0.0.1", int(spec["store_port"]), is_master=False, timeout=timeout)
    try:
        run_worker(spec, store)
    except BaseException:
        store.set(f"error:{spec['replica']}:{spec['rank']}", traceback.format_exc()[-6000:])
        raise


if __name__ == "__main__":
    main()
