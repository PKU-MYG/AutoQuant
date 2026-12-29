#!/usr/bin/env python3
"""Zero-modification timed & memory-instrumented launcher for AutoQuant quantization runs.

Attaches lightweight CUDA-synchronized timing wrappers around model loading, calibration data
loading, rotation, quantization compute, and checkpoint export, parses AutoQuant's per-layer
phase timers, monitors GPU VRAM via 1 Hz nvidia-smi polling, and writes `timing.json`.
Evaluation time is strictly excluded from quantization timing.
"""
from __future__ import annotations

import json
import logging
import os
import re
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _read_vmhwm_gb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return round(kb / (1024**2), 3)
    except Exception:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2), 3)


def _git_head(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True, timeout=10
        ).strip()
    except Exception:
        sha_file = repo_root / ".COMMIT_SHA"
        if sha_file.is_file():
            return sha_file.read_text(encoding="utf-8").strip()
        return "UNKNOWN"


class GPUSampler:
    """1 Hz external nvidia-smi sampler for visible physical GPUs."""

    def __init__(self, physical_ids: list[int], own_pid: int) -> None:
        self.physical_ids = physical_ids
        self.own_pid = own_pid
        self.stop_evt = threading.Event()
        self.peak_mib: dict[int, int] = {g: 0 for g in physical_ids}
        self.gpu_types: dict[int, str] = {}
        self.foreign_pids: set[int] = set()
        self.samples = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_evt.set()
        self.thread.join(timeout=5.0)

    def _run(self) -> None:
        uuid_to_idx: dict[str, int] = {}
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                text=True,
                timeout=5,
            )
            for ln in out.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 3:
                    idx = int(parts[0])
                    if idx in self.physical_ids:
                        uuid_to_idx[parts[1]] = idx
                        self.gpu_types[idx] = parts[2]
        except Exception:
            pass

        while not self.stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                )
                for ln in out.strip().splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 2:
                        idx, mem = int(parts[0]), int(parts[1])
                        if idx in self.peak_mib and mem > self.peak_mib[idx]:
                            self.peak_mib[idx] = mem
                pout = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                    text=True,
                    timeout=5,
                )
                pids_per_gpu: dict[int, set[int]] = {}
                for ln in pout.strip().splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 2 and parts[0] in uuid_to_idx:
                        try:
                            pids_per_gpu.setdefault(uuid_to_idx[parts[0]], set()).add(int(parts[1]))
                        except Exception:
                            pass
                for _gidx, pids in pids_per_gpu.items():
                    if len(pids) > 1:
                        self.foreign_pids.update(pids)
                self.samples += 1
            except Exception:
                pass
            self.stop_evt.wait(1.0)


class PhaseLogParser(logging.Handler):
    """Non-invasively collects exact per-layer phase timings logged by AutoQuant's driver."""

    _RTN_RE = re.compile(
        r"RTN(?:\+requant)? layer \d+/\d+ done on .+ in [\d.]+s "
        r"\(fp=([\d.]+) rtn=([\d.]+) rtn_sync=([\d.]+) requant=([\d.]+) inps=([\d.]+) save=([\d.]+)\)"
    )
    _REF_FWD_RE = re.compile(r"reference forwards ([\d.]+)s")
    _GREEDY_SOLVE_RE = re.compile(r"solve=([\d.]+)s")
    _STAGE_TOTALS_RE = re.compile(r"stage totals over \d+ layers \(s\): (.+)$")

    def __init__(self) -> None:
        super().__init__()
        self.rtn_fp = 0.0
        self.rtn_p1 = 0.0
        self.rtn_p2 = 0.0
        self.rtn_inps = 0.0
        self.rtn_save = 0.0
        self.rtn_ref_fwd = 0.0
        self.rtn_greedy_solve = 0.0
        self.rtn_layers = 0
        self.gptq_stage_totals: dict[str, float] = {}

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        m = self._RTN_RE.search(msg)
        if m:
            self.rtn_fp += float(m.group(1))
            self.rtn_p1 += float(m.group(2)) + float(m.group(3))
            self.rtn_p2 += float(m.group(4))
            self.rtn_inps += float(m.group(5))
            self.rtn_save += float(m.group(6))
            self.rtn_layers += 1
            mr = self._REF_FWD_RE.search(msg)
            if mr:
                self.rtn_ref_fwd += float(mr.group(1))
            ms = self._GREEDY_SOLVE_RE.search(msg)
            if ms:
                self.rtn_greedy_solve += float(ms.group(1))
            return
        mt = self._STAGE_TOTALS_RE.search(msg)
        if mt:
            for pair in re.findall(r"([a-zA-Z0-9_]+)=([\d.]+)s?", mt.group(1)):
                self.gptq_stage_totals[pair[0]] = float(pair[1])


def _visible_physical_gpus() -> list[int]:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        out = [int(p.strip()) for p in cvd.split(",") if p.strip().isdigit()]
        if out:
            return out
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit(
            "Usage: run_quant_timed.py --timing-out PATH [--repo PATH] [--expected-commit SHA] -- <run_quantization.py args>"
        )
    sep = sys.argv.index("--")
    meta_argv = sys.argv[1:sep]
    aq_argv = sys.argv[sep + 1 :]

    timing_out: Path | None = None
    repo_root = DEFAULT_REPO_ROOT
    expected_commit: str | None = None
    i = 0
    while i < len(meta_argv):
        if meta_argv[i] == "--timing-out":
            timing_out = Path(meta_argv[i + 1]).resolve()
            i += 2
        elif meta_argv[i] == "--repo":
            repo_root = Path(meta_argv[i + 1]).resolve()
            i += 2
        elif meta_argv[i] == "--expected-commit":
            expected_commit = meta_argv[i + 1].strip()
            i += 2
        else:
            raise SystemExit(f"Unknown wrapper arg: {meta_argv[i]}")
    if timing_out is None:
        raise SystemExit("--timing-out is required")

    actual_sha = _git_head(repo_root)
    if expected_commit and actual_sha != expected_commit:
        raise RuntimeError(f"Commit mismatch: expected {expected_commit}, got {actual_sha}")

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import transformers
    import auto_quant
    import auto_quant.auto_quant as aq_mod
    import auto_quant.calibration.driver as drv_mod
    import auto_quant.modeling.disk_layerwise as dl_mod
    import scripts.run_quantization as rq_script

    aq_file = Path(auto_quant.__file__).resolve()
    if not aq_file.is_relative_to(repo_root.resolve()):
        raise RuntimeError(f"auto_quant imported from wrong path: {aq_file} (expected under {repo_root})")

    timers: dict[str, float] = {
        "model_load_s": 0.0,
        "calib_load_s": 0.0,
        "rotation_s": 0.0,
        "quant_compute_s": 0.0,
        "export_s": 0.0,
    }

    def _wrap_sync(obj: Any, attr: str, key: str) -> None:
        orig = getattr(obj, attr)

        def wrapped(*a: Any, **kw: Any) -> Any:
            _cuda_sync()
            t0 = time.perf_counter()
            try:
                return orig(*a, **kw)
            finally:
                _cuda_sync()
                timers[key] += time.perf_counter() - t0

        setattr(obj, attr, wrapped)

    _orig_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained

    def _timed_from_pretrained(*a: Any, **kw: Any) -> Any:
        _cuda_sync()
        t0 = time.perf_counter()
        try:
            mdl = _orig_from_pretrained(*a, **kw)
            gc_cfg = getattr(mdl, "generation_config", None)
            if gc_cfg is not None and not getattr(gc_cfg, "do_sample", False):
                if getattr(gc_cfg, "temperature", None) not in (None, 1.0) or getattr(gc_cfg, "top_p", None) not in (None, 1.0):
                    gc_cfg.do_sample = True
            return mdl
        finally:
            _cuda_sync()
            timers["model_load_s"] += time.perf_counter() - t0

    transformers.AutoModelForCausalLM.from_pretrained = _timed_from_pretrained
    rq_script.AutoModelForCausalLM.from_pretrained = _timed_from_pretrained

    _wrap_sync(dl_mod, "hydrate_non_block_modules_", "model_load_s")
    _wrap_sync(rq_script, "_load_calibration_dataset", "calib_load_s")
    _wrap_sync(drv_mod, "_maybe_rotate", "rotation_s")
    if hasattr(drv_mod, "_setup_streaming_rotation"):
        _wrap_sync(drv_mod, "_setup_streaming_rotation", "rotation_s")
    if hasattr(drv_mod, "_setup_local_rotation"):
        _wrap_sync(drv_mod, "_setup_local_rotation", "rotation_s")
    _wrap_sync(aq_mod.AutoQuant, "quantize", "quant_compute_s")
    _wrap_sync(aq_mod.AutoQuant, "export", "export_s")

    log_parser = PhaseLogParser()
    logging.getLogger("auto_quant").addHandler(log_parser)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(local_rank)
        torch.cuda.reset_peak_memory_stats(local_rank)

    phys_gpus = _visible_physical_gpus()
    sampler = GPUSampler(phys_gpus, os.getpid()) if rank == 0 else None
    if sampler is not None:
        sampler.start()

    ckpt_dir = None
    for idx, tok in enumerate(aq_argv):
        if tok == "--quantized-model-dir" and idx + 1 < len(aq_argv):
            ckpt_dir = Path(aq_argv[idx + 1]).resolve()

    if rank == 0:
        print(f"[QUANT_TIMED] commit={actual_sha} import={aq_file}", flush=True)

    t_e2e0 = time.perf_counter()
    sys.argv = [str(repo_root / "scripts" / "run_quantization.py"), *aq_argv]
    try:
        rq_script.main()
    finally:
        _cuda_sync()
        total_e2e_s = time.perf_counter() - t_e2e0
        if sampler is not None:
            sampler.stop()

    if rank != 0:
        return

    phase1_s: float | None = None
    phase2_s: float | None = None
    calib_fwd_s: float | None = None
    if log_parser.rtn_layers > 0:
        phase1_s = round(log_parser.rtn_p1, 3)
        phase2_s = round(log_parser.rtn_p2, 3) if log_parser.rtn_p2 > 0 else None
        calib_fwd_s = round(log_parser.rtn_fp + log_parser.rtn_inps + log_parser.rtn_ref_fwd, 3)
    elif log_parser.gptq_stage_totals:
        st = log_parser.gptq_stage_totals
        phase1_s = round(st.get("solve", 0.0) + st.get("merge", 0.0) + st.get("sync", 0.0), 3)
        phase2_s = round(st["requant"], 3) if "requant" in st and st["requant"] > 0 else None
        calib_fwd_s = round(st.get("stats", 0.0) + st.get("fp", 0.0) + st.get("update", 0.0), 3)

    peak_alloc_gb = 0.0
    peak_reserved_gb = 0.0
    if torch.cuda.is_available():
        peak_alloc_gb = max(torch.cuda.max_memory_allocated(g) for g in range(torch.cuda.device_count())) / (1024**3)
        peak_reserved_gb = max(torch.cuda.max_memory_reserved(g) for g in range(torch.cuda.device_count())) / (1024**3)
    peak_smi_gb = max(sampler.peak_mib.values(), default=0) / 1024.0
    gpu_count = max(1, len(phys_gpus)) if phys_gpus else 0
    gpu_type = next(iter(sampler.gpu_types.values()), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

    quant_total_s = round(timers["quant_compute_s"], 3)
    rotation_s = round(timers["rotation_s"], 3)
    record: dict[str, Any] = {
        "commit_sha": actual_sha,
        "command": ["scripts/run_quantization.py", *aq_argv],
        "physical_gpus": phys_gpus,
        "gpu_count": gpu_count,
        "gpu_type": gpu_type,
        "gpu_contention_detected": bool(sampler.foreign_pids),
        "foreign_pids": sorted(sampler.foreign_pids),
        "total_end_to_end_s": round(total_e2e_s, 3),
        "quant_compute_s": quant_total_s,
        "model_load_s": round(timers["model_load_s"], 3),
        "calib_load_s": round(timers["calib_load_s"], 3),
        "rotation_s": rotation_s,
        "calib_forward_s": calib_fwd_s,
        "phase1_s": phase1_s,
        "phase2_s": phase2_s,
        "phase2_greedy_solve_s": round(log_parser.rtn_greedy_solve, 3) if log_parser.rtn_greedy_solve > 0 else None,
        "export_s": round(timers["export_s"], 3),
        "gptq_stage_totals": log_parser.gptq_stage_totals or None,
        "peak_gpu_vram_alloc_gb": round(peak_alloc_gb, 3),
        "peak_gpu_vram_reserved_gb": round(peak_reserved_gb, 3),
        "peak_gpu_vram_smi_gb": round(peak_smi_gb, 3),
        "peak_gpu_vram_gb": round(max(peak_reserved_gb, peak_smi_gb), 3),
        "peak_cpu_ram_gb": _read_vmhwm_gb(),
        "gpu_hours": round(total_e2e_s * gpu_count / 3600.0, 5),
        "quant_gpu_hours": round(quant_total_s * gpu_count / 3600.0, 5),
        "checkpoint_size_gb": round(_dir_size_bytes(ckpt_dir) / (1024**3), 3) if ckpt_dir else None,
        "checkpoint_dir": str(ckpt_dir) if ckpt_dir else None,
    }
    timing_out.parent.mkdir(parents=True, exist_ok=True)
    timing_out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if ckpt_dir and ckpt_dir.is_dir():
        (ckpt_dir / "timing.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("[TIMING]", json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
