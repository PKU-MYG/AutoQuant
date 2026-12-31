#!/usr/bin/env python3
"""Unified resumable benchmark runner for Qwen3.5-35B-A3B and Qwen4-35B-A3B.

Runs the complete quantization & evaluation protocol on AutoQuant:
  - Methods: A0 (BF16), A1 (RTN), A2 (GPTQ), A3 (GPTAQ), A4 (standalone AWQ),
             A5 (CDQuant-style H-only), A6_std (ReQuant standard paired, token_mask=none)
  - Precisions: W3A16, W4A16, W4A4, W2A16 (symmetric G128, clip-scale search, 512x2048 WikiText-2 seed 0)
  - Rotation: QuaRot R1+R2+R4 (cross_head_hadamard=false) for Qwen3.5-35B-A3B;
              architecture-specific local rotation (scheme: auto) for Qwen4-35B-A3B.
  - Evaluation:
      Stage 1: Quantize (2-GPU torchrun + disk_layerwise + timing.json)
      Stage 2: Fresh-reload WikiText-2 test PPL + Full-vocabulary KL + KL@20
      Stage 3: Strict 10-task QA (vLLM TP=N with EngineEvidence for Qwen3.5; HF multi-GPU for Qwen4, or vLLM with --eval-backend vllm)
      Stage 4: Strict 3-RC (GSM8K 1,319 + MATH-500 500 + HumanEval+ 164)
      Stage 5: Verify completion & auto-clean large checkpoint weights (unless --keep-checkpoints)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen3.5-35b-a3b": {
        "display_name": "Qwen3.5-35B-A3B",
        "short": "Q35",
        "rotation_scheme": "quarot_r1_r2_r4",
        "eval_backend": "vllm",
        "default_vllm_offload_gb": 12.0,
        "default_vllm_gpu_util": 0.86,
        "vllm_enforce_eager": True,
        "vllm_triton_attn": True,
        "token_mask_note": (
            "Cumulative token mask (Scheme C) is unsupported for gated shared experts in Qwen3.5-35B-A3B; "
            "evaluating standard paired ReQuant (alpha=0.5, beta=0.25, token_mask=none)."
        ),
    },
    "qwen4-35b-a3b": {
        "display_name": "Qwen4-35B-A3B",
        "short": "Q4",
        "rotation_scheme": "local",
        # --eval-backend vllm needs vLLM >= 0.36 (Qwen4MoeForConditionalGeneration). The rows of one table share an engine.
        "eval_backend": "hf",
        # Measured on 2x RTX 4090: the hybrid cache needs many blocks per request, so more offloading serves more requests, and
        # copying a layer in bulk is faster than reading its offloaded weights in place.
        "default_vllm_offload_gb": 24.0,
        "default_vllm_gpu_util": 0.95,
        "vllm_env": {"VLLM_WEIGHT_OFFLOADING_DISABLE_UVA": "1"},
        "vllm_enforce_eager": True,
        "vllm_triton_attn": True,
        "token_mask_note": (
            "Cumulative token mask (Scheme C) is unsupported for hyper-connections and gated shared experts in Qwen4-35B-A3B; "
            "evaluating standard paired ReQuant (alpha=0.5, beta=0.25, token_mask=none)."
        ),
    },
}

PRECISION_SPECS: dict[str, tuple[int, int]] = {
    "W3A16": (3, 16),
    "W4A16": (4, 16),
    "W4A4": (4, 4),
    "W2A16": (2, 16),
}

METHOD_SPECS: list[tuple[str, str, str]] = [
    ("A6_std", "ReQuant (standard paired, no mask)", "requant_std"),
    ("A5", "CDQuant-style (H-only)", "cdquant"),
    ("A1", "RTN", "rtn"),
    ("A2", "GPTQ", "gptq"),
    ("A3", "GPTAQ", "gptaq"),
    ("A4", "AWQ", "awq"),
]


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, timeout=10
        ).strip()
    except Exception:
        return "UNKNOWN"


def build_arms(model_key: str, precisions: list[str], methods: list[str] | None) -> list[dict[str, Any]]:
    prof = MODEL_PROFILES[model_key]
    short = prof["short"]
    method_filter = set(methods) if methods else None
    arms: list[dict[str, Any]] = []

    if method_filter is None or "A0" in method_filter or "bf16" in method_filter:
        arms.append({
            "exp_id": f"{short}_A0_bf16",
            "model": prof["display_name"],
            "precision": "BF16",
            "method_id": "A0",
            "method_label": "BF16",
            "method_kind": "bf16",
            "bits": 16,
            "a_bits": 16,
            "rotation": "none",
        })

    for prec in precisions:
        w_bits, a_bits = PRECISION_SPECS[prec]
        for mid, mlabel, mkind in METHOD_SPECS:
            if method_filter is not None and mid not in method_filter and mkind not in method_filter:
                continue
            label = mlabel if (mkind != "awq" or a_bits >= 16) else f"AWQ+RTN-A{a_bits}"
            rot = "none (unrotated AWQ)" if mkind == "awq" else prof["rotation_scheme"]
            arms.append({
                "exp_id": f"{short}_{prec}_{mid}_{mkind}",
                "model": prof["display_name"],
                "precision": prec,
                "method_id": mid,
                "method_label": label,
                "method_kind": mkind,
                "bits": w_bits,
                "a_bits": a_bits,
                "rotation": rot,
            })
    return arms


def make_env(gpus: list[int], extra_pythonpath: str | None = None, offline: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    py_entries = [str(REPO_ROOT)]
    if extra_pythonpath:
        py_entries.append(extra_pythonpath)
    if env.get("PYTHONPATH"):
        py_entries.append(env["PYTHONPATH"])
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
        "PYTHONPATH": ":".join(py_entries),
        "PYTORCH_CUDA_ALLOC_CONF": env.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": env.get("VLLM_USE_FLASHINFER_SAMPLER", "0"),
        "VLLM_DISABLE_PYNCCL": env.get("VLLM_DISABLE_PYNCCL", "1"),
        "VLLM_PLUGINS": env.get("VLLM_PLUGINS", "auto_quant"),
        "USE_HUB_KERNELS": "0",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "8"),
        "MKL_NUM_THREADS": env.get("MKL_NUM_THREADS", "8"),
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": env.get("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "900"),
    })
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    return env


def write_quant_yaml(
    entry: dict[str, Any],
    profile: dict[str, Any],
    model_path: Path,
    dataset_root: Path,
    cfg_path: Path,
    ckpt_dir: Path,
    n_gpus: int,
    batch_size: int,
    local_rotation_cache: Path | None,
) -> None:
    mkind = entry["method_kind"]
    w_bits = int(entry["bits"])
    a_bits = int(entry["a_bits"])

    if profile["rotation_scheme"] == "local":
        rot_cfg: dict[str, Any] = {"enabled": True, "scheme": "auto"}
        if local_rotation_cache and local_rotation_cache.is_file():
            rot_cfg["local_state_path"] = str(local_rotation_cache)
    else:
        rot_cfg = {"enabled": True, "cross_head_hadamard": False}

    quant_cfg: dict[str, Any] = {
        "bits": w_bits,
        "group_size": 128,
        "sym": True,
        "clip_scale_search": True,
        "clip_scale_search_chunk": 16,
        "a_bits": a_bits,
        "k_bits": 16,
        "rotation": rot_cfg,
    }
    if a_bits < 16:
        quant_cfg["a_asym"] = True
        quant_cfg["a_clip_ratio"] = 0.9

    if mkind == "rtn":
        quant_cfg["algorithm"] = "rtn"
        quant_cfg["use_requant"] = False
    elif mkind == "gptq":
        quant_cfg["algorithm"] = "gptq"
        quant_cfg["act_order"] = True
        quant_cfg["damp_percent"] = 0.01
        quant_cfg["block_size"] = 128
        quant_cfg["use_requant"] = False
    elif mkind == "gptaq":
        quant_cfg["algorithm"] = "gptaq"
        quant_cfg["alpha"] = 0.25
        quant_cfg["act_order"] = True
        quant_cfg["damp_percent"] = 0.01
        quant_cfg["block_size"] = 128
        quant_cfg["use_requant"] = False
    elif mkind == "cdquant":
        quant_cfg["algorithm"] = "rtn"
        quant_cfg["use_requant"] = True
        quant_cfg["requant"] = {
            "strategy": "parallel_greedy",
            "mismatch": "none",
            "token_mask": "none",
            "num_sweeps": 4,
            "num_candidates": 2,
            "min_gain_eps": 0.2,
            "threshold": "exact",
        }
    elif mkind == "requant_std":
        quant_cfg["algorithm"] = "rtn"
        quant_cfg["use_requant"] = True
        quant_cfg["requant"] = {
            "strategy": "parallel_greedy",
            "mismatch": "paired",
            "compensation": 0.5,
            "residual_compensation": 0.25,
            "token_mask": "none",
            "num_sweeps": 4,
            "num_candidates": 2,
            "min_gain_eps": 0.2,
            "threshold": "exact",
        }
    else:
        raise ValueError(f"Unsupported AutoQuant method_kind: {mkind}")

    is_gptq = mkind in ("gptq", "gptaq")
    doc: dict[str, Any] = {
        "run_name": entry["exp_id"],
        "pretrained_model": str(model_path),
        "dataset_root": str(dataset_root),
        "output_dir": str(ckpt_dir),
        "backend": "standalone",
        "device_map": ",".join(str(i) for i in range(n_gpus)) if n_gpus > 1 else "0,cpu",
        "acts_device": "cpu",
        "hessian_device": "cuda",
        "disk_layerwise": True,
        "expert_parallel_solve": "auto",
        "solve_intra_parallel": 1 if is_gptq else 0,
        "eval_ppl": False,
        "eval_seqlen": 2048,
        "seed": 0,
        "quant": quant_cfg,
        "calibration": {
            "dataset": "wikitext2",
            "nsamples": 512,
            "seqlen": 2048,
            "batch_size": batch_size,
        },
    }
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def run_cmd(cmd: list[str], env: dict[str, str], log_file: Path, stage: str) -> int:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{utcnow()}] STAGE={stage} GPUS={env.get('CUDA_VISIBLE_DEVICES')} CMD={' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc = proc.wait()
        lf.write(f"\n=== [{utcnow()}] STAGE={stage} EXIT={rc} WALL={time.time()-t0:.1f}s ===\n")
        lf.flush()
    return rc


def clean_intermediate_disk_layerwise(ckpt_dir: Path) -> None:
    if any(ckpt_dir.glob("*.safetensors")):
        for sub in ("layers", "activations"):
            shutil.rmtree(ckpt_dir / sub, ignore_errors=True)
        for fn in ("non_block.pt", "manifest.json", "checkpoint_manifest.json"):
            (ckpt_dir / fn).unlink(missing_ok=True)


def clean_final_weights(ckpt_dir: Path) -> float:
    freed = 0
    if not ckpt_dir.is_dir():
        return 0.0
    for pat in ("*.safetensors", "*.bin", "*.pt"):
        for fp in ckpt_dir.glob(pat):
            freed += fp.stat().st_size
            fp.unlink(missing_ok=True)
    for sub in ("layers", "activations"):
        sub_p = ckpt_dir / sub
        if sub_p.is_dir():
            for fp in sub_p.rglob("*"):
                if fp.is_file():
                    freed += fp.stat().st_size
            shutil.rmtree(sub_p, ignore_errors=True)
    for fn in ("model.safetensors.index.json", "manifest.json", "checkpoint_manifest.json"):
        fp = ckpt_dir / fn
        if fp.is_file():
            freed += fp.stat().st_size
            fp.unlink(missing_ok=True)
    return round(freed / (1024**3), 2)


def compile_csvs(out_root: Path, arms: list[dict[str, Any]]) -> None:
    res_rows = []
    tim_rows = []
    for entry in arms:
        eid = entry["exp_id"]
        rdir = out_root / "runs" / eid
        st_f = rdir / "status.json"
        lm_f = rdir / "lm_eval.json"
        qa_f = rdir / "qa10" / "qa10_summary.json"
        rc_f = rdir / "rc3" / "summary.json"
        tm_f = rdir / "timing.json"

        st = json.loads(st_f.read_text()) if st_f.is_file() else {"status": "PENDING"}
        lm = json.loads(lm_f.read_text()) if lm_f.is_file() else {}
        qa = json.loads(qa_f.read_text()) if qa_f.is_file() else {}
        rc = json.loads(rc_f.read_text()) if rc_f.is_file() else {}
        tm = json.loads(tm_f.read_text()) if tm_f.is_file() else {}

        acc10 = qa.get("acc_10")
        gsm = (rc.get("gsm8k") or {}).get("exact_match")
        m500 = (rc.get("math500") or {}).get("accuracy")
        hep = (rc.get("humanevalplus") or {}).get("pass_at_1")
        acc13 = None
        if acc10 is not None and gsm is not None and m500 is not None and hep is not None:
            acc13 = round((acc10 * 10.0 + gsm + m500 + hep) / 13.0, 4)

        res_rows.append({
            "exp_id": eid,
            "model": entry["model"],
            "status": st.get("status", "PENDING"),
            "precision": entry["precision"],
            "method_id": entry["method_id"],
            "method_label": entry["method_label"],
            "bits": entry["bits"],
            "a_bits": entry["a_bits"],
            "rotation": entry["rotation"],
            "ppl": round(lm["ppl"], 6) if "ppl" in lm else "",
            "full_kl": round(lm["full_vocab_kl"], 6) if "full_vocab_kl" in lm else "",
            "kl_at_20": round(lm["kl_at_20"], 6) if "kl_at_20" in lm else "",
            "acc_10": acc10 if acc10 is not None else "",
            "gsm8k": gsm if gsm is not None else "",
            "math500": m500 if m500 is not None else "",
            "humanevalplus": hep if hep is not None else "",
            "acc_13": acc13 if acc13 is not None else "",
            "weights_cleaned": st.get("weights_cleaned", False),
        })
        tim_rows.append({
            "exp_id": eid,
            "status": st.get("status", "PENDING"),
            "quant_compute_s": tm.get("quant_compute_s", ""),
            "total_end_to_end_s": tm.get("total_end_to_end_s", ""),
            "gpu_hours": tm.get("gpu_hours", ""),
            "peak_gpu_vram_gb": tm.get("peak_gpu_vram_gb", ""),
            "peak_cpu_ram_gb": tm.get("peak_cpu_ram_gb", ""),
            "gpu_count": tm.get("gpu_count", ""),
            "gpu_type": tm.get("gpu_type", ""),
            "checkpoint_size_gb": tm.get("checkpoint_size_gb", ""),
        })

    if not res_rows:
        return
    with (out_root / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res_rows[0].keys()))
        w.writeheader()
        w.writerows(res_rows)
    with (out_root / "timing.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tim_rows[0].keys()))
        w.writeheader()
        w.writerows(tim_rows)


def run_arm(entry: dict[str, Any], args: argparse.Namespace, profile: dict[str, Any], arms: list[dict[str, Any]]) -> bool:
    eid = entry["exp_id"]
    out_root = Path(args.output_dir).resolve()
    rdir = out_root / "runs" / eid
    ldir = out_root / "logs" / eid
    rdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model_path).resolve()
    ds_root = Path(args.dataset_root).resolve()
    rc_dir = Path(args.rc_data_dir).resolve() if args.rc_data_dir else None
    ref_cache = out_root / "ref_cache"
    ckpt_dir = model_path if entry["method_id"] == "A0" else (out_root / "checkpoints" / eid)
    local_rot_cache = Path(args.local_rotation_cache).resolve() if args.local_rotation_cache else (
        out_root / "cache" / f"{profile['short']}_online_rotation.safetensors"
    )
    status_file = rdir / "status.json"

    st = json.loads(status_file.read_text()) if status_file.is_file() else {}
    if st.get("status") == "COMPLETED":
        print(f"[{utcnow()}] SKIP {eid}: already COMPLETED", flush=True)
        return True

    quant_gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    eval_gpus = [int(g.strip()) for g in (args.eval_gpus or args.gpus).split(",") if g.strip()]
    qpy = args.quant_python or sys.executable
    vpy = args.vllm_python or qpy
    if args.eval_backend == "vllm":
        for name, value in profile.get("vllm_env", {}).items():
            os.environ.setdefault(name, value)

    st.update({
        "exp_id": eid,
        "model": entry["model"],
        "commit_sha": git_head(),
        "status": "RUNNING",
        "quant_gpus": quant_gpus,
        "eval_gpus": eval_gpus,
        "started_at": st.get("started_at") or utcnow(),
        "updated_at": utcnow(),
    })
    status_file.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    compile_csvs(out_root, arms)

    try:
        # -------- Stage 1: Quantize --------
        if entry["method_id"] != "A0":
            timing_file = rdir / "timing.json"
            has_ckpt = (ckpt_dir / "config.json").is_file() and (
                any(ckpt_dir.glob("*.safetensors")) or st.get("weights_cleaned")
            )
            if not has_ckpt:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if entry["method_kind"] == "awq":
                    cmd = [
                        qpy, "-B", "-u", str(SCRIPT_DIR / "awq_adapter.py"),
                        "--pretrained-model", str(model_path),
                        "--quantized-model-dir", str(ckpt_dir),
                        "--bits", str(entry["bits"]),
                        "--a-bits", str(entry["a_bits"]),
                        "--group-size", "128",
                        "--n-samples", "512", "--seq-len", "2048", "--batch-size", "8", "--seed", "0",
                        "--dataset", "wikitext2", "--dataset-root", str(ds_root),
                        "--device", "cuda:0",
                    ]
                    (rdir / "command.sh").write_text("#!/usr/bin/env bash\n" + " ".join(cmd) + "\n", encoding="utf-8")
                    print(f"[{utcnow()}] STAGE1 START {eid} (AWQ GPU {quant_gpus[0]})", flush=True)
                    rc = run_cmd(cmd, make_env(quant_gpus[:1], args.extra_pythonpath, args.offline), ldir / "quant.log", "quant_awq")
                    if rc != 0:
                        raise RuntimeError(f"AWQ quant failed rc={rc}")
                    shutil.copy2(ckpt_dir / "timing.json", timing_file)
                    shutil.copy2(ckpt_dir / "config.yaml", rdir / "config.yaml")
                else:
                    cfg_path = out_root / "configs" / f"{eid}.yaml"
                    rc = 1
                    for bs in (8, 4):
                        write_quant_yaml(
                            entry, profile, model_path, ds_root, cfg_path, ckpt_dir,
                            n_gpus=len(quant_gpus), batch_size=bs,
                            local_rotation_cache=local_rot_cache if profile["rotation_scheme"] == "local" else None,
                        )
                        wrapper_args = [
                            str(SCRIPT_DIR / "run_quant_timed.py"),
                            "--timing-out", str(timing_file),
                            "--repo", str(REPO_ROOT),
                        ]
                        if args.expected_commit:
                            wrapper_args.extend(["--expected-commit", args.expected_commit])
                        aq_args = [
                            "--",
                            "--config", str(cfg_path),
                            "--pretrained-model", str(model_path),
                            "--quantized-model-dir", str(ckpt_dir),
                            "--dataset-root", str(ds_root),
                            "--resume-from", str(ckpt_dir),
                        ]
                        if len(quant_gpus) > 1:
                            port = free_port()
                            cmd = [
                                qpy, "-m", "torch.distributed.run",
                                "--standalone", f"--master_port={port}", f"--nproc_per_node={len(quant_gpus)}",
                                *wrapper_args, *aq_args,
                            ]
                        else:
                            cmd = [qpy, "-B", "-u", *wrapper_args, *aq_args]
                        (rdir / "command.sh").write_text("#!/usr/bin/env bash\n" + " ".join(cmd) + "\n", encoding="utf-8")
                        print(f"[{utcnow()}] STAGE1 START {eid} (GPUs {quant_gpus} bs={bs})", flush=True)
                        rc = run_cmd(cmd, make_env(quant_gpus, args.extra_pythonpath, args.offline), ldir / "quant.log", f"quant_bs{bs}")
                        if rc == 0:
                            break
                        print(f"[{utcnow()}] STAGE1 RETRY {eid}: rc={rc} with bs={bs}", flush=True)
                    if rc != 0:
                        raise RuntimeError(f"Quant failed rc={rc}")
                    if (ckpt_dir / "config.yaml").is_file():
                        shutil.copy2(ckpt_dir / "config.yaml", rdir / "config.yaml")
                    if (ckpt_dir / "run_summary.json").is_file():
                        shutil.copy2(ckpt_dir / "run_summary.json", rdir / "run_summary.json")
                    if profile["rotation_scheme"] == "local" and (ckpt_dir / "online_rotation.safetensors").is_file():
                        if not local_rot_cache.is_file():
                            local_rot_cache.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(ckpt_dir / "online_rotation.safetensors", local_rot_cache)
                    clean_intermediate_disk_layerwise(ckpt_dir)
                compile_csvs(out_root, arms)
                print(f"[{utcnow()}] STAGE1 DONE  {eid}", flush=True)

        # -------- Stage 2: Fresh-Reload WT2 PPL + Full KL + KL@20 --------
        lm_file = rdir / "lm_eval.json"
        if not lm_file.is_file():
            cmd = [
                qpy, "-B", "-u", str(SCRIPT_DIR / "eval_lm.py"),
                "--model-path", str(ckpt_dir),
                "--fp-model-path", str(model_path),
                "--output-file", str(lm_file),
                "--dataset-root", str(ds_root),
                "--ref-cache-dir", str(ref_cache),
                "--seq-len", "2048",
                "--device", "cuda:0",
            ]
            if entry["method_id"] == "A0":
                cmd.append("--is-bf16-ref")
            elif int(entry["a_bits"]) < 16:
                cmd.extend(["--expect-act-quant-min", "200"])
            print(f"[{utcnow()}] STAGE2 START {eid} (LM eval GPU {eval_gpus[0]})", flush=True)
            rc = run_cmd(cmd, make_env(eval_gpus[:1], args.extra_pythonpath, args.offline), ldir / "lm_eval.log", "lm_eval")
            if rc != 0 or not lm_file.is_file():
                raise RuntimeError(f"lm_eval failed rc={rc}")
            lm = json.loads(lm_file.read_text())
            print(f"[{utcnow()}] STAGE2 DONE  {eid} PPL={lm['ppl']:.6f} KL={lm['full_vocab_kl']:.6f}", flush=True)
            compile_csvs(out_root, arms)

        # -------- Stage 3: Strict 10-Task QA --------
        qa_ok = True
        if not args.skip_qa10:
            qa_dir = rdir / "qa10"
            qa_sum_file = qa_dir / "qa10_summary.json"
            if not qa_sum_file.is_file():
                backend = args.eval_backend
                eval_py = vpy if backend == "vllm" else qpy
                for attempt in range(1, 3):
                    if qa_dir.exists() and not qa_sum_file.is_file():
                        shutil.rmtree(qa_dir, ignore_errors=True)
                    cmd = [
                        eval_py, "-B", "-u", str(SCRIPT_DIR / "eval_10qa.py"),
                        "--model-path", str(ckpt_dir),
                        "--output-dir", str(qa_dir),
                        "--dataset-root", str(ds_root),
                        "--backend", backend,
                        "--tp-size", str(len(eval_gpus)),
                        "--vllm-python", vpy,
                        "--gpu-memory-utilization", str(args.vllm_gpu_memory_utilization),
                        "--hf-max-mem-gib", str(args.hf_max_mem_gib),
                    ]
                    if args.offline:
                        cmd.append("--offline")
                    if backend == "vllm":
                        cmd.extend(["--batch-size", "256", "--max-num-seqs", "256", "--max-num-batched-tokens", "16384"])
                        if args.vllm_cpu_offload_gb > 0:
                            cmd.extend(["--cpu-offload-gb", str(args.vllm_cpu_offload_gb)])
                        if profile["vllm_enforce_eager"]:
                            cmd.append("--enforce-eager")
                        if profile["vllm_triton_attn"]:
                            cmd.append("--triton-attn")
                    else:
                        cmd.extend(["--batch-size", str(args.hf_qa_batch_size)])
                    print(f"[{utcnow()}] STAGE3 START {eid} (10-QA {backend} GPUs={eval_gpus}, try {attempt}/2)", flush=True)
                    rc = run_cmd(cmd, make_env(eval_gpus, args.extra_pythonpath, args.offline), ldir / "qa10.log", f"qa10_try{attempt}")
                    if rc == 0 and qa_sum_file.is_file():
                        break
                    if attempt < 2:
                        time.sleep(30)
                if not qa_sum_file.is_file():
                    raise RuntimeError(f"10-QA failed for {eid}")
                qa_sum = json.loads(qa_sum_file.read_text())
                if not qa_sum.get("complete_10"):
                    raise RuntimeError(f"10-QA incomplete for {eid}: {qa_sum.get('missing_tasks')}")
                print(f"[{utcnow()}] STAGE3 DONE  {eid} ACC-10={qa_sum['acc_10']}", flush=True)
                compile_csvs(out_root, arms)
            else:
                qa_ok = bool(json.loads(qa_sum_file.read_text()).get("complete_10"))

        # -------- Stage 4: Strict 3-RC (GSM8K + MATH-500 + HumanEval+) --------
        rc_ok = True
        if not args.skip_rc3:
            if rc_dir is None or not (rc_dir / "gsm8k.jsonl").is_file():
                raise RuntimeError("--rc-data-dir with gsm8k.jsonl / math500.jsonl / humanevalplus.jsonl is required unless --skip-rc3")
            rc_out = rdir / "rc3"
            rc_sum_file = rc_out / "summary.json"
            if not rc_sum_file.is_file():
                backend = args.eval_backend
                eval_py = vpy if backend == "vllm" else qpy
                for attempt in range(1, 3):
                    cmd = [
                        eval_py, "-B", "-u", str(SCRIPT_DIR / "eval_rc.py"),
                        "--data-dir", str(rc_dir),
                        "--name", eid,
                        "--model", str(ckpt_dir),
                        "--out-dir", str(rc_out),
                        "--backend", backend,
                        "--tp-size", str(len(eval_gpus)),
                        "--gpu-memory-utilization", str(args.vllm_gpu_memory_utilization),
                        "--hf-batch-size", str(args.hf_batch_size),
                        "--hf-max-mem-gib", str(args.hf_max_mem_gib),
                        "--he-workers", "16",
                    ]
                    if backend == "vllm":
                        cmd.extend(["--max-num-seqs", "256"])
                        if args.vllm_cpu_offload_gb > 0:
                            cmd.extend(["--cpu-offload-gb", str(args.vllm_cpu_offload_gb)])
                        if profile["vllm_enforce_eager"]:
                            cmd.append("--enforce-eager")
                        if profile["vllm_triton_attn"]:
                            cmd.append("--triton-attn")
                    print(f"[{utcnow()}] STAGE4 START {eid} (3-RC {backend} GPUs={eval_gpus}, try {attempt}/2)", flush=True)
                    rc = run_cmd(cmd, make_env(eval_gpus, args.extra_pythonpath, args.offline), ldir / "rc3.log", f"rc3_try{attempt}")
                    if rc == 0 and rc_sum_file.is_file():
                        break
                    if attempt < 2:
                        time.sleep(30)
                if not rc_sum_file.is_file():
                    raise RuntimeError(f"3-RC failed for {eid}")
                rc_sum = json.loads(rc_sum_file.read_text())
                if not rc_sum.get("complete"):
                    raise RuntimeError(f"3-RC incomplete for {eid}")
                print(
                    f"[{utcnow()}] STAGE4 DONE  {eid} "
                    f"GSM8K={rc_sum['gsm8k']['exact_match']} MATH-500={rc_sum['math500']['accuracy']} "
                    f"HE+={rc_sum['humanevalplus']['pass_at_1']}",
                    flush=True,
                )
            else:
                rc_ok = bool(json.loads(rc_sum_file.read_text()).get("complete"))

        # -------- Stage 5: Verify & Auto-Clean Weights --------
        if entry["method_id"] != "A0" and not args.keep_checkpoints and qa_ok and rc_ok:
            freed_gb = clean_final_weights(ckpt_dir)
            st["weights_cleaned"] = True
            st["weights_freed_gib"] = freed_gb
        st["status"] = "COMPLETED"
        st["finished_at"] = utcnow()
        st["updated_at"] = utcnow()
        status_file.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
        compile_csvs(out_root, arms)
        print(f"[{utcnow()}] COMPLETED {eid}", flush=True)
        return True
    except Exception as exc:
        st["status"] = "FAILED"
        st["error"] = str(exc)
        st["updated_at"] = utcnow()
        status_file.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
        compile_csvs(out_root, arms)
        print(f"[{utcnow()}] FAILED {eid}: {exc}", flush=True)
        return False


def main() -> None:
    p = argparse.ArgumentParser(description="Resumable Qwen3.5-35B-A3B / Qwen4-35B-A3B benchmark runner")
    p.add_argument("--model", required=True, choices=tuple(MODEL_PROFILES.keys()))
    p.add_argument("--model-path", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--rc-data-dir", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--gpus", default="0,1", help="Comma-separated GPU IDs for quantization (and default eval)")
    p.add_argument("--eval-gpus", default=None, help="Optional separate GPU IDs for evaluation (e.g. 4 GPUs for Qwen4 HF eval)")
    p.add_argument("--precisions", default="W3A16,W4A16,W4A4,W2A16")
    p.add_argument("--methods", default=None, help="Optional comma-separated method IDs/kinds (e.g. A0,A6_std,A5,A1,A2,A3,A4)")
    p.add_argument("--only", nargs="*", default=None, help="Explicit list of exp_ids to run in exact order")
    p.add_argument("--quant-python", default=None)
    p.add_argument("--vllm-python", default=None)
    p.add_argument("--eval-backend", choices=("vllm", "hf"), default=None, help="Engine of the 10-QA and 3-RC stages (default: that of the model profile)")
    p.add_argument("--extra-pythonpath", default=None)
    p.add_argument("--vllm-cpu-offload-gb", type=float, default=None)
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=None)
    p.add_argument("--hf-batch-size", type=int, default=24)
    p.add_argument("--hf-qa-batch-size", type=int, default=8)
    p.add_argument("--hf-max-mem-gib", type=int, default=20)
    p.add_argument("--local-rotation-cache", default=None)
    p.add_argument("--expected-commit", default=None)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--skip-qa10", action="store_true")
    p.add_argument("--skip-rc3", action="store_true")
    p.add_argument("--keep-checkpoints", action="store_true")
    args = p.parse_args()

    profile = MODEL_PROFILES[args.model]
    if args.eval_backend is None:
        args.eval_backend = profile["eval_backend"]
    if args.vllm_cpu_offload_gb is None:
        args.vllm_cpu_offload_gb = profile["default_vllm_offload_gb"]
    if args.vllm_gpu_memory_utilization is None:
        args.vllm_gpu_memory_utilization = profile["default_vllm_gpu_util"]

    out_root = Path(args.output_dir).resolve()
    for d in (out_root / "runs", out_root / "logs", out_root / "configs", out_root / "checkpoints", out_root / "ref_cache"):
        d.mkdir(parents=True, exist_ok=True)

    precisions = [x.strip() for x in args.precisions.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()] if args.methods else None
    all_arms = build_arms(args.model, precisions, methods)

    if args.only:
        by_id = {a["exp_id"]: a for a in all_arms}
        missing = [eid for eid in args.only if eid not in by_id]
        if missing:
            raise SystemExit(f"Unknown exp_id(s) in --only: {missing}. Available: {list(by_id.keys())}")
        selected = [by_id[eid] for eid in args.only]
    else:
        selected = all_arms

    print(f"[{utcnow()}] Starting {profile['display_name']} benchmark (HEAD={git_head()}, arms={len(selected)})", flush=True)
    print(f"[{utcnow()}] Note: {profile['token_mask_note']}", flush=True)
    compile_csvs(out_root, selected)

    for entry in selected:
        if (out_root / "STOP").exists():
            print(f"[{utcnow()}] STOP file detected at {out_root / 'STOP'}; exiting cleanly.", flush=True)
            break
        run_arm(entry, args, profile, selected)

    compile_csvs(out_root, selected)
    print(f"[{utcnow()}] Finished all {len(selected)} selected arms -> {out_root / 'results.csv'}", flush=True)


if __name__ == "__main__":
    main()
