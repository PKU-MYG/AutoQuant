#!/usr/bin/env python3
"""Evaluate a fake-quant model after round-tripping weights through packed int4."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_quant.export.int4_runtime import apply_int4_dir_to_model, pack_model_from_layer_dir, stale_int4_problem
from eval.checkpoint import load_eval_checkpoint_config
from eval.model_loader import restore_inference_wrappers
from scripts.run_quantization import eval_wikitext2_ppl


def _load_model(model_dir: str, device_map: str):
    from auto_quant.modeling.qwen35_mtp import install_qwen35_mtp_support

    install_qwen35_mtp_support()
    kwargs = dict(
        config=AutoConfig.from_pretrained(model_dir, trust_remote_code=True),  # see eval.model_loader
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if device_map:
        kwargs["device_map"] = device_map
    return AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)


def _parity_check(int4_dir: Path, fake_quant_dir: Path, layer_idx: int = 0) -> None:
    from auto_quant.export.int4_pack import dequant_linear_entry, entry_from_dict

    layer_file = fake_quant_dir / "layers" / f"layer_{layer_idx:04d}.pt"
    int4_file = int4_dir / f"int4_{layer_idx:04d}.pt"
    layer_blob = torch.load(layer_file, map_location="cpu", weights_only=False)
    int4_blob = torch.load(int4_file, map_location="cpu", weights_only=False)
    max_diff = 0.0
    checked = 0
    for key, q in layer_blob["quantizers"].items():
        rel = key.split(f".{layer_idx}.", 1)[-1] + ".weight"
        if rel not in layer_blob["state_dict"]:
            continue
        fake = layer_blob["state_dict"][rel].float()
        entry = entry_from_dict(int4_blob["entries"][key])
        recon = dequant_linear_entry(entry, dtype=torch.bfloat16).float()
        diff = (fake - recon).abs().max().item()
        max_diff = max(max_diff, diff)
        checked += 1
    print(f"[parity] layer {layer_idx}: checked {checked} tensors, max_abs_diff={max_diff:.6g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Assembled fake-quant HF checkpoint dir")
    parser.add_argument("--int4-dir", default=None, help="Packed int4 dir (default: <model-dir>/int4)")
    parser.add_argument("--pack", action="store_true", help="Pack int4 shards from layers/ before eval")
    parser.add_argument("--check-parity", action="store_true", help="Verify int4 pack round-trip on layer 0")
    parser.add_argument("--parity-layer", type=int, default=0)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--ppl", action="store_true", help="Run wikitext-2 PPL")
    parser.add_argument("--ppl-max-batches", type=int, default=16)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--lm-eval", action="store_true", help="Run lm-eval harness")
    parser.add_argument("--tasks", default="arc_easy,hellaswag,winogrande")
    parser.add_argument("--limit", type=float, default=50.0)
    parser.add_argument("--output-json", default=None, help="Write eval summary JSON here")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    model_dir = Path(args.model_dir)
    int4_dir = Path(args.int4_dir or (model_dir / "int4"))

    if args.pack or not int4_dir.exists():
        print(f"[Info] packing int4 shards -> {int4_dir}")
        pack_model_from_layer_dir(model_dir, int4_dir)
    elif (problem := stale_int4_problem(int4_dir, model_dir)) is not None:
        parser.error(f"{int4_dir} does not hold the weights of {model_dir}: {problem}. Pass --pack to pack them again.")

    if args.check_parity:
        _parity_check(int4_dir, model_dir, layer_idx=args.parity_layer)

    print(f"[Info] loading model from {model_dir} (device_map={args.device_map})")
    model = _load_model(str(model_dir), args.device_map)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    print(f"[Info] applying int4 weights from {int4_dir}")
    n = apply_int4_dir_to_model(model, int4_dir, dtype=torch.bfloat16)
    print(f"[Info] applied {n} int4 entries")
    # The packed weights are the stored ones: they need the same online rotations and activation quantizers.
    restore_inference_wrappers(model, load_eval_checkpoint_config(model_dir), model_dir)

    summary = {"model_dir": str(model_dir), "int4_dir": str(int4_dir), "int4_entries": n}

    if args.ppl:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        ppl = eval_wikitext2_ppl(
            model,
            tokenizer,
            device,
            max_batches=args.ppl_max_batches,
            dataset_root=args.dataset_root,
        )
        summary["wikitext2_ppl"] = ppl
        print(f"wikitext-2 PPL (subset): {ppl:.4f}")

    if args.lm_eval:
        out_dir = Path(args.output_json).parent if args.output_json else model_dir / "eval_results_int4"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={model_dir},dtype=bfloat16,trust_remote_code=True,parallelize=True",
            "--tasks",
            args.tasks,
            "--batch_size",
            "1",
            "--limit",
            str(args.limit),
            "--output_path",
            str(out_dir),
        ]
        print("[Info] running:", " ".join(cmd))
        # lm-eval reloads the model from disk; for int4 we need in-memory eval instead.
        # Use a lightweight subprocess that imports this module's patched weights via a temp save,
        # or run harness through python API. Prefer python API:
        import lm_eval
        from lm_eval.models.huggingface import HFLM

        lm = HFLM(
            pretrained=str(model_dir),
            dtype="bfloat16",
            trust_remote_code=True,
            parallelize=True,
        )
        # Replace underlying model with our int4-patched copy.
        lm._model = model
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=args.tasks.split(","),
            batch_size=1,
            limit=args.limit,
        )
        summary["lm_eval"] = results["results"]
        print(json.dumps(results["results"], indent=2))

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[Info] wrote {args.output_json}")


if __name__ == "__main__":
    main()
