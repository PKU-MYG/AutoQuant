#!/usr/bin/env python3
"""Compare the Qwen3.5 MTP head of rotated / quantized models with the source model.

Rotation only (in memory, no quantization; expect bf16-level differences)::

    python scripts/verify_qwen35_mtp.py --source /models/Qwen3.5-27B \\
        --text-file sample.txt --rotate-in-memory --device-map cuda:0 --rotate-device cuda:0

Exported checkpoints (rotation flags restored from their config.yaml)::

    python scripts/verify_qwen35_mtp.py --source /models/Qwen3.5-27B --text-file sample.txt \\
        --checkpoint outputs/qwen35-27b-rot --checkpoint outputs/qwen35-27b-rot-disk \\
        --device-map auto --control

Each row reports, over the positions ``t`` of the sample:

* ``main_kl`` / ``main_top1``: KL(source || model) and top-1 agreement of the main logits;
* ``mtp_kl`` / ``mtp_top1``: the same for the step-0 MTP draft logits (``h_t``, ``x[t+1]``);
* ``mtp_accept``: argmax MTP[t] == argmax main[t+1] of the same model, the greedy
  acceptance rate of a one-token draft;
* ``mtp_acc``: argmax MTP[t] == x[t+2].

``--control`` repeats each checkpoint with the source ``mtp.*`` tensors and no
rotation adapter (the pre-fix export); its MTP rows should collapse.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def _log_probs(model, ids: torch.Tensor):
    embed = model.get_input_embeddings().weight
    ids = ids.to(embed.device)
    out = model(ids[:, :-1], output_hidden_states=True)
    hidden = out.hidden_states[-1].to(model.mtp.fc.weight.device)  # final-norm output
    mtp = model.mtp_logits(hidden, input_ids=ids[:, 1:])
    return out.logits.float().log_softmax(-1).cpu(), mtp.float().log_softmax(-1).cpu()


def _kl(ref: torch.Tensor, got: torch.Tensor) -> float:
    return float((ref.exp() * (ref - got)).sum(-1).mean())


def _top1(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.argmax(-1) == b.argmax(-1)).float().mean())


def _metrics(name: str, reference, result, ids: torch.Tensor) -> dict:
    ref_main, ref_mtp = reference
    main, mtp = result
    draft = mtp[:, :-1].argmax(-1)
    return {
        "model": name,
        "main_kl": _kl(ref_main, main),
        "main_top1": _top1(ref_main, main),
        "mtp_kl": _kl(ref_mtp, mtp),
        "mtp_top1": _top1(ref_mtp, mtp),
        "mtp_accept": float((draft == main[:, 1:].argmax(-1)).float().mean()),
        "mtp_acc": float((draft == ids[:, 2:]).float().mean()),
    }


def _source_mtp_state(source: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    from auto_quant.modeling.qwen35_mtp import _read_weight_map

    state = {}
    weight_map = _read_weight_map(source)
    for shard in sorted({s for k, s in weight_map.items() if k.startswith("mtp.")}):
        with safe_open(str(source / shard), framework="pt") as handle:
            for key in handle.keys():
                if key.startswith("mtp."):
                    state[key[len("mtp.") :]] = handle.get_tensor(key)
    return state


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Original Qwen3.5 checkpoint directory.")
    parser.add_argument("--text-file", required=True, help="Plain text the logits are compared on.")
    parser.add_argument("--checkpoint", action="append", default=[], help="Exported AutoQuant run directory.")
    parser.add_argument("--rotate-in-memory", action="store_true", help="Also check QuaRot without quantization.")
    parser.add_argument("--rotate-device", default="cuda:0", help="Compute device of the in-memory rotation.")
    parser.add_argument("--control", action="store_true", help="Also run checkpoints with the source MTP head.")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0, help="Rotation seed (--rotate-in-memory).")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32", "float64"])
    args = parser.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from auto_quant.modeling.qwen35_mtp import install_qwen35_mtp_support
    from eval.model_loader import load_eval_model

    install_qwen35_mtp_support()
    source = Path(args.source)
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(source))
    text = Path(args.text_file).read_text(encoding="utf-8")
    ids = tokenizer(text, return_tensors="pt").input_ids[:, : args.seq_len + 1]
    if ids.shape[1] < 3:
        raise SystemExit("The sample needs at least 3 tokens.")

    # Passing the config keeps dtype effective for composite checkpoints (see eval.model_loader.load_eval_model).
    model = AutoModelForCausalLM.from_pretrained(
        str(source), config=AutoConfig.from_pretrained(str(source)), dtype=dtype, device_map=args.device_map
    ).eval()
    if getattr(model, "mtp", None) is None:
        raise SystemExit(f"{source} has no MTP head (text_config.mtp_num_hidden_layers / mtp.* weights).")
    reference = _log_probs(model, ids)
    rows = [_metrics("source", reference, reference, ids)]
    if args.rotate_in_memory:
        from auto_quant.algorithms.transforms.rotation import RotationConfig, RotationTransform

        rotation = RotationConfig(enabled=True, mode="quarot", online_compensation=True, seed=args.seed)
        RotationTransform(rotation).apply(model, device=args.rotate_device)
        rows.append(_metrics("rotated (in memory)", reference, _log_probs(model, ids), ids))
    del model
    _release()

    mtp_state = _source_mtp_state(source) if args.control else None
    for path in args.checkpoint:
        model, _ = load_eval_model(path, dtype=dtype, device_map=args.device_map)
        rows.append(_metrics(path, reference, _log_probs(model, ids), ids))
        if mtp_state is not None:
            model.mtp.rotation_adapter = None
            model.mtp.load_state_dict(mtp_state, strict=True)
            rows.append(_metrics(f"{path} + source MTP", reference, _log_probs(model, ids), ids))
        del model
        _release()

    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
