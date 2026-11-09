#!/usr/bin/env python
"""Make a tiny RANDOM Llama + actual GPTQ W4 checkpoint for offline plumbing checks.

This is synthetic data and an untrained model. Its PPL cannot decide which
objective is better on a pretrained language model. Never label it WikiText.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from auto_quant import GPTQConfig
    from auto_quant.calibration.driver import run_gptq_family
    from auto_quant.calibration.qk_refinement import checkpoint_sha256
    from tests._tiny_lm import write_tiny_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    fp = write_tiny_checkpoint(args.output / "fp", seed=7, layers=2, hidden=16, heads=2, kv_heads=1)
    model = AutoModelForCausalLM.from_pretrained(fp, dtype=torch.float32).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.mul_(8)
            layer.self_attn.k_proj.weight.mul_(8)
    model.save_pretrained(fp)
    for split, seed, count in (("calibration", 13, 4), ("validation", 21, 4), ("test", 37, 4)):
        tokens = torch.randint(3, 64, (count, 16), generator=torch.Generator().manual_seed(seed))
        torch.save(tokens, args.output / (split + ".pt"))
    batches = list(torch.load(args.output / "calibration.pt", weights_only=True).split(1))
    config = GPTQConfig(bits=4, sym=False, group_size=-1, act_order=True,
                        clip_scale_search=False, use_requant=False)
    quantizers = run_gptq_family(model, config, batches, device="cpu", seqlen=16)
    # Strip identity activation wrappers before writing a normal HF checkpoint.
    from auto_quant.algorithms.quantization.act import ActQuantWrapper
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, ActQuantWrapper):
                setattr(module, name, child.module)
    ptq = args.output / "gptq_w4"
    model.save_pretrained(ptq)
    AutoTokenizer.from_pretrained(fp).save_pretrained(ptq)
    torch.save(dict(quantizers), ptq / "quantizers.pt")
    (args.output / "fixture.json").write_text(json.dumps(dict(
        kind="untrained random tiny Llama, synthetic token IDs, CPU smoke only",
        source_sha256=checkpoint_sha256(ptq), algorithm="GPTQ", bits=4), indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
