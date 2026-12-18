#!/usr/bin/env python
"""Weight-level study of pure RTN range fitting, one switch at a time.

No model forward, no calibration data and no evaluation text are used: for
each rotation profile the script rotates the model, then quantizes a seeded
sample of output rows of every linear of the chosen decoder blocks with each
quantizer variant and reports the relative weight error

    rel_err = ||Q - W||_F^2 / ||W||_F^2        (float64, W as stored in the model)

Rotation profiles (``--rotations``):

* ``none``      no rotation;
* ``r1r2``      fused norms, R1 on the residual stream, head-wise R2 on V/O
                (``--rotate`` without ``--online-compensation``);
* ``r1r2down``  ``r1r2`` plus the paired transform on the input dimension of
                ``mlp.down_proj`` (``--rotate --online-compensation``).

Quantizer variants (``--variants``), all with contiguous groups of
``--group-size`` columns along the input dimension of each output row:

* ``native``            AutoQuant signed symmetric grid, no clip search, in
                        the weight's own dtype (what ``--no-clip-scale-search``
                        runs);
* ``native_fp32``       the same fitted and rounded in float32;
* ``native_clip``       clip search on (``--clip-scale-search``), own dtype;
* ``native_clip_fp32``  clip search on, float32;
* ``upstream_sym``      grid of the original GPTQ implementation, symmetric
                        range (``scale = 2 * absmax / (2**bits - 1)``);
* ``upstream_sym_mse``  the same with that implementation's own range search;
* ``upstream_asym``     its asymmetric (min/max) range.

The stored result is always cast to the layer dtype, as the RTN driver does.
Weight error is a diagnostic, not a model metric: it says how much each switch
changes what RTN writes, not what perplexity results.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auto_quant.algorithms.quantization.act import unwrap_weight_module  # noqa: E402
from auto_quant.algorithms.transforms.rotation.config import RotationConfig  # noqa: E402
from auto_quant.algorithms.transforms.rotation.transform import RotationTransform  # noqa: E402
from auto_quant.kernels.gptq_upstream import make_upstream_quantizer  # noqa: E402
from auto_quant.kernels.quant_primitives import WeightQuantizer  # noqa: E402
from auto_quant.modeling.analyzer import ModelAnalyzer  # noqa: E402

ROTATIONS = ("none", "r1r2", "r1r2down")
VARIANTS = (
    "native",
    "native_fp32",
    "native_clip",
    "native_clip_fp32",
    "upstream_sym",
    "upstream_sym_mse",
    "upstream_asym",
)


def _native(bits: int, groupsize: int, *, clip: bool, chunk: int) -> WeightQuantizer:
    quantizer = WeightQuantizer()
    quantizer.configure(
        bits, perchannel=True, sym=True, clip_scale_search=clip,
        weight_groupsize=groupsize, clip_scale_search_chunk=chunk,
    )
    return quantizer


def quantize_variant(weight: torch.Tensor, variant: str, bits: int, groupsize: int, chunk: int):
    """``(fake-quantized weight in the dtype of ``weight``, scale [rows, groups])``."""
    layer_dtype = weight.dtype
    if variant.startswith("native"):
        x = weight.float() if variant.endswith("fp32") else weight
        quantizer = _native(bits, groupsize, clip="clip" in variant, chunk=chunk)
        quantizer.find_params(x)
        q, _codes, _scale = quantizer.fake_quantize(x)
        return q.to(layer_dtype), quantizer.scale.float()
    quantizer = make_upstream_quantizer(
        bits, sym=variant != "upstream_asym", mse=variant.endswith("mse"), weight_groupsize=groupsize
    )
    quantizer.find_params(weight.float())
    q, _codes, _scale = quantizer.fake_quantize(weight.float())
    return q.to(layer_dtype), quantizer.scale.float()


def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _rotate(model, profile: str, seed: int) -> None:
    if profile == "none":
        return
    config = RotationConfig(
        enabled=True, seed=seed, mode="quarot", online_compensation=profile == "r1r2down", tie_gating=False
    )
    RotationTransform(config).apply(model, device="cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pretrained-model", required=True)
    parser.add_argument("--output", required=True, help="CSV of per-linear results")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--rotation-seed", type=int, default=0)
    parser.add_argument("--rotations", default=",".join(ROTATIONS))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--blocks", default="all", help="comma-separated block indices, or 'all'")
    parser.add_argument("--rows", type=int, default=256, help="output rows sampled per linear (0: all)")
    parser.add_argument("--row-seed", type=int, default=0)
    parser.add_argument("--clip-scale-search-chunk", type=int, default=16)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    rotations = [r for r in args.rotations.split(",") if r]
    variants = [v for v in args.variants.split(",") if v]
    for r in rotations:
        if r not in ROTATIONS:
            parser.error(f"unknown rotation profile {r!r}")
    for v in variants:
        if v not in VARIANTS:
            parser.error(f"unknown variant {v!r}")

    from transformers import AutoModelForCausalLM

    rows_out = []
    for profile in rotations:
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(args.pretrained_model, dtype=torch.bfloat16)
        model.eval()
        with torch.no_grad():
            _rotate(model, profile, args.rotation_seed)
        layers = ModelAnalyzer(model).get_layers()
        blocks = range(len(layers)) if args.blocks == "all" else [int(b) for b in args.blocks.split(",")]
        print(f"[{profile}] model ready in {time.time() - t0:.0f}s; {len(layers)} blocks", flush=True)
        generator = torch.Generator().manual_seed(args.row_seed)
        for block_idx in blocks:
            for name, module in ModelAnalyzer.find_block_linears(layers[block_idx]).items():
                weight = unwrap_weight_module(module).weight.data
                if args.rows and args.rows < weight.shape[0]:
                    pick = torch.randperm(weight.shape[0], generator=generator)[: args.rows].sort().values
                    weight = weight[pick]
                weight = weight.contiguous()
                reference = weight.double()
                energy = float(reference.square().sum())
                base_scale = None
                for variant in variants:
                    t1 = time.time()
                    with torch.no_grad():
                        q, scale = quantize_variant(
                            weight, variant, args.bits, args.group_size, args.clip_scale_search_chunk
                        )
                    err = float((q.double() - reference).square().sum())
                    if variant == "native":
                        base_scale = scale
                    row = {
                        "rotation": profile,
                        "variant": variant,
                        "block": block_idx,
                        "linear": name,
                        "leaf": _leaf(name),
                        "rows": weight.shape[0],
                        "columns": weight.shape[1],
                        "energy": energy,
                        "sq_err": err,
                        "rel_err": err / energy if energy else float("nan"),
                        "zero_frac": float((q == 0).double().mean()),
                        # Mean ratio of the fitted scale to the unclipped native scale.
                        "scale_ratio": (
                            float((scale / base_scale).double().mean())
                            if base_scale is not None and scale.shape == base_scale.shape
                            else float("nan")
                        ),
                        "seconds": time.time() - t1,
                    }
                    rows_out.append(row)
            print(f"[{profile}] block {block_idx} done ({time.time() - t0:.0f}s)", flush=True)
        del model

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)

    # Summary: total relative error per (rotation, variant) and per linear type.
    leaves = sorted({r["leaf"] for r in rows_out})
    print("\nrelative weight error (sum of squared error / sum of energy)")
    print(f"{'rotation':10s} {'variant':18s} {'ALL':>9s} " + " ".join(f"{leaf:>9s}" for leaf in leaves))
    for profile in rotations:
        for variant in variants:
            sel = [r for r in rows_out if r["rotation"] == profile and r["variant"] == variant]

            def _ratio(items):
                energy = sum(r["energy"] for r in items)
                return sum(r["sq_err"] for r in items) / energy if energy else float("nan")

            cells = " ".join(f"{_ratio([r for r in sel if r['leaf'] == leaf]):9.5f}" for leaf in leaves)
            print(f"{profile:10s} {variant:18s} {_ratio(sel):9.5f} {cells}")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
