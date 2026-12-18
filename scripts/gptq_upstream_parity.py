#!/usr/bin/env python
"""Differential harness: the original GPTQ implementation against AutoQuant.

Needs a checkout of IST-DASLab/gptq at 2d65066eeb06a5c9ff5184d8cebdf33662c67faf
(``--upstream-dir`` or ``AUTOQUANT_GPTQ_UPSTREAM_DIR``); its ``gptq.py`` and
``quant.py`` are executed after a hash check. Everything runs in float32 on
one device (CPU by default), where "equal" means bit for bit.

``--model`` captures real inputs of the linears of chosen decoder blocks
(text windows of ``--dataset``, or random tokens) and compares, on the first
``--rows`` output rows of every linear (rows are independent given ``H``):

1. ``shared-grid``  the update rule alone: one float32 weight, one Hessian,
   one grid (the reference's, fitted once) and the same flags for the
   reference, the port (``gptq_implementation: upstream``) and AutoQuant's native
   solver;
2. ``own-grid``     the reference with its quantizer against the native solver
   with AutoQuant's signed quantizer, same Hessian and flags: the difference
   the two grids make;
3. ``complete``     the reference and the port from raw inputs to the stored
   weight, over the flag combinations of ``--flags``.

Tolerances are fixed before anything is compared (:data:`TOLERANCES`) and
printed first: stages 1 and 3 must be bit-identical, stage 2 is a measured
difference, not a pass/fail. ``--blocksize 96`` gives a partial final block
and G128 groups that cross block boundaries; ``--dead-column`` zeroes one
input feature of every linear.

Without ``--model`` the same comparisons run on seeded toy tensors.
``--write-fixture`` stores reference results for the test that runs without a
checkout (``tests/test_gptq_upstream_parity.py::test_stored_reference_results``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auto_quant.kernels.gptq import GPTQ  # noqa: E402
from auto_quant.kernels.gptq_upstream import (  # noqa: E402
    make_upstream_quantizer,
    upstream_add_batch_,
    upstream_fasterquant,
)
from auto_quant.kernels.quant_primitives import WeightQuantizer  # noqa: E402
from auto_quant.utils.gptq_reference import (  # noqa: E402
    compare_solutions,
    load_reference,
    output_error,
    reference_solve,
)

#: Stated before testing. One process, one device, float32: the port has to
#: reproduce the reference bit for bit, so there is nothing to tune afterwards.
TOLERANCES = {
    "shared-grid": "weights, codes: bit-identical (0 differing codes, max |dW| = 0) for the port and "
                   "for the native solver on the reference grid",
    "complete": "Hessian, scales, zeros, codes, weights: bit-identical for the port",
    "own-grid": "no tolerance: reports what the native signed grid changes (scale ratio, differing "
                "codes, output error)",
    "across platforms (stored fixture)": "zeros, codes: equal; scales: rtol 1e-5; weights: rtol 1e-5, atol 1e-6",
}

#: name -> (groupsize, actorder, static_groups); blocksize 128 unless overridden.
FLAG_SETS = {
    "row": (-1, False, False),
    "row+act": (-1, True, False),
    "g128-dyn": (128, False, False),
    "g128-static": (128, False, True),
    "g128-dyn+act": (128, True, False),
    "g128-static+act": (128, True, True),
}


def port_solve(weight, hessian, *, bits, sym, grid=None, **flags):
    quantizer = make_upstream_quantizer(bits, sym=sym)
    if grid is not None:
        quantizer.scale, quantizer.zero = grid[0].clone(), grid[1].clone()
    solve = upstream_fasterquant(weight, hessian.clone(), quantizer, **flags)
    return {"weight": solve.weight, "scale": solve.scale, "zero": solve.zero, "codes": solve.codes, "perm": solve.perm}


def native_solve(weight, hessian, *, bits, sym_grid, grid=None, **flags):
    """AutoQuant's native solver; ``grid`` given: its asymmetric quantizer on that grid."""
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    layer.weight.data = weight.clone()
    wrapper = GPTQ(layer)
    wrapper.H = hessian.clone()
    wrapper.quantizer = WeightQuantizer()
    wrapper.quantizer.configure(bits, perchannel=True, sym=sym_grid and grid is None)
    if grid is not None:
        wrapper.quantizer.scale, wrapper.quantizer.zero = grid[0].clone(), grid[1].clone()
    wrapper.fasterquant(**flags)
    scale, zero = wrapper.quantizer.expanded_params(weight.shape[1])
    scale, zero = scale.expand_as(weight), zero.expand_as(weight)
    solved = layer.weight.data
    if grid is None and sym_grid:
        # Signed codes -4..3 shifted to the reference's 0..7 labels, to count
        # weights that land on a different grid point index.
        codes = torch.round(solved / scale) + 2 ** (bits - 1)
    else:
        codes = torch.clamp(torch.round(solved / scale) + zero, 0, 2**bits - 1)
    return {"weight": solved, "scale": scale, "zero": zero, "codes": codes, "perm": None}


def compare_linear(reference, name, weight, inputs, *, bits, sym, flag_sets, blocksize, percdamp, rows_out):
    """All three comparisons of one weight; appends report rows to ``rows_out``."""
    weight = weight.float().contiguous()
    hessian = torch.zeros(weight.shape[1], weight.shape[1])
    count = 0
    for batch in inputs:
        count = upstream_add_batch_(hessian, count, batch)

    def add(stage, flags_name, candidate_name, report, note=""):
        report.update(linear=name, stage=stage, flags=flags_name, candidate=candidate_name, note=note,
                      rows=weight.shape[0], columns=weight.shape[1])
        rows_out.append(report)

    # 1. shared grid, per output channel (a group-wise grid is refitted inside the solve).
    theirs = reference.Quantizer()
    theirs.configure(bits, perchannel=True, sym=sym, mse=False)
    theirs.find_params(weight, weight=True)
    grid = (theirs.scale, theirs.zero)
    for flags_name in ("row", "row+act"):
        if flags_name not in flag_sets:
            continue
        _g, actorder, _s = FLAG_SETS[flags_name]
        flags = dict(blocksize=blocksize, percdamp=percdamp, groupsize=-1, actorder=actorder)
        expected = reference_solve(reference, weight, hessian=hessian, bits=bits, sym=sym, grid=grid, **flags)
        add("shared-grid", flags_name, "port",
            compare_solutions(name, weight, expected, port_solve(weight, hessian, bits=bits, sym=sym, grid=grid, **flags), hessian))
        add("shared-grid", flags_name, "native-solver",
            compare_solutions(name, weight, expected, native_solve(weight, hessian, bits=bits, sym_grid=sym, grid=grid, **flags), hessian))

    # 2. each implementation's own quantizer, same Hessian and flags.
    for flags_name in flag_sets:
        groupsize, actorder, static = FLAG_SETS[flags_name]
        if groupsize != -1 and weight.shape[1] % groupsize:
            continue  # AutoQuant's group-wise fit needs whole groups
        flags = dict(blocksize=blocksize, percdamp=percdamp, groupsize=groupsize, actorder=actorder, static_groups=static)
        expected = reference_solve(reference, weight, hessian=hessian, bits=bits, sym=sym, **flags)
        native = native_solve(weight, hessian, bits=bits, sym_grid=sym, **flags)
        report = compare_solutions(name, weight, expected, native, hessian)
        ratio = (native["scale"] / expected["scale"]).flatten()
        add("own-grid", flags_name, "native",
            report, note=f"scale ratio native/reference median {float(ratio.median()):.4f}")

    # 3. complete paths from raw inputs.
    for flags_name in flag_sets:
        groupsize, actorder, static = FLAG_SETS[flags_name]
        flags = dict(blocksize=blocksize, percdamp=percdamp, groupsize=groupsize, actorder=actorder, static_groups=static)
        expected = reference_solve(reference, weight, inputs=inputs, bits=bits, sym=sym, **flags)
        assert torch.equal(expected["hessian"], hessian), "Hessian accumulation differs"
        ours = port_solve(weight, hessian, bits=bits, sym=sym, **flags)
        add("complete", flags_name, "port", compare_solutions(name, weight, expected, ours, hessian))


def toy_problems(count=4, rows=8, columns=384, sequences=6, tokens=160, dead=True):
    for seed in range(count):
        generator = torch.Generator().manual_seed(seed)
        weight = torch.randn(rows, columns, generator=generator)
        weight[1] = weight[1].abs() + 0.01
        weight[2] = -weight[2].abs() - 0.01
        weight[3] = 0
        gain = 1 + (torch.arange(columns) * 7 % 5).float()
        inputs = [torch.randn(1, tokens, columns, generator=generator) * gain for _ in range(sequences)]
        if dead:
            for batch in inputs:
                batch[..., 5 + seed] = 0
        yield f"toy{seed}", weight, inputs


def model_problems(args):
    """``(name, weight rows, inputs)`` of every linear of the chosen blocks of a real model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from auto_quant.modeling.analyzer import ModelAnalyzer

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    if args.dataset == "random":
        generator = torch.Generator().manual_seed(args.seed)
        windows = torch.randint(0, model.config.vocab_size, (args.windows, args.seqlen), generator=generator)
    else:
        from auto_quant.calibration.data import get_calibration_batches

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        samples = get_calibration_batches(
            tokenizer, nsamples=args.windows, seqlen=args.seqlen, dataset=args.dataset,
            seed=args.seed, dataset_root=args.dataset_root,
        )
        windows = torch.cat([s if s.dim() == 2 else s.unsqueeze(0) for s in samples])[: args.windows]
    layers = ModelAnalyzer(model).get_layers()
    captured: dict[str, list] = {}
    handles = []
    for block in args.blocks:
        for name, module in ModelAnalyzer.find_block_linears(layers[block]).items():
            key = f"layers.{block}.{name}"
            captured[key] = []
            handles.append(
                module.register_forward_hook(lambda _m, inp, _out, key=key: captured[key].append(inp[0].detach().float()))
            )
    with torch.no_grad():
        for window in windows:
            model(window.unsqueeze(0))
    for handle in handles:
        handle.remove()
    modules = dict(model.named_modules())
    prefix = next(n for n, m in modules.items() if m is layers)
    for key, inputs in captured.items():
        weight = modules[f"{prefix}.{key.split('.', 1)[1]}"].weight.data
        rows = weight.shape[0] if args.rows <= 0 else min(args.rows, weight.shape[0])
        if args.dead_column:
            for batch in inputs:
                batch[..., 11] = 0
        yield key, weight[:rows], inputs


def write_fixture(reference, path: Path, margin: float = 1e-3) -> None:
    """Reference results on small problems whose rounding decisions are not near ties."""
    cases = []
    seed = 0
    wanted = [
        (3, True, dict(blocksize=16, percdamp=0.01, groupsize=-1, actorder=False, static_groups=False)),
        (4, False, dict(blocksize=16, percdamp=0.01, groupsize=-1, actorder=True, static_groups=False)),
        (3, True, dict(blocksize=12, percdamp=0.01, groupsize=8, actorder=False, static_groups=False)),
        (3, True, dict(blocksize=12, percdamp=0.01, groupsize=8, actorder=True, static_groups=False)),
        (3, True, dict(blocksize=16, percdamp=0.01, groupsize=8, actorder=True, static_groups=True)),
        (2, False, dict(blocksize=16, percdamp=0.01, groupsize=16, actorder=False, static_groups=True)),
    ]
    while wanted:
        bits, sym, flags = wanted[0]
        generator = torch.Generator().manual_seed(seed)
        seed += 1
        weight = torch.randn(5, 40, generator=generator)
        weight[1] = weight[1].abs() + 0.01
        weight[3] = 0
        gain = 1 + (torch.arange(40) * 7 % 5).float()
        hessian = torch.zeros(40, 40)
        count = 0
        for _ in range(4):
            batch = torch.randn(1, 24, 40, generator=generator) * gain
            batch[..., 7] = 0  # a dead column
            count = upstream_add_batch_(hessian, count, batch)
        expected = reference_solve(reference, weight, hessian=hessian, bits=bits, sym=sym, **flags)
        # Distance of every pre-rounding value from a tie, recovered from the port's
        # trace of the same solve (identical on this machine).
        ours = port_solve(weight, hessian, bits=bits, sym=sym, **flags)
        if not torch.equal(ours["weight"], expected["weight"]):
            raise SystemExit("port and reference differ on a fixture case; fix that first")
        if _tie_margin(weight, hessian, bits, sym, flags) < margin:
            continue  # try the next seed
        cases.append(
            {
                "name": f"w{bits}-{'sym' if sym else 'asym'}-g{flags['groupsize']}-"
                        f"{'act' if flags['actorder'] else 'nat'}-{'static' if flags['static_groups'] else 'dyn'}",
                "bits": bits, "sym": sym, "flags": flags,
                "weight": weight, "hessian": hessian,
                "solved": expected["weight"], "scale": expected["scale"],
                "zero": expected["zero"], "codes": expected["codes"],
            }
        )
        wanted.pop(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"commit": reference.commit, "margin": margin, "cases": cases}, path)
    print(f"wrote {len(cases)} cases to {path}")


def _tie_margin(weight, hessian, bits, sym, flags) -> float:
    """Smallest distance of ``w / scale`` from a rounding tie over a solve (port, float32)."""
    margins = []
    original_round = torch.round

    def recording_round(x, *args, **kwargs):
        if x.dim() == 2 and x.shape[1] == 1:  # the per-column quantization step
            frac = (x - torch.floor(x)).abs()
            margins.append(float((frac - 0.5).abs().min()))
        return original_round(x, *args, **kwargs)

    torch.round = recording_round
    try:
        port_solve(weight, hessian, bits=bits, sym=sym, **flags)
    finally:
        torch.round = original_round
    return min(margins) if margins else 0.0


def _describe_mismatch(first) -> str:
    """One line for the first differing code (see :func:`compare_solutions`)."""
    if not first:
        return ""
    ref, cand = first["reference"], first["candidate"]
    return (
        f"first: row {first['row']} column {first['column']} (step {first['permuted_column']}) "
        f"w={first['original_weight']:.6g} | reference scale={ref['scale']:.6g} zero={ref['zero']:g} "
        f"code={ref['code']:g} -> {ref['weight']:.6g} | candidate scale={cand['scale']:.6g} "
        f"zero={cand['zero']:g} code={cand['code']:g} -> {cand['weight']:.6g}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream-dir", default=None)
    parser.add_argument("--model", default=None, help="HF model directory (omit for toy tensors)")
    parser.add_argument("--blocks", type=lambda v: [int(b) for b in v.split(",")], default=[0])
    parser.add_argument("--rows", type=int, default=64, help="output rows per linear (<=0: all)")
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--dataset", default="wikitext2", help="calibration text, or 'random' tokens")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--sym", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--blocksize", type=int, default=128)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--flags", default=",".join(FLAG_SETS))
    parser.add_argument("--dead-column", action="store_true", help="zero input feature 11 of every linear")
    parser.add_argument("--output", default=None, help="CSV report")
    parser.add_argument("--write-fixture", default=None)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    reference = load_reference(args.upstream_dir)
    if args.write_fixture:
        write_fixture(reference, Path(args.write_fixture))
        return
    flag_sets = [f for f in args.flags.split(",") if f]
    print("tolerances (fixed before the comparison):")
    for stage, rule in TOLERANCES.items():
        print(f"  {stage}: {rule}")
    print(f"settings: bits={args.bits} sym={args.sym} blocksize={args.blocksize} percdamp={args.percdamp} "
          f"flags={flag_sets} dead_column={args.dead_column} threads={torch.get_num_threads()}", flush=True)
    problems = model_problems(args) if args.model else toy_problems()
    rows_out: list[dict] = []
    for name, weight, inputs in problems:
        compare_linear(
            reference, name, weight, inputs, bits=args.bits, sym=args.sym, flag_sets=flag_sets,
            blocksize=args.blocksize, percdamp=args.percdamp, rows_out=rows_out,
        )
        print(f"compared {name} {tuple(weight.shape)}", flush=True)

    print(f"\n{'linear':28s} {'stage':12s} {'flags':16s} {'candidate':13s} "
          f"{'scale=':>6s} {'zero=':>5s} {'codes!=':>9s} {'max|dW|':>10s} {'err ref':>11s} {'err cand':>11s}  first mismatch")
    for r in rows_out:
        print(
            f"{r['linear'][-28:]:28s} {r['stage']:12s} {r['flags']:16s} {r['candidate']:13s} "
            f"{str(r['scale_equal']):>6s} {str(r['zero_equal']):>5s} "
            f"{r['code_mismatches']:>9d} {r['weight_max_abs_diff']:10.3e} "
            f"{r['output_error_reference']:11.4e} {r['output_error_candidate']:11.4e}  "
            f"{_describe_mismatch(r['first_mismatch'])} {r['note']}"
        )
    exact = [r for r in rows_out if r["stage"] in ("shared-grid", "complete")]
    bad = [r for r in exact if not r["weight_bit_identical"]]
    print(f"\nupdate-rule and complete-path comparisons: {len(exact) - len(bad)}/{len(exact)} bit-identical")
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
            writer.writeheader()
            for row in rows_out:
                writer.writerow(dict(row, first_mismatch=json.dumps(row["first_mismatch"]) if row["first_mismatch"] else ""))
        print(f"wrote {out}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    _ = output_error  # re-exported for interactive use
    main()
