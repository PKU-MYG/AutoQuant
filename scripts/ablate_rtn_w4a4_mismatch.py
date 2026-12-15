#!/usr/bin/env python
"""RTN + ReQuant at W4A4: calibration activation-quant x mismatch correction, separately.

Four arms on the repository's CPU fixture (the hybrid MoE toy model of
``tests/test_hybrid_requant.py``), every one **evaluated at A4**:

    arm  calibration activation-quant   mismatch correction
    A    off                            off  (requant.mismatch=none)
    B    on                             off
    C    off                            on   (requant.mismatch=paired, --beta)
    D    on                             on

"Activation quantization" is the calibration policy only
(``requant.calib_act_quant``). Matched across arms: starting weights, RTN
codes and grid (ReQuant never moves a scale), calibration windows, seeds,
sweep budget, no rotation, no clip search, and the evaluation protocol.

Two protocols, because in an end-to-end run the arms also change the
quantized stream that later blocks are calibrated on:

* ``local`` (the controlled comparison): every block is refined on the same
  incoming streams in all arms. The quantized prefix is the deployed one of
  the unrefined model (RTN codes, A4 on); the reference prefix is the
  full-precision model's. Metric: the block's A4 output on the held-out
  quantized prefix against the full-precision block's output on the
  held-out reference prefix.
* ``e2e``: ordinary ``run_rtn``. Metric: logits of the A4 model against the
  full-precision model's. How far each arm's calibration stream is from arm
  A's at every block entry is reported separately (prefix divergence).

Both metrics are relative squared errors (lower is better), measured on
held-out windows disjoint from the calibration windows, and on the
calibration windows for comparison. They are synthetic reconstruction
errors of a randomly initialised toy model: not perplexity, and no evidence
about real models.

Also run: A16 controls (the calibration switch must be an exact no-op), a
beta sweep (0, 0.25, 1) for both calibration policies, and the four arms
under three acceptance margins:

    surrogate  requant.threshold=surrogate, min_gain_eps (the historical rule)
    exact      requant.threshold=exact,     min_gain_eps (relative to the complete L_beta)
    zero       min_gain_eps=0               (every strict decrease)

Arms A and B are H-only, where ``surrogate`` and ``exact`` are the same rule
(checked). ``--weight-dtype bfloat16`` runs the fixture with low-precision
weights: Phase-2 then scores moves on the stored weights. Comparing that
with the float32 run separates storage precision from the margin rule.

    python scripts/ablate_rtn_w4a4_mismatch.py --seeds 10 --out ablation.json

The local protocol overwrites the driver's activation banks before each
block (it patches ``driver._open_block`` in this process only).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from auto_quant import RTNConfig  # noqa: E402
from auto_quant.algorithms.quantization.act import wrap_actquant_for_inference  # noqa: E402
from auto_quant.algorithms.transforms.rotation.config import RotationConfig  # noqa: E402
from auto_quant.calibration import driver  # noqa: E402
from auto_quant.config import ReQuantHParams  # noqa: E402

ARMS = {"A": (False, "none"), "B": (True, "none"), "C": (False, "paired"), "D": (True, "paired")}
EFFECTS = {
    "activation | no correction (B-A)": ("B", "A"),
    "activation | correction (D-C)": ("D", "C"),
    "mismatch | calib AQ off (C-A)": ("C", "A"),
    "mismatch | calib AQ on (D-B)": ("D", "B"),
}
METRICS = ("local_heldout", "local_calib", "e2e_heldout", "e2e_calib")


def _fixture():
    spec = importlib.util.spec_from_file_location("autoquant_toy_fixture", REPO / "tests" / "test_hybrid_requant.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _windows(seed: int, n: int, seqlen: int, vocab: int = 32, exclude=()) -> torch.Tensor:
    """``n`` distinct token windows, none of them in ``exclude``."""
    generator = torch.Generator().manual_seed(seed)
    seen = {tuple(row) for row in exclude}
    rows = []
    while len(rows) < n:
        row = tuple(torch.randint(0, vocab, (seqlen,), generator=generator).tolist())
        if row not in seen:
            seen.add(row)
            rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def _batches(tokens: torch.Tensor, batch: int):
    return [tokens[i:i + batch] for i in range(0, tokens.shape[0], batch)]


def _config(args, *, a_bits: int, calib_act_quant: bool, mismatch: str, beta: float, use_requant: bool = True,
            threshold: str | None = None, min_gain_eps: float | None = None):
    # Callers with their own namespace (older harnesses) get the historical rule.
    threshold = getattr(args, "threshold", "surrogate") if threshold is None else threshold
    requant = dict(
        num_sweeps=args.sweeps, num_candidates=args.candidates, beta=beta,
        min_gain_eps=getattr(args, "min_gain_eps", 0.2) if min_gain_eps is None else min_gain_eps,
        mismatch=mismatch, calib_act_quant=calib_act_quant,
    )
    if threshold != "surrogate":
        requant["threshold"] = threshold  # the historical rule needs no field
    return RTNConfig(
        bits=args.bits, sym=False, group_size=-1, clip_scale_search=False, a_bits=a_bits, use_requant=use_requant,
        requant=ReQuantHParams(**requant),
        rotation=RotationConfig(enabled=False),
    )


def _margins(args) -> dict:
    """Acceptance margins compared on the four arms: ``label -> (threshold, min_gain_eps)``."""
    margins = {"surrogate": ("surrogate", args.min_gain_eps), "exact": ("exact", args.min_gain_eps), "zero": ("surrogate", 0.0)}
    return {label: margins[label] for label in margins if label in getattr(args, "margins", margins)}


def _blocks(model):
    return model.model.language_model.layers


@torch.no_grad()
def _trace(model, batches, *, a_bits: int, replace=None):
    """Forward ``model`` at ``a_bits``; block inputs, block outputs and logits.

    ``replace[i]`` (``[windows, seq, d]``) substitutes the input of block
    ``i``: with every block's input replaced, one forward gives each block's
    output on its own fixed prefix.
    """
    model = copy.deepcopy(model)
    if a_bits < 16:
        wrap_actquant_for_inference(model, SimpleNamespace(a_bits=a_bits, a_asym=True, a_clip_ratio=0.9))
    blocks = _blocks(model)
    inputs = [[] for _ in blocks]
    outputs = [[] for _ in blocks]
    cursor = {"row": 0}
    handles = []
    for i, block in enumerate(blocks):
        def pre(_module, hook_args, i=i):
            hidden = hook_args[0]
            if replace is not None:
                hidden = replace[i][cursor["row"]:cursor["row"] + hidden.shape[0]]
            inputs[i].append(hidden.detach().clone())
            return (hidden, *hook_args[1:])

        handles.append(block.register_forward_pre_hook(pre))
        handles.append(block.register_forward_hook(lambda _m, _a, out, i=i: outputs[i].append(out.detach().clone())))
    logits = []
    try:
        for batch in batches:
            logits.append(model(batch))
            cursor["row"] += batch.shape[0]
    finally:
        for handle in handles:
            handle.remove()
    return SimpleNamespace(
        inputs=[torch.cat(x) for x in inputs], outputs=[torch.cat(x) for x in outputs], logits=torch.cat(logits)
    )


def _relative_error(value: torch.Tensor, reference: torch.Tensor) -> float:
    value, reference = value.double(), reference.double()
    return float((value - reference).pow(2).sum() / reference.pow(2).sum())


def _run_rtn(model, config, calib_batches, seqlen, *, fixed_prefix=None, fixed_reference=None):
    """``run_rtn``; with ``fixed_prefix`` every block is calibrated on those incoming banks."""
    entries = []
    real_open = driver._open_block

    def open_block(session, i, **kwargs):
        if fixed_prefix is not None and session.inps is not None:
            session.inps.copy_(fixed_prefix[i])
            if session.fp_inps is not None:
                session.fp_inps.copy_(fixed_reference[i])
        if session.inps is not None:
            entries.append(session.inps.detach().clone())
        return real_open(session, i, **kwargs)

    with patch.object(driver, "_open_block", open_block):
        driver.run_rtn(model, config, calib_batches, device="cpu", seqlen=seqlen)
    return entries


def _evaluate(args, fp_model, seed_data, config, a_bits):
    """One configuration under both protocols; all metrics of ``METRICS`` plus diagnostics."""
    d = seed_data
    # -- end to end ------------------------------------------------------------
    e2e_model = copy.deepcopy(fp_model)
    entries = _run_rtn(e2e_model, config, d.calib_batches, args.seq_len)
    result = {
        "e2e_heldout": _relative_error(
            _trace(e2e_model, d.held_batches, a_bits=a_bits).logits, d.fp_held.logits
        ),
        "e2e_calib": _relative_error(
            _trace(e2e_model, d.calib_batches, a_bits=a_bits).logits, d.fp_calib.logits
        ),
    }
    # -- local, fixed incoming prefix --------------------------------------------
    local_model = copy.deepcopy(fp_model)
    prefix = d.prefix[a_bits]
    _run_rtn(
        local_model, config, d.calib_batches, args.seq_len,
        fixed_prefix=prefix["calib"].inputs, fixed_reference=d.fp_calib.inputs,
    )
    for split, batches, fp in (("heldout", d.held_batches, d.fp_held), ("calib", d.calib_batches, d.fp_calib)):
        key = "held" if split == "heldout" else "calib"
        local = _trace(local_model, batches, a_bits=a_bits, replace=prefix[key].inputs)
        per_block = [_relative_error(out, ref) for out, ref in zip(local.outputs, fp.outputs)]
        result[f"local_{split}"] = sum(per_block) / len(per_block)
        result[f"local_{split}_per_block"] = per_block
    return result, entries, e2e_model, local_model


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def run_seed(args, seed: int, fixture) -> dict:
    torch.manual_seed(seed)
    fp_model = fixture._build(T=args.seq_len, n_layers=args.layers, seed=seed)
    fp_model = fp_model.to(getattr(torch, getattr(args, "weight_dtype", "float32")))
    calib = _windows(10_000 + seed, args.calib_windows, args.seq_len)
    held = _windows(20_000 + seed, args.heldout_windows, args.seq_len, exclude=calib.tolist())
    assert not {tuple(r) for r in calib.tolist()} & {tuple(r) for r in held.tolist()}
    data = SimpleNamespace(
        calib_batches=_batches(calib, args.batch), held_batches=_batches(held, args.batch), prefix={}
    )
    data.fp_calib = _trace(fp_model, data.calib_batches, a_bits=16)
    data.fp_held = _trace(fp_model, data.held_batches, a_bits=16)

    out = {"seed": seed, "arms": {}, "beta_sweep": {}, "a16": {}, "checks": {}}
    rtn_codes = {}
    for a_bits in (args.a_bits, 16):
        # The unrefined model (RTN codes only) gives the fixed quantized prefix of the local protocol.
        rtn_model = copy.deepcopy(fp_model)
        driver.run_rtn(
            rtn_model,
            _config(args, a_bits=a_bits, calib_act_quant=False, mismatch="none", beta=0.0, use_requant=False),
            None, device="cpu", seqlen=args.seq_len,
        )
        rtn_codes[a_bits] = rtn_model
        data.prefix[a_bits] = {
            "calib": _trace(rtn_model, data.calib_batches, a_bits=a_bits),
            "held": _trace(rtn_model, data.held_batches, a_bits=a_bits),
        }
    out["rtn_only"] = {
        "e2e_heldout": _relative_error(data.prefix[args.a_bits]["held"].logits, data.fp_held.logits),
        "e2e_calib": _relative_error(data.prefix[args.a_bits]["calib"].logits, data.fp_calib.logits),
    }
    for split, key, fp in (("heldout", "held", data.fp_held), ("calib", "calib", data.fp_calib)):
        local = _trace(rtn_codes[args.a_bits], getattr(data, f"{key}_batches"), a_bits=args.a_bits,
                       replace=data.prefix[args.a_bits][key].inputs)
        per_block = [_relative_error(o, r) for o, r in zip(local.outputs, fp.outputs)]
        out["rtn_only"][f"local_{split}"] = sum(per_block) / len(per_block)

    # -- the four arms -------------------------------------------------------------
    models, entries = {}, {}
    for arm, (calib_aq, mismatch) in ARMS.items():
        config = _config(args, a_bits=args.a_bits, calib_act_quant=calib_aq, mismatch=mismatch, beta=args.beta)
        out["arms"][arm], entries[arm], e2e_model, local_model = _evaluate(args, fp_model, data, config, args.a_bits)
        models[arm] = (e2e_model, local_model)
    # Prefix divergence of the end-to-end runs: each arm's calibration stream at
    # block entry against arm A's, and against the reference stream.
    for arm in ARMS:
        out["arms"][arm]["e2e_prefix_vs_A"] = [
            _relative_error(x, a) for x, a in zip(entries[arm], entries["A"])
        ]
        out["arms"][arm]["e2e_prefix_vs_reference"] = [
            _relative_error(x, ref) for x, ref in zip(entries[arm], data.fp_calib.inputs)
        ]

    # -- acceptance margins on the same four arms ------------------------------------
    out["margins"] = {}
    for label, (threshold, eps) in _margins(args).items():
        out["margins"][label] = {}
        for arm, (calib_aq, mismatch) in ARMS.items():
            if (threshold, eps) == (args.threshold, args.min_gain_eps):
                result, pair = out["arms"][arm], models[arm]
            else:
                config = _config(args, a_bits=args.a_bits, calib_act_quant=calib_aq, mismatch=mismatch,
                                 beta=args.beta, threshold=threshold, min_gain_eps=eps)
                result, _entries, e2e_model, local_model = _evaluate(args, fp_model, data, config, args.a_bits)
                pair = (e2e_model, local_model)
            out["margins"][label][arm] = {metric: result[metric] for metric in METRICS}
            models[label, arm] = pair
    if "exact" in out["margins"]:
        # H-only arms have no move-independent loss term: both relative rules are one rule there.
        out["checks"]["exact_equals_surrogate_on_h_only_arms"] = all(
            _same(models["exact", arm][k], models["surrogate", arm][k]) for arm in ("A", "B") for k in (0, 1)
        )

    # -- beta sweep (both calibration policies) --------------------------------------
    for calib_aq in (False, True):
        for beta in args.betas:
            config = _config(args, a_bits=args.a_bits, calib_act_quant=calib_aq, mismatch="paired", beta=beta)
            result, _entries, e2e_model, local_model = _evaluate(args, fp_model, data, config, args.a_bits)
            out["beta_sweep"][f"calib_aq={'on' if calib_aq else 'off'},beta={beta:g}"] = result
            if beta == 0.0:
                arm = "B" if calib_aq else "A"
                out["checks"][f"beta0_equals_arm_{arm}"] = _same(e2e_model, models[arm][0]) and _same(
                    local_model, models[arm][1]
                )
            if beta == args.beta:
                arm = "D" if calib_aq else "C"
                out["checks"][f"beta{beta:g}_equals_arm_{arm}"] = _same(e2e_model, models[arm][0])

    # -- A16 controls: calibration and evaluation at A16 ----------------------------
    a16_models = {}
    for mismatch in ("none", "paired"):
        for calib_aq in (False, True):
            config = _config(args, a_bits=16, calib_act_quant=calib_aq, mismatch=mismatch, beta=args.beta)
            result, _entries, e2e_model, local_model = _evaluate(args, fp_model, data, config, 16)
            a16_models[mismatch, calib_aq] = (e2e_model, local_model)
            if not calib_aq:
                out["a16"][mismatch] = result
        out["checks"][f"a16_calib_switch_is_identity_{mismatch}"] = all(
            _same(a16_models[mismatch, False][k], a16_models[mismatch, True][k]) for k in (0, 1)
        )
    # Same starting codes and grid in every arm: the unrefined models agree by construction.
    out["checks"]["finite"] = all(
        torch.isfinite(torch.tensor([out["arms"][arm][m] for arm in ARMS for m in METRICS])).tolist()
    )
    return out


def _mean_se(values):
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else float("nan")
    return mean, se


def summarize(per_seed: list, args) -> dict:
    summary = {"metrics": {}, "beta_sweep": {}, "a16": {}, "prefix": {}, "checks": {}}
    for metric in METRICS:
        arms = {arm: [seed["arms"][arm][metric] for seed in per_seed] for arm in ARMS}
        block = {"raw": {arm: _mean_se(values) for arm, values in arms.items()}, "effects": {}}
        block["raw"]["rtn_only"] = _mean_se([seed["rtn_only"][metric] for seed in per_seed])
        for label, (x, y) in EFFECTS.items():
            diffs = [a - b for a, b in zip(arms[x], arms[y])]
            block["effects"][label] = (*_mean_se(diffs), sum(d < 0 for d in diffs), len(diffs))
        interaction = [d - c - b + a for a, b, c, d in zip(arms["A"], arms["B"], arms["C"], arms["D"])]
        block["effects"]["interaction (D-C-B+A)"] = (
            *_mean_se(interaction), sum(v < 0 for v in interaction), len(interaction)
        )
        summary["metrics"][metric] = block
    summary["margins"] = {}
    for label in per_seed[0]["margins"]:
        block = {}
        for metric in METRICS:
            arms = {arm: [seed["margins"][label][arm][metric] for seed in per_seed] for arm in ARMS}
            entry = {"raw": {arm: _mean_se(values) for arm, values in arms.items()}, "effects": {}}
            for name, (x, y) in EFFECTS.items():
                diffs = [a - b for a, b in zip(arms[x], arms[y])]
                entry["effects"][name] = (*_mean_se(diffs), sum(d < 0 for d in diffs), len(diffs))
            interaction = [d - c - b + a for a, b, c, d in zip(arms["A"], arms["B"], arms["C"], arms["D"])]
            entry["effects"]["interaction (D-C-B+A)"] = (
                *_mean_se(interaction), sum(v < 0 for v in interaction), len(interaction)
            )
            # The margin's own effect on each arm, against the historical rule.
            entry["vs_surrogate"] = {}
            for arm in ARMS:
                diffs = [seed["margins"][label][arm][metric] - seed["margins"]["surrogate"][arm][metric]
                         for seed in per_seed]
                entry["vs_surrogate"][arm] = (*_mean_se(diffs), sum(d < 0 for d in diffs), len(diffs))
            block[metric] = entry
        summary["margins"][label] = block
    for key in per_seed[0]["beta_sweep"]:
        summary["beta_sweep"][key] = {
            metric: _mean_se([seed["beta_sweep"][key][metric] for seed in per_seed]) for metric in METRICS
        }
    for key in per_seed[0]["a16"]:
        summary["a16"][key] = {
            metric: _mean_se([seed["a16"][key][metric] for seed in per_seed]) for metric in METRICS
        }
    for metric in METRICS:
        diffs = [seed["a16"]["paired"][metric] - seed["a16"]["none"][metric] for seed in per_seed]
        summary["a16"].setdefault("mismatch effect (paired - none)", {})[metric] = (
            *_mean_se(diffs), sum(d < 0 for d in diffs), len(diffs)
        )
    for arm in ARMS:
        summary["prefix"][arm] = {
            key: [
                statistics.fmean(seed["arms"][arm][key][i] for seed in per_seed)
                for i in range(len(per_seed[0]["arms"][arm][key]))
            ]
            for key in ("e2e_prefix_vs_A", "e2e_prefix_vs_reference")
        }
    for key in per_seed[0]["checks"]:
        summary["checks"][key] = all(seed["checks"][key] for seed in per_seed)
    return summary


def report(summary: dict, args) -> str:
    scale = 1e3
    lines = [
        f"RTN W{args.bits}A{args.a_bits} + ReQuant, {args.n_seeds} seeds, {args.layers} blocks, "
        f"{args.calib_windows} calibration / {args.heldout_windows} held-out windows of {args.seq_len} tokens, "
        f"beta={args.beta:g}, sweeps={args.sweeps}, candidates={args.candidates}, "
        f"threshold={args.threshold}, min_gain_eps={args.min_gain_eps:g}, weights {args.weight_dtype}.",
        "Relative squared error x1e3 (lower is better), evaluated at "
        f"A{args.a_bits}; mean +- standard error over seeds.",
        "",
    ]
    names = {
        "local_heldout": "LOCAL, fixed prefix: block output error, held-out",
        "local_calib": "LOCAL, fixed prefix: block output error, calibration windows",
        "e2e_heldout": "END TO END: logit error, held-out",
        "e2e_calib": "END TO END: logit error, calibration windows",
    }
    for metric in METRICS:
        block = summary["metrics"][metric]
        lines.append(f"[{names[metric]}]")
        lines.append("  " + "   ".join(
            f"{arm}={block['raw'][arm][0] * scale:.3f}+-{block['raw'][arm][1] * scale:.3f}" for arm in ARMS
        ) + f"   (unrefined RTN={block['raw']['rtn_only'][0] * scale:.3f})")
        for label, (mean, se, negative, n) in block["effects"].items():
            lines.append(f"  {label:<36} {mean * scale:+.3f} +- {se * scale:.3f}   lower in {negative}/{n} seeds")
        lines.append("")
    lines.append("[END TO END: calibration-stream divergence at block entry, mean relative squared difference]")
    for arm in ARMS:
        lines.append(f"  {arm} vs A: " + " ".join(f"{v:.2e}" for v in summary["prefix"][arm]["e2e_prefix_vs_A"])
                     + "   vs reference stream: "
                     + " ".join(f"{v:.2e}" for v in summary["prefix"][arm]["e2e_prefix_vs_reference"]))
    lines.append("")
    lines.append(f"[acceptance margins on the four arms; x1e3; min_gain_eps={args.min_gain_eps:g}]")
    for metric in ("local_heldout", "e2e_heldout"):
        lines.append(f"  {names[metric]}")
        for label, block in summary["margins"].items():
            entry = block[metric]
            lines.append(f"    {label:<9} " + "  ".join(
                f"{arm}={entry['raw'][arm][0] * scale:.3f}+-{entry['raw'][arm][1] * scale:.3f}" for arm in ARMS
            ))
            lines.append("              " + "  ".join(
                f"{name.split(' (')[1].rstrip(')')}={mean * scale:+.3f}+-{se * scale:.3f} ({neg}/{n})"
                for name, (mean, se, neg, n) in entry["effects"].items()
            ))
            if label != "surrogate":
                lines.append("              minus surrogate: " + "  ".join(
                    f"{arm}={mean * scale:+.3f}+-{se * scale:.3f} ({neg}/{n})"
                    for arm, (mean, se, neg, n) in entry["vs_surrogate"].items()
                ))
    lines.append("")
    lines.append("[beta sweep, mismatch=paired; x1e3]")
    for key, block in summary["beta_sweep"].items():
        lines.append(f"  {key:<26} " + "  ".join(
            f"{metric}={block[metric][0] * scale:.3f}+-{block[metric][1] * scale:.3f}" for metric in METRICS
        ))
    lines.append("")
    lines.append("[A16 controls: calibration and evaluation at A16; x1e3]")
    for key in ("none", "paired"):
        block = summary["a16"][key]
        lines.append(f"  mismatch={key:<7} " + "  ".join(
            f"{metric}={block[metric][0] * scale:.3f}+-{block[metric][1] * scale:.3f}" for metric in METRICS
        ))
    block = summary["a16"]["mismatch effect (paired - none)"]
    lines.append("  paired - none    " + "  ".join(
        f"{metric}={block[metric][0] * scale:+.3f}+-{block[metric][1] * scale:.3f} ({block[metric][2]}/{block[metric][3]})"
        for metric in METRICS
    ))
    lines.append("")
    lines.append("[checks] " + ", ".join(f"{key}={value}" for key, value in summary["checks"].items()))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", dest="n_seeds", type=int, default=10, help="Matched seeds (model and windows).")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--calib-windows", type=int, default=64)
    parser.add_argument("--heldout-windows", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--a-bits", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.25, help="beta of arms C and D.")
    parser.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.25, 1.0], help="beta sweep.")
    parser.add_argument("--sweeps", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--min-gain-eps", type=float, default=0.2, help="Relative margin of the four arms.")
    parser.add_argument("--threshold", choices=("surrogate", "exact"), default="surrogate",
                        help="Loss the margin of the four arms is relative to (requant.threshold).")
    parser.add_argument("--margins", nargs="+", choices=("surrogate", "exact", "zero"),
                        default=["surrogate", "exact", "zero"],
                        help="Acceptance margins compared on the four arms; 'surrogate' is always included.")
    parser.add_argument("--weight-dtype", choices=("float32", "bfloat16", "float16"), default="float32",
                        help="Weight dtype of the fixture; Phase-2 scores stored weights of a low-precision one.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=str, default=None, help="Write per-seed values and the summary as JSON.")
    args = parser.parse_args()
    args.margins = sorted({"surrogate", *args.margins}, key=("surrogate", "exact", "zero").index)

    logging.disable(logging.CRITICAL)
    torch.set_num_threads(args.threads)
    fixture = _fixture()
    started = time.time()
    per_seed = [run_seed(args, seed, fixture) for seed in range(args.first_seed, args.first_seed + args.n_seeds)]
    summary = summarize(per_seed, args)
    print(report(summary, args))
    print(f"\n{time.time() - started:.0f}s")
    if args.out:
        Path(args.out).write_text(
            json.dumps({"args": vars(args), "per_seed": per_seed, "summary": summary}, indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
