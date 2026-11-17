#!/usr/bin/env python
"""Refine the q/k integer codes of a saved quantized checkpoint.

  --mode independent   original ReQuant Phase-2 on q_proj and k_proj separately
  --mode alternating   alternating Q/K sweeps on a joint objective:
                       --objective attention_kl (default): full teacher-to-student
                         attention KL over every visible key;
                       --objective attention_prob_mse: post-softmax probability MSE.
                         Both propose moves from block statistics (--block) and
                         accept them exactly: --acceptance scalar (default)
                         verifies every proposed code alone against the latest
                         committed state and commits it only if it lowers the loss
                         by more than max(--accept-atol, --qk-min-gain-eps * L_A / D_A);
                         --acceptance block checks a whole proposed block once.
                         Scalar attention_kl scores from per-channel caches
                         (--scoring cached, default): exact K steps from the
                         cached probabilities and logit directions of every
                         visible pair, Q central-moment brackets of order
                         --q-moment-order (4 default, or 6) with exact fallback;
                         --scoring direct recomputes every candidate's logits.
                       Legacy objectives, only when named explicitly:
                       --objective teacher_topk_kl_surrogate: second-order attention
                         KL at the teacher over each query's --topk keys, plus
                         --proj-weight;
                       --objective logit: the original raw pre-softmax logit MSE.
                       (The old name 'softmax' is rejected as ambiguous.)
                       --guard rolls back sweeps that raise the calibration
                       attention-output error (default: on for the legacy
                       objectives, off for the full ones).

The checkpoint must come from ``scripts/run_quantization.py --disk-layerwise``
(``quantizers.pt`` holds the fixed scales / zero-points). Output: the same
checkpoint format with refined q/k weights and ``qk_refinement.json``
(settings, source hash, wall time, peak allocated memory, per-layer moves and
calibration logit MSE).

  python scripts/refine_qk_checkpoint.py --mode alternating \\
      --fp-model /path/to/fp-model --checkpoint /path/to/gptq-w4 --output-dir /path/to/out \\
      --dataset wikitext2 --dataset-root /path/to/datasets --device cuda:0

runs full-KL refinement with scalar acceptance (the defaults).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.calibration.qk_refinement import QKRefineSettings, refine_checkpoint  # noqa: E402
from auto_quant.kernels.qk_refine import (  # noqa: E402
    DEFAULT_QK_CACHE_MB,
    DEFAULT_QK_OBJECTIVE,
    QK_ACCEPTANCE,
    QK_MODES,
    QK_MOMENT_ORDERS,
    QK_OBJECTIVES,
    QK_SCORING,
    normalize_qk_objective,
    resolve_qk_objective,
)


def objective_arg(value: str) -> str:
    """``--objective`` value; the ambiguous ``softmax`` gets an explanation, not a bare choice error."""
    try:
        return normalize_qk_objective(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=QK_MODES, required=True)
    parser.add_argument("--fp-model", required=True, help="full-precision teacher model directory")
    parser.add_argument("--checkpoint", required=True, help="quantized checkpoint to start from")
    parser.add_argument("--output-dir", default=None, help="where to write the refined checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=4, help="Q and K sweeps (independent: ReQuant sweeps)")
    parser.add_argument("--radius", type=int, default=2, help="integer search radius (ReQuant candidates)")
    parser.add_argument("--beta", type=float, default=0.3, help="independent: ReQuant beta")
    parser.add_argument("--min-gain-eps", type=float, default=0.2, help="independent: ReQuant min gain eps")
    parser.add_argument("--no-act-order", action="store_true", help="independent: natural column order")
    parser.add_argument("--block", type=int, default=64,
                        help="alternating: columns per statistics block (full objectives: g/H reuse; "
                             "acceptance is set by --acceptance)")
    parser.add_argument("--objective", type=objective_arg, default=DEFAULT_QK_OBJECTIVE,
                        metavar="{" + ",".join(QK_OBJECTIVES) + "}",
                        help="alternating: attention_kl (default) / attention_prob_mse are the full objectives; "
                             "teacher_topk_kl_surrogate and logit are legacy and run only when named")
    parser.add_argument("--acceptance", choices=QK_ACCEPTANCE, default=None,
                        help="full objectives: scalar (default) verifies and commits one code at a time against "
                             "the latest committed state; block commits a whole proposed block on one endpoint check")
    parser.add_argument("--scoring", choices=QK_SCORING, default=None,
                        help="full objectives: cached (default for attention_kl + scalar acceptance) scores "
                             "from per-channel caches; direct recomputes every candidate's logits. Same decisions in FP64; "
                             "near-threshold ones can differ with FP32 projections")
    parser.add_argument("--q-moment-order", type=int, choices=QK_MOMENT_ORDERS, default=None,
                        help="cached scoring: order of the Q central-moment bracket (default 4)")
    parser.add_argument("--qk-min-gain-eps", type=float, default=None,
                        help="full objectives: relative minimum decrease (ReQuant min_gain_eps rule): accept only "
                             "decreases above max(--accept-atol, eps * L_A / (head_dim * in_features)); default 0")
    parser.add_argument("--cache-mb", type=float, default=DEFAULT_QK_CACHE_MB,
                        help="cached scoring: largest packed FP64 pair cache of one channel, MiB")
    parser.add_argument("--topk", type=int, default=None,
                        help="teacher_topk_kl_surrogate only: teacher keys per query (default 32)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="teacher_topk_kl_surrogate only: flatten teacher weights within the top-k "
                             "(inf: uniform; default 1)")
    parser.add_argument("--proj-weight", type=float, default=0.0,
                        help="legacy objectives: projection-preserving weight (relative to the attention curvature)")
    parser.add_argument("--guard", action=argparse.BooleanOptionalAction, default=None,
                        help="alternating: roll back sweeps that raise the calibration attention-output error "
                             "(default: on for the legacy objectives, off for the full ones)")
    parser.add_argument("--tile", type=int, default=32, help="full objectives: query rows per attention tile; all keys")
    parser.add_argument("--max-displacement", type=int, default=None,
                        help="full objectives: maximum code distance from the start (default radius*rounds)")
    parser.add_argument("--proposal-budget", type=int, default=0,
                        help="full objectives: root blocks per side/round (0 = exhaustive)")
    parser.add_argument("--exact-budget", type=int, default=0,
                        help="full objectives: exact candidate checks per side/round, including retries (0 = unlimited)")
    parser.add_argument("--diagnostic-limit", type=int, default=0, help="additional single-code proxy probes per layer")
    parser.add_argument("--near-zero", type=float, default=1e-10, help="mean-loss delta threshold for proxy sign comparisons")
    parser.add_argument("--accept-atol", type=float, default=1e-12,
                        help="absolute minimum mean-loss decrease of an update (equality rejects)")
    parser.add_argument("--calibration-file", default=None, help="saved [n_samples, seq_len] token tensor; identical across arms")
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default="wikitext2")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--max-layers", type=int, default=None, help="refine only the first N layers (smoke runs)")
    parser.add_argument("--mem-poll-ms", type=float, default=2.0, help="MPS peak-memory polling period")
    parser.add_argument("--json", default=None, help="also write the result JSON here")
    args = parser.parse_args(argv)
    if args.mode == "alternating":
        try:  # reject options that do not apply to the objective before loading anything
            resolve_qk_objective(args.objective, topk=args.topk, temperature=args.temperature,
                                 proj_weight=args.proj_weight, guard=args.guard, acceptance=args.acceptance,
                                 scoring=args.scoring, q_moment_order=args.q_moment_order,
                                 min_gain_eps=args.qk_min_gain_eps)
        except ValueError as err:
            parser.error(str(err))
        if not args.cache_mb > 0:
            parser.error("--cache-mb must be > 0")

    settings = QKRefineSettings(
        mode=args.mode, rounds=args.rounds, radius=args.radius, beta=args.beta,
        min_gain_eps=args.min_gain_eps, act_order=not args.no_act_order, block=args.block,
        objective=args.objective, topk=args.topk, temperature=args.temperature, proj_weight=args.proj_weight,
        guard=args.guard, acceptance=args.acceptance, scoring=args.scoring, q_moment_order=args.q_moment_order,
        qk_min_gain_eps=args.qk_min_gain_eps, cache_mb=args.cache_mb,
        tile=args.tile, max_displacement=args.max_displacement, proposal_budget=args.proposal_budget,
        exact_budget=args.exact_budget, diagnostic_limit=args.diagnostic_limit, near_zero=args.near_zero,
        accept_atol=args.accept_atol, calibration_file=args.calibration_file,
        nsamples=args.n_samples, seqlen=args.seq_len, seed=args.seed, dataset=args.dataset,
        dataset_root=args.dataset_root,
    )
    result = refine_checkpoint(
        args.fp_model, args.checkpoint, args.output_dir, settings, args.device,
        log=lambda msg: print(msg, flush=True), mem_poll_s=args.mem_poll_ms / 1e3, max_layers=args.max_layers,
    )
    summary = {k: v for k, v in result.items() if k != "per_layer"}
    print(json.dumps(summary, indent=2), flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    main()
