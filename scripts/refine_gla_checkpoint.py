#!/usr/bin/env python
"""Refine the q/k integer codes of a saved Gated Linear Attention (GLA) checkpoint.

  --mode independent      original ReQuant Phase-2 on q_proj and k_proj separately
                          (--rounds sweeps, --beta, --min-gain-eps, act order)
  --mode gla_readout_mse  one sweep of exact readout-MSE code selection
                          (default): current student K scores Q, current student
                          Q scores K; a code moves only when the pre-normalization
                          head-readout MSE falls by more than --tau.
                          --verify block (default) checks every block per head
                          with the deployed forward and rolls back failures;
                          --verify code re-scores every visit a rounding estimate
                          cannot settle (practical in float64 only); --audit N
                          compares N model dL per side and layer with the deployed
                          forward; --compare scores ReQuant's objective at every
                          visit from the same state (matched-trace disagreement).
                          --weighting rmsnorm weights every (token, head) by
                          d_v / (||o*||^2 + d_v eps) (mean 1), the first-order
                          weight of an error after the per-head RMSNorm.
  --mode gla_state_surrogate
                          the same sweep on J_lambda = <lambda ||S*_t - S_t||_F^2
                          + ||o*_t - o_t||^2> (recurrent-state surrogate): Q
                          moves scored with the current K (readout term; the
                          state does not depend on Q), K moves with the current
                          Q (readout term + the state row they write, teacher
                          state from the teacher's own keys / values / gates).
                          Exactly one of --state-lambda (lambda, every layer and
                          KV head) or --state-eta (lambda_p = eta rho^2
                          <||q*||^2> / d_k per layer and KV head). --verify block
                          checks J (readout + state) per block; --verify code and
                          --audit are not available for this mode.
  --mode requant_sweep    ReQuant's per-projection objective (as independent) as one
                          sweep in gla_readout_mse's coordinate order, same candidates
                          and stored-weight displacements (matched-budget reference).

--budget PATH (gla_readout_mse / gla_state_surrogate / requant_sweep) takes the per-layer q / k code-change
counts of another refinement JSON (e.g. a requant_sweep run's gla_qk_refinement.json)
as targets: each side runs one sweep per trial threshold and tau is searched per layer
and side until the count matches within --budget-rtol (default 3%).

The checkpoint must come from ``scripts/run_quantization.py --disk-layerwise``
(``quantizers.pt`` holds the fixed scales / zero-points). Output: the same
checkpoint format with refined q/k weights and ``gla_qk_refinement.json``
(settings, source / output hashes, calibration-token hash, refinement time with
per-side construction / visit / refresh / verification, peak memory, per-layer
calibration readout MSE and moves).

  python scripts/refine_gla_checkpoint.py --mode gla_readout_mse \\
      --fp-model /path/to/gla-fp --checkpoint /path/to/gla-gptq-w3 --output-dir /path/to/out \\
      --dataset wikitext2 --dataset-root /path/to/datasets --device mps
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.calibration.gla_refinement import (  # noqa: E402
    GLA_REFINE_MODES,
    GLA_WEIGHTINGS,
    GLARefineSettings,
    refine_gla_checkpoint,
)
from auto_quant.kernels.gla_readout import GLA_ORDERS, GLA_VERIFY  # noqa: E402


def main():
    defaults = GLARefineSettings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=GLA_REFINE_MODES, default=defaults.mode)
    parser.add_argument("--fp-model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--radius", type=int, default=defaults.radius)
    parser.add_argument("--rounds", type=int, default=defaults.rounds, help="independent: ReQuant sweeps")
    parser.add_argument("--beta", type=float, default=defaults.beta)
    parser.add_argument("--min-gain-eps", type=float, default=defaults.min_gain_eps)
    parser.add_argument("--no-act-order", dest="act_order", action="store_false")
    parser.add_argument("--block", type=int, default=defaults.block)
    parser.add_argument("--order", choices=GLA_ORDERS, default=defaults.order)
    parser.add_argument("--tau", type=float, default=defaults.tau, help="minimum decrease of the sweep objective per move (readout MSE, or J for gla_state_surrogate; "
                             "mean units)")
    parser.add_argument("--verify", choices=GLA_VERIFY, default=defaults.verify)
    parser.add_argument("--bound-factor", type=float, default=defaults.bound_factor)
    parser.add_argument("--chunk", type=int, default=defaults.chunk)
    parser.add_argument("--audit", type=int, default=defaults.audit)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--weighting", choices=GLA_WEIGHTINGS, default=defaults.weighting,
                        help="gla_readout_mse loss weights: none (Eq. 1) or rmsnorm (first-order post-norm weights)")
    parser.add_argument("--state-lambda", type=float, default=None,
                        help="gla_state_surrogate: state weight lambda of J_lambda (same for every layer and KV head)")
    parser.add_argument("--state-eta", type=float, default=None,
                        help="gla_state_surrogate: lambda_p = eta rho^2 <||q*||^2> / d_k per layer and KV head instead")
    parser.add_argument("--budget", default=None,
                        help="refinement JSON whose per-layer code_changes are the q / k code-change targets")
    parser.add_argument("--budget-rtol", type=float, default=defaults.budget_rtol)
    parser.add_argument("--budget-max-trials", type=int, default=defaults.budget_max_trials)
    parser.add_argument("--n-samples", type=int, default=defaults.nsamples)
    parser.add_argument("--seq-len", type=int, default=defaults.seqlen)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--calibration-file", default=None, help="frozen [n_samples, seq_len] calibration tokens")
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--mem-poll-ms", type=float, default=2.0)
    parser.add_argument("--result-json", default=None,
                        help="also write the full result (per-layer records) here; useful without --output-dir")
    args = parser.parse_args()

    settings = GLARefineSettings(
        mode=args.mode, radius=args.radius, rounds=args.rounds, beta=args.beta, min_gain_eps=args.min_gain_eps,
        act_order=args.act_order, block=args.block, order=args.order, tau=args.tau, verify=args.verify,
        bound_factor=args.bound_factor, chunk=args.chunk, audit=args.audit, compare=args.compare,
        weighting=args.weighting, budget=args.budget, budget_rtol=args.budget_rtol,
        state_lambda=args.state_lambda, state_eta=args.state_eta,
        budget_max_trials=args.budget_max_trials, nsamples=args.n_samples, seqlen=args.seq_len, seed=args.seed, dataset=args.dataset,
        dataset_root=args.dataset_root, calibration_file=args.calibration_file,
    )
    result = refine_gla_checkpoint(args.fp_model, args.checkpoint, args.output_dir, settings, args.device,
                                   log=lambda m: print(m, flush=True), mem_poll_s=args.mem_poll_ms / 1e3,
                                   max_layers=args.max_layers)
    summary = {k: result[k] for k in ("mode", "refinement_s", "refinement_breakdown_s", "end_to_end_s",
                                      "peak_allocated_bytes", "source_sha256", "calibration_sha256")}
    summary["code_changes"] = {s: sum(layer["code_changes"][s] for layer in result["per_layer"]) for s in "qk"}
    for when in ("before", "after"):
        summary[f"calib_state_mse_{when}_mean_over_layers"] = (
            sum(layer[f"calib_state_mse_{when}"] for layer in result["per_layer"]) / len(result["per_layer"]))
    summary["output_sha256"] = result.get("output_sha256")
    if args.result_json:
        with open(args.result_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
