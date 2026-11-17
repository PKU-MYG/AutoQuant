#!/usr/bin/env python
"""Refine the q/k integer codes of a saved Gated Linear Attention (GLA) checkpoint.

Every mode descends with ReQuant's parallel_greedy strategy: each step applies the
best legal (column, integer step) move of every independent output row at once, a
row stops when its best move no longer passes the acceptance threshold, and a solve
takes at most --rounds * in_features steps.

  --mode independent      original ReQuant Phase-2 objective on q_proj and k_proj
                          separately (--beta, --min-gain-eps), each output row of a
                          projection descending in parallel.
  --mode gla_readout_mse  exact readout-MSE code selection (default): current
                          student K scores Q, current student Q scores K; a move
                          is accepted only when the pre-normalization head-readout
                          MSE falls by more than --tau. The heads' rows of one
                          output channel descend in parallel (over all input
                          columns), the channels of a side one after another.
                          --verify block (default) checks every channel's moves
                          per head with the deployed forward and rolls back
                          failures; --verify code re-scores every greedy step a
                          rounding estimate cannot settle (practical in float64
                          only).
                          --weighting rmsnorm weights every (token, head) by
                          d_v / (||o*||^2 + d_v eps) (mean 1), the first-order
                          weight of an error after the per-head RMSNorm.
                          --order kvq (opt-in) also refines v_proj: K with the
                          current Q and V, then V's codes with the committed keys
                          (--v-block input columns at a time, each block scored on
                          the readout MSE and checked by the deployed forward,
                          the residual carried to the next block), then Q on the
                          state of the committed K and V. Pre-norm metric,
                          --verify block or none.
  --mode independent --order kvq
                          ReQuant on k_proj, v_proj and q_proj, each separately.
  --mode gla_state_surrogate
                          the same solver on J_lambda = <lambda ||S*_t - S_t||_F^2
                          + ||o*_t - o_t||^2> (recurrent-state surrogate): Q
                          moves scored with the current K (readout term; the
                          state does not depend on Q), K moves with the current
                          Q (readout term + the state row they write, teacher
                          state from the teacher's own keys / values / gates).
                          Exactly one of --state-lambda (lambda, every layer and
                          KV head) or --state-eta (lambda_p = eta rho^2
                          <||q*||^2> / d_k per layer and KV head; pre-norm
                          metric only). --verify block checks J (readout +
                          state) per channel; --verify code is not available for
                          this mode.

  --mode gla_exact_postnorm
                          exact selection on the post-RMSNorm loss
                          (docs/specs/GLA_QK_EXACT_POSTNORM_REVISED_EN.md): cyclic
                          coordinate order (--rounds sweeps; sides in --order;
                          output channels; input columns; heads in parallel),
                          every legal stored-weight displacement within --radius
                          scored exactly with the current opposite projection,
                          smallest code on ties, commit only below -tau.
                          Candidates the deployed-arithmetic bound cannot discard
                          are rescored with the deployed forward (--solver-dtype:
                          float32 = the model's arithmetic). --audit runs the
                          lockstep oracle (every legal code through the deployed
                          forward at every visit, compared with the production
                          decision); its time is excluded from refinement_s.
                          --exact-tile-bytes bounds the float64 K tile (default
                          1 GiB). Single process; set
                          CUBLAS_WORKSPACE_CONFIG=:4096:8 on CUDA.

--readout-metric {prenorm,postnorm} (kernel modes) sets how a readout error is
measured. prenorm is the head-readout MSE before the per-head RMSNorm. postnorm is
the first-order error after that norm (affine weight included, output gate
excluded): each (token, head) error is divided by the teacher readout's mean square
and loses its component along the teacher readout, which the norm removes. With
postnorm, the state term divides each state error by the teacher state's energy, so
--state-lambda is dimensionless: 1 weighs one random-probe readout per KV head like
one query head's readout. Default: postnorm for gla_state_surrogate, prenorm for
gla_readout_mse. postnorm excludes --weighting rmsnorm, --verify code and
--state-eta. Every layer reports the calibration post-norm relative error
(calib_postnorm_relative_error_before / _after) for every mode.

--budget PATH (gla_readout_mse / gla_state_surrogate) takes the per-layer q / k code-change
counts of another refinement JSON (e.g. an independent run's gla_qk_refinement.json)
as targets: each side runs one single-side solve per trial threshold and tau is searched
per layer and side until the count matches within --budget-rtol (default 3%).

Data parallel: launch with torchrun (one process per GPU, NCCL), e.g.

  torchrun --standalone --nproc_per_node 4 scripts/refine_gla_checkpoint.py --device cuda ...

Rank r uses cuda:LOCAL_RANK. The global calibration windows (rank 0 builds them)
are split into contiguous shards; every token sum (ReQuant H / dXXT, the GLA
kernel's statistics, block checks and losses, reported MSEs) is summed over ranks,
so all ranks take the single-GPU greedy steps in the single-GPU order. Rank 0 writes
the output; gla_qk_refinement.json gains data_parallel (per-rank runtime and peak
memory, rank_code_mismatches). --device cpu under torchrun uses gloo (tests).
--solver-dtype float64 (kernel modes) makes single- vs multi-GPU checks exact up to
float64 summation order.

Kernel modes keep each channel's statistics and greedy solve on the GPU. On CUDA the
solve is one Triton launch per channel; every rank solves the same reduced problem
itself, and no rank's result is broadcast. --greedy-backend {auto,triton,torch} chooses
where the solve runs (auto: Triton on CUDA, torch elsewhere). Every backend takes the
same decisions bit for bit: running a layer with --greedy-backend torch and then with
triton must give identical checkpoints. The first Triton solve of each problem shape is
also compared with torch at run time; on a mismatch, auto warns and uses torch
(greedy_backend / greedy_backend_notes in the JSON).

The checkpoint must come from ``scripts/run_quantization.py --disk-layerwise``
(``quantizers.pt`` holds the fixed scales / zero-points). Output: the same
checkpoint format with refined q/k weights and ``gla_qk_refinement.json``
(settings, strategy, source / output hashes, calibration-token hash, refinement
time with per-side statistics / greedy steps / refresh / verification, peak memory,
per-layer calibration readout / post-norm / state errors, moves and kernel statistics).

  python scripts/refine_gla_checkpoint.py --mode gla_readout_mse \\
      --fp-model /path/to/gla-fp --checkpoint /path/to/gla-gptq-w3 --output-dir /path/to/out \\
      --dataset wikitext2 --dataset-root /path/to/datasets --device mps
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auto_quant.calibration.gla_refinement import (  # noqa: E402
    GLA_REFINE_MODES,
    GLA_WEIGHTINGS,
    GLARefineSettings,
    refine_gla_checkpoint,
)
from auto_quant.kernels.gla_greedy import GREEDY_BACKENDS  # noqa: E402
from auto_quant.kernels.gla_readout import (  # noqa: E402
    GLA_ORDERS,
    GLA_READOUT_METRICS,
    GLA_V_ORDERS,
    GLA_VERIFY,
)
from auto_quant.utils.distributed import (  # noqa: E402
    DPContext,
    cleanup_distributed,
    init_distributed,
    is_torchrun,
)


def _data_parallel(device: str):
    """``(dpc, this rank's device)``: a process group under torchrun, ``(None, device)`` otherwise."""
    if not is_torchrun():
        return None, device
    kind = torch.device(device).type
    if kind == "cuda":
        _, _, local_rank = init_distributed()  # NCCL (AUTOQUANT_DIST_BACKEND), one GPU per local rank
        return DPContext.current(), f"cuda:{local_rank}"
    if kind == "cpu":
        import torch.distributed as dist

        if not dist.is_initialized():
            dist.init_process_group("gloo")
        return DPContext.current(), "cpu"
    raise SystemExit(f"data parallel runs need --device cuda (one GPU per rank) or cpu (gloo); got {device!r}")


def main():
    defaults = GLARefineSettings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=GLA_REFINE_MODES, default=defaults.mode)
    parser.add_argument("--fp-model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--radius", type=int, default=defaults.radius)
    parser.add_argument("--rounds", type=int, default=defaults.rounds,
                        help="ReQuant num_sweeps: at most rounds * in_features greedy steps per projection "
                             "(independent) or per output channel (kernel modes)")
    parser.add_argument("--beta", type=float, default=defaults.beta, help="independent: activation-mismatch weight")
    parser.add_argument("--min-gain-eps", type=float, default=defaults.min_gain_eps,
                        help="independent: relative acceptance threshold")
    parser.add_argument("--order", choices=(*GLA_ORDERS, *GLA_V_ORDERS), default=defaults.order,
                        help="qk / kq: q_proj and k_proj (kernel side order); kvq (independent / gla_readout_mse): "
                             "also v_proj, the kernel running K, then V, then Q")
    parser.add_argument("--v-block", type=int, default=defaults.v_block,
                        help="gla_readout_mse --order kvq: input columns per V-stage block")
    parser.add_argument("--tau", type=float, default=defaults.tau,
                        help="minimum decrease of the kernel objective per move (readout MSE, or J for "
                             "gla_state_surrogate; mean units)")
    parser.add_argument("--verify", choices=GLA_VERIFY, default=defaults.verify)
    parser.add_argument("--bound-factor", type=float, default=defaults.bound_factor)
    parser.add_argument("--chunk", type=int, default=defaults.chunk)
    parser.add_argument("--weighting", choices=GLA_WEIGHTINGS, default=defaults.weighting,
                        help="gla_readout_mse loss weights: none (Eq. 1) or rmsnorm (first-order post-norm weights)")
    parser.add_argument("--state-lambda", type=float, default=None,
                        help="gla_state_surrogate: state weight lambda of J_lambda (same for every layer and KV head; "
                             "dimensionless with --readout-metric postnorm)")
    parser.add_argument("--state-eta", type=float, default=None,
                        help="gla_state_surrogate with --readout-metric prenorm: lambda_p = eta rho^2 <||q*||^2> / d_k "
                             "per layer and KV head instead")
    parser.add_argument("--readout-metric", choices=GLA_READOUT_METRICS, default=None,
                        help="kernel modes: prenorm (head-readout MSE) or postnorm (first-order per-head RMSNorm "
                             "error, normalized state term); default postnorm for gla_state_surrogate, prenorm for "
                             "gla_readout_mse")
    parser.add_argument("--budget", default=None,
                        help="refinement JSON whose per-layer code_changes are the q / k code-change targets")
    parser.add_argument("--budget-rtol", type=float, default=defaults.budget_rtol)
    parser.add_argument("--budget-max-trials", type=int, default=defaults.budget_max_trials)
    parser.add_argument("--solver-dtype", choices=("float32", "float64"), default=defaults.solver_dtype,
                        help="kernel modes: working precision (float64 for exact 1-GPU vs N-GPU checks); "
                             "gla_exact_postnorm: the deployed arithmetic (float32 = the model)")
    parser.add_argument("--audit", action="store_true",
                        help="gla_exact_postnorm: lockstep audit oracle at every visit (excluded from refinement_s)")
    parser.add_argument("--exact-tile-bytes", type=int, default=defaults.exact_tile_bytes,
                        help="gla_exact_postnorm: float64 working-set budget of one K tile in bytes")
    parser.add_argument("--greedy-backend", choices=GREEDY_BACKENDS, default=defaults.greedy_backend,
                        help="kernel modes: greedy solve on Triton (CUDA) or torch; identical decisions")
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
        order=args.order, v_block=args.v_block, tau=args.tau, verify=args.verify, bound_factor=args.bound_factor, chunk=args.chunk,
        weighting=args.weighting, budget=args.budget, budget_rtol=args.budget_rtol,
        state_lambda=args.state_lambda, state_eta=args.state_eta, readout_metric=args.readout_metric,
        solver_dtype=args.solver_dtype,
        greedy_backend=args.greedy_backend,
        budget_max_trials=args.budget_max_trials, nsamples=args.n_samples, seqlen=args.seq_len, seed=args.seed, dataset=args.dataset,
        dataset_root=args.dataset_root, calibration_file=args.calibration_file,
        exact_audit=args.audit, exact_tile_bytes=args.exact_tile_bytes,
    )
    dpc, device = _data_parallel(args.device)
    try:
        result = refine_gla_checkpoint(args.fp_model, args.checkpoint, args.output_dir, settings, device,
                                       log=lambda m: print(m, flush=True), mem_poll_s=args.mem_poll_ms / 1e3,
                                       max_layers=args.max_layers, dpc=dpc)
        if dpc is None or dpc.is_main:
            _report(args, result)
    finally:
        if dpc is not None:
            cleanup_distributed()


def _report(args, result) -> None:
    summary = {k: result[k] for k in ("mode", "strategy", "readout_metric", "refinement_s", "refinement_breakdown_s",
                                      "end_to_end_s", "peak_allocated_bytes", "source_sha256", "calibration_sha256")}
    summary["order"] = result["settings"]["order"]
    summary["code_changes"] = {s: sum(layer["code_changes"][s] for layer in result["per_layer"])
                               for s in result["per_layer"][0]["code_changes"]}
    backends = {layer["kernel"].get("greedy_backend") for layer in result["per_layer"] if "kernel" in layer}
    if backends - {None}:  # kernel modes: where the greedy solve ran (notes explain a fallback to torch)
        summary["greedy_backend"] = "+".join(sorted(backends - {None}, reverse=True))
        notes = sorted({n for layer in result["per_layer"] for n in layer["kernel"].get("greedy_backend_notes", ())})
        if notes:
            summary["greedy_backend_notes"] = notes
    for key in ("calib_state_mse", "calib_state_relative_error", "calib_postnorm_relative_error"):
        for when in ("before", "after"):
            summary[f"{key}_{when}_mean_over_layers"] = (
                sum(layer[f"{key}_{when}"] for layer in result["per_layer"]) / len(result["per_layer"]))
    summary["output_sha256"] = result.get("output_sha256")
    if result.get("exact_summary") is not None:
        ex = result["exact_summary"]
        summary["audit_s"] = result.get("audit_s")
        summary["exact"] = dict(
            mean_rescored_per_visit={s: ex["stats"][s]["mean_rescored_per_visit"] for s in "qk"}
            | {"overall": ex["overall"]["mean_rescored_per_visit"]},
            visits={s: ex["stats"][s]["visits"] for s in "qk"} | {"overall": ex["overall"]["visits"]},
            audit={k: ex["audit"][k] for k in ("enabled", "visits", "mismatches", "decision_mismatches",
                                               "code_mismatches", "first_mismatch", "incumbent_loss_mismatches",
                                               "oracle_forwards")})
    dp = result["data_parallel"]
    summary["data_parallel"] = {k: dp[k] for k in ("world_size", "backend", "max_refinement_s", "max_end_to_end_s",
                                                   "max_wall_s", "max_peak_allocated_bytes", "max_peak_reserved_bytes",
                                                   "rank_code_mismatches")}
    if args.result_json:
        with open(args.result_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
