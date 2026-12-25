"""Run AutoQuant post-training quantization.

Default backend runs block-wise multi-GPU offload::

    python scripts/run_quantization.py \\
        --pretrained-model /path/to/model \\
        --quantized-model-dir ./outputs/my-model-w4 \\
        --device-map 0,1,2,3 \\
        --low-gpu-mem-usage

Use ``--backend standalone`` for the single-process ``AutoQuant`` driver.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


_NON_MAIN_LOG_FH = None


def _redirect_non_main_rank_output_early() -> None:
    """Keep torchrun terminal logs readable by hiding duplicate non-rank0 output.

    This must run before importing torch/transformers because those imports can
    emit warnings/progress from every rank.  Non-main rank output is
    redirected to per-rank files instead of being discarded, so failures can
    still be inspected when needed.
    """
    global _NON_MAIN_LOG_FH
    if os.environ.get("AUTOQUANT_SHOW_ALL_RANK_LOGS", "").strip().lower() in {"1", "true", "yes", "on"}:
        return
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world <= 1 or rank == 0:
        return

    log_dir = Path(os.environ.get("AUTOQUANT_RANK_LOG_DIR", "/tmp"))
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        _NON_MAIN_LOG_FH = open(log_dir / f"autoquant_rank{rank}.log", "a", buffering=1)
        os.dup2(_NON_MAIN_LOG_FH.fileno(), sys.stdout.fileno())
        os.dup2(_NON_MAIN_LOG_FH.fileno(), sys.stderr.fileno())
    except Exception:
        # Last resort: do not break quantization just because log redirection
        # failed. The run will keep the old noisy behavior.
        _NON_MAIN_LOG_FH = None


_redirect_non_main_rank_output_early()

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from auto_quant.calibration.data import (
    build_calibration_batches,
    get_calibration_batches,
    resolve_tokens_cache_path,
)
from auto_quant.config import (
    REMOVED_REQUANT_OPTIONS,
    REQUANT_COMPENSATION,
    parse_calib_act_quant,
    resolve_requant_policy,
    resolve_requant_selector,
)


class _RotateAction(argparse.BooleanOptionalAction):
    """``--rotate`` / ``--no-rotate``: remembers that the rotation was asked for, not only on by default."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        namespace.rotation_required = bool(getattr(namespace, self.dest))


#: Command-line spellings of the removed ``quant.requant`` options.
_REMOVED_CLI_OPTIONS = {
    "--requant-beta": "beta",
    "--requant-rtn-calibration-schedule": "rtn_calibration_schedule",
}


def _reject_removed_options(parser: argparse.ArgumentParser, argv) -> None:
    """Exit with what replaced an option that no longer exists (never ignore it)."""
    for token in argv:
        option = token.split("=", 1)[0]
        if option in _REMOVED_CLI_OPTIONS:
            parser.error(f"{option}: {REMOVED_REQUANT_OPTIONS[_REMOVED_CLI_OPTIONS[option]]}.")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AutoQuant PTQ on a causal LM.")
    parser.add_argument(
        "--pretrained-model",
        type=str,
        required=True,
        help="Path to the unquantized HF model directory.",
    )
    parser.add_argument(
        "--quantized-model-dir",
        type=str,
        required=True,
        help="Output directory for the quantized model and run summary.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="standalone",
        choices=("standalone",),
        help="In-tree AutoQuant driver.",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="gptq",
        choices=("rtn", "gptq", "gptaq"),
        help="Phase-1 quantization algorithm.",
    )
    parser.add_argument("--bits", type=int, default=4, help="Weight bit width.")
    parser.add_argument("--group-size", type=int, default=-1, help="Per-channel when -1.")
    parser.add_argument(
        "--w-asym",
        action="store_true",
        help="Use asymmetric weight quantization.",
    )
    parser.add_argument(
        "--act-order",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Use GPTQ activation-order column sorting.",
    )
    parser.add_argument(
        "--clip-scale-search",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Enable clip-based per-channel scale search when fitting "
        "weight scale/zero-point (phase-1).",
    )
    parser.add_argument(
        "--clip-scale-search-chunk",
        type=int,
        default=None,
        help="Candidates per batched clip-grid step (YAML: "
        "quant.clip_scale_search_chunk; default 16). Native dtype; bit-exact "
        "with serial nested search.",
    )
    parser.add_argument(
        "--clip-scale-search-dtype",
        choices=("weight", "float32"),
        default="weight",
        help="Dtype the clip search compares candidate errors in. 'weight' (default): the "
        "weight's own; bfloat16 sums tie candidates closer than 0.4%%. 'float32': the same "
        "candidate scales, compared in float32 (changes the RTN grid of bfloat16 weights).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=128,
        help="Number of calibration windows.",
    )
    parser.add_argument("--seq-len", type=int, default=2048, help="Calibration sequence length.")
    parser.add_argument(
        "--device-map",
        type=str,
        default="0",
        help="Device map: GPU index, comma list (e.g. 0,1,2,3), or 'auto'. "
        "Indices are relative to CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--low-gpu-mem-usage",
        action="store_true",
        help="Enable block-wise GPU offload (recommended for large models).",
    )
    parser.add_argument(
        "--disk-layerwise",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Stream blocks from disk (meta skeleton; hydrate each block from the "
        "source safetensors right before quantization, save it to an incremental "
        "per-layer checkpoint right after, release it, and assemble the final HF "
        "checkpoint at the end). Keeps CPU memory at a few GB regardless of "
        "model size. Compatible with Hadamard --rotate via streaming "
        "rotate-on-hydrate.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="[disk-layerwise only] Resume an interrupted run from this run "
        "directory: reuse its layers/ checkpoints, restart at the first "
        "unfinished block, and reload activations from activations/ instead of "
        "re-capturing from block 0. Usually the same path as "
        "--quantized-model-dir.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="[standalone only] Single device, e.g. cuda:0.",
    )
    parser.add_argument(
        "--acts-device",
        type=str,
        default="auto",
        help="Device for streamed calibration activations (inps/fp_inps) and "
        "FPInputsCache: auto|cpu|cuda|gpu|cuda:N. auto keeps multi-GPU on CPU.",
    )
    parser.add_argument(
        "--hessian-device",
        type=str,
        default="auto",
        help="Device for H/dXXT accumulation and Cholesky/P: auto|cpu|cuda|gpu. "
        "auto uses the size heuristic (and GPTQ_HESSIAN_* env).",
    )
    parser.add_argument(
        "--expert-parallel-solve",
        type=str,
        default="false",
        help="Shard RTN/ReQuant linears and GPTQ/GPTAQ sequential groups across "
        "torchrun ranks by expert id: false|true|auto. auto/true enable when "
        "world_size>1.",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Calibration batch size.")
    parser.add_argument("--seed", type=int, default=0, help="Calibration and rotation seed.")
    parser.add_argument("--format", type=str, default="auto_quant", help="Export format.")
    parser.add_argument(
        "--rotate",
        default=True,
        action=_RotateAction,
        help="Rotate the weights with Hadamard matrices before quantization (on by default; "
        "--no-rotate for ablations). A model without a supported rotation is quantized unrotated "
        "with a warning, or refused if --rotate is given.",
    )
    parser.add_argument(
        "--rotation-scheme",
        default="auto",
        choices=("auto", "global", "local"),
        help="With --rotate (QuaRot), where the rotations act. 'global': the residual stream, folded "
        "into the weights. 'local': the inputs of the quantized linears, with online Hadamard "
        "transforms the checkpoint needs at inference. 'auto' (default): local for models with "
        "hyper-connections (Qwen4), whose stream has no rotation, global for all others.",
    )
    parser.add_argument(
        "--rotation-sites",
        default="auto",
        help="[rotation-scheme local] Comma-separated inputs to transform: branch_input, "
        "attention_output, down_input, branch_output. 'auto': the first three.",
    )
    parser.add_argument(
        "--rotation-equalize",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="[rotation-scheme local] Balance features against the weights that read them before each "
        "transform, on the original model's activations; --no-rotation-equalize: random signs.",
    )
    parser.add_argument(
        "--rotation-center",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="[rotation-scheme local] Subtract the original model's mean activation before each transform "
        "and add its effect as a constant bias.",
    )
    parser.add_argument(
        "--rotation-windows",
        type=int,
        default=32,
        help="[rotation-scheme local] Calibration windows --rotation-equalize and --rotation-center measure.",
    )
    parser.add_argument(
        "--rotation-state",
        type=str,
        default=None,
        help="[rotation-scheme local] Reuse the transforms of an earlier run (its "
        "online_rotation.safetensors) instead of measuring them.",
    )
    parser.add_argument(
        "--rotation-mode",
        type=str,
        default="quarot",
        choices=("quarot", "spinquant"),
        help="With --rotate, choose the rotation backend: 'quarot' (QuaRot, "
        "default) or 'spinquant'.",
    )
    parser.add_argument(
        "--online-compensation",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="R4 of QuaRot: a Hadamard matrix in front of every down_proj, half in the weight, half an online "
        "transform of its input. On by default with --rotation-mode quarot (--no-online-compensation for "
        "ablations), off with spinquant.",
    )
    parser.add_argument(
        "--cross-head-hadamard",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="[rotation-mode quarot] A Hadamard matrix across the attention heads in front of the output "
        "projection, half in the weight, half online (on by default).",
    )
    parser.add_argument(
        "--qk-hadamard",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="[rotation-mode quarot] R3: with --k-bits < 16, rotate queries and keys behind the position "
        "embedding before the keys are quantized (on by default).",
    )
    parser.add_argument(
        "--optimized-rotation-path",
        type=str,
        default=None,
        help="Path to a fixed R1/R2 rotation checkpoint.",
    )
    parser.add_argument(
        "--tie-gating",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="For a model with tied embeddings, keep them tied and leave R1 out. By default lm_head gets a weight of "
        "its own and the whole rotation is applied.",
    )
    parser.add_argument(
        "--spinquant-r1",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="[rotation-mode spinquant] Apply R1 residual/hidden rotation (offline-fused).",
    )
    parser.add_argument(
        "--spinquant-r2",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="[rotation-mode spinquant] Apply R2 head-dim rotation on v/o (offline-fused).",
    )
    parser.add_argument(
        "--spinquant-r3",
        action="store_true",
        help="[rotation-mode spinquant] Apply R3 online Q/K post-RoPE rotation (registers hooks).",
    )
    parser.add_argument(
        "--spinquant-r4",
        action="store_true",
        help="[rotation-mode spinquant] Apply R4 online down_proj-input rotation (registers hooks).",
    )
    parser.add_argument(
        "--spinquant-online-r1",
        action="store_true",
        help="[rotation-mode spinquant] Use online (hooked) R1 instead of offline-fused R1. "
        "Online R1 is NOT serialized by save_pretrained.",
    )
    parser.add_argument(
        "--spinquant-train",
        action="store_true",
        help="[rotation-mode spinquant] Learn R1/R2 with Cayley SGD before quantization "
        "(requires calibration data). Prefer scripts/optimize_spinquant_rotation.py "
        "then --optimized-rotation-path for production.",
    )
    parser.add_argument(
        "--spinquant-train-iters",
        type=int,
        default=200,
        help="[rotation-mode spinquant] Cayley training iterations.",
    )
    parser.add_argument(
        "--spinquant-train-lr",
        type=float,
        default=1e-4,
        help="[rotation-mode spinquant] SGDG learning rate for trainable rotations.",
    )
    parser.add_argument(
        "--awq",
        action="store_true",
        help="Prepend an AWQ activation-aware smoothing preprocessor before the "
        "GPTQ-family block quantizer (composes [AWQ, GPTQ-family]).",
    )
    parser.add_argument(
        "--awq-duo-scaling",
        type=str,
        default="true",
        choices=("true", "false", "both"),
        help="AWQ scaling search mode: 'true' (duo), 'false' (activation-only), or 'both'.",
    )
    parser.add_argument("--awq-n-grid", type=int, default=20, help="AWQ scaling-ratio grid-search points.")
    parser.add_argument("--requant", action="store_true", help="Enable ReQuant phase-2 refinement.")
    parser.add_argument(
        "--a-bits",
        type=int,
        default=16,
        help="Activation bits (16 = off). Evaluation runs at this bit-width. With --requant "
        "and <16 the quantized calibration stream is activation-quantized as well "
        "(see --requant-calib-act-quant).",
    )
    parser.add_argument(
        "--a-asym",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Asymmetric activation quantization (default); --no-a-asym selects symmetric ranges.",
    )
    parser.add_argument("--a-clip-ratio", type=float, default=0.9)
    parser.add_argument(
        "--a-groupsize",
        type=int,
        default=None,
        help="Activation quantization range: -1 (default) one range per token; N > 0 one range "
        "per token and group of N consecutive features (YAML: quant.a_groupsize).",
    )
    parser.add_argument(
        "--k-bits",
        type=int,
        default=None,
        help="Bits of the keys in the K cache (default 16 = off; YAML: quant.k_bits). Used like --a-bits: in the "
        "evaluation and, with --requant, on the quantized calibration stream. Values are not quantized.",
    )
    parser.add_argument(
        "--k-asym",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Asymmetric ranges for the keys (default: symmetric).",
    )
    parser.add_argument("--k-clip-ratio", type=float, default=None, help="Clip ratio of the key ranges (default 1.0).")
    parser.add_argument(
        "--k-groupsize",
        type=int,
        default=None,
        help="Key quantization range: -1 (default) one range per token over all heads; the size of a head for one "
        "range per head.",
    )
    parser.add_argument(
        "--damp-percent",
        type=float,
        default=None,
        help="GPTQ / GPTAQ Hessian damping as a fraction of mean(diag(H)) (YAML: "
        "quant.damp_percent; default 0.01).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="GPTQ / GPTAQ error-feedback column block size (YAML: quant.block_size; default 128).",
    )
    parser.add_argument(
        "--static-groups",
        default=None,
        action=argparse.BooleanOptionalAction,
        help="Fit every group's weight grid before the GPTQ / GPTAQ loop (YAML: "
        "quant.static_groups; default off).",
    )
    parser.add_argument(
        "--ignore-layers",
        nargs="*",
        default=None,
        metavar="SUBSTRING",
        help="Module-name substrings kept in full precision (YAML: quant.ignore_layers). Given "
        "without a value it clears a preset's list.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.25,
        help="GPTAQ phase-1 correction strength (phase 1 only).",
    )
    parser.add_argument("--requant-sweeps", type=int, default=4)
    parser.add_argument("--requant-candidates", type=int, default=2)
    parser.add_argument(
        "--requant-mismatch",
        choices=("paired", "none"),
        default="paired",
        help="Reference of ReQuant's phase-2 objective, the same for RTN, GPTQ and GPTAQ. "
        "'paired' (default): dense linears and the shared expert are scored against the "
        "full-precision reference stream on fresh quantized-stream inputs: a projection "
        "inside a branch against its paired output W X, a projection that writes the "
        "residual stream (attention output, MLP down, shared-expert down) against the "
        "reference residual sum minus what the quantized stream already carries. Routed MoE "
        "experts stay H-only (their token sets differ between the streams). 'none': H-only "
        "everywhere (target W U).",
    )
    parser.add_argument(
        "--requant-calib-act-quant",
        choices=("auto", "on", "off"),
        default="auto",
        help="Activation fake-quant on the quantized calibration stream of a --requant run "
        "with --a-bits or --k-bits < 16. auto/on: calibrate on the deployed (quantized) activations; "
        "off: calibrate on unquantized activations. The full-precision reference stream is "
        "never activation-quantized; evaluation always uses --a-bits and --k-bits.",
    )
    parser.add_argument(
        "--requant-min-gain-eps",
        type=float,
        default=0.2,
        help="Relative acceptance margin of phase 2: a move must gain more than this fraction "
        "of loss / in_features (see --requant-threshold). 0 accepts every strict decrease.",
    )
    parser.add_argument(
        "--requant-compensation",
        type=float,
        default=REQUANT_COMPENSATION,
        help="Share gamma of the mismatch a paired solve compensates, in [0, 1]: it fits W D + gamma (T - W D). "
        "1: the full reference target; 0: weighted H with zero cross term. Also the coefficient of the "
        "directional step of --requant-dir-comp. Default: %(default)s; other values are experimental.",
    )
    parser.add_argument(
        "--requant-residual-compensation",
        type=float,
        default=None,
        metavar="BETA",
        help="Share beta of the incoming stream error that a projection writing the residual stream compensates, in "
        "[0, 1]: it fits W D + gamma (its own mismatch) + beta (the error of what its output is added to). Every other "
        "projection only has the first part. Default: the same share as --requant-compensation; other values are "
        "experimental.",
    )
    parser.add_argument(
        "--requant-compensation-bound",
        choices=("none", "local"),
        default="none",
        help="Experimental. 'local': a paired row compensates a_i = min(1, sqrt(E0_i / K_i)) of "
        "its mismatch (E0 its local quantization error, K its compensated mismatch energy), so "
        "that energy never exceeds E0. Needs --requant-strategy parallel_greedy.",
    )
    parser.add_argument(
        "--requant-token-weight",
        choices=(
            "none", "rmsnorm", "rms", "radial", "rmsnorm_radial", "rms_radial",
            "rmsnorm_sym", "rms_sym", "rmsnorm_sym_radial", "rms_sym_radial", "mismatch",
            "norm_residual", "norm_residual_sym",
        ),
        default="none",
        help="Experimental. Token weights of the Phase-2 statistics of residual-stream writers: "
        "'rmsnorm' b / (b + r_t^2), 'rms' b / r_t^2, r_t^2 the mean square of the reference "
        "residual sum at the token and b its calibration-wide median. 'radial' (alone or as a "
        "suffix) removes from the mismatch of a residual-target solve its component along the "
        "reference residual sum, which the next RMSNorm divides away. The '*_sym' weights use "
        "max(r_t^2, rhat_t^2), rhat_t the quantized stream's value of the same sum under the "
        "original weight. 'mismatch' is b / (b + m_t^2), m_t^2 the mean square of the residual-sum "
        "mismatch of the token (one Cauchy reweighting step with scale b).",
    )
    parser.add_argument(
        "--requant-reference-scope",
        choices=("default", "paired", "writers", "writers_stream", "stream_and_readers"),
        default="default",
        help="Which Phase-2 solves read the reference stream. 'default': the complete objective, residual writers "
        "against the reference residual sum and every other projection against its paired output, for RTN, GPTQ and "
        "GPTAQ alike. 'paired': the writers against their paired output as well (the former default of GPTQ and GPTAQ; "
        "continues their checkpoints). The others are experimental. 'writers_stream': a "
        "residual-stream writer is solved against its own output on the quantized input plus the "
        "incoming stream error, every other projection against shared inputs (no paired-input "
        "term anywhere). 'writers': the writers keep the full reference residual sum, every other "
        "projection is shared-input. 'stream_and_readers': the writers as in 'writers_stream', "
        "every other projection against its paired input. Needs --requant-mismatch paired.",
    )
    parser.add_argument(
        "--requant-reader-weight",
        choices=("none", "mismatch", "energy_ratio"),
        default="none",
        help="Experimental. Token weights of the paired-input statistics of the projections that "
        "read the residual stream (attention q/k/v, MLP gate/up): 'mismatch' is b / (b + m_t^2), "
        "m_t^2 the mean square of the difference of the two streams' states at the branch input "
        "and b the calibration-wide median token energy of the reference state there; "
        "'energy_ratio' is min(e_t, ehat_t) / max(e_t, ehat_t), the ratio of the two streams' "
        "token energies at the branch input. Needs --requant-mismatch paired.",
    )
    parser.add_argument(
        "--requant-dir-comp",
        choices=("none", "gate", "gate_up"),
        default="none",
        help="Experimental, RTN + ReQuant. Refine the gate ('gate') or the gate and up ('gate_up') features of a SwiGLU "
        "MLP along the direction in which they change the next RMSNorm's output, starting from an H-only block.",
    )
    parser.add_argument(
        "--requant-dir-comp-robust",
        choices=("none", "mean", "rms", "median_pos", "mismatch"),
        default="none",
        help="Experimental. Robust token weights b / (b + ell_t) of --requant-dir-comp; names the scale b.",
    )
    parser.add_argument("--requant-dir-comp-top-features", type=int, default=32,
                        help="Intermediate features refined per block.")
    parser.add_argument("--requant-dir-comp-chunk-features", type=int, default=8,
                        help="Features whose statistics are held at once.")
    parser.add_argument("--requant-dir-comp-rounds", type=int, default=1, help="Gate / up rounds of 'gate_up'.")
    parser.add_argument(
        "--requant-dir-comp-refresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refresh block residual y_0 between feature chunks in direction-aware compensation.",
    )
    parser.add_argument(
        "--requant-cross-layer-val",
        choices=("none", "dir_comp", "existing"),
        default="none",
        help="Experimental, RTN + ReQuant, not with --disk-layerwise. Keep, per block, the candidate with the smallest "
        "error after the next block on the windows of --requant-cross-layer-val-tokens: H-only against "
        "--requant-dir-comp ('dir_comp') or against the paired objective ('existing').",
    )
    parser.add_argument("--requant-cross-layer-val-tokens", type=str, default="",
                        help="Saved token windows of the validation (torch file); never the test set.")
    parser.add_argument("--requant-cross-layer-val-samples", type=int, default=64,
                        help="Number of validation windows used.")
    parser.add_argument(
        "--requant-precision",
        choices=("default", "high", "mixed"),
        default="default",
        help="Experimental. 'high': float64 Phase-2 statistics and solves. 'mixed': float32 "
        "per-batch products accumulated in float64, float64 solves.",
    )
    parser.add_argument(
        "--requant-arithmetic",
        choices=("corrected", "historical"),
        default="corrected",
        help="Reference-stream statistics: 'corrected' subtracts the operands before scaling them "
        "(equal streams give exactly 0); 'historical' reproduces commit 15ffe45 bit for bit, for "
        "comparisons and to continue its checkpoints. H-only runs are identical under both.",
    )
    parser.add_argument(
        "--requant-threshold",
        choices=("exact", "surrogate", "local", "reducible"),
        default="exact",
        help="Loss --requant-min-gain-eps is relative to. 'exact' (default): the complete row "
        "loss (2/n)|T - q D|^2 (one extra value per output row is collected). 'surrogate' "
        "(the historical rule): the tracked part of the objective, which leaves out the "
        "move-independent part of that loss and can be far below it. The objective itself is "
        "the same; the modes agree at --requant-min-gain-eps 0 and on H-only linears.",
    )
    parser.add_argument(
        "--requant-lambda-anchor",
        type=float,
        default=0.0,
        help="Optional anchor lambda*|Q - Q_start|^2 of GPTQ / GPTAQ + ReQuant (default 0: the "
        "unregularized objective, used by every preset). Not supported with --algorithm rtn.",
    )
    parser.add_argument(
        "--requant-early-stop-consecutive-cols",
        type=int,
        default=0,
        help="Cyclic ReQuant: stop a linear after this many consecutive columns without an "
        "accepted move (0 = off; ignored by --requant-strategy parallel_greedy).",
    )
    parser.add_argument(
        "--requant-strategy",
        choices=("cyclic", "parallel_greedy"),
        default="cyclic",
        help="ReQuant descent order: 'cyclic' sweeps columns --requant-sweeps times; "
        "'parallel_greedy' applies every output channel's best move per step until "
        "none improves (at most --requant-sweeps * in_features steps).",
    )
    qk = parser.add_argument_group(
        "joint Q/K refinement",
        "Phase-2 solver of q_proj / k_proj (needs --requant and --algorithm gptq|gptaq). "
        "The --requant-sweeps/--requant-candidates/--requant-min-gain-eps/"
        "--requant-strategy options configure ordinary ReQuant; with "
        "--requant-qk-mode alternating they apply to every linear except q_proj / k_proj, "
        "and only the --requant-qk-* options below apply to the joint solver.",
    )
    qk.add_argument(
        "--requant-qk-mode",
        choices=("independent", "alternating"),
        default="independent",
        help="'independent': q_proj / k_proj get ordinary ReQuant like every linear "
        "(default). 'alternating': replace it with joint refinement of their integer "
        "codes against the full-precision attention (Q sweep with K fixed, then K with "
        "the updated Q; see --requant-qk-objective), right after Phase-1 inside each "
        "block; a move is accepted only on a strict decrease.",
    )
    qk.add_argument(
        "--requant-qk-objective",
        type=_qk_objective_arg,
        default="attention_kl",
        metavar="{attention_kl,attention_prob_mse,teacher_topk_kl_surrogate,logit}",
        help="'attention_kl' (default): full teacher-to-student attention KL over every "
        "visible key, exact acceptance. 'attention_prob_mse': post-softmax probability "
        "MSE, same solver. Legacy, only when named: 'teacher_topk_kl_surrogate' "
        "(second-order KL over each query's top-k teacher keys) and 'logit' (raw "
        "pre-softmax logit MSE; can wreck attention when q/k carry large biases). The "
        "old name 'softmax' is rejected as ambiguous.",
    )
    qk.add_argument("--requant-qk-acceptance", choices=("scalar", "block"), default=None,
                    help="Full objectives: 'scalar' (default) verifies every proposed code alone "
                    "against the latest committed state and commits it only on a strict decrease; "
                    "'block' commits a whole proposed block on one endpoint check.")
    qk.add_argument("--requant-qk-topk", type=int, default=None,
                    help="teacher_topk_kl_surrogate only: teacher keys kept per query (default 32).")
    qk.add_argument("--requant-qk-tile", type=int, default=32)
    qk.add_argument("--requant-qk-max-displacement", type=int, default=None)
    qk.add_argument("--requant-qk-proposal-budget", type=int, default=0)
    qk.add_argument("--requant-qk-exact-budget", type=int, default=0)
    qk.add_argument("--requant-qk-diagnostic-limit", type=int, default=0)
    qk.add_argument("--requant-qk-near-zero", type=float, default=1e-10)
    qk.add_argument("--requant-qk-accept-atol", type=float, default=1e-12)
    qk.add_argument("--requant-qk-temperature", type=float, default=None,
                    help="teacher_topk_kl_surrogate only: flattening of the teacher weights within "
                    "the top-k (inf: uniform; default 1).")
    qk.add_argument("--requant-qk-proj-weight", type=float, default=0.0,
                    help="Legacy objectives: weight of a term keeping the q/k projections near the "
                    "teacher's, relative to the attention term's curvature (0: off).")
    qk.add_argument("--requant-qk-guard", dest="requant_qk_guard", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="Roll back a joint Q/K sweep when it raises the block's attention-output "
                    "error on the calibration windows (default: on for the legacy objectives, off "
                    "for the full ones, whose acceptance loss is the objective itself).")
    qk.add_argument("--requant-qk-rounds", type=int, default=4,
                    help="Joint Q/K rounds (one Q sweep + one K sweep each; stops early when idle).")
    qk.add_argument("--requant-qk-radius", type=int, default=2,
                    help="Largest integer step |delta code| of one joint Q/K move.")
    qk.add_argument("--requant-qk-block", type=int, default=64,
                    help="Columns per statistics block of the joint solver (full objectives: columns "
                    "sharing one g/H; acceptance is set by --requant-qk-acceptance).")
    parser.add_argument(
        "--solve-intra-parallel",
        type=int,
        default=1,
        help="Within-rank parallel width for owned experts. ReQuant and the "
        "per-channel, non-act-order GPTQ Phase-1 of routed experts use "
        "shape-batched solves with batch size N (0=auto: all same-shaped "
        "linears on this rank); grouped / act-order GPTQ/GPTAQ use "
        "threads+streams (0=auto: min(16, n_groups)). 1=serial, N>1=width. "
        "Composes with --expert-parallel-solve.",
    )
    parser.add_argument(
        "--requant-intra-parallel",
        type=int,
        default=None,
        help=argparse.SUPPRESS,  # deprecated alias of --solve-intra-parallel
    )
    parser.add_argument("--eval-ppl", action="store_true", help="Run a wikitext-2 PPL subset after quant.")
    parser.add_argument(
        "--eval-seq-len",
        type=int,
        default=2048,
        help="Token window length for post-quant PPL (default 2048; independent "
        "of --seq-len calibration length).",
    )
    parser.add_argument(
        "--eval-max-batches",
        type=int,
        default=16,
        help="Number of eval-seq-len windows for PPL eval. <=0 evaluates the full "
        "wikitext2 test set.",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Root containing datasets/ (+ optional cache/) for offline "
        "calibration mirrors. Defaults to AUTOQUANT_DATA_ROOT or <repo>/ when "
        "<repo>/datasets exists. Missing mirrors fall back to the HF hub.",
    )
    parser.add_argument(
        "--tokens-cache",
        type=str,
        default=None,
        help="Pre-tokenized calibration cache (.pt). Auto-resolved under "
        "{cache}/tokens/ when omitted.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="neuralmagic",
        choices=("neuralmagic", "wikitext2", "ultrachat_2k", "numinamath"),
        help="Calibration dataset. Default neuralmagic = "
        "neuralmagic/LLM_compression_calibration (Open-Platypus).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Load an ExperimentConfig YAML preset (see configs/). Explicit CLI "
        "flags override the values it provides.",
    )
    parser.add_argument(
        "--save-config",
        type=str,
        default=None,
        help="Write the resolved ExperimentConfig here (default: {output_dir}/config.yaml).",
    )
    # A --config preset seeds argparse defaults, so any explicit CLI flag still
    # wins. A minimal pre-parser reads --config without triggering the main
    # parser's required-argument checks; then a full parse applies defaults.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre, _ = pre_parser.parse_known_args()
    _reject_removed_options(parser, sys.argv[1:])
    if pre.config:
        # The loaded preset is the base of the resolved configuration: schema
        # fields without a CLI option keep their YAML value (see
        # ``_experiment_from_args``).
        parser.set_defaults(preset_experiment=_apply_config_defaults(parser, pre.config))
    args = parser.parse_args()
    preset = getattr(args, "preset_experiment", None)
    if preset is not None and args.rotation_mode != str(preset.quant.rotation.mode):
        # The online rotations a preset names are those of its own mode.
        parser.set_defaults(online_compensation=None, cross_head_hadamard=None, qk_hadamard=None)
        args = parser.parse_args()
    return args


def _apply_config_defaults(parser: argparse.ArgumentParser, config_path: str):
    from auto_quant.config import ExperimentConfig

    import yaml

    e = ExperimentConfig.load(config_path)
    # The CLI expresses "RTN+ReQuant" as algorithm=rtn + --requant, whereas the
    # schema has a dedicated ``requant`` algorithm; normalize to the CLI convention.
    # ``algorithm: requant`` alone turns refinement on; next to an explicit
    # ``use_requant: false`` it is a contradiction and raises.
    with open(config_path) as fh:
        raw_quant = (yaml.safe_load(fh) or {}).get("quant") or {}
    raw_rotation = raw_quant.get("rotation") or {}
    algorithm, use_requant = resolve_requant_selector(
        e.quant.algorithm, raw_quant.get("use_requant") if "use_requant" in raw_quant else None
    )
    if str(e.quant.algorithm) != "requant":
        use_requant = e.quant.use_requant
    defaults = {
        "pretrained_model": e.pretrained_model or None,
        "quantized_model_dir": e.output_dir or None,
        "backend": e.backend,
        "device_map": e.device_map,
        "device": e.device,
        "acts_device": e.acts_device,
        "hessian_device": e.hessian_device,
        "expert_parallel_solve": e.expert_parallel_solve,
        "solve_intra_parallel": getattr(e, "solve_intra_parallel", 1),
        "disk_layerwise": e.disk_layerwise,
        "eval_ppl": e.eval_ppl,
        "eval_seq_len": e.eval_seqlen,
        "eval_max_batches": e.eval_max_batches,
        "dataset_root": e.dataset_root,
        "seed": e.seed,
        "algorithm": algorithm,
        "bits": e.quant.bits,
        "group_size": e.quant.group_size,
        "w_asym": not e.quant.sym,
        "act_order": e.quant.act_order,
        "clip_scale_search": e.quant.clip_scale_search,
        "clip_scale_search_chunk": getattr(e.quant, "clip_scale_search_chunk", 16),
        "clip_scale_search_dtype": getattr(e.quant, "clip_scale_search_dtype", "weight"),
        "a_bits": getattr(e.quant, "a_bits", 16),
        "a_asym": getattr(e.quant, "a_asym", True),
        "a_clip_ratio": getattr(e.quant, "a_clip_ratio", 0.9),
        "alpha": e.quant.alpha,
        "requant": use_requant,
        "rotate": e.quant.rotation.enabled,
        # Asked for in the preset, not only by the default of the schema.
        "rotation_required": bool(raw_rotation.get("required", raw_rotation.get("enabled", False))),
        "rotation_scheme": str(e.quant.rotation.scheme),
        "rotation_sites": e.quant.rotation.local_sites,
        "rotation_equalize": e.quant.rotation.local_equalize,
        "rotation_center": e.quant.rotation.local_center,
        "rotation_windows": e.quant.rotation.local_windows,
        "rotation_state": e.quant.rotation.local_state_path,
        "rotation_mode": str(e.quant.rotation.mode),
        # Only as far as the preset says so: their defaults depend on the rotation mode, which an option may change.
        **{name: raw_rotation.get(name) for name in ("online_compensation", "cross_head_hadamard", "qk_hadamard")},
        "optimized_rotation_path": e.quant.rotation.optimized_rotation_path,
        "tie_gating": e.quant.rotation.tie_gating,
        "spinquant_r1": e.quant.rotation.spinquant_r1,
        "spinquant_r2": e.quant.rotation.spinquant_r2,
        "spinquant_r3": e.quant.rotation.spinquant_r3,
        "spinquant_r4": e.quant.rotation.spinquant_r4,
        "spinquant_online_r1": e.quant.rotation.spinquant_online_r1,
        "spinquant_train": e.quant.rotation.spinquant_trainable,
        "spinquant_train_iters": e.quant.rotation.spinquant_train_iters,
        "spinquant_train_lr": e.quant.rotation.spinquant_train_lr,
        "requant_sweeps": e.quant.requant.num_sweeps,
        "requant_candidates": e.quant.requant.num_candidates,
        "requant_mismatch": _mismatch_choice(e.quant.requant.mismatch),
        "requant_calib_act_quant": _CALIB_ACT_QUANT_CHOICE[
            parse_calib_act_quant(e.quant.requant.calib_act_quant)
        ],
        "requant_min_gain_eps": e.quant.requant.min_gain_eps,
        "requant_threshold": str(getattr(e.quant.requant, "threshold", "exact")),
        "requant_compensation": e.quant.requant.compensation,
        "requant_residual_compensation": getattr(e.quant.requant, "residual_compensation", None),
        "requant_compensation_bound": str(getattr(e.quant.requant, "compensation_bound", "none")),
        "requant_token_weight": str(getattr(e.quant.requant, "token_weight", "none")),
        "requant_precision": str(getattr(e.quant.requant, "precision", "default")),
        "requant_arithmetic": str(getattr(e.quant.requant, "arithmetic", "corrected")),
        "requant_reference_scope": str(getattr(e.quant.requant, "reference_scope", "default")),
        "requant_reader_weight": str(getattr(e.quant.requant, "reader_weight", "none")),
        "requant_dir_comp": str(getattr(e.quant.requant, "dir_comp", "none")),
        "requant_dir_comp_robust": str(getattr(e.quant.requant, "dir_comp_robust", "none")),
        "requant_dir_comp_top_features": int(getattr(e.quant.requant, "dir_comp_top_features", 32)),
        "requant_dir_comp_chunk_features": int(getattr(e.quant.requant, "dir_comp_chunk_features", 8)),
        "requant_dir_comp_rounds": int(getattr(e.quant.requant, "dir_comp_rounds", 1)),
        "requant_dir_comp_refresh": e.quant.requant.dir_comp_refresh,
        "requant_cross_layer_val": str(getattr(e.quant.requant, "cross_layer_val", "none")),
        "requant_cross_layer_val_tokens": str(getattr(e.quant.requant, "cross_layer_val_tokens", "")),
        "requant_cross_layer_val_samples": int(getattr(e.quant.requant, "cross_layer_val_samples", 64)),
        "requant_lambda_anchor": e.quant.requant.lambda_anchor,
        "requant_early_stop_consecutive_cols": e.quant.requant.early_stop_consecutive_cols,
        "requant_strategy": str(getattr(e.quant.requant, "strategy", "cyclic")),
        "requant_qk_mode": str(e.quant.requant.qk.mode),
        "requant_qk_rounds": e.quant.requant.qk.rounds,
        "requant_qk_radius": e.quant.requant.qk.radius,
        "requant_qk_block": e.quant.requant.qk.block,
        "requant_qk_objective": str(e.quant.requant.qk.objective),
        "requant_qk_topk": e.quant.requant.qk.topk,
        "requant_qk_temperature": e.quant.requant.qk.temperature,
        "requant_qk_proj_weight": e.quant.requant.qk.proj_weight,
        "requant_qk_guard": e.quant.requant.qk.guard,
        "requant_qk_tile": e.quant.requant.qk.tile,
        "requant_qk_max_displacement": e.quant.requant.qk.max_displacement,
        "requant_qk_proposal_budget": e.quant.requant.qk.proposal_budget,
        "requant_qk_exact_budget": e.quant.requant.qk.exact_budget,
        "requant_qk_diagnostic_limit": e.quant.requant.qk.diagnostic_limit,
        "requant_qk_near_zero": e.quant.requant.qk.near_zero,
        "requant_qk_accept_atol": e.quant.requant.qk.accept_atol,
        "requant_qk_acceptance": getattr(e.quant.requant.qk, "acceptance", None),
        "n_samples": e.calibration.nsamples,
        "seq_len": e.calibration.seqlen,
        "batch_size": e.calibration.batch_size,
        "dataset": e.calibration.dataset,
    }
    if str(e.quant.requant.qk.mode) != "alternating":
        # Joint-solver objective options are unused in independent mode. Configs
        # saved before attention_kl became the default carry objective 'softmax'
        # (plus topk / temperature / guard), which would fail the objective check
        # although nothing reads them. An alternating config keeps them, so a
        # stale 'softmax' there is rejected rather than reinterpreted.
        for key in ("requant_qk_objective", "requant_qk_topk", "requant_qk_temperature", "requant_qk_guard",
                    "requant_qk_acceptance"):
            defaults.pop(key)
    defaults = {k: v for k, v in defaults.items() if v is not None}
    parser.set_defaults(**defaults)
    # Args the preset already supplies no longer need to be on the CLI.
    for action in parser._actions:
        if action.dest in defaults and getattr(action, "required", False):
            action.required = False
    return e


_CALIB_ACT_QUANT_CHOICE = {None: "auto", True: "on", False: "off"}


def _mismatch_choice(value) -> str:
    """``quant.requant.mismatch`` of a preset as the ``--requant-mismatch`` choice."""
    return str(getattr(value, "value", value)).strip().lower()


def _calib_act_quant_value(args: argparse.Namespace):
    """``--requant-calib-act-quant`` as ``quant.requant.calib_act_quant`` (``None`` = auto)."""
    return parse_calib_act_quant(getattr(args, "requant_calib_act_quant", "auto"))


def _resolve_solve_intra_parallel_arg(args: argparse.Namespace) -> int:
    """Prefer ``--solve-intra-parallel``; accept deprecated requant alias."""
    legacy = getattr(args, "requant_intra_parallel", None)
    if legacy is not None:
        return int(legacy)
    return int(getattr(args, "solve_intra_parallel", 1))


#: ``quant`` fields whose CLI option defaults to "not given": the preset's
#: value (or the schema default) stays unless the option is on the command line.
_QUANT_PASSTHROUGH_OPTIONS = {
    "a_groupsize": "a_groupsize",
    "k_bits": "k_bits",
    "k_asym": "k_asym",
    "k_clip_ratio": "k_clip_ratio",
    "k_groupsize": "k_groupsize",
    "damp_percent": "damp_percent",
    "block_size": "block_size",
    "static_groups": "static_groups",
    "ignore_layers": "ignore_layers",
}


def _experiment_from_args(args: argparse.Namespace):
    """The resolved ExperimentConfig of this invocation: what is saved and what runs.

    Precedence: an explicit CLI option, then the ``--config`` preset, then the
    schema defaults. The options are merged onto the loaded preset, so a
    schema field without a CLI option (``quant.layer_config``,
    ``quant.quant_lm_head``, ...) keeps its YAML value, including zero / false
    / null / nested values. :func:`_build_standalone_quant_config` derives the
    driver's config from this object; nothing is rebuilt from the namespace
    alone.
    """
    from auto_quant.config import ExperimentConfig

    preset = getattr(args, "preset_experiment", None)

    quant = {
        "algorithm": args.algorithm,
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": not args.w_asym,
        "act_order": args.act_order,
        "clip_scale_search": args.clip_scale_search,
        "a_bits": getattr(args, "a_bits", 16),
        "a_asym": getattr(args, "a_asym", True),
        "a_clip_ratio": getattr(args, "a_clip_ratio", 0.9),
        "alpha": float(getattr(args, "alpha", 0.25)),
        "use_requant": args.requant,
        "requant": {
            "num_sweeps": args.requant_sweeps,
            "num_candidates": args.requant_candidates,
            "mismatch": getattr(args, "requant_mismatch", "paired"),
            "calib_act_quant": _calib_act_quant_value(args),
            "min_gain_eps": args.requant_min_gain_eps,
            "threshold": getattr(args, "requant_threshold", "exact"),
            "compensation": getattr(args, "requant_compensation", REQUANT_COMPENSATION),
            "residual_compensation": getattr(args, "requant_residual_compensation", None),
            "compensation_bound": getattr(args, "requant_compensation_bound", "none"),
            "token_weight": getattr(args, "requant_token_weight", "none"),
            "precision": getattr(args, "requant_precision", "default"),
            "arithmetic": getattr(args, "requant_arithmetic", "corrected"),
            "reference_scope": getattr(args, "requant_reference_scope", "default"),
            "reader_weight": getattr(args, "requant_reader_weight", "none"),
            "dir_comp": getattr(args, "requant_dir_comp", "none"),
            "dir_comp_robust": getattr(args, "requant_dir_comp_robust", "none"),
            "dir_comp_top_features": int(getattr(args, "requant_dir_comp_top_features", 32)),
            "dir_comp_chunk_features": int(getattr(args, "requant_dir_comp_chunk_features", 8)),
            "dir_comp_rounds": int(getattr(args, "requant_dir_comp_rounds", 1)),
            "dir_comp_refresh": getattr(args, "requant_dir_comp_refresh", True),
            "cross_layer_val": getattr(args, "requant_cross_layer_val", "none"),
            "cross_layer_val_tokens": str(getattr(args, "requant_cross_layer_val_tokens", "") or ""),
            "cross_layer_val_samples": int(getattr(args, "requant_cross_layer_val_samples", 64)),
            "lambda_anchor": float(getattr(args, "requant_lambda_anchor", 0.0)),
            "early_stop_consecutive_cols": int(getattr(args, "requant_early_stop_consecutive_cols", 0)),
            "strategy": getattr(args, "requant_strategy", "cyclic"),
            "qk": _qk_hparams_dict(args),
        },
        "rotation": {
            "enabled": args.rotate,
            "required": bool(args.rotate and getattr(args, "rotation_required", False)),
            "seed": args.seed,
            "scheme": getattr(args, "rotation_scheme", "auto"),
            "local_sites": getattr(args, "rotation_sites", "auto"),
            "local_equalize": getattr(args, "rotation_equalize", True),
            "local_center": getattr(args, "rotation_center", True),
            "local_windows": getattr(args, "rotation_windows", 32),
            "local_state_path": getattr(args, "rotation_state", None),
            "mode": args.rotation_mode,
            "online_compensation": getattr(args, "online_compensation", None),
            "cross_head_hadamard": getattr(args, "cross_head_hadamard", None),
            "qk_hadamard": getattr(args, "qk_hadamard", None),
            "optimized_rotation_path": args.optimized_rotation_path,
            "tie_gating": getattr(args, "tie_gating", False),
            "spinquant_r1": getattr(args, "spinquant_r1", True),
            "spinquant_r2": getattr(args, "spinquant_r2", True),
            "spinquant_r3": getattr(args, "spinquant_r3", False),
            "spinquant_r4": getattr(args, "spinquant_r4", False),
            "spinquant_online_r1": getattr(args, "spinquant_online_r1", False),
            "spinquant_trainable": getattr(args, "spinquant_train", False),
            "spinquant_train_iters": getattr(args, "spinquant_train_iters", 200),
            "spinquant_train_lr": getattr(args, "spinquant_train_lr", 1e-4),
        },
    }
    if getattr(args, "clip_scale_search_chunk", None) is not None:
        quant["clip_scale_search_chunk"] = int(args.clip_scale_search_chunk)
    quant["clip_scale_search_dtype"] = getattr(args, "clip_scale_search_dtype", None) or "weight"
    for dest, name in _QUANT_PASSTHROUGH_OPTIONS.items():
        value = getattr(args, dest, None)
        if value is not None:
            quant[name] = tuple(value) if name == "ignore_layers" else value

    base = preset if preset is not None else ExperimentConfig()
    run_name = Path(args.quantized_model_dir).name
    if preset is not None and preset.run_name != ExperimentConfig().run_name:
        run_name = preset.run_name  # named by the preset; there is no CLI option for it
    return base.update_with(
        run_name=run_name,
        pretrained_model=args.pretrained_model,
        output_dir=str(args.quantized_model_dir),
        backend=args.backend,
        device_map=args.device_map,
        device=args.device,
        acts_device=getattr(args, "acts_device", "auto"),
        hessian_device=getattr(args, "hessian_device", "auto"),
        expert_parallel_solve=getattr(args, "expert_parallel_solve", "false"),
        solve_intra_parallel=_resolve_solve_intra_parallel_arg(args),
        disk_layerwise=args.disk_layerwise,
        seed=args.seed,
        eval_ppl=args.eval_ppl,
        eval_seqlen=getattr(args, "eval_seq_len", 2048),
        eval_max_batches=args.eval_max_batches,
        dataset_root=getattr(args, "dataset_root", None),
        quant=quant,
        calibration={
            "nsamples": args.n_samples,
            "seqlen": args.seq_len,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "dataset": args.dataset,
        },
    )


def _optional(value, kind):
    return None if value is None else kind(value)


def _qk_objective_arg(value: str) -> str:
    """``--requant-qk-objective``; the ambiguous ``softmax`` gets an explanation."""
    from auto_quant.kernels.qk_refine import normalize_qk_objective

    try:
        return normalize_qk_objective(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def _qk_hparams_dict(args: argparse.Namespace) -> dict:
    """``quant.requant.qk`` from the ``--requant-qk-*`` options."""
    return {
        "mode": getattr(args, "requant_qk_mode", "independent"),
        "rounds": int(getattr(args, "requant_qk_rounds", 4)),
        "radius": int(getattr(args, "requant_qk_radius", 2)),
        "block": int(getattr(args, "requant_qk_block", 64)),
        "objective": getattr(args, "requant_qk_objective", "attention_kl"),
        # None: the objective's default (see resolve_qk_objective); never a value
        # that would conflict with the full objectives.
        "topk": _optional(getattr(args, "requant_qk_topk", None), int),
        "temperature": _optional(getattr(args, "requant_qk_temperature", None), float),
        "proj_weight": float(getattr(args, "requant_qk_proj_weight", 0.0)),
        "guard": _optional(getattr(args, "requant_qk_guard", None), bool),
        "acceptance": getattr(args, "requant_qk_acceptance", None),
        "tile": int(getattr(args, "requant_qk_tile", 32)),
        "max_displacement": getattr(args, "requant_qk_max_displacement", None),
        "proposal_budget": int(getattr(args, "requant_qk_proposal_budget", 0)),
        "exact_budget": int(getattr(args, "requant_qk_exact_budget", 0)),
        "diagnostic_limit": int(getattr(args, "requant_qk_diagnostic_limit", 0)),
        "near_zero": float(getattr(args, "requant_qk_near_zero", 1e-10)),
        "accept_atol": float(getattr(args, "requant_qk_accept_atol", 1e-12)),
    }


def _build_standalone_quant_config(args: argparse.Namespace):
    """The driver's quant config, taken from the resolved ExperimentConfig.

    Every ``quant`` field of :func:`_experiment_from_args` reaches the driver
    (the saved ``config.yaml`` and the executed configuration cannot differ).
    Two fields keep the class value, as before: ``algorithm``, and ``alpha``
    outside GPTAQ (only GPTAQ reads it), so run fingerprints are unchanged.
    """
    import copy
    import dataclasses

    from auto_quant import GPTAQConfig, GPTQConfig, RTNConfig
    from auto_quant.config import check_quant_config_supported

    quant = _experiment_from_args(args).quant
    values = {f.name: copy.deepcopy(getattr(quant, f.name)) for f in dataclasses.fields(quant)}
    values.pop("algorithm")
    if args.algorithm != "gptaq":
        values.pop("alpha")
    if args.algorithm == "rtn":
        config = RTNConfig(**values)
    elif args.algorithm == "gptaq":
        config = GPTAQConfig(**values)
    else:
        config = GPTQConfig(**values)
    # Fields and combinations a run would not honour fail here, before any model loading.
    check_quant_config_supported(config)
    _validate_joint_qk(config)
    resolve_requant_policy(config).check_supported(config)
    return config


def _validate_joint_qk(config) -> None:
    """Fail before any model loading when --requant-qk-mode cannot run with these settings."""
    from auto_quant.calibration.qk_phase2 import joint_qk_requested, joint_qk_settings

    if joint_qk_requested(config):
        driver = "rtn" if str(config.algorithm) in ("rtn", "requant") else "gptq_family"
        joint_qk_settings(config, driver=driver)


@torch.no_grad()
def eval_wikitext2_ppl(
    model,
    tokenizer,
    device,
    seqlen=2048,
    max_batches=16,
    dataset_root=None,
    split="test",
) -> float:
    from datasets import load_dataset

    from auto_quant.calibration.data import resolve_data_root, resolve_datasets_dir

    model.eval()
    data_root = resolve_data_root(dataset_root)
    datasets_dir = resolve_datasets_dir(data_root)
    # Prefer a local mirror; otherwise use the namespaced Hub id (newer
    # huggingface_hub rejects the legacy bare ``wikitext`` dataset id).
    wiki_local = datasets_dir / "wikitext" if datasets_dir is not None else None
    if wiki_local is not None and wiki_local.is_dir():
        data = load_dataset(str(wiki_local), "wikitext-2-raw-v1", split=split)
    else:
        data = load_dataset(
            "Salesforce/wikitext", "wikitext-2-raw-v1", split=split
        )
    text = "\n\n".join(data["text"])
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    nll = 0.0
    ntok = 0
    full_limit = input_ids.shape[1] // seqlen * seqlen
    if max_batches is None or max_batches <= 0:
        limit = full_limit
    else:
        limit = min(full_limit, max_batches * seqlen)
    for i in range(0, limit, seqlen):
        chunk = input_ids[:, i : i + seqlen]
        labels = chunk.clone()
        out = model(chunk, labels=labels)
        nll += out.loss.item() * (seqlen - 1)
        ntok += seqlen - 1
    return float(torch.exp(torch.tensor(nll / max(ntok, 1))))


def _resolve_eval_device(model, fallback: str) -> str:
    if hasattr(model, "device"):
        return str(model.device)
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return fallback


def _load_calibration_dataset(args: argparse.Namespace, tokenizer, model_name: str):
    raw = get_calibration_batches(
        tokenizer,
        nsamples=args.n_samples,
        seqlen=args.seq_len,
        seed=getattr(args, "seed", 0) or 0,
        model_name=model_name,
        dataset=args.dataset,
        dataset_root=getattr(args, "dataset_root", None),
        tokens_cache=args.tokens_cache,
    )
    return build_calibration_batches(
        raw,
        seqlen=args.seq_len,
        batch_size=args.batch_size,
        device="cpu",
    )


def _standalone_device_map(args: argparse.Namespace):
    """Multi-GPU / offload device map for the standalone backend, or ``None``.

    Reuses ``--device-map``: a single index (``"0"``) stays single-GPU; anything
    naming more than one device (``"0,1,2,3"``), ``"auto"``, or including ``cpu``
    enables the block-wise driver's spread / CPU-offload placement. Blocks are
    placed on different devices but the per-block math is unchanged, so results
    are bit-identical to the single-GPU run.
    """
    dm = getattr(args, "device_map", None)
    if not dm:
        return None
    s = str(dm).replace(" ", "")
    parts = [p for p in s.split(",") if p]
    if len(parts) > 1 or any(p in ("cpu", "offload", "auto") for p in parts):
        return s
    return None


def _model_dtype(disk_layerwise: bool):
    """Data type a model is loaded, rotated, run and stored in: bfloat16.

    ``AQ_EXP_MODEL_DTYPE=float32`` is an experimental precision control.
    """
    name = os.environ.get("AQ_EXP_MODEL_DTYPE", "").strip() or "bfloat16"
    if name not in ("bfloat16", "float32"):
        raise SystemExit(f"AQ_EXP_MODEL_DTYPE must be bfloat16 or float32, got {name!r}.")
    if name == "float32" and disk_layerwise:
        raise SystemExit("AQ_EXP_MODEL_DTYPE=float32 is not implemented with --disk-layerwise, which streams bfloat16.")
    return getattr(torch, name)


def _require_streaming_for_qwen4(model_path) -> None:
    """Qwen4 is exported by ``--disk-layerwise`` runs only."""
    from transformers import AutoConfig

    from auto_quant.modeling.fused_moe.replace_modules import QWEN4_MOE_TYPES

    if AutoConfig.from_pretrained(model_path, trust_remote_code=True).model_type in QWEN4_MOE_TYPES:
        raise SystemExit(
            "Qwen4 needs --disk-layerwise: its n-gram table, vision tower and MTP head are copied from the "
            "source checkpoint, and an in-memory export would drop them."
        )


def _run_standalone(args: argparse.Namespace, out_dir: Path, model_name: str, cache_path) -> dict:
    import inspect

    from auto_quant import AutoQuant, CalibrationConfig
    from auto_quant.algorithms.transforms.rotation.local import LocalRotation
    from auto_quant.export.exporter import write_quant_settings

    from auto_quant.modeling.moe_unfuse import (
        patch_fused_moe_loading,
        prepare_fused_moe_after_load,
    )

    device = args.device or "cuda:0"
    device_map = _standalone_device_map(args)
    load_device_map = "cpu" if device_map else device
    if device_map:
        print(f"[Info] backend=standalone device_map={device_map} (multi-GPU/offload) primary={device}")
    else:
        print(f"[Info] backend=standalone device={device}")

    disk_layerwise = bool(getattr(args, "disk_layerwise", False))
    resume_from = getattr(args, "resume_from", None)
    disk_ctx = None
    run_dir = Path(resume_from) if resume_from else out_dir
    layers_dir = run_dir / "layers"
    if resume_from and not disk_layerwise:
        raise RuntimeError("--resume-from requires --disk-layerwise.")
    load_dtype = _model_dtype(disk_layerwise)
    if disk_layerwise:
        from auto_quant.modeling.disk_layerwise import (
            DiskLayerwiseContext,
            build_meta_model,
            hydrate_non_block_modules_,
        )
        from auto_quant.modeling.fused_moe.replace_modules import apply_replacements

        print(f"[Info] disk-layerwise: meta skeleton; blocks stream from {args.pretrained_model}")
        if args.rotate:
            print("[Info] disk-layerwise + rotate: streaming rotate-on-hydrate")
        if resume_from:
            print(f"[Info] disk-layerwise resume: reusing {layers_dir} and its activations/")
        model = build_meta_model(args.pretrained_model, dtype=torch.bfloat16)
        apply_replacements(model)
        disk_ctx = DiskLayerwiseContext(
            args.pretrained_model, model, save_dir=layers_dir, dtype=torch.bfloat16,
            resume=bool(resume_from),
        )
        hydrate_non_block_modules_(model, disk_ctx.loader, device="cpu", dtype=torch.bfloat16)
    else:
        _require_streaming_for_qwen4(args.pretrained_model)
        moe_patched = patch_fused_moe_loading(args.pretrained_model)
        if load_dtype != torch.bfloat16:
            print(f"[Info] experimental model dtype: {load_dtype}")
        model = AutoModelForCausalLM.from_pretrained(
            args.pretrained_model,
            config=AutoConfig.from_pretrained(args.pretrained_model, trust_remote_code=True),  # see eval.model_loader
            dtype=load_dtype,
            device_map=load_device_map,
            trust_remote_code=True,
        )
        prepare_fused_moe_after_load(model, moe_patched)
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, trust_remote_code=True)

    calib_batches = _load_calibration_dataset(args, tokenizer, model_name)
    quant_config = _build_standalone_quant_config(args)
    calib_config = CalibrationConfig(
        nsamples=args.n_samples,
        seqlen=args.seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    aq_kwargs = dict(
        quant_config=quant_config,
        calibration_config=calib_config,
        tokenizer=tokenizer,
        calib_data=calib_batches,
        device=device,
    )
    if device_map and "device_map" in inspect.signature(AutoQuant.__init__).parameters:
        aq_kwargs["device_map"] = device_map
    if disk_ctx is not None:
        aq_kwargs["disk_ctx"] = disk_ctx
    aq_kwargs["acts_device"] = getattr(args, "acts_device", "auto")
    aq_kwargs["hessian_device"] = getattr(args, "hessian_device", "auto")
    aq_kwargs["expert_parallel_solve"] = getattr(
        args, "expert_parallel_solve", "false"
    )
    aq_kwargs["solve_intra_parallel"] = _resolve_solve_intra_parallel_arg(args)

    from auto_quant.utils import distributed as dp

    tick = time.time()
    quant = AutoQuant(model, **aq_kwargs)
    print(
        f"[Info] acts_device={aq_kwargs['acts_device']} "
        f"hessian_device={aq_kwargs['hessian_device']} "
        f"expert_parallel_solve={aq_kwargs['expert_parallel_solve']} "
        f"solve_intra_parallel={aq_kwargs['solve_intra_parallel']}"
    )
    _prev_diag_out = os.environ.get("AUTOQUANT_DIAG_OUT_DIR")
    os.environ["AUTOQUANT_DIAG_OUT_DIR"] = str(out_dir)
    try:
        quantizers = quant.quantize()
    finally:
        if _prev_diag_out is None:
            os.environ.pop("AUTOQUANT_DIAG_OUT_DIR", None)
        else:
            os.environ["AUTOQUANT_DIAG_OUT_DIR"] = _prev_diag_out
        if disk_ctx is not None:
            disk_ctx.close()
    elapsed_min = (time.time() - tick) / 60.0
    # As it was executed: without the default rotation, or the parts of it, that the model does not support.
    quant_config = quant.quant_config
    rotation = quant_config.rotation
    args.rotate, args.qk_hadamard = bool(rotation.enabled), rotation.qk_hadamard
    if (rotation.applied or {}).get("scheme") == "global":
        args.online_compensation, args.cross_head_hadamard = rotation.online_compensation, rotation.cross_head_hadamard

    if not dp.is_main():
        return {"backend": "standalone", "device": device, "quantized_layers": len(quantizers)}

    print(f"Elapsed time: {elapsed_min:.2f} minutes. Quantized {len(quantizers)} layers.")

    if disk_layerwise:
        from auto_quant.modeling.disk_layerwise import assemble_hf_checkpoint

        assemble_hf_checkpoint(args.pretrained_model, layers_dir, out_dir)
        local = disk_ctx.streaming_rotation if isinstance(disk_ctx.streaming_rotation, LocalRotation) else None
        write_quant_settings(out_dir, args.format, quant_config, local)
    else:
        quant.export(str(out_dir))
    # From here on config.yaml describes these weights, whatever happens to the evaluation.
    for path in {out_dir / "config.yaml", Path(args.save_config or out_dir / "config.yaml")}:
        _experiment_from_args(args).save(str(path))
    tokenizer.save_pretrained(out_dir)

    summary = {
        "backend": "standalone",
        "device": device,
        "quantized_layers": len(quantizers),
        "elapsed_min": elapsed_min,
        "disk_layerwise": disk_layerwise,
        # Effective phase-2 objective and calibration policy of this run.
        "requant_objective": resolve_requant_policy(quant_config).summary(),
        # The configuration the driver executed (every quant field, as resolved
        # from the CLI, the --config preset and the defaults).
        "quant_config": quant_config.asdict(),
    }

    # In DP every rank kept its replica on CPU, so after quant all GPUs are free:
    # rank 0 spreads the full model across them for PPL (the other ranks idle at
    # the barrier in ``main``).
    if dp.get_world_size() > 1:
        device_map = ",".join(str(i) for i in range(dp.get_world_size()))

    if args.eval_ppl:
        # Export unwraps OnlineHadamardLinear for HF-compatible keys; re-wrap
        # before PPL so that the rotated weights see the inputs they are made for.
        if disk_layerwise:
            del model
            torch.cuda.empty_cache()
            reload_map = "auto" if device_map else device
            print(
                f"[Info] disk-layerwise: reloading assembled checkpoint from "
                f"{out_dir} (device_map={reload_map})"
            )
            model = AutoModelForCausalLM.from_pretrained(
                str(out_dir),
                config=AutoConfig.from_pretrained(str(out_dir), trust_remote_code=True),
                dtype=torch.bfloat16,
                device_map=reload_map,
                trust_remote_code=True,
            )
            if LocalRotation.needed_by(out_dir):  # the other wrappers split packed experts themselves
                prepare_fused_moe_after_load(model, False)
            eval_device = _resolve_eval_device(model, device)
        elif device_map:
            try:
                from accelerate import dispatch_model
                from accelerate.utils import infer_auto_device_map

                gpu_ids = [int(x) for x in str(device_map).split(",") if x.strip().isdigit()]
                max_memory = {i: "0GiB" for i in range(torch.cuda.device_count())}
                for gid in gpu_ids:
                    max_memory[gid] = "999GiB"
                dm = infer_auto_device_map(model, max_memory=max_memory)
                model = dispatch_model(model, device_map=dm)
                eval_device = _resolve_eval_device(model, device)
            except Exception as exc:  # noqa: BLE001
                print(f"[Warn] multi-GPU eval dispatch failed ({exc}); moving model to {device}.")
                model = model.to(device)
                eval_device = device
        else:
            eval_device = _resolve_eval_device(model, device)

        if LocalRotation.needed_by(out_dir):
            from auto_quant.modeling.analyzer import ModelAnalyzer

            n = LocalRotation.of_checkpoint(ModelAnalyzer(model), out_dir).wrap_model()
            print(f"[Info] restored the online rotations of {n} linears for PPL eval")
        elif args.rotate and getattr(args, "rotation_mode", "quarot") == "spinquant":
            from auto_quant.algorithms.transforms.rotation.spinquant import (
                restore_spinquant_hooks_for_inference,
            )

            n = restore_spinquant_hooks_for_inference(model)
            if n:
                print(f"[Info] restored SpinQuant online hooks ({n}) for PPL eval")
        elif rotation.enabled and rotation.needs_runtime_hadamard:
            from auto_quant.algorithms.transforms.rotation.transform import (
                wrap_online_hadamard_for_inference,
            )

            n = wrap_online_hadamard_for_inference(
                model, down_proj=rotation.rotates_down_input, cross_head=rotation.mixes_heads
            )
            print(f"[Info] restored {n} online Hadamard wrappers for PPL eval")
        if min(quant_config.a_bits, quant_config.k_bits) < 16:
            from auto_quant.algorithms.quantization.act import wrap_actquant_for_inference

            n_aq = wrap_actquant_for_inference(model, quant_config)
            print(
                f"[Info] restored ActQuant on {n_aq} linears for PPL eval "
                f"(a_bits={quant_config.a_bits}, k_bits={quant_config.k_bits})"
            )

        eval_seqlen = int(getattr(args, "eval_seq_len", 2048) or 2048)
        ppl = eval_wikitext2_ppl(
            model,
            tokenizer,
            eval_device,
            seqlen=eval_seqlen,
            max_batches=args.eval_max_batches,
            dataset_root=getattr(args, "dataset_root", None),
        )
        summary["wikitext2_ppl_subset"] = ppl
        print(f"wikitext-2 PPL (seqlen={eval_seqlen}, subset): {ppl:.4f}")

    return summary


def main() -> None:
    from auto_quant.utils import distributed as dp

    rank, world, local_rank = dp.init_distributed()
    dp.configure_rank_logging(rank)
    args = get_args()

    if world > 1 and args.rotate and not args.disk_layerwise:
        raise RuntimeError(
            "torchrun + rotate (on by default) without --disk-layerwise would load a full CPU "
            "model replica per rank (~70GB+). Pass --no-rotate for an unrotated run, or prefer:\n"
            "  torchrun --nproc_per_node=8 scripts/run_quantization.py \\\n"
            "    --config configs/qwen3.5/qwen3.5-35b-rtn-rotate-requant.yaml\n"
            "(disk_layerwise + streaming rotate), or single-process CPU offload."
        )

    if world > 1:
        # Samples are sharded across ranks; Hessians are all-reduced in the driver
        # so each rank applies the same solved weights.
        args.device = f"cuda:{local_rank}"
        args.device_map = f"{local_rank},cpu"

    # Unsupported joint Q/K combinations fail here, before the model is loaded.
    requant_policy = resolve_requant_policy(_build_standalone_quant_config(args))
    if dp.is_main() and args.requant:
        print(f"[Info] {requant_policy.describe()}")

    out_dir = Path(args.quantized_model_dir)
    if dp.is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
    model_name = Path(args.pretrained_model).resolve().name

    # Persist the resolved config into the run folder for reproducibility. A checkpoint that is in the folder
    # already keeps the config.yaml it is loaded with until this run has replaced its weights.
    if dp.is_main():
        if args.save_config or not (out_dir / "config.json").is_file():
            cfg_path = Path(args.save_config) if args.save_config else out_dir / "config.yaml"
            _experiment_from_args(args).save(str(cfg_path))
            print(f"[Info] resolved config -> {cfg_path}")
        if world > 1:
            print(f"[Info] data-parallel across {world} GPUs (torchrun); samples sharded per rank.")

    cache_path = resolve_tokens_cache_path(
        model_name=model_name,
        nsamples=args.n_samples,
        seqlen=args.seq_len,
        dataset=args.dataset,
        dataset_root=getattr(args, "dataset_root", None),
        tokens_cache=args.tokens_cache,
    )

    if dp.is_main():
        print(f"[Info] pretrained_model={args.pretrained_model}")
        print(f"[Info] quantized_model_dir={out_dir}")
        data_root_msg = (
            getattr(args, "dataset_root", None)
            or "AUTOQUANT_DATA_ROOT / ~/dataset / HF hub"
        )
        print(f"[Info] dataset_root={data_root_msg}")
        print(f"[Info] tokens_cache={cache_path or args.tokens_cache or 'auto'}")
        print(
            f"[Info] algorithm={args.algorithm} W{args.bits} rotate={int(args.rotate)} "
            f"requant={int(args.requant)}"
            + (f" requant_strategy={args.requant_strategy}" if args.requant else "")
            + (f" requant_mismatch={args.requant_mismatch}" if args.requant else "")
            + (f" requant_qk_mode={args.requant_qk_mode}" if args.requant else "")
            + f" n_samples={args.n_samples} seq_len={args.seq_len}"
        )

    run_summary = _run_standalone(args, out_dir, model_name, cache_path)

    if dp.is_main():
        summary = {
            "pretrained_model": args.pretrained_model,
            "quantized_model_dir": str(out_dir),
            "algorithm": args.algorithm,
            "bits": args.bits,
            "group_size": args.group_size,
            "w_asym": args.w_asym,
            "act_order": args.act_order,
            "clip_scale_search": args.clip_scale_search,
            "rotate": args.rotate,
            "requant": args.requant,
            "requant_qk_mode": args.requant_qk_mode if args.requant else None,
            "n_samples": args.n_samples,
            "seq_len": args.seq_len,
            "tokens_cache": str(cache_path) if cache_path else None,
            "dataset_root": getattr(args, "dataset_root", None),
            **run_summary,
        }
        (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Done.")

    dp.barrier()
    dp.cleanup_distributed()


if __name__ == "__main__":
    main()
