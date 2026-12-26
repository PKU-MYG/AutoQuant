"""Layer-wise Q/K refinement of a saved quantized checkpoint.

Starts from a fake-quant checkpoint written by ``scripts/run_quantization.py``
with ``--disk-layerwise`` (its ``quantizers.pt`` keeps the fixed scales and
zero-points). The integer codes of every ``q_proj`` / ``k_proj`` are
recovered from the saved weights on that grid and refined in one of two
modes; every other tensor is copied unchanged:

* ``independent`` — the original ReQuant Phase-2 solve
  (:func:`~auto_quant.kernels.requant.requant_from_config`) on ``q_proj`` and
  ``k_proj`` separately, with the pipeline's statistics: undamped
  ``H = (2/N) X X'`` of the inputs the quantized layer receives, the
  activation-mismatch term ``dXXT``, act-order column order.
* ``alternating`` — :func:`~auto_quant.kernels.qk_refine.alternating_qk_refine`
  jointly on ``q``/``k`` against the teacher. ``objective="attention_kl"``
  (default) is the full teacher-to-student attention KL over every visible
  key; with ``acceptance="scalar"`` (default) every proposed code is verified
  exactly against the latest committed state and committed alone on a strict
  decrease (``"block"``: one endpoint check per proposed block). Legacy
  objectives run only when named: ``teacher_topk_kl_surrogate`` (second-order
  attention KL over the teacher's top-k keys, plus a projection-preserving
  term) and ``logit`` (the original raw pre-softmax logit MSE). The ambiguous
  alias ``softmax`` is rejected. With ``guard`` (default for the legacy
  objectives only) every sweep is kept only if the attention block's output
  error on the calibration windows (the module's own forward: student q/k/v/o
  vs the FP teacher) does not increase.

Calibration windows come from the pipeline's loader. Teacher (full
precision) and student (quantized, refined so far) hidden states are carried
block by block as in the calibration driver.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import torch

from auto_quant.calibration.data import get_calibration_batches
from auto_quant.calibration.driver import _build_block_context, _capture_block_inputs
from auto_quant.calibration.qk_phase2 import (
    AttentionOutputGuard,
    _square_sum,
    module_attention,
    side_on_grid,
)
from auto_quant.calibration.qk_phase2 import attention_output as _chunked_output
from auto_quant.config import REQUANT_COMPENSATION
from auto_quant.utils.checkpoint_files import replaced_checkpoint, weight_map
from auto_quant.kernels.hessian import accumulate_hessian_
from auto_quant.kernels.qk_refine import (
    DEFAULT_QK_OBJECTIVE,
    QKCalibration,
    QKSide,
    alternating_qk_refine,
    normalize_qk_mode,
    qk_logit_loss,
    resolve_qk_objective,
    rotate_half_rope,
)
from auto_quant.kernels.requant import (
    ReQuantConfig,
    _phase2_statistics,
    _recover_w_int,
    requant_from_config,
)
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.block_replay import run_block


@dataclass
class QKRefineSettings:
    mode: str = "alternating"
    rounds: int = 4
    """Q sweeps and K sweeps (``independent``: ReQuant ``num_sweeps`` per projection)."""
    radius: int = 2
    """Integer search radius (ReQuant ``num_candidates``)."""
    min_gain_eps: float = 0.2
    """``independent`` only: ReQuant relative acceptance threshold."""
    act_order: bool = True
    """``independent`` only: sweep columns by descending ``diag(H)`` like the pipeline's jobs."""
    block: int = 64
    """``alternating`` only: column block of the exact intra-block refresh."""
    objective: str = DEFAULT_QK_OBJECTIVE
    """``alternating`` only: ``attention_kl`` (default, full KL), ``attention_prob_mse``, or the legacy
    ``teacher_topk_kl_surrogate`` / ``logit``. ``softmax`` is rejected as ambiguous."""
    topk: Optional[int] = None
    """``alternating`` + ``teacher_topk_kl_surrogate`` only: teacher keys kept per query (``None``: 32)."""
    temperature: Optional[float] = None
    """``alternating`` + ``teacher_topk_kl_surrogate`` only: flattening of the teacher weights within
    the top-k (``inf``: uniform; ``None``: 1)."""
    proj_weight: float = 0.0
    """``alternating`` + legacy objective: projection-preserving weight (relative to the attention term's curvature)."""
    guard: Optional[bool] = None
    """``alternating`` only: roll back sweeps that raise the calibration attention-output error
    (``None``: off for the full objectives, on for the legacy ones)."""
    acceptance: Optional[str] = None
    """``alternating`` + full objective: ``scalar`` (``None``; commit one verified code at a time) or ``block``."""
    nsamples: int = 128
    seqlen: int = 2048
    seed: int = 0
    dataset: str = "wikitext2"
    dataset_root: Optional[str] = None
    tile: int = 32
    max_displacement: Optional[int] = None
    proposal_budget: int = 0
    exact_budget: int = 0
    diagnostic_limit: int = 0
    near_zero: float = 1e-10
    accept_atol: float = 1e-12
    calibration_file: Optional[str] = None
    compensation: float = REQUANT_COMPENSATION
    """``independent`` only: share of the paired mismatch the solves compensate (``requant.compensation``)."""


def token_windows_sha256(windows) -> str:
    digest = hashlib.sha256()
    for window in windows:
        digest.update(str(tuple(window.shape)).encode())
        digest.update(window.detach().cpu().to(torch.int64).contiguous().numpy().tobytes())
    return digest.hexdigest()


def runtime_metadata(device):
    import transformers
    dev = torch.device(device)
    hardware = torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or platform.machine()
    if dev.type == "mps":
        try:
            hardware = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
                                               stderr=subprocess.DEVNULL).strip() + " (MPS)"
        except (OSError, subprocess.CalledProcessError):
            hardware = "Apple GPU (MPS)"
    return dict(hardware=hardware, platform=platform.platform(), torch=torch.__version__,
                transformers=transformers.__version__, torch_threads=torch.get_num_threads(),
                float32_matmul_precision=torch.get_float32_matmul_precision())


def _capture_streams(model, analyzer, batches, seqlen, device, saved):
    """Capture each model's OWN pre-block inputs, including saved embeddings."""
    teacher, args, kwargs = _capture_block_inputs(model, analyzer, batches, seqlen, device)
    pre_ids = {id(p) for module in analyzer.get_pre_block_modules() for p in module.parameters()}
    restored = []
    try:
        for name, param in model.named_parameters():
            if id(param) in pre_ids and name in saved:
                restored.append((param, param.data))
                param.data = saved[name].to(device=param.device, dtype=param.dtype)
        student, student_args, student_kwargs = _capture_block_inputs(model, analyzer, batches, seqlen, device)
    finally:
        for param, original in restored:
            param.data = original
    # The checkpoint is of the same architecture/configuration; token positions
    # and masks are determined by the shared windows, not their embeddings.
    for key in ("position_embeddings", "attention_mask"):
        left, right = kwargs.get(key), student_kwargs.get(key)
        if torch.is_tensor(left) and not torch.equal(left, right):
            raise ValueError(f"teacher and student {key} differ")
        if isinstance(left, tuple) and any(not torch.equal(a, b) for a, b in zip(left, right)):
            raise ValueError(f"teacher and student {key} differ")
    context = _build_block_context(model, analyzer, batches, device, args, kwargs)
    return teacher, student, context


def attention_calibration(attn, X, q_ref, k_ref, cos, sin, mask=None):
    return QKCalibration(X, q_ref, k_ref, cos, sin,
                         window=getattr(attn, "sliding_window", None),
                         scaling=float(getattr(attn, "scaling", attn.head_dim ** -0.5)),
                         attention_mask=mask)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class PeakMemory:
    """Peak allocated accelerator memory over an interval.

    CUDA uses the allocator's peak counter. MPS has none, so the current
    allocation is polled from a background thread (every ``interval_s``) and
    at explicit :meth:`probe` calls; the result is a sampled peak.
    """

    def __init__(self, device: torch.device, interval_s: float = 0.002):
        self.device = device
        self.interval_s = interval_s
        self.peak = self.start_bytes = 0
        self._stop = threading.Event()
        self._thread = None

    def _read(self) -> int:
        if self.device.type == "mps":
            return int(torch.mps.current_allocated_memory())
        if self.device.type == "cuda":
            return int(torch.cuda.memory_allocated(self.device))
        return 0

    def probe(self) -> None:
        value = self._read()
        if value > self.peak:
            self.peak = value

    def _poll(self):
        while not self._stop.wait(self.interval_s):
            self.probe()

    def start(self) -> None:
        _sync(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start_bytes = self.peak = self._read()
        if self.device.type == "mps" and self.interval_s > 0:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        _sync(self.device)
        self.probe()
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
        if self.device.type == "cuda":
            self.peak = max(self.peak, int(torch.cuda.max_memory_allocated(self.device)))


class PhaseTimer:
    """Synchronized wall-clock laps; ``measure`` laps are excluded from the total."""

    EXCLUDED = ("measure",)

    def __init__(self, device: torch.device):
        self.device = device
        self.totals: Dict[str, float] = {}
        self._t = None

    def start(self):
        _sync(self.device)
        self._t = time.perf_counter()

    def lap(self, name: str):
        _sync(self.device)
        now = time.perf_counter()
        self.totals[name] = self.totals.get(name, 0.0) + now - self._t
        self._t = now

    @property
    def timed_total(self) -> float:
        return sum(v for k, v in self.totals.items() if k not in self.EXCLUDED)


def checkpoint_sha256(ckpt_dir) -> str:
    """Hash of the weight files and quantizers (the refinement inputs/outputs)."""
    ckpt_dir = Path(ckpt_dir)
    digest = hashlib.sha256()
    files = sorted(ckpt_dir.glob("*.safetensors")) + [ckpt_dir / "quantizers.pt"]
    for path in files:
        if not path.is_file():
            continue
        digest.update(path.name.encode())
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                digest.update(chunk)
    return digest.hexdigest()


def require_unrotated(ckpt_dir) -> None:
    """Everything here compares the weights and streams of a checkpoint with the original model's, name by name."""
    from auto_quant.algorithms.transforms.rotation.record import checkpoint_rotation

    if checkpoint_rotation(ckpt_dir) is not None:
        raise ValueError(
            f"{ckpt_dir} holds rotated weights: they and the hidden states are in other coordinates than those of the "
            "original model, so they cannot be compared with it. Quantize with --no-rotate for the Q/K refinement."
        )


def load_checkpoint_tensors(ckpt_dir) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    tensors: Dict[str, torch.Tensor] = {}
    for name in _weight_files(ckpt_dir):
        tensors.update(load_file(str(Path(ckpt_dir) / name)))
    return tensors


def _weight_files(ckpt_dir) -> list[str]:
    """The files a loader takes the weights from, not those of an earlier checkpoint in the same directory."""
    if not (files := sorted(set(weight_map(ckpt_dir).values()))):
        raise FileNotFoundError(f"no *.safetensors weights in {ckpt_dir}")
    return files


def load_quantizers(ckpt_dir) -> dict:
    path = Path(ckpt_dir) / "quantizers.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: Q/K refinement needs the fixed scales / zero-points; "
            "quantize with --disk-layerwise so quantizers.pt is persisted"
        )
    return torch.load(path, map_location="cpu", weights_only=False)


def qk_vectors(attn, X: torch.Tensor, cos, sin):
    """``(q, k)`` as they enter the dot product, ``[S, T, heads, head_dim]``."""
    S, T, _ = X.shape
    h = attn.head_dim
    q = attn.q_proj(X).view(S, T, -1, h)
    k = attn.k_proj(X).view(S, T, -1, h)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    return rotate_half_rope(q, cos, sin), rotate_half_rope(k, cos, sin)


def logit_error(attn, X, cos, sin, q_ref, k_ref, attention_mask=None) -> tuple[float, int]:
    """Direct ``(F, pairs)`` of the module's current q/k against the teacher."""
    q, k = qk_vectors(attn, X, cos, sin)
    hm = lambda t: t.permute(2, 0, 1, 3)  # noqa: E731
    from auto_quant.kernels.qk_attention import attention_metrics
    metrics = attention_metrics(hm(q), hm(k), hm(q_ref), hm(k_ref),
                                attention_calibration(attn, X, q_ref, k_ref, cos, sin, attention_mask))
    # Preserve the original F/(h*pairs) reporting convention.
    return metrics["logit_mse"] * metrics["pairs"] * attn.head_dim, metrics["pairs"]


def module_attention_metrics(attn, X, cos, sin, q_ref, k_ref, mask, *, tile):
    from auto_quant.kernels.qk_attention import attention_metrics
    q, k = qk_vectors(attn, X, cos, sin)
    hm = lambda x: x.permute(2, 0, 1, 3)
    return attention_metrics(hm(q), hm(k), hm(q_ref), hm(k_ref),
                             attention_calibration(attn, X, q_ref, k_ref, cos, sin, mask), tile=tile)


@torch.no_grad()
def check_attention_mapping(attn, X, cos, sin, attention_mask) -> float:
    """Relative error of attention rebuilt from :func:`qk_vectors` vs the module forward.

    Validates the head layout, GQA mapping, RoPE and causal mask the
    refinement assumes (one sequence, causal, no padding).
    """
    ref = attn(hidden_states=X, position_embeddings=(cos, sin), attention_mask=attention_mask)[0]
    q, k = qk_vectors(attn, X, cos, sin)
    _, T, Hq, h = q.shape
    v = attn.v_proj(X).view(1, T, -1, h)
    rep = Hq // k.shape[2]
    k = k.repeat_interleave(rep, dim=2)
    v = v.repeat_interleave(rep, dim=2)
    from auto_quant.kernels.qk_attention import masked_log_probs, visible_mask
    logits = torch.einsum("bthd,buhd->bhtu", q, k) * float(getattr(attn, "scaling", h**-0.5))
    calib = attention_calibration(attn, X, q, k, cos, sin, attention_mask)
    probs = torch.zeros_like(logits)
    for head in range(Hq):
        visible, bias = visible_mask(calib, 0, head, 0, T, device=X.device, dtype=X.dtype)
        probs[0, head] = masked_log_probs(logits[0, head] + bias, visible)[1]
    out = torch.einsum("bhtu,buhd->bthd", probs, v).reshape(1, T, Hq * h)
    out = attn.o_proj(out)
    return float((out - ref).abs().max() / ref.abs().max())


def _module_forward(attn, cos, sin, attention_mask):
    return module_attention(attn, lambda _B: {"position_embeddings": (cos, sin), "attention_mask": attention_mask})


@torch.no_grad()
def attention_output(attn, X, cos, sin, attention_mask, chunk: int = 8) -> torch.Tensor:
    """The attention block's output (after ``o_proj``) for windows ``X`` ``[S, T, d]``, via the module."""
    return _chunked_output(_module_forward(attn, cos, sin, attention_mask), X, chunk=chunk)


def AttentionGuard(attn, X, cos, sin, attention_mask, target, sides) -> AttentionOutputGuard:
    """:class:`~auto_quant.calibration.qk_phase2.AttentionOutputGuard` of ``attn``'s q / k projections."""
    return AttentionOutputGuard(_module_forward(attn, cos, sin, attention_mask), (attn.q_proj, attn.k_proj),
                                sides, X, target)


def _side_from_checkpoint(linear, quantizer, W_saved, n_heads, head_dim, norm, device):
    """Codes / expanded grid of one projection; checks they reproduce the saved weight."""
    try:
        return side_on_grid(W_saved, quantizer, n_heads, head_dim, bias=linear.bias, norm=norm, device=device)
    except ValueError as exc:
        raise ValueError(f"{exc} (the checkpoint and quantizers.pt do not belong together)") from exc


def _independent_requant(side: QKSide, W_fp, H, dXXT, bounds, s: QKRefineSettings) -> int:
    """Original ReQuant Phase-2 on one projection, as the pipeline's deferred job runs it.

    The solve gets what ordinary Phase-2 gets: the statistics as collected
    and the original weight (:func:`~auto_quant.kernels.requant._phase2_statistics`).
    An input channel that is zero on every token has ``H[j, :] = 0`` and
    ``dXXT[:, j] = 0``, so no move on it is ever scored and its code is kept,
    while its teacher column and its reference row ``dXXT[j, :]`` stay in the
    target of the other columns. ``H`` / ``dXXT`` are shared by the q and k
    solves and are not modified. With ``side.storage_dtype`` set the moves
    are scored on the stored weights, like the joint solvers.
    """
    W_orig = W_fp.float().clone()
    H, dX = _phase2_statistics(H, dXXT)
    Q = side.dequant(torch.float32)
    W_int, scale, zero = side.W_int.clone(), side.scale, side.zero
    invperm = None
    if s.act_order:
        # The pipeline's order: Phase-1 sorts by its stabilized diagonal
        # (unobserved channels count as 1).
        order = torch.diag(H).clone()
        order[order == 0] = 1
        perm = torch.argsort(order, descending=True)
        W_orig, Q, W_int, scale, zero = (t[:, perm].contiguous() for t in (W_orig, Q, W_int, scale, zero))
        H = H[perm][:, perm]
        if dX is not None:
            dX = dX[perm][:, perm]
        invperm = torch.argsort(perm)
    cfg = ReQuantConfig(num_sweeps=s.rounds, num_candidates=s.radius,
                        min_gain_eps=s.min_gain_eps, compensation=s.compensation, quiet=True)
    _, W_int, n = requant_from_config(
        W_orig, Q, W_int, scale, zero, H, dX, bounds[0], bounds[1], cfg, weight_dtype=side.storage_dtype
    )
    if invperm is not None:
        W_int = W_int[:, invperm]
    side.W_int.copy_(W_int)
    return int(n)


def _forward_all(layer, hidden, args, kwargs, device):
    for s in range(hidden.shape[0]):
        hidden[s:s + 1] = run_block(layer, hidden[s:s + 1], args, kwargs, device)
    return hidden


@torch.no_grad()
def refine_checkpoint(
    fp_model_path: str,
    ckpt_dir: str,
    out_dir: Optional[str],
    settings: QKRefineSettings,
    device: str,
    *,
    log: Callable[[str], None] = print,
    mem_poll_s: float = 0.002,
    max_layers: Optional[int] = None,
) -> dict:
    """Refine every layer's q/k codes of ``ckpt_dir``; write the result to ``out_dir``."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require_unrotated(ckpt_dir)
    mode = normalize_qk_mode(settings.mode)
    # Objective options apply to the joint solver only; resolve (and reject
    # conflicting ones) before loading anything.
    options = resolve_qk_objective(
        settings.objective, topk=settings.topk, temperature=settings.temperature,
        proj_weight=settings.proj_weight, guard=settings.guard, acceptance=settings.acceptance,
    ) if mode == "alternating" else None
    objective = options.objective if options is not None else None
    full_objective = options is not None and options.full
    label = objective if options is not None else "independent_requant"
    dev = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForCausalLM.from_pretrained(fp_model_path, dtype=torch.float32)
    model.eval()
    model.config.use_cache = False
    analyzer = ModelAnalyzer(model)
    quantizers = load_quantizers(ckpt_dir)
    saved = load_checkpoint_tensors(ckpt_dir)
    if settings.calibration_file:
        tokens = torch.load(settings.calibration_file, map_location="cpu", weights_only=True)
        if not torch.is_tensor(tokens) or tokens.ndim != 2 or tokens.shape != (settings.nsamples, settings.seqlen):
            raise ValueError("calibration-file must contain an [n_samples, seq_len] integer token tensor")
        batches = list(tokens.to(torch.int64).split(1))
    else:
        batches = get_calibration_batches(
            tokenizer, nsamples=settings.nsamples, seqlen=settings.seqlen, seed=settings.seed,
            dataset=settings.dataset, dataset_root=settings.dataset_root,
        )
    cfg = model.config
    n_heads, n_kv = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    layers = analyzer.get_layers()
    n_layers = len(layers) if max_layers is None else min(len(layers), int(max_layers))

    timer = PhaseTimer(dev)
    mem = PeakMemory(dev, mem_poll_s)
    mem.start()
    timer.start()
    hs_t, hs_s, context = _capture_streams(model, analyzer, batches, settings.seqlen, dev, saved)
    args, kwargs = context.resized(0, 1)
    inps = hs_t
    cos, sin = kwargs.get("position_embeddings", (None, None))
    cos, sin = (None if x is None else x.float() for x in (cos, sin))
    timer.lap("capture")

    per_layer = []
    updates: Dict[str, torch.Tensor] = {}
    for li in range(n_layers):
        args, kwargs = context.resized(li, 1)
        layer = layers[li]
        prefix = f"{analyzer.block_path}.{li}."
        layer.to(dev)
        attn = layer.self_attn
        X_t = layer.input_layernorm(hs_t)
        q_ref, k_ref = qk_vectors(attn, X_t, cos, sin)
        guarded = options is not None and options.guard
        O_t = attention_output(attn, X_t, cos, sin, kwargs.get("attention_mask")) if guarded else None
        timer.lap("statistics" if mode == "alternating" else "measure")
        if li == 0 or full_objective:
            rel = check_attention_mapping(attn, X_t[:1], cos, sin, kwargs.get("attention_mask"))
            log(f"attention mapping check (layer {li}, teacher): max rel err {rel:.2e}")
            if rel > 1e-3:
                raise RuntimeError(f"q/k extraction does not reproduce the attention module (rel err {rel:.2e})")
            timer.lap("measure")
        fp_q = attn.q_proj.weight.detach().clone()
        fp_k = attn.k_proj.weight.detach().clone()
        _forward_all(layer, hs_t, args, kwargs, dev)
        timer.lap("teacher_forward")

        # Student block: every saved tensor of this block (fake-quant weights).
        for name, param in layer.named_parameters():
            key = prefix + name
            if key in saved:
                param.data.copy_(saved[key].to(dev, torch.float32))
        X_s = layer.input_layernorm(hs_s)
        names = {"q": prefix + "self_attn.q_proj", "k": prefix + "self_attn.k_proj"}
        q_side, bounds = _side_from_checkpoint(
            attn.q_proj, quantizers[names["q"]], saved[names["q"] + ".weight"], n_heads, attn.head_dim,
            getattr(attn, "q_norm", None), dev)
        k_side, _ = _side_from_checkpoint(
            attn.k_proj, quantizers[names["k"]], saved[names["k"] + ".weight"], n_kv, attn.head_dim,
            getattr(attn, "k_norm", None), dev)
        if full_objective:
            q_side.storage_dtype = saved[names["q"] + ".weight"].dtype
            k_side.storage_dtype = saved[names["k"] + ".weight"].dtype
        timer.lap("statistics")
        F0, pairs = logit_error(attn, X_s, cos, sin, q_ref, k_ref, kwargs.get("attention_mask"))
        timer.lap("measure")

        record = dict(layer=li, objective=label)
        if full_objective:
            module_before = module_attention_metrics(attn, X_s, cos, sin, q_ref, k_ref,
                                                     kwargs.get("attention_mask"), tile=settings.tile)
            timer.lap("exact_module_verification")
        if mode == "alternating":
            guard = None
            if guarded:
                guard = AttentionGuard(attn, X_s, cos, sin, kwargs.get("attention_mask"), O_t, (q_side, k_side))
                timer.lap("guard")
            res = alternating_qk_refine(
                q_side, k_side, attention_calibration(attn, X_s, q_ref, k_ref, cos, sin, kwargs.get("attention_mask")),
                min_int=bounds[0], max_int=bounds[1], radius=settings.radius, rounds=settings.rounds,
                block=settings.block, mem_probe=mem.probe, objective=options.objective, topk=options.topk,
                temperature=options.temperature, proj_weight=options.proj_weight, guard=guard,
                acceptance=options.acceptance,
                tile=settings.tile, max_displacement=settings.max_displacement,
                proposal_budget=settings.proposal_budget, exact_budget=settings.exact_budget,
                proposal_seed=settings.seed, diagnostic_limit=settings.diagnostic_limit,
                near_zero=settings.near_zero, accept_atol=settings.accept_atol,
            )
            record.update(rounds=res["rounds"], kernel_time=res["timers"])
            for key in ("objective_before", "objective_after", "initial_metrics", "final_metrics", "counts",
                        "proxy_accuracy", "proposal_diagnostics", "max_displacement", "acceptance_probability_dtype", "code_changes",
                        "acceptance", "commit_granularity", "committed_updates", "rolled_back_sweeps",
                        "strict_descent_every_code"):
                if key in res:
                    record[key] = res[key]
            if "teacher_mass" in res:
                record["teacher_mass"] = res["teacher_mass"]
            if guard is not None:
                record.update(attn_out_err_before=guard.start, attn_out_err_after=guard.best, guard=guard.log)
                del O_t
            timer.lap("refine")
        else:
            d = X_s.shape[-1]
            H = torch.zeros(d, d, device=dev)
            dXXT = torch.zeros(d, d, device=dev)
            accumulate_hessian_(H, 0, X_s.reshape(-1, d), dXXT=dXXT, fp_inp=X_t.reshape(-1, d).t())
            mem.probe()
            timer.lap("statistics")
            nq = _independent_requant(q_side, fp_q, H, dXXT, bounds, settings)
            nk = _independent_requant(k_side, fp_k, H, dXXT, bounds, settings)
            record.update(q_moves=nq, k_moves=nk)
            del H, dXXT
            timer.lap("refine")

        for side, name, lin in ((q_side, names["q"], attn.q_proj), (k_side, names["k"], attn.k_proj)):
            dtype_saved = saved[name + ".weight"].dtype
            W_new = side.dequant(torch.float32).to(dtype_saved)
            lin.weight.data.copy_(W_new.float())
            updates[name + ".weight"] = W_new.cpu()
        timer.lap("refine")
        if full_objective:
            module_after = module_attention_metrics(attn, X_s, cos, sin, q_ref, k_ref,
                                                    kwargs.get("attention_mask"), tile=settings.tile)
            # Final safeguard for implementation-specific matmul/norm rounding:
            # score the module with exactly the weights that will be serialized.
            value = module_after[objective]
            changed = any(not torch.equal(updates[name + ".weight"], saved[name + ".weight"])
                          for name in names.values())
            kept = not changed or (torch.isfinite(torch.tensor(value)).item() and
                                   value < module_before[objective] - settings.accept_atol)
            if not kept:
                for name, lin in ((names["q"], attn.q_proj), (names["k"], attn.k_proj)):
                    updates[name + ".weight"] = saved[name + ".weight"].clone()
                    lin.weight.data.copy_(saved[name + ".weight"].to(dev, torch.float32))
                module_after = module_before
            record.update(module_objective_before=module_before[objective],
                          module_objective_after=module_after[objective], module_verification_kept=kept)
            timer.lap("exact_module_verification")
        F1, _ = logit_error(attn, X_s, cos, sin, q_ref, k_ref, kwargs.get("attention_mask"))
        timer.lap("measure")
        h = attn.head_dim
        record.update(calib_logit_mse_before=F0 / (h * pairs), calib_logit_mse_after=F1 / (h * pairs),
                      calib_pairs=pairs)
        del X_t, X_s, q_ref, k_ref, q_side, k_side, fp_q, fp_k
        _forward_all(layer, hs_s, args, kwargs, dev)
        timer.lap("student_forward")
        layer.to("cpu")
        mem.probe()
        per_layer.append(record)
        guard_txt = ""
        if "attn_out_err_before" in record:
            rolled = sum(1 for g in record["guard"] if not g["kept"])
            guard_txt = (f" | attn out err {record['attn_out_err_before']:.5e} -> {record['attn_out_err_after']:.5e}"
                         f" ({rolled} sweep(s) rolled back)")
        log(f"layer {li:2d}: calib logit MSE {record['calib_logit_mse_before']:.5e} -> "
            f"{record['calib_logit_mse_after']:.5e} | "
            + (" ".join(f"r{r['round']}:q{r['q_moves']}/k{r['k_moves']}" for r in record["rounds"])
               if mode == "alternating" else f"q{record['q_moves']} k{record['k_moves']} moves")
            + guard_txt + f" | {timer.timed_total:.1f}s")
    timer.lap("student_forward")
    mem.stop()

    result = dict(
        mode=mode,
        objective=label,
        objective_options=asdict(options) if options is not None else None,
        settings=asdict(settings),
        device=str(dev),
        source_checkpoint=str(ckpt_dir),
        source_sha256=checkpoint_sha256(ckpt_dir),
        layers_refined=n_layers,
        refinement_wall_s=timer.timed_total,
        phase_s=dict(timer.totals),
        peak_allocated_bytes=mem.peak if dev.type != "cpu" else None,
        start_allocated_bytes=mem.start_bytes,
        peak_method="cuda max_memory_allocated" if dev.type == "cuda" else
        (f"mps current_allocated_memory sampled every {mem_poll_s * 1e3:.0f} ms + probes" if dev.type == "mps"
         else "not applicable: CPU run; no accelerator memory measured"),
        calibration_tokens=int(inps.shape[0] * inps.shape[1]),
        calibration_sha256=token_windows_sha256(batches),
        solver_dtype="float32",
        runtime=runtime_metadata(dev),
        per_layer=per_layer,
    )
    if out_dir is not None:
        save_refined_checkpoint(ckpt_dir, out_dir, updates)
        result["output_checkpoint"] = str(out_dir)
        result["output_sha256"] = checkpoint_sha256(out_dir)
        with open(Path(out_dir) / "qk_refinement.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return result


def save_refined_checkpoint(src_dir, out_dir, updates: Dict[str, torch.Tensor]) -> None:
    """Copy ``src_dir`` (same format) with the refined q/k weights substituted, in place of a checkpoint in ``out_dir``."""
    from safetensors.torch import load_file, save_file

    from auto_quant.algorithms.transforms.rotation.record import checkpoint_settings

    src_dir, pending = Path(src_dir), dict(updates)
    with replaced_checkpoint(out_dir, checkpoint_settings(src_dir)) as staged:
        for path in src_dir.iterdir():
            if path.is_file() and path.suffix != ".safetensors":
                shutil.copy2(path, staged / path.name)
        for name in _weight_files(src_dir):
            tensors = load_file(str(src_dir / name))
            for key in list(tensors):
                if key in pending:
                    new = pending.pop(key)
                    if new.shape != tensors[key].shape or new.dtype != tensors[key].dtype:
                        raise ValueError(f"refined {key} does not match the saved tensor")
                    tensors[key] = new.contiguous()
            save_file(tensors, str(staged / name), metadata={"format": "pt"})
        if pending:
            raise KeyError(f"refined tensors missing from the checkpoint: {sorted(pending)[:4]}")


@torch.no_grad()
def heldout_logit_mse(fp_model_path: str, ckpt_dir: str, windows, device: str) -> dict:
    """Masked q/k logit MSE per visible pair of ``ckpt_dir`` vs the FP model on held-out windows.

    Teacher and student hidden states are propagated block by block (each
    side through its own weights); per layer the student's logits are
    compared with the teacher's on the same tokens.
    """
    from transformers import AutoModelForCausalLM

    require_unrotated(ckpt_dir)
    dev = torch.device(device)
    model = AutoModelForCausalLM.from_pretrained(fp_model_path, dtype=torch.float32)
    model.eval()
    model.config.use_cache = False
    analyzer = ModelAnalyzer(model)
    saved = load_checkpoint_tensors(ckpt_dir)
    seqlen = int(windows[0].shape[1])
    hs_t, hs_s, context = _capture_streams(model, analyzer, windows, seqlen, dev, saved)
    args, kwargs = context.resized(0, 1)
    inps = hs_t
    cos, sin = (None if t is None else t.float() for t in kwargs.get("position_embeddings", (None, None)))
    per_layer, F_sum, pair_sum = [], 0.0, 0
    for li, layer in enumerate(analyzer.get_layers()):
        args, kwargs = context.resized(li, 1)
        prefix = f"{analyzer.block_path}.{li}."
        layer.to(dev)
        attn = layer.self_attn
        q_ref, k_ref = qk_vectors(attn, layer.input_layernorm(hs_t), cos, sin)
        _forward_all(layer, hs_t, args, kwargs, dev)
        for name, param in layer.named_parameters():
            if prefix + name in saved:
                param.data.copy_(saved[prefix + name].to(dev, torch.float32))
        F, pairs = logit_error(attn, layer.input_layernorm(hs_s), cos, sin, q_ref, k_ref, kwargs.get("attention_mask"))
        _forward_all(layer, hs_s, args, kwargs, dev)
        layer.to("cpu")
        per_layer.append(F / (attn.head_dim * pairs))
        F_sum += F / attn.head_dim
        pair_sum += pairs
    return dict(heldout_logit_mse=F_sum / pair_sum, per_layer=per_layer,
                heldout_tokens=int(inps.shape[0] * inps.shape[1]))


@torch.no_grad()
def _attention_divergence(q_s, k_s, q_t, k_t) -> tuple[float, float, int, int]:
    """``(sum KL(p* || p) over queries, sum scaled-logit sq. error over visible pairs, queries, pairs)``.

    Inputs ``[S, T, heads, h]`` as :func:`qk_vectors` returns them; causal, no padding.
    """
    S, T, Hq, h = q_s.shape
    rep = Hq // k_s.shape[2]
    mask = torch.ones(T, T, dtype=torch.bool, device=q_s.device).tril()
    kl = mse = 0.0
    for s in range(S):
        def logits(q, k):
            return torch.einsum("thd,uhd->htu", q[s], k[s].repeat_interleave(rep, 1)) * h ** -0.5

        zs, zt = logits(q_s, k_s), logits(q_t, k_t)
        mse += float(((zs - zt).square() * mask).sum())
        lps = zs.masked_fill(~mask, float("-inf")).log_softmax(-1)
        lpt = zt.masked_fill(~mask, float("-inf")).log_softmax(-1)
        kl += float(torch.where(mask, lpt.exp() * (lpt - lps), torch.zeros_like(lpt)).sum())
    return kl, mse, S * T * Hq, S * int(mask.sum()) * Hq


@torch.no_grad()
def heldout_attention_metrics(fp_model_path: str, ckpt_dir: str, windows, device: str, *, tile=32,
                             max_layers=None) -> dict:
    """Per-layer attention fidelity of ``ckpt_dir`` vs the FP model on held-out windows.

    Teacher and student hidden states are propagated block by block, each
    through its own weights. Per layer: scaled-logit MSE per visible pair (the
    original refinement objective), mean ``KL(p* || p)`` per query and head,
    and the attention block's output error ``||O - O*||^2 / ||O*||^2``.
    """
    from transformers import AutoModelForCausalLM

    require_unrotated(ckpt_dir)
    dev = torch.device(device)
    model = AutoModelForCausalLM.from_pretrained(fp_model_path, dtype=torch.float32)
    model.eval()
    model.config.use_cache = False
    analyzer = ModelAnalyzer(model)
    saved = load_checkpoint_tensors(ckpt_dir)
    seqlen = int(windows[0].shape[1])
    hs_t, hs_s, context = _capture_streams(model, analyzer, windows, seqlen, dev, saved)
    args, kwargs = context.resized(0, 1)
    inps = hs_t
    cos, sin = (None if t is None else t.float() for t in kwargs.get("position_embeddings", (None, None)))
    mask = kwargs.get("attention_mask")
    from auto_quant.kernels.qk_attention import attention_metrics
    logit, kls, outs, prob_mses, layer_sums = [], [], [], [], []
    total_kl = total_mse = total_logit = total_out_error = total_out_reference = 0.0
    total_rows = total_pairs = 0
    for li, layer in enumerate(analyzer.get_layers()):
        if max_layers is not None and li >= max_layers:
            break
        args, kwargs = context.resized(li, 1)
        mask = kwargs.get("attention_mask")
        prefix = f"{analyzer.block_path}.{li}."
        layer.to(dev)
        attn = layer.self_attn
        X_t = layer.input_layernorm(hs_t)
        q_t, k_t = qk_vectors(attn, X_t, cos, sin)
        O_t = attention_output(attn, X_t, cos, sin, mask)
        del X_t
        _forward_all(layer, hs_t, args, kwargs, dev)
        for name, param in layer.named_parameters():
            if prefix + name in saved:
                param.data.copy_(saved[prefix + name].to(dev, torch.float32))
        X_s = layer.input_layernorm(hs_s)
        q_s, k_s = qk_vectors(attn, X_s, cos, sin)
        O_s = attention_output(attn, X_s, cos, sin, mask)
        hm = lambda x: x.permute(2, 0, 1, 3)
        metrics = attention_metrics(hm(q_s), hm(k_s), hm(q_t), hm(k_t),
                                    attention_calibration(attn, X_s, q_t, k_t, cos, sin, mask), tile=tile)
        error, reference = _square_sum(O_s - O_t), _square_sum(O_t)
        if reference <= 0:
            raise ValueError("teacher attention output has zero energy; relative error is undefined")
        logit.append(metrics["logit_mse"])
        kls.append(metrics["attention_kl"])
        prob_mses.append(metrics["attention_prob_mse"])
        outs.append(error / reference)
        layer_sums.append(dict(output_error_squared_sum=error, teacher_output_squared_sum=reference,
                               valid_query_head_rows=metrics["rows"], visible_pairs=metrics["pairs"]))
        total_kl += metrics["attention_kl"] * metrics["rows"]
        total_mse += metrics["attention_prob_mse"] * metrics["rows"]
        total_logit += metrics["logit_mse"] * metrics["pairs"]
        total_rows += metrics["rows"]
        total_pairs += metrics["pairs"]
        total_out_error += error
        total_out_reference += reference
        del X_s, q_s, k_s, q_t, k_t, O_s, O_t
        _forward_all(layer, hs_s, args, kwargs, dev)
        layer.to("cpu")
    n = len(kls)
    return dict(per_layer_logit_mse=logit, per_layer_kl=kls, per_layer_attn_out_err=outs,
                per_layer_prob_mse=prob_mses, per_layer_sums=layer_sums,
                heldout_attention_kl=total_kl / total_rows,
                heldout_attention_prob_mse=total_mse / total_rows,
                heldout_attention_output_relative_squared_error=total_out_error / total_out_reference,
                heldout_logit_mse=total_logit / total_pairs,
                output_metric="sum_layer,window,token,channel ||student_attn_after_WO - teacher_attn_after_WO||^2 / "
                              "sum_layer,window,token,channel ||teacher_attn_after_WO||^2; own inputs, V and WO",
                mean_kl=sum(kls) / n, mean_attn_out_err=sum(outs) / n, max_kl=max(kls),
                heldout_sha256=token_windows_sha256(windows),
                heldout_tokens=int(inps.shape[0] * inps.shape[1]))
