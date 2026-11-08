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
  on the joint pre-softmax logits against the teacher's ``q``/``k``.

Calibration windows come from the pipeline's loader. Teacher (full
precision) and student (quantized, refined so far) hidden states are carried
block by block as in the calibration driver.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import torch

from auto_quant.calibration.data import get_calibration_batches
from auto_quant.calibration.driver import _capture_block_inputs
from auto_quant.kernels.hessian import accumulate_hessian_
from auto_quant.kernels.qk_refine import (
    QKCalibration,
    QKSide,
    alternating_qk_refine,
    normalize_qk_mode,
    qk_logit_loss,
    rotate_half_rope,
)
from auto_quant.kernels.requant import ReQuantConfig, _recover_w_int, requant_from_config
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.block_replay import run_block


@dataclass
class QKRefineSettings:
    mode: str = "alternating"
    rounds: int = 4
    """Q sweeps and K sweeps (``independent``: ReQuant ``num_sweeps`` per projection)."""
    radius: int = 2
    """Integer search radius (ReQuant ``num_candidates``)."""
    beta: float = 0.3
    """``independent`` only: ReQuant activation-mismatch weight."""
    min_gain_eps: float = 0.2
    """``independent`` only: ReQuant relative acceptance threshold."""
    act_order: bool = True
    """``independent`` only: sweep columns by descending ``diag(H)`` like the pipeline's jobs."""
    block: int = 64
    """``alternating`` only: column block of the exact intra-block refresh."""
    nsamples: int = 128
    seqlen: int = 2048
    seed: int = 0
    dataset: str = "wikitext2"
    dataset_root: Optional[str] = None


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


def load_checkpoint_tensors(ckpt_dir) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    tensors: Dict[str, torch.Tensor] = {}
    for path in sorted(Path(ckpt_dir).glob("*.safetensors")):
        tensors.update(load_file(str(path)))
    if not tensors:
        raise FileNotFoundError(f"no *.safetensors weights in {ckpt_dir}")
    return tensors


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
        k = attn.k_norm(k)
    return rotate_half_rope(q, cos, sin), rotate_half_rope(k, cos, sin)


def logit_error(attn, X, cos, sin, q_ref, k_ref) -> tuple[float, int]:
    """Direct ``(F, pairs)`` of the module's current q/k against the teacher."""
    q, k = qk_vectors(attn, X, cos, sin)
    hm = lambda t: t.permute(2, 0, 1, 3)  # noqa: E731
    return qk_logit_loss(hm(q), hm(k), hm(q_ref), hm(k_ref))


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
    logits = torch.einsum("bthd,buhd->bhtu", q, k) * h**-0.5
    causal = torch.ones(T, T, dtype=torch.bool, device=X.device).tril()
    probs = logits.masked_fill(~causal, float("-inf")).softmax(-1)
    out = torch.einsum("bhtu,buhd->bthd", probs, v).reshape(1, T, Hq * h)
    out = attn.o_proj(out)
    return float((out - ref).abs().max() / ref.abs().max())


def _side_from_checkpoint(linear, quantizer, W_saved, n_heads, head_dim, norm, device):
    """Codes / expanded grid of one projection; checks they reproduce the saved weight."""
    W = W_saved.to(device=device, dtype=torch.float32)
    W_int = _recover_w_int(W, quantizer)
    scale, zero = quantizer.expanded_params(W.shape[1], device=device)
    scale = scale.float().expand_as(W).contiguous()
    maxq = int(quantizer.maxq.item())
    if quantizer.sym:
        zero = torch.zeros_like(W)
        bounds = (-(maxq + 1), maxq)
    else:
        zero = zero.float().expand_as(W).contiguous()
        bounds = (0, maxq)
    side = QKSide(
        W_int, scale, zero, n_heads, head_dim,
        bias=None if linear.bias is None else linear.bias.detach().float(),
        norm_weight=None if norm is None else norm.weight.detach().float(),
        norm_eps=float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))) if norm is not None else 1e-6,
    )
    rebuilt = side.dequant(torch.float32).to(W_saved.dtype)
    mismatched = int((rebuilt.cpu() != W_saved).sum())
    if mismatched:
        raise ValueError(
            f"{mismatched} weights are not reproduced by the persisted quantizer grid; "
            "the checkpoint and quantizers.pt do not belong together"
        )
    return side, bounds


def _independent_requant(side: QKSide, W_fp, H, dXXT, bounds, s: QKRefineSettings) -> int:
    """Original ReQuant Phase-2 on one projection, as the pipeline's deferred job runs it."""
    W_orig = W_fp.float().clone()
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W_orig[:, dead] = 0
    dX = None if dXXT is None else dXXT.clone()
    if dX is not None:
        dX[:, dead] = 0
    Q = side.dequant(torch.float32)
    W_int, scale, zero = side.W_int.clone(), side.scale, side.zero
    invperm = None
    if s.act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W_orig, Q, W_int, scale, zero = (t[:, perm].contiguous() for t in (W_orig, Q, W_int, scale, zero))
        H = H[perm][:, perm]
        if dX is not None:
            dX = dX[perm][:, perm]
        invperm = torch.argsort(perm)
    cfg = ReQuantConfig(num_sweeps=s.rounds, num_candidates=s.radius, beta=s.beta,
                        min_gain_eps=s.min_gain_eps, quiet=True)
    _, W_int, n = requant_from_config(W_orig, Q, W_int, scale, zero, H, dX, bounds[0], bounds[1], cfg)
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

    mode = normalize_qk_mode(settings.mode)
    dev = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForCausalLM.from_pretrained(fp_model_path, dtype=torch.float32)
    model.eval()
    model.config.use_cache = False
    analyzer = ModelAnalyzer(model)
    quantizers = load_quantizers(ckpt_dir)
    saved = load_checkpoint_tensors(ckpt_dir)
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
    inps, args, kwargs = _capture_block_inputs(model, analyzer, batches, settings.seqlen, dev)
    cos, sin = kwargs["position_embeddings"]
    cos, sin = cos.float(), sin.float()
    hs_t = inps
    hs_s = inps.clone()
    timer.lap("capture")

    per_layer = []
    updates: Dict[str, torch.Tensor] = {}
    for li in range(n_layers):
        layer = layers[li]
        prefix = f"{analyzer.block_path}.{li}."
        layer.to(dev)
        attn = layer.self_attn
        X_t = layer.input_layernorm(hs_t)
        q_ref, k_ref = qk_vectors(attn, X_t, cos, sin)
        timer.lap("statistics" if mode == "alternating" else "measure")
        if li == 0:
            rel = check_attention_mapping(attn, X_t[:1], cos, sin, kwargs.get("attention_mask"))
            log(f"attention mapping check (layer 0, teacher): max rel err {rel:.2e}")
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
        timer.lap("statistics")
        F0, pairs = logit_error(attn, X_s, cos, sin, q_ref, k_ref)
        timer.lap("measure")

        record = dict(layer=li)
        if mode == "alternating":
            res = alternating_qk_refine(
                q_side, k_side, QKCalibration(X_s, q_ref, k_ref, cos, sin),
                min_int=bounds[0], max_int=bounds[1], radius=settings.radius, rounds=settings.rounds,
                block=settings.block, mem_probe=mem.probe,
            )
            record.update(rounds=res["rounds"], kernel_time=res["timers"])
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

        dtype_saved = saved[names["q"] + ".weight"].dtype
        for side, name, lin in ((q_side, names["q"], attn.q_proj), (k_side, names["k"], attn.k_proj)):
            W_new = side.dequant(torch.float32).to(dtype_saved)
            lin.weight.data.copy_(W_new.float())
            updates[name + ".weight"] = W_new.cpu()
        timer.lap("refine")
        F1, _ = logit_error(attn, X_s, cos, sin, q_ref, k_ref)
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
        log(f"layer {li:2d}: calib logit MSE {record['calib_logit_mse_before']:.5e} -> "
            f"{record['calib_logit_mse_after']:.5e} | "
            + (" ".join(f"r{r['round']}:q{r['q_moves']}/k{r['k_moves']}" for r in record["rounds"])
               if mode == "alternating" else f"q{record['q_moves']} k{record['k_moves']} moves")
            + f" | {timer.timed_total:.1f}s")
    timer.lap("student_forward")
    mem.stop()

    result = dict(
        mode=mode,
        settings=asdict(settings),
        device=str(dev),
        source_checkpoint=str(ckpt_dir),
        source_sha256=checkpoint_sha256(ckpt_dir),
        layers_refined=n_layers,
        refinement_wall_s=timer.timed_total,
        phase_s=dict(timer.totals),
        peak_allocated_bytes=mem.peak,
        start_allocated_bytes=mem.start_bytes,
        peak_method="cuda max_memory_allocated" if dev.type == "cuda" else
        f"mps current_allocated_memory sampled every {mem_poll_s * 1e3:.0f} ms + probes",
        calibration_tokens=int(inps.shape[0] * inps.shape[1]),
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
    """Copy ``src_dir`` (same format) with the refined q/k weights substituted."""
    from safetensors.torch import load_file, save_file

    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in src_dir.iterdir():
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copy2(path, out_dir / path.name)
    pending = dict(updates)
    for path in sorted(src_dir.glob("*.safetensors")):
        tensors = load_file(str(path))
        for key in list(tensors):
            if key in pending:
                new = pending.pop(key)
                if new.shape != tensors[key].shape or new.dtype != tensors[key].dtype:
                    raise ValueError(f"refined {key} does not match the saved tensor")
                tensors[key] = new.contiguous()
        save_file(tensors, str(out_dir / path.name), metadata={"format": "pt"})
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

    dev = torch.device(device)
    model = AutoModelForCausalLM.from_pretrained(fp_model_path, dtype=torch.float32)
    model.eval()
    model.config.use_cache = False
    analyzer = ModelAnalyzer(model)
    saved = load_checkpoint_tensors(ckpt_dir)
    seqlen = int(windows[0].shape[1])
    inps, args, kwargs = _capture_block_inputs(model, analyzer, windows, seqlen, dev)
    cos, sin = (t.float() for t in kwargs["position_embeddings"])
    hs_t, hs_s = inps, inps.clone()
    per_layer, F_sum, pair_sum = [], 0.0, 0
    for li, layer in enumerate(analyzer.get_layers()):
        prefix = f"{analyzer.block_path}.{li}."
        layer.to(dev)
        attn = layer.self_attn
        q_ref, k_ref = qk_vectors(attn, layer.input_layernorm(hs_t), cos, sin)
        _forward_all(layer, hs_t, args, kwargs, dev)
        for name, param in layer.named_parameters():
            if prefix + name in saved:
                param.data.copy_(saved[prefix + name].to(dev, torch.float32))
        F, pairs = logit_error(attn, layer.input_layernorm(hs_s), cos, sin, q_ref, k_ref)
        _forward_all(layer, hs_s, args, kwargs, dev)
        layer.to("cpu")
        per_layer.append(F / (attn.head_dim * pairs))
        F_sum += F / attn.head_dim
        pair_sum += pairs
    return dict(heldout_logit_mse=F_sum / pair_sum, per_layer=per_layer,
                heldout_tokens=int(inps.shape[0] * inps.shape[1]))
