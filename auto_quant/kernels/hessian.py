# Hessian utilities for GPTQ / GPTAQ block quantization.
#
# Device policy (highest priority first):
#   1. ``configure_hessian_device(...)`` / ExperimentConfig ``hessian_device``
#   2. env ``GPTQ_HESSIAN_USE_CPU`` when preference is ``auto``
#      * ``0`` / ``false`` / ``off``: keep workspaces on the compute GPU
#      * otherwise: CPU when cols are wide or the matrix exceeds a byte cap
#   3. size heuristic (``GPTQ_HESSIAN_CPU_MIN_COLS``, ``GPTQ_HESSIAN_GPU_MAX_BYTES``)

from __future__ import annotations

import contextlib
import gc
import logging
import math
import os

import torch

_DEFAULT_HESSIAN_CPU_MIN_COLS = 16384

# Run-level preference set by the calibration driver. ``auto`` defers to env + size.
_hessian_device_pref: str = "auto"


def cleanup_memory(
    verbos: bool = False,
    *,
    collect: bool = True,
    empty_cache: bool = True,
) -> None:
    """Optionally free Python / CUDA cached memory.

    Prefer dropping tensor references on hot paths (per-linear ``free``).
    Reserve ``collect`` / ``empty_cache`` for phase boundaries (disk resume,
    end of capture, etc.) — both are expensive and hurt MoE expert-parallel
    ranks that finish early and wait on NCCL.
    """
    if collect:
        gc.collect()
    if empty_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()


def configure_hessian_device(pref: str | None = "auto") -> None:
    """Set the process-wide Hessian storage / Cholesky device preference.

    Accepted values: ``auto``, ``cpu``, ``gpu``, ``cuda`` (alias of ``gpu``).
    """
    global _hessian_device_pref
    if pref is None or str(pref).strip() == "":
        _hessian_device_pref = "auto"
        return
    p = str(pref).strip().lower()
    if p == "cuda":
        p = "gpu"
    if p not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"hessian_device must be auto|cpu|gpu|cuda, got {pref!r}"
        )
    _hessian_device_pref = p


def get_hessian_device_pref() -> str:
    """Return the current Hessian device preference (``auto`` / ``cpu`` / ``gpu``)."""
    return _hessian_device_pref


def _hessian_env_force_gpu() -> bool:
    v = os.environ.get("GPTQ_HESSIAN_USE_CPU", "auto").strip().lower()
    return v in ("0", "false", "no", "off")


def hessian_workspace_on_cpu(cols: int, dev: torch.device, nbytes: int | None = None) -> bool:
    """Whether ``cols×cols`` Hessian workspaces should use CPU."""
    pref = _hessian_device_pref
    if pref == "cpu":
        return True
    if pref == "gpu":
        return False
    # auto
    if _hessian_env_force_gpu():
        return False
    min_cols_cpu = int(
        os.environ.get("GPTQ_HESSIAN_CPU_MIN_COLS", str(_DEFAULT_HESSIAN_CPU_MIN_COLS))
    )
    gpu_max_bytes = int(
        os.environ.get("GPTQ_HESSIAN_GPU_MAX_BYTES", str(2 * 1024 * 1024 * 1024))
    )
    if nbytes is None:
        nbytes = cols * cols * 4
    return cols >= min_cols_cpu or (dev.type == "cuda" and nbytes > gpu_max_bytes)


def hessian_storage_device(cols: int, dev: torch.device) -> torch.device:
    """Device for ``H`` / ``dXXT`` during calibration accumulation."""
    if hessian_workspace_on_cpu(cols, dev):
        return torch.device("cpu")
    return dev


#: Experimental (``requant.precision=mixed``): dtype of the per-batch products
#: when it differs from the accumulators' (float32 products summed in float64).
#: ``None``: products in the accumulator's dtype, as always.
_PRODUCT_DTYPE: torch.dtype | None = None


@contextlib.contextmanager
def product_dtype(dtype: torch.dtype | None):
    """Run the statistics products of the enclosed collection in ``dtype`` (``None``: unchanged)."""
    global _PRODUCT_DTYPE
    previous = _PRODUCT_DTYPE
    _PRODUCT_DTYPE = dtype
    try:
        yield
    finally:
        _PRODUCT_DTYPE = previous


def accumulate_hessian_(
    H: torch.Tensor,
    n_acc: int,
    inp: torch.Tensor,
    *,
    dXXT: torch.Tensor | None = None,
    fp_inp: torch.Tensor | None = None,
    row_energy=None,
    token_weight: torch.Tensor | None = None,
) -> int:
    """Fold one batch of layer inputs into running ``H`` (and ``dXXT``) in place.

    ``token_weight`` (``[tokens]``, experimental) weights every token's
    contribution to all statistics of this call: inputs and paired inputs are
    scaled by its square root, so ``H``, ``dXXT`` and the row energies are the
    statistics of one weighted least-squares problem. The token count is
    unchanged (a common factor moves no decision).

    ``H`` is the token-normalized ``2/n * sum(x x^T)`` shared by GPTQ, GPTAQ and
    ReQuant: counting tokens (``batch * seq``) makes batched and window-at-a-
    time collection agree, including uneven final batches. ``dXXT`` (when
    given) is rescaled with ``H``; with ``fp_inp`` (the matching FP inputs,
    ``[cols, tokens]``, the same tokens in the same order as ``inp``) it also
    accumulates ``(X_fp - X_q) X_q^T``. A different shape raises, before
    anything is modified.

    ``row_energy`` is a sequence of ``(acc, weight)`` pairs, one per linear
    reading this input: ``acc`` (``[out]``) is that linear's running
    ``(2/n) sum_t [weight (x_fp,t - x_q,t)]^2``, the per-output-row energy of
    the input mismatch seen through the original ``weight`` (``[out, cols]``).
    It is the part of the paired objective that ``H`` and ``dXXT`` do not
    hold (``requant.threshold=exact``), costs one ``out x tokens`` product per
    batch and no ``cols x cols`` matrix, and is averaged over tokens exactly
    like ``H``. It needs ``fp_inp``.

    An empty batch (a routed expert that was called without a token) carries
    no evidence: the statistics and the count are returned unchanged.

    Inputs are moved to the accumulator's device and dtype (float32 in every
    default path) before the products, so block computation on CUDA may
    accumulate into CPU storage (``hessian_device=cpu`` or the size
    heuristic). Returns the new count.
    """
    if inp.dim() == 2:
        inp = inp.unsqueeze(0)
    tmp = inp.shape[0] * inp.shape[1]
    inp = inp.reshape(-1, inp.shape[-1]).t()
    if token_weight is not None and token_weight.numel() != inp.shape[1]:
        raise ValueError(
            f"token_weight has {token_weight.numel()} entries for {inp.shape[1]} tokens."
        )
    if dXXT is not None and fp_inp is not None and tuple(fp_inp.shape) != tuple(inp.shape):
        # Paired statistics need the same tokens on both sides; a count
        # mismatch (e.g. routed experts) must never be paired by position.
        raise ValueError(
            "paired inputs must cover the same tokens: full-precision inputs are "
            f"{tuple(fp_inp.shape)}, quantized-stream inputs {tuple(inp.shape)} ([features, tokens])."
        )
    if row_energy and fp_inp is None:
        raise ValueError("row_energy needs the paired full-precision inputs (fp_inp).")
    if tmp == 0:
        return n_acc
    factor = n_acc / (n_acc + tmp)
    H.mul_(factor)
    if dXXT is not None:
        dXXT.mul_(factor)
    for acc, _weight in row_energy or ():
        acc.mul_(factor)
    n_acc += tmp
    hdev = H.device
    work = _PRODUCT_DTYPE or H.dtype  # float32 unless the caller asked for float64 statistics
    inp = math.sqrt(2 / n_acc) * (inp.float() if work == torch.float32 else inp.to(work)).to(hdev)
    root = None
    if token_weight is not None:
        root = token_weight.reshape(1, -1).to(device=hdev, dtype=work).sqrt()
        inp = inp * root
    H.add_(inp.matmul(inp.t()).to(H.dtype))
    if dXXT is not None and fp_inp is not None:
        if dXXT.device != hdev:
            raise ValueError(
                f"H ({hdev}) and dXXT ({dXXT.device}) must share a storage device."
            )
        fp_row = fp_inp.to(device=hdev, dtype=work)
        if root is not None:
            fp_row = fp_row * root
        delta = fp_row * math.sqrt(2 / n_acc) - inp
        dXXT.add_(delta.matmul(inp.t()).to(dXXT.dtype))
        for acc, weight in row_energy or ():
            _accumulate_row_energy_(acc, weight, delta)
    elif row_energy:
        fp_row = fp_inp.to(device=hdev, dtype=work)
        if root is not None:
            fp_row = fp_row * root
        delta = fp_row * math.sqrt(2 / n_acc) - inp
        for acc, weight in row_energy:
            _accumulate_row_energy_(acc, weight, delta)
    return n_acc


def accumulate_target_(
    H: torch.Tensor,
    cross: torch.Tensor,
    energy: torch.Tensor,
    n_acc: int,
    feat: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    token_weight: torch.Tensor | None = None,
    radial: torch.Tensor | None = None,
) -> int:
    """Fold one batch of an explicit-target least-squares problem into its statistics.

    ``radial`` (``[tokens, out]`` unit vectors, experimental): the mismatch
    ``T_t - W D_t`` loses its component along ``radial_t`` before it enters
    ``cross`` and ``energy``, i.e. the statistics are those of the target
    ``W D_t + P_t (T_t - W D_t)`` with ``P_t = I - radial_t radial_t^T``.
    ``H`` is unchanged by it.

    ``token_weight`` (``[tokens]``, experimental): the statistics of the
    weighted problem ``sum_t omega_t |T_t - Q D_t|^2`` (features and residuals
    are scaled by ``sqrt(omega_t)``); the token count is unchanged.

    ``feat`` (``[tokens, in]``: the inputs ``D`` the stored weight multiplies)
    and ``target`` (``[tokens, out]``: ``T``, what the weight's output should
    be) cover the same tokens in the same order. With the original ``weight``
    (``[out, in]``), ``k = 2/n`` and ``n`` the token count, the running
    statistics are

        H      = k sum_t D_t D_t^T                    ([in, in])
        cross  = k sum_t (T_t - W D_t) D_t^T          ([out, in])
        energy = k sum_t (T_t - W D_t)^2  per row     ([out])

    so that for any ``Q`` the row loss ``k sum_t (T_t - Q D_t)_i^2`` equals
    ``e H e^T + 2 e.cross_i + energy_i`` with ``e = W_i - Q_i``. All three are
    token-normalized exactly like :func:`accumulate_hessian_`, and an empty
    batch changes nothing. The products run in float32 on ``H``'s device (the
    operands are cast before the subtraction); the squares are summed in
    float64. Returns the new token count.
    """
    feat = feat.reshape(-1, feat.shape[-1])
    target = target.reshape(-1, target.shape[-1])
    if feat.shape[0] != target.shape[0]:
        raise ValueError(
            "target statistics need features and targets of the same tokens: "
            f"{feat.shape[0]} feature rows, {target.shape[0]} target rows."
        )
    if tuple(cross.shape) != (target.shape[1], feat.shape[1]) or tuple(weight.shape) != tuple(cross.shape):
        raise ValueError(
            f"cross statistic {tuple(cross.shape)} / weight {tuple(weight.shape)} do not match "
            f"targets x features ({target.shape[1]}, {feat.shape[1]})."
        )
    tmp = feat.shape[0]
    if tmp == 0:
        return n_acc
    factor = n_acc / (n_acc + tmp)
    H.mul_(factor)
    cross.mul_(factor)
    energy.mul_(factor)
    n_acc += tmp
    hdev = H.device
    work = _PRODUCT_DTYPE or H.dtype  # float32 unless the caller asked for float64 statistics
    scale = math.sqrt(2 / n_acc)
    feat = feat.to(device=hdev, dtype=work) * scale
    residual = target.to(device=hdev, dtype=work) * scale
    if token_weight is not None:
        if token_weight.numel() != tmp:
            raise ValueError(f"token_weight has {token_weight.numel()} entries for {tmp} tokens.")
        root = token_weight.reshape(-1, 1).to(device=hdev, dtype=work).sqrt()
        feat = feat * root
        residual = residual * root
    H.add_(feat.t().matmul(feat).to(H.dtype))
    residual.sub_(feat.matmul(weight.detach().to(device=hdev, dtype=work).t()))
    if radial is not None:
        if tuple(radial.shape) != tuple(residual.shape):
            raise ValueError(
                f"radial directions {tuple(radial.shape)} do not match the targets {tuple(residual.shape)}."
            )
        unit = radial.to(device=hdev, dtype=work)
        residual.sub_(unit * (unit * residual).sum(dim=1, keepdim=True))
    cross.add_(residual.t().matmul(feat).to(cross.dtype))
    if hdev.type == "mps":  # MPS has no float64
        energy.add_(residual.square_().sum(dim=0))
    else:
        energy.add_(residual.double().square_().sum(dim=0).to(energy.dtype))
    return n_acc


#: Elements of one ``out x tokens`` product of the row-energy accumulation
#: (128 MiB of float32); longer batches are folded in token chunks.
_ROW_ENERGY_CHUNK_ELEMENTS = 1 << 25


def _accumulate_row_energy_(acc: torch.Tensor, weight: torch.Tensor, delta: torch.Tensor) -> None:
    """``acc += sum_t (weight @ delta[:, t])^2`` per output row, in token chunks.

    ``delta`` is ``[cols, tokens]``, already scaled by ``sqrt(2/n)``. The
    products run in float32 on ``delta``'s device; the squares are summed in
    float64 so that long streams do not lose small rows.
    """
    weight = weight.detach().to(device=delta.device, dtype=delta.dtype)
    step = max(1, _ROW_ENERGY_CHUNK_ELEMENTS // max(1, weight.shape[0]))
    total = torch.zeros(weight.shape[0], dtype=torch.float64, device="cpu")
    wide = delta.device.type != "mps"  # MPS has no float64
    if wide:
        total = total.to(delta.device)
    for start in range(0, delta.shape[1], step):
        out = weight.matmul(delta[:, start : start + step])
        part = out.double().square_().sum(dim=1) if wide else out.square_().sum(dim=1).cpu().double()
        total.add_(part)
    acc.add_(total.to(device=acc.device, dtype=acc.dtype))


def cholesky_inverse_hessian(H: torch.Tensor, *, dev: torch.device) -> torch.Tensor:
    """Upper Cholesky factor of ``H^{-1}`` after damping on the diagonal of ``H``."""
    cols = H.shape[0]
    nbytes = H.numel() * H.element_size()
    use_cpu = hessian_workspace_on_cpu(cols, dev, nbytes)
    work = torch.device("cpu") if use_cpu else dev
    if H.device != work:
        if use_cpu:
            logging.info(
                "Hessian Cholesky %dx%d (%.2f GiB) on CPU (cols>=%s)",
                cols,
                cols,
                nbytes / (1024**3),
                os.environ.get(
                    "GPTQ_HESSIAN_CPU_MIN_COLS", str(_DEFAULT_HESSIAN_CPU_MIN_COLS)
                ),
            )
        H = H.to(work)

    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    # CUDA's batched Cholesky does not always raise ``LinAlgError`` for
    # ill-conditioned / borderline-PD matrices; it can silently return a factor
    # containing NaN/Inf.  Surface that as a ``LinAlgError`` so the caller's
    # damping-retry loop treats it like a failed factorization and adds more
    # damping (instead of breaking out with a poisoned inverse Hessian).
    if not torch.isfinite(H).all():
        raise torch.linalg.LinAlgError(
            "cholesky_inverse_hessian produced a non-finite factor "
            "(ill-conditioned Hessian); increase damping."
        )
    if not use_cpu and H.device != dev:
        H = H.to(dev)
    return H


def gptaq_build_correction_P(
    dXXT: torch.Tensor,
    Hinv: torch.Tensor,
    alpha: float,
    *,
    dev: torch.device,
    cols: int,
) -> torch.Tensor:
    """``P = alpha * triu(dXXT @ Hinv.T, 1) @ Hinv`` (CPU for wide layers when auto)."""
    nbytes = cols * cols * dXXT.element_size()
    use_cpu = hessian_workspace_on_cpu(cols, dev, nbytes)
    if use_cpu:
        if dXXT.is_cuda:
            dXXT = dXXT.cpu()
        if Hinv.is_cuda:
            Hinv = Hinv.cpu()
        logging.info(
            "GPTAQ correction P %dx%d (%.2f GiB) on CPU",
            cols,
            cols,
            nbytes / (1024**3),
        )
        return alpha * ((dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv
    dXXT = dXXT.to(dev)
    Hinv = Hinv.to(dev)
    return alpha * ((dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv


def hessian_block_on_dev(block: torch.Tensor, dev: torch.device) -> torch.Tensor:
    if block.device == dev:
        return block
    return block.to(dev, non_blocking=dev.type == "cuda")
