"""Load the original GPTQ implementation from a local checkout.

Only the differential tests and ``scripts/gptq_upstream_parity.py`` use this
module; quantization runs never do, and nothing here is needed by
``quant.gptq_implementation: upstream`` itself (that mode is implemented in
:mod:`auto_quant.kernels.gptq_upstream`).

The checkout is found through ``AUTOQUANT_GPTQ_UPSTREAM_DIR`` (or an explicit
path)::

    git clone https://github.com/IST-DASLab/gptq
    git -C gptq checkout 2d65066eeb06a5c9ff5184d8cebdf33662c67faf
    export AUTOQUANT_GPTQ_UPSTREAM_DIR=$PWD/gptq

``gptq.py`` and ``quant.py`` are loaded by path, after their SHA-256 has been
compared with the pinned revision, so a different revision cannot pass for
the reference by accident. Loading executes those two files: point the
variable only at a checkout you have read.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ENV_VAR = "AUTOQUANT_GPTQ_UPSTREAM_DIR"
PINNED_COMMIT = "2d65066eeb06a5c9ff5184d8cebdf33662c67faf"
#: SHA-256 of the reference files at :data:`PINNED_COMMIT`.
PINNED_SHA256 = {
    "gptq.py": "bb47468cc2c788577562751de414d76eeb9968ff1c6098e21153557ef3d154c7",
    "quant.py": "211528568b962b868d20fc58b55200b615f41ebd9f36b4d2d7e4a196a095ea5a",
}


class ReferenceUnavailable(RuntimeError):
    """No usable checkout of the pinned reference revision."""


def reference_dir(path: str | os.PathLike | None = None) -> Path | None:
    """The checkout to use (``path``, else the environment variable), or ``None``."""
    value = path if path is not None else os.environ.get(ENV_VAR)
    return Path(value).expanduser() if value else None


def _load_module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference(path: str | os.PathLike | None = None, *, verify: bool = True) -> SimpleNamespace:
    """Load ``GPTQ``, ``Quantizer`` and ``quantize`` of the reference checkout.

    Raises :class:`ReferenceUnavailable` when there is no checkout, a file is
    missing or (with ``verify``) a file is not the pinned revision's. The
    reference sets ``torch.backends.cuda.matmul.allow_tf32`` and
    ``torch.backends.cudnn.allow_tf32`` to ``False`` when imported; both are
    restored here, callers that need them off set them themselves.
    """
    root = reference_dir(path)
    if root is None:
        raise ReferenceUnavailable(f"set {ENV_VAR} to a checkout of the reference at {PINNED_COMMIT}")
    for name, expected in PINNED_SHA256.items():
        file = root / name
        if not file.is_file():
            raise ReferenceUnavailable(f"{file} does not exist")
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if verify and digest != expected:
            raise ReferenceUnavailable(
                f"{file} is not the pinned revision {PINNED_COMMIT} (sha256 {digest}, expected {expected})"
            )
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    previous = sys.modules.get("quant")
    try:
        # ``quant.py`` reports a missing CUDA extension on stdout; ``gptq.py``
        # does ``from quant import *``.
        with contextlib.redirect_stdout(io.StringIO()):
            quant = _load_module("quant", root / "quant.py")
            sys.modules["quant"] = quant
            gptq = _load_module("_autoquant_reference_gptq", root / "gptq.py")
    finally:
        if previous is None:
            sys.modules.pop("quant", None)
        else:
            sys.modules["quant"] = previous
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
    return SimpleNamespace(
        GPTQ=gptq.GPTQ,
        Quantizer=quant.Quantizer,
        quantize=quant.quantize,
        root=root,
        commit=PINNED_COMMIT,
    )


@contextlib.contextmanager
def reference_runtime():
    """Let the reference's ``fasterquant`` run where it was not written to.

    It calls ``torch.cuda.synchronize()`` unconditionally and prints timings.
    On a build without CUDA the call is replaced by a no-op for the duration;
    stdout is discarded. Nothing numerical changes.
    """
    original = torch.cuda.synchronize
    if not torch.cuda.is_available():
        torch.cuda.synchronize = lambda *args, **kwargs: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        torch.cuda.synchronize = original


# -- differential harness ------------------------------------------------------


def _recording_quantizer(reference):
    """A ``Quantizer`` subclass of the reference that logs every ``find_params`` result.

    The log is shared by deep copies (the reference deep-copies the quantizer
    for static groups), so one list holds every fit of a solve in call order.
    """
    log: list = []

    class RecordingQuantizer(reference.Quantizer):
        def find_params(self, x, weight=False):
            super().find_params(x, weight=weight)
            log.append((tuple(x.shape), self.scale.clone(), self.zero.clone()))

    return RecordingQuantizer, log


def reference_solve(
    reference,
    weight: torch.Tensor,
    *,
    hessian: torch.Tensor | None = None,
    inputs=None,
    bits: int,
    sym: bool,
    mse: bool = False,
    blocksize: int = 128,
    percdamp: float = 0.01,
    groupsize: int = -1,
    actorder: bool = False,
    static_groups: bool = False,
    grid: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict:
    """Run the reference implementation on one linear weight (``[out, in]``).

    Statistics come from ``inputs`` (an iterable of ``[sequences, tokens, in]``
    batches fed to the reference's ``add_batch``) or from a ready ``hessian``.
    ``grid`` (``(scale, zero)``, per output channel) replaces the reference's
    own range fit, to compare the update rule alone.

    Returns the solved weight (in the dtype of ``weight``), the per-column
    ``scale`` / ``zero`` the reference used and its ``codes``, all in the
    original column order, plus the Hessian it solved with.
    """
    rows, columns = weight.shape
    layer = torch.nn.Linear(columns, rows, bias=False, device=weight.device, dtype=weight.dtype)
    layer.weight.data = weight.clone()
    gptq = reference.GPTQ(layer)
    if hessian is not None:
        gptq.H = hessian.clone().to(weight.device)
        gptq.nsamples = 1
    else:
        for batch in inputs:
            gptq.add_batch(batch, None)
    used_hessian = gptq.H.clone()
    quantizer_cls, log = _recording_quantizer(reference)
    quantizer = quantizer_cls()
    quantizer.configure(bits, perchannel=True, sym=sym, mse=mse)
    if grid is not None:
        quantizer.scale, quantizer.zero = grid[0].clone(), grid[1].clone()
    gptq.quantizer = quantizer
    with reference_runtime():
        gptq.fasterquant(
            blocksize=blocksize, percdamp=percdamp, groupsize=groupsize,
            actorder=actorder, static_groups=static_groups,
        )
    solved = layer.weight.data
    # Per-column parameters, from the logged fits (see ``GPTQ.fasterquant``).
    diag = torch.diag(used_hessian).clone()
    diag[diag == 0] = 1
    perm = torch.argsort(diag, descending=True) if actorder else torch.arange(columns, device=weight.device)
    scale = torch.empty(rows, columns, device=weight.device)
    zero = torch.empty(rows, columns, device=weight.device)
    fits = list(log)
    if grid is not None:
        scale[:] = grid[0].reshape(rows, 1)
        zero[:] = grid[1].reshape(rows, 1)
    elif groupsize == -1:
        scale[:] = fits[0][1].reshape(rows, 1)
        zero[:] = fits[0][2].reshape(rows, 1)
    else:
        group_fits = fits[1:]  # fits[0] is the initial whole-weight fit
        n_groups = -(-columns // groupsize)
        if len(group_fits) != n_groups:
            raise RuntimeError(f"expected {n_groups} group fits of the reference, saw {len(group_fits)}")
        for k, (_shape, group_scale, group_zero) in enumerate(group_fits):
            if static_groups:  # contiguous original columns
                cols = torch.arange(k * groupsize, min((k + 1) * groupsize, columns), device=weight.device)
            else:  # contiguous solve positions
                cols = perm[k * groupsize : (k + 1) * groupsize]
            scale[:, cols] = group_scale.reshape(rows, 1)
            zero[:, cols] = group_zero.reshape(rows, 1)
    maxq = float(quantizer.maxq)
    codes = torch.clamp(torch.round(solved.float() / scale) + zero, 0, maxq)
    return {
        "weight": solved,
        "scale": scale,
        "zero": zero,
        "codes": codes,
        "perm": perm if actorder else None,
        "hessian": used_hessian,
        "fits": len(fits),
    }


def output_error(original: torch.Tensor, solved: torch.Tensor, hessian: torch.Tensor) -> float:
    """``trace((W - Q) H (W - Q)^T)`` in float64: the layer-output error ``H`` measures."""
    delta = (original.double() - solved.double()).to(hessian.device)
    return float(torch.einsum("ij,jk,ik->", delta, hessian.double(), delta))


def compare_solutions(name: str, original, reference_result: dict, candidate: dict, hessian) -> dict:
    """Differences between a reference solve and a candidate solve of one weight.

    ``candidate`` holds ``weight``, ``scale``, ``zero`` and ``codes`` in the
    original column order (``perm`` optional). ``name`` identifies the weight
    (layer and projection). ``first_mismatch`` describes the code that
    differs earliest in solve order, since later differences can follow from
    it: row, original column, permuted column (the solve step), both grids,
    both codes, both dequantized weights and the original weight.
    """
    ref_w, cand_w = reference_result["weight"].float(), candidate["weight"].float()
    mismatch = reference_result["codes"] != candidate["codes"]
    first = None
    if bool(mismatch.any()):
        perm = reference_result.get("perm")
        order = torch.argsort(perm) if perm is not None else torch.arange(ref_w.shape[1], device=ref_w.device)
        steps = order.expand_as(mismatch).masked_fill(~mismatch, ref_w.shape[1])
        step = int(steps.min())
        row, column = (int(v) for v in (steps == step).nonzero()[0])

        def at(result, key):
            return float(result[key].expand_as(ref_w)[row, column]) if key in result else None

        first = {
            "layer": name,
            "row": row,
            "column": column,
            "permuted_column": step,
            "original_weight": float(original.float()[row, column]),
            "reference": {
                "scale": at(reference_result, "scale"), "zero": at(reference_result, "zero"),
                "code": at(reference_result, "codes"), "weight": float(ref_w[row, column]),
            },
            "candidate": {
                "scale": at(candidate, "scale"), "zero": at(candidate, "zero"),
                "code": at(candidate, "codes"), "weight": float(cand_w[row, column]),
            },
        }
    return {
        "case": name,
        "scale_equal": bool(torch.equal(reference_result["scale"], candidate["scale"])),
        "zero_equal": bool(torch.equal(reference_result["zero"], candidate["zero"])),
        "scale_max_rel_diff": float(
            ((reference_result["scale"] - candidate["scale"]).abs() / reference_result["scale"].abs()).max()
        ),
        "code_mismatches": int(mismatch.sum()),
        "codes": int(mismatch.numel()),
        "weight_bit_identical": bool(torch.equal(ref_w, cand_w)),
        "weight_max_abs_diff": float((ref_w - cand_w).abs().max()),
        "output_error_reference": output_error(original, ref_w, hessian),
        "output_error_candidate": output_error(original, cand_w, hessian),
        "first_mismatch": first,
    }
