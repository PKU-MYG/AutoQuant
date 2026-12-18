# GPTQ and RTN with the semantics of the original GPTQ implementation.
#
# Numerical reference: IST-DASLab/gptq at commit
# 2d65066eeb06a5c9ff5184d8cebdf33662c67faf (``quant.py``, ``gptq.py``,
# ``llama.py``). The functions below keep the reference's operations and their
# order, so that on one device, with the same inputs, they return the same bits
# (``tests/test_gptq_upstream_parity.py`` compares them with the reference
# source when a checkout is available, and with stored fixtures otherwise).
#
# What differs from AutoQuant's native kernel (``gptq.py`` /
# ``quant_primitives.py``), and is selected with ``quant.gptq_implementation: upstream``:
#
# * grid: unsigned codes ``0 .. 2**bits - 1`` with a zero point, also for
#   symmetric ranges (``scale = 2 * absmax / (2**bits - 1)``, zero point
#   ``2**(bits - 1)``); the native symmetric grid is signed
#   (``scale = absmax / (2**(bits - 1) - 1)``, no zero point);
# * every range contains zero, a zero-width range becomes ``[-1, 1]``, and no
#   range search runs unless ``mse`` is requested (the reference's own
#   one-dimensional search, never AutoQuant's two-dimensional clip grid);
# * the Hessian counts sequences, not tokens (a global factor ``seq_len``);
# * the solve never replaces an empty Hessian by the identity and never raises
#   the damping: a failed factorization is an error.

from __future__ import annotations

import copy
import dataclasses
import logging
import math

import torch

from auto_quant.kernels.hessian import hessian_storage_device
from auto_quant.kernels.quant_primitives import (
    WeightQuantizer,
    act_order_group_index,
    group_param_quantizer,
)

UPSTREAM_REPOSITORY = "https://github.com/IST-DASLab/gptq"
UPSTREAM_COMMIT = "2d65066eeb06a5c9ff5184d8cebdf33662c67faf"

#: Defaults of the reference ``llama.py`` entry point (its argparse defaults and
#: the fixed arguments of its ``Quantizer.configure`` / ``fasterquant`` calls).
UPSTREAM_DEFAULTS = {
    "sym": False,
    "group_size": -1,
    "block_size": 128,
    "damp_percent": 0.01,
    "act_order": False,
    "static_groups": False,
    "true_sequential": False,
    "mse": False,
    "nsamples": 128,
    "seqlen": 2048,
}


class UpstreamSolveError(RuntimeError):
    """A solve that the reference implementation has no defined answer for.

    Raised instead of AutoQuant's native recoveries (identity Hessian, raised
    damping): a parity run must not change the algorithm silently.
    """


def upstream_quantize(x, scale, zero, maxq):
    """``quant.quantize`` of the reference: ``scale * (clamp(round(x / scale) + zero, 0, maxq) - zero)``."""
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def upstream_codes(x, scale, zero, maxq):
    """Integer codes of :func:`upstream_quantize` (``0 .. maxq``), as float values."""
    return torch.clamp(torch.round(x / scale) + zero, 0, maxq)


def _upstream_fit(x, maxq, *, sym: bool, mse: bool, norm: float, grid: int, maxshrink: float):
    """``Quantizer.find_params`` of the reference for one row of ``x`` per range.

    ``x`` is ``[ranges, values]``. Returns ``(scale, zero)``, one per range.
    """
    dev = x.device
    tmp = torch.zeros(x.shape[0], device=dev)
    xmin = torch.minimum(x.min(1)[0], tmp)
    xmax = torch.maximum(x.max(1)[0], tmp)

    if sym:
        xmax = torch.maximum(torch.abs(xmin), xmax)
        tmp = xmin < 0
        if torch.any(tmp):
            xmin[tmp] = -xmax[tmp]
    tmp = (xmin == 0) & (xmax == 0)
    xmin[tmp] = -1
    xmax[tmp] = +1

    scale = (xmax - xmin) / maxq
    if sym:
        zero = torch.full_like(scale, (maxq + 1) / 2)
    else:
        zero = torch.round(-xmin / scale)

    if mse:
        best = torch.full([x.shape[0]], float("inf"), device=dev)
        for i in range(int(maxshrink * grid)):
            p = 1 - i / grid
            xmin1 = p * xmin
            xmax1 = p * xmax
            scale1 = (xmax1 - xmin1) / maxq
            zero1 = torch.round(-xmin1 / scale1) if not sym else zero
            q = upstream_quantize(x, scale1.unsqueeze(1), zero1.unsqueeze(1), maxq)
            q -= x
            q.abs_()
            q.pow_(norm)
            err = torch.sum(q, 1)
            tmp = err < best
            if torch.any(tmp):
                best[tmp] = err[tmp]
                scale[tmp] = scale1[tmp]
                zero[tmp] = zero1[tmp]
    return scale, zero


class UpstreamWeightQuantizer(WeightQuantizer):
    """``quant.Quantizer`` of the reference, in AutoQuant's quantizer interface.

    ``range_sym`` is the reference's ``sym`` flag: the fitted *range* is
    symmetric about zero when a row has negative values (``[-absmax, absmax]``,
    zero point ``(maxq + 1) / 2``); a row without negative values keeps
    ``[0, max]`` with the same zero point, so only its upper codes are used.

    The inherited ``sym`` attribute describes the code layout that the rest of
    AutoQuant reads (signed codes without a zero point when true). The
    reference always stores unsigned codes with a zero point, so it is false
    here whatever ``range_sym`` says; exported scales, zero points and group
    indices use the ordinary asymmetric layout.

    With ``weight_groupsize > 0`` :meth:`find_params` fits one range per output
    row and contiguous column group (``[out, n_groups]``), which is what the
    reference computes with ``find_params(W[:, i:i + groupsize])`` for each
    group. All arithmetic is float32, as in the reference.
    """

    upstream = True

    def configure(
        self,
        bits,
        perchannel: bool = False,
        sym: bool = True,
        mse: bool = False,
        norm: float = 2.4,
        grid: int = 100,
        maxshrink: float = 0.8,
        weight_groupsize: int = -1,
    ) -> None:
        if int(bits) >= 16:
            raise ValueError(
                f"the reference quantizer is not defined for bits={bits}: AutoQuant reads "
                "16 bits as 'not quantized'."
            )
        self.bits = int(bits)
        self.perchannel = perchannel
        self.range_sym = bool(sym)
        self.sym = False
        self.mse = bool(mse)
        # Read by AutoQuant code that asks whether a range search ran.
        self.clip_scale_search = bool(mse)
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        self.weight_groupsize = weight_groupsize
        self.clip_scale_search_chunk = 1
        self.maxq = torch.tensor(2**self.bits - 1)

    def _fit(self, x):
        return _upstream_fit(
            x.float(), self.maxq, sym=self.range_sym, mse=self.mse,
            norm=self.norm, grid=self.grid, maxshrink=self.maxshrink,
        )

    def find_params(self, x) -> None:
        dev = x.device
        self.maxq = self.maxq.to(dev)
        shape = x.shape
        groupsize = int(getattr(self, "weight_groupsize", -1) or -1)
        if groupsize > 0:
            if x.dim() != 2:
                raise ValueError(f"group-wise ranges need a [out, in] weight; got {tuple(shape)}")
            rows, columns = shape
            full = (columns // groupsize) * groupsize
            scales, zeros = [], []
            if full:
                scale, zero = self._fit(x[:, :full].reshape(rows * (full // groupsize), groupsize))
                scales.append(scale.reshape(rows, -1))
                zeros.append(zero.reshape(rows, -1))
            if full < columns:  # a short last group, as the reference's column slice gives
                scale, zero = self._fit(x[:, full:])
                scales.append(scale.reshape(rows, 1))
                zeros.append(zero.reshape(rows, 1))
            self.scale = torch.cat(scales, dim=1).contiguous()
            self.zero = torch.cat(zeros, dim=1).contiguous()
            self.g_idx = None
            return
        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)
        scale, zero = self._fit(x)
        if not self.perchannel:
            scale = scale.repeat(shape[0])
            zero = zero.repeat(shape[0])
        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = scale.reshape(shape)
        self.zero = zero.reshape(shape)

    def quantize(self, x):
        """Fake-quantize ``x`` in float32 (the reference's ``Quantizer.quantize``)."""
        if not self.ready():
            return x
        scale, zero = self.expanded_params(x.shape[-1], device=x.device)
        return upstream_quantize(x.float(), scale, zero, self.maxq.to(x.device)).to(x.dtype)

    def fake_quantize(self, x, st_idx=None, end_idx=None):
        """``(fake-quantized x, codes, scale)``; the arithmetic is float32."""
        if not self.ready():
            return None, None, None
        scale, zero = self.expanded_params(x.shape[-1], device=x.device)
        if st_idx is not None and end_idx is not None:
            scale = scale[st_idx:end_idx]
            zero = zero[st_idx:end_idx]
        maxq = self.maxq.to(x.device)
        codes = upstream_codes(x.float(), scale, zero, maxq)
        return (scale * (codes - zero)).to(x.dtype), codes, scale


def make_upstream_quantizer(
    bits: int, *, sym: bool, mse: bool = False, weight_groupsize: int = -1
) -> UpstreamWeightQuantizer:
    """A per-output-channel reference quantizer (``configure(bits, perchannel=True, ...)``)."""
    quantizer = UpstreamWeightQuantizer()
    quantizer.configure(bits, perchannel=True, sym=sym, mse=mse, weight_groupsize=weight_groupsize)
    return quantizer


def upstream_add_batch_(H: torch.Tensor, nsamples: int, inp: torch.Tensor) -> int:
    """``GPTQ.add_batch`` of the reference; returns the new sample count.

    A sample is one sequence (``inp.shape[0]`` per call), not one token:
    ``H = (2 / n_sequences) * sum(x x^T)``. For sequences of one length this is
    ``seq_len`` times AutoQuant's token-normalized Hessian. ``H`` is float32
    and the batch is moved to its device.
    """
    if len(inp.shape) == 2:
        inp = inp.unsqueeze(0)
    tmp = inp.shape[0]
    if len(inp.shape) == 3:
        inp = inp.reshape((-1, inp.shape[-1]))
    inp = inp.t()
    H *= nsamples / (nsamples + tmp)
    nsamples += tmp
    inp = math.sqrt(2 / nsamples) * inp.float().to(H.device)
    H += inp.matmul(inp.t())
    return nsamples


@dataclasses.dataclass
class UpstreamSolve:
    """Result of :func:`upstream_fasterquant` (everything in original column order)."""

    #: Fake-quantized weight, float32.
    weight: torch.Tensor
    #: Integer codes ``0 .. maxq`` (float32 values).
    codes: torch.Tensor
    #: Scale and zero point every column was quantized with (``[out, in]``).
    scale: torch.Tensor
    zero: torch.Tensor
    #: Activation order (``perm[k]``: original column solved at step ``k``), or ``None``.
    perm: torch.Tensor | None
    #: Number of columns with a zero Hessian diagonal (their weights are zeroed).
    dead_columns: int
    #: Damping added to the Hessian diagonal (``percdamp * mean(diag(H))``).
    damp: float
    #: ``sum((w - q)**2 / d**2) / 2`` of the reference's ``Losses``.
    loss: float


def upstream_fasterquant(
    weight: torch.Tensor,
    H: torch.Tensor,
    quantizer,
    *,
    blocksize: int = 128,
    percdamp: float = 0.01,
    groupsize: int = -1,
    actorder: bool = False,
    static_groups: bool = False,
) -> UpstreamSolve:
    """``GPTQ.fasterquant`` of the reference on ``weight`` (``[out, in]``) and ``H``.

    ``H`` is modified in place, as in the reference. ``quantizer`` is a
    reference-semantics quantizer (:class:`UpstreamWeightQuantizer`, or the
    reference's own ``Quantizer`` in the differential tests); after the call
    it holds the last group's parameters, as the reference leaves it.

    Deviations, none of which changes a result the reference defines:
    codes, per-column scales and zero points are recorded; a Hessian without
    any signal and a failed or non-finite factorization raise
    :class:`UpstreamSolveError`.
    """
    dev = weight.device
    if H.device != dev:
        H = H.to(dev)
    W = weight.clone()
    W = W.float()
    columns = W.shape[1]

    def _find_params(q, x):
        # The reference's quantizer takes ``weight=True``; AutoQuant's does not.
        if isinstance(q, WeightQuantizer):
            q.find_params(x)
        else:
            q.find_params(x, weight=True)

    if not quantizer.ready():
        _find_params(quantizer, W)

    if not bool(torch.any(torch.diag(H) != 0)):
        raise UpstreamSolveError(
            "the Hessian is empty (no calibration input reached this linear): the reference "
            "would zero the whole weight. Refusing instead of rounding to nearest."
        )
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0

    if static_groups:
        groups = []
        for i in range(0, columns, groupsize):
            group_quantizer = copy.deepcopy(quantizer)
            _find_params(group_quantizer, W[:, i : (i + groupsize)])
            groups.append(group_quantizer)

    perm = invperm = None
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
        invperm = torch.argsort(perm)

    Losses = torch.zeros_like(W)
    Q = torch.zeros_like(W)
    Codes = torch.zeros_like(W)
    Scale = torch.zeros_like(W)
    Zero = torch.zeros_like(W)

    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(columns, device=dev)
    H[diag, diag] += damp
    try:
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
    except torch.linalg.LinAlgError as exc:
        raise UpstreamSolveError(
            f"Cholesky factorization failed with percdamp={percdamp} (damp={float(damp):.6g}). "
            "The reference stops here; the damping is not raised automatically."
        ) from exc
    Hinv = H
    if not bool(torch.isfinite(Hinv).all()):
        raise UpstreamSolveError(
            f"the inverse Hessian factor is not finite with percdamp={percdamp} "
            f"(damp={float(damp):.6g}); the damping is not raised automatically."
        )

    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1

        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Losses1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]

            if groupsize != -1:
                if not static_groups:
                    if (i1 + i) % groupsize == 0:
                        _find_params(quantizer, W[:, (i1 + i) : (i1 + i + groupsize)])
                else:
                    idx = i1 + i
                    if actorder:
                        idx = perm[idx]
                    quantizer = groups[idx // groupsize]

            # ``quantize(w.unsqueeze(1), scale, zero, maxq)`` with its codes kept.
            scale, zero = quantizer.scale, quantizer.zero
            codes = torch.clamp(torch.round(w.unsqueeze(1) / scale) + zero, 0, quantizer.maxq)
            q = (scale * (codes - zero)).flatten()
            Q1[:, i] = q
            Losses1[:, i] = (w - q) ** 2 / d**2
            Codes[:, i1 + i] = codes.flatten()
            Scale[:, i1 + i] = scale.flatten()
            Zero[:, i1 + i] = zero.flatten()

            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1

        Q[:, i1:i2] = Q1
        Losses[:, i1:i2] = Losses1 / 2

        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

    if dev.type == "cuda":
        torch.cuda.synchronize()

    if actorder:
        Q = Q[:, invperm]
        Codes = Codes[:, invperm]
        Scale = Scale[:, invperm]
        Zero = Zero[:, invperm]

    if not bool(torch.isfinite(Q).all()):
        raise UpstreamSolveError("the solved weight is not finite (NaN or Inf).")
    return UpstreamSolve(
        weight=Q,
        codes=Codes,
        scale=Scale,
        zero=Zero,
        perm=perm,
        dead_columns=int(dead.sum()),
        damp=float(damp),
        loss=float(torch.sum(Losses)),
    )


def upstream_rtn(weight: torch.Tensor, quantizer: UpstreamWeightQuantizer):
    """Round to nearest as the reference's ``--nearest`` path does.

    ``find_params`` on the whole weight, then ``quantize``; float32 arithmetic.
    The reference uses per-output-channel ranges there; with
    ``quantizer.weight_groupsize > 0`` each contiguous column group of a row
    gets its own range. Returns ``(fake-quantized weight in float32, codes)``.
    """
    W = weight.float()
    quantizer.find_params(W)
    scale, zero = quantizer.expanded_params(W.shape[-1], device=W.device)
    codes = upstream_codes(W, scale, zero, quantizer.maxq.to(W.device))
    return scale * (codes - zero), codes


class GPTQUpstream:
    """Statistics and solve of one linear with the reference's semantics.

    Same interface as :class:`auto_quant.kernels.gptq.GPTQ`, so the block-wise
    driver can use either. ``H`` lives on the Hessian storage device of the
    run (``hessian_device``); the solve runs on the weight's device, which is
    where the reference keeps everything.
    """

    upstream = True

    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows, self.columns = layer.weight.shape
        hdev = hessian_storage_device(self.columns, self.dev)
        self.H = torch.zeros((self.columns, self.columns), device=hdev)
        self.nsamples = 0
        #: :class:`UpstreamSolve` of the last solve, without its weight-sized tensors.
        self.solve_record: dict | None = None

    def add_batch(self, inp, out):
        self.nsamples = upstream_add_batch_(self.H, self.nsamples, inp)

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        groupsize=-1,
        actorder=False,
        static_groups=False,
    ):
        # ``H`` can be shared by the members of a sequential group (they read
        # one input, so their Hessians are equal bit for bit); the solve
        # modifies it in place.
        H = self.H.clone()
        del self.H
        template = copy.deepcopy(self.quantizer)
        solve = upstream_fasterquant(
            self.layer.weight.data,
            H,
            self.quantizer,
            blocksize=blocksize,
            percdamp=percdamp,
            groupsize=groupsize,
            actorder=actorder,
            static_groups=static_groups,
        )
        if groupsize != -1:
            invperm = torch.argsort(solve.perm) if solve.perm is not None else None
            self.quantizer = group_param_quantizer(
                template,
                solve.scale,
                solve.zero,
                groupsize,
                g_idx=act_order_group_index(invperm, groupsize, actorder, static_groups),
            )
        self.solve_record = {
            "dead_columns": solve.dead_columns,
            "damp": solve.damp,
            "loss": solve.loss,
            "act_order": bool(actorder),
            "static_groups": bool(static_groups),
            "nsamples": int(self.nsamples),
        }
        if solve.dead_columns:
            logging.getLogger("auto_quant").info(
                "upstream GPTQ: %d dead column(s) (zero Hessian diagonal) zeroed.", solve.dead_columns
            )
        self.layer.weight.data = solve.weight.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype
        )

    def free(self):
        self.H = None
