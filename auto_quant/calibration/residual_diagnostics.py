"""Residual-stream diagnostics of a block refinement.

Offline measurements only: the calibration drivers do not import this module,
and nothing here changes what a run computes. It answers two questions about
a block whose projections were refined (RTN + ReQuant):

* Did each projection's objective, which was decreased on the inputs its
  statistics were collected on (*frozen* inputs: the block as RTN left it),
  also decrease on the inputs it receives once the whole block is refined
  (*updated* inputs)? A projection whose objective improved on the frozen
  inputs and got worse on the updated ones is a *reversal*.
* What did the refinement do to the block's output error? With the same
  incoming student states ``s`` for both passes and teacher states ``t``::

      e = s - t                                  incoming error
      d = [f_student(s) - s] - [f_teacher(t) - t]    increment error
      output error = e + d

  so, exactly,

      |e + d_after|^2 - |e + d_before|^2
          = |d_after|^2 - |d_before|^2 + 2 <e, d_after - d_before>.

  A refinement can therefore make the block's increment more accurate and
  its output less accurate: the cross term is not controlled by any
  projection-local objective.

For the GPTQ family, whose groups are solved one after another, the first
question becomes: are the inputs a projection's statistics were collected on
the inputs it receives in the finished block? :func:`input_staleness`
compares the two input sets of one projection.

All sums are accumulated in float64. :func:`diagnose_block` works on any
block given its three weight sets; :func:`observe_blocks` applies it to the
blocks of a calibration run through the run's own replay context.
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
from typing import Callable, Iterable, Mapping, Optional

import torch
import torch.nn as nn

__all__ = [
    "ProjectionLosses",
    "ResidualDecomposition",
    "RefinementDiagnosis",
    "diagnose_block",
    "input_staleness",
    "observe_blocks",
]


def _loss_sum(W, Q, U, X, beta: float) -> float:
    """``sum_t |W [u_t + beta (x_t - u_t)] - Q u_t|^2`` in float64 (``X=None``: ``beta = 0``)."""
    U = U.to(torch.float64)
    W, Q = W.to(U.device, torch.float64), Q.to(U.device, torch.float64)
    residual = U @ (W - Q).T
    if X is not None and beta != 0.0:
        residual = residual + beta * ((X.to(U.device, torch.float64) - U) @ W.T)
    return float(residual.pow(2).sum())


@dataclasses.dataclass
class ProjectionLosses:
    """``L_beta`` of one projection before / after refinement, on frozen and updated inputs.

    ``L_beta(Q) = (2/n) |W [U + beta (X - U)] - Q U|_F^2`` with ``n`` tokens;
    H-only projections (``paired=False``: routed experts, ``beta = 0``) use
    ``beta = 0`` and their own token set in each pass.
    """

    name: str
    paired: bool
    beta: float
    tokens_frozen: int = 0
    tokens_updated: int = 0
    sum_frozen_before: float = 0.0
    sum_frozen_after: float = 0.0
    sum_updated_before: float = 0.0
    sum_updated_after: float = 0.0

    def add(self, W, Q_before, Q_after, U_frozen, U_updated, X=None) -> None:
        """One batch: ``U_*`` / ``X`` are ``[tokens, in_features]`` inputs of the projection."""
        X = X if self.paired else None
        if U_frozen.shape[0]:
            self.tokens_frozen += U_frozen.shape[0]
            self.sum_frozen_before += _loss_sum(W, Q_before, U_frozen, X, self.beta)
            self.sum_frozen_after += _loss_sum(W, Q_after, U_frozen, X, self.beta)
        if U_updated.shape[0]:
            self.tokens_updated += U_updated.shape[0]
            self.sum_updated_before += _loss_sum(W, Q_before, U_updated, X, self.beta)
            self.sum_updated_after += _loss_sum(W, Q_after, U_updated, X, self.beta)

    @staticmethod
    def _mean(total: float, tokens: int) -> float:
        return 2.0 * total / tokens if tokens else 0.0

    @property
    def frozen_before(self) -> float:
        return self._mean(self.sum_frozen_before, self.tokens_frozen)

    @property
    def frozen_after(self) -> float:
        return self._mean(self.sum_frozen_after, self.tokens_frozen)

    @property
    def updated_before(self) -> float:
        return self._mean(self.sum_updated_before, self.tokens_updated)

    @property
    def updated_after(self) -> float:
        return self._mean(self.sum_updated_after, self.tokens_updated)

    @property
    def improved_frozen(self) -> bool:
        return self.frozen_after < self.frozen_before

    @property
    def improved_updated(self) -> bool:
        return self.updated_after < self.updated_before

    @property
    def reversed(self) -> bool:
        """Better on the frozen inputs, worse on the updated ones."""
        return self.improved_frozen and self.updated_after > self.updated_before

    @property
    def updated_change(self) -> float:
        """Relative change of the objective on the updated inputs (positive: worse)."""
        return self.updated_after / self.updated_before - 1.0 if self.updated_before > 0.0 else 0.0

    def as_dict(self) -> dict:
        return {
            "name": self.name, "paired": self.paired, "beta": self.beta,
            "tokens_frozen": self.tokens_frozen, "tokens_updated": self.tokens_updated,
            "frozen_before": self.frozen_before, "frozen_after": self.frozen_after,
            "updated_before": self.updated_before, "updated_after": self.updated_after,
            "improved_frozen": self.improved_frozen, "improved_updated": self.improved_updated,
            "reversed": self.reversed, "updated_change": self.updated_change,
        }


@dataclasses.dataclass
class ResidualDecomposition:
    """Sums over tokens of the block-level error terms (see the module docstring)."""

    tokens: int = 0
    input_error: float = 0.0
    increment_before: float = 0.0
    increment_after: float = 0.0
    output_before: float = 0.0
    output_after: float = 0.0
    cross_before: float = 0.0
    cross_after: float = 0.0
    #: ``|f_teacher(t)|^2``, to express the errors relative to the signal.
    teacher_output: float = 0.0

    def add(self, student_in, teacher_in, out_before, out_after, teacher_out) -> None:
        s, t = student_in.to(torch.float64), teacher_in.to(torch.float64)
        reference = teacher_out.to(torch.float64)
        e = s - t
        d_before = (out_before.to(torch.float64) - s) - (reference - t)
        d_after = (out_after.to(torch.float64) - s) - (reference - t)
        self.tokens += int(e[..., 0].numel())
        self.input_error += float(e.pow(2).sum())
        self.increment_before += float(d_before.pow(2).sum())
        self.increment_after += float(d_after.pow(2).sum())
        self.output_before += float((e + d_before).pow(2).sum())
        self.output_after += float((e + d_after).pow(2).sum())
        self.cross_before += float((e * d_before).sum())
        self.cross_after += float((e * d_after).sum())
        self.teacher_output += float(reference.pow(2).sum())

    @property
    def delta_increment(self) -> float:
        return self.increment_after - self.increment_before

    @property
    def delta_output(self) -> float:
        return self.output_after - self.output_before

    @property
    def cross_term(self) -> float:
        """``2 <e, d_after - d_before>``."""
        return 2.0 * (self.cross_after - self.cross_before)

    @property
    def identity_gap(self) -> float:
        """``delta_output - (delta_increment + cross_term)``: zero up to rounding."""
        return self.delta_output - (self.delta_increment + self.cross_term)

    def as_dict(self) -> dict:
        return {
            **dataclasses.asdict(self),
            "delta_increment": self.delta_increment,
            "delta_output": self.delta_output,
            "cross_term": self.cross_term,
            "identity_gap": self.identity_gap,
            "increment_more_accurate": self.increment_after < self.increment_before,
            "output_less_accurate": self.output_after > self.output_before,
        }


class RefinementDiagnosis:
    """Projection losses and the residual decomposition of one refined block."""

    def __init__(self, beta: float, *, layer: Optional[int] = None):
        self.beta = float(beta)
        self.layer = layer
        self.residual = ResidualDecomposition()
        self.projections: dict[str, ProjectionLosses] = {}
        #: Teacher block outputs, batch by batch (``keep_teacher_outputs``).
        self.teacher_outputs: list = []

    def projection(self, name: str, paired: bool) -> ProjectionLosses:
        if name not in self.projections:
            self.projections[name] = ProjectionLosses(name, paired, self.beta if paired else 0.0)
        return self.projections[name]

    @property
    def reversals(self) -> list[ProjectionLosses]:
        return [p for p in self.projections.values() if p.reversed]

    def as_dict(self) -> dict:
        solved = [p for p in self.projections.values() if p.tokens_frozen]
        reversals = self.reversals
        return {
            "layer": self.layer,
            "beta": self.beta,
            "residual": self.residual.as_dict(),
            "projections": len(solved),
            "improved_frozen": sum(p.improved_frozen for p in solved),
            "improved_updated": sum(p.improved_updated for p in solved),
            "reversals": len(reversals),
            "max_reversal": max((p.updated_change for p in reversals), default=0.0),
            "reversed": [p.as_dict() for p in reversals],
            "losses": [p.as_dict() for p in self.projections.values()],
        }


@contextlib.contextmanager
def _weights(linears: Mapping[str, nn.Module], weights: Optional[Mapping[str, torch.Tensor]]):
    """Run the body with ``weights`` in place of the linears' own (``None``: as they are)."""
    if weights is None:
        yield
        return
    own = {name: module.weight.data for name, module in linears.items()}
    try:
        for name, module in linears.items():
            if name in weights:
                module.weight.data = weights[name].to(own[name].device, own[name].dtype)
        yield
    finally:
        for name, module in linears.items():
            module.weight.data = own[name]


def _flat(x: torch.Tensor) -> torch.Tensor:
    return x.detach().reshape(-1, x.shape[-1])


@torch.no_grad()
def input_staleness(W, Q, collected, final, *, device=None) -> dict:
    """Compare the inputs a projection was calibrated on with those it ends up with.

    ``collected`` are the student inputs when its statistics were gathered,
    ``final`` its inputs in the finished block, both ``(tokens, in_features)``
    over the same windows (the token counts may differ for a routed expert).

    Returns the quantization loss ``sum_t |(W - Q) u_t|^2`` on either input
    set, their relative difference ``loss_gap``, and ``statistics_gap``, the
    relative Frobenius distance of the two second-moment matrices ``U^T U``.
    Both gaps are zero when every projection that feeds this one was final
    before its statistics were collected.
    """
    device = W.device if device is None else device

    def f64(tensor):
        return tensor.to(device).to(torch.float64)

    D = f64(W) - f64(Q)
    U, V = f64(collected), f64(final)
    loss_collected = float((U @ D.T).square().sum())
    loss_final = float((V @ D.T).square().sum())
    gram_final = V.T @ V
    scale = float(gram_final.norm())
    difference = float((U.T @ U - gram_final).norm())
    return {
        "tokens_collected": int(U.shape[0]),
        "tokens_final": int(V.shape[0]),
        "loss_collected": loss_collected,
        "loss_final": loss_final,
        "loss_gap": abs(loss_final - loss_collected) / loss_final if loss_final > 0 else None,
        "statistics_gap": difference / scale if scale > 0 else None,
    }


@torch.no_grad()
def diagnose_block(
    block: nn.Module,
    weights: Mapping[str, Optional[Mapping[str, torch.Tensor]]],
    batches: Iterable,
    *,
    beta: float,
    forward: Optional[Callable] = None,
    paired: Optional[Callable[[str], bool]] = None,
    linears: Optional[Mapping[str, nn.Module]] = None,
    projections: bool = True,
    layer: Optional[int] = None,
    keep_teacher_outputs: bool = False,
) -> RefinementDiagnosis:
    """Diagnose the refinement of one block.

    Args:
        block: The block; its linears hold any of the three weight sets.
        weights: ``{"teacher", "initial", "refined"}`` -> ``{name: weight}`` of
            the block's original weights, the weights before refinement and
            after it. ``None`` for a role means "what the linears hold now".
        batches: ``(student_in, teacher_in)`` hidden-state batches. The same
            student input is used for the initial and the refined pass.
        beta: ``beta`` of the objective the refinement descended.
        forward: ``forward(block, hidden, role) -> output`` with ``role`` one
            of ``teacher`` / ``initial`` / ``refined``. Default: ``block(hidden)``.
        paired: ``paired(name)``: whether the projection's objective pairs the
            two streams. Default: every projection outside ``.experts.``, when
            ``beta != 0``.
        linears: ``{name: linear}`` whose weights are swapped and diagnosed.
            Default: every ``nn.Linear`` of the block named in ``weights``.
        projections: ``False`` skips the per-projection losses (block-level
            errors only).
        keep_teacher_outputs: Keep the teacher outputs (to advance a teacher
            stream outside).
    """
    if linears is None:
        named = {name: module for name, module in block.named_modules() if isinstance(module, nn.Linear)}
        wanted = set()
        for role in ("teacher", "initial", "refined"):
            wanted.update(weights.get(role) or ())
        linears = {name: module for name, module in named.items() if name in wanted}
    if paired is None:
        def paired(name: str) -> bool:
            return beta != 0.0 and ".experts." not in f".{name}"
    if forward is None:
        def forward(module, hidden, _role):
            out = module(hidden)
            return out[0] if isinstance(out, (tuple, list)) else out

    diagnosis = RefinementDiagnosis(beta, layer=layer)
    captured: dict[str, list] = {}

    def hook(_module, args, name):
        captured.setdefault(name, []).append(_flat(args[0]))

    def run(role, hidden):
        captured.clear()
        with _weights(linears, weights.get(role)):
            out = forward(block, hidden, role)
        inputs = {name: torch.cat(parts) for name, parts in captured.items()}
        return out.detach(), inputs

    current = {name: module.weight.data for name, module in linears.items()}
    reference = weights.get("teacher") or current
    before = weights.get("initial") or current
    after = weights.get("refined") or current
    handles = [
        module.register_forward_pre_hook(lambda m, args, name=name: hook(m, args, name))
        for name, module in (linears.items() if projections else ())
    ]
    try:
        for student_in, teacher_in in batches:
            teacher_out, X = run("teacher", teacher_in)
            out_before, U_frozen = run("initial", student_in)
            out_after, U_updated = run("refined", student_in)
            diagnosis.residual.add(student_in, teacher_in, out_before, out_after, teacher_out)
            if keep_teacher_outputs:
                diagnosis.teacher_outputs.append(teacher_out)
            for name, module in linears.items() if projections else ():
                empty = module.weight.new_zeros(0, module.weight.shape[1])
                frozen, updated = U_frozen.get(name, empty), U_updated.get(name, empty)
                is_paired = bool(paired(name))
                x = X.get(name) if is_paired else None
                if is_paired and (x is None or x.shape != frozen.shape or x.shape != updated.shape):
                    raise RuntimeError(
                        f"{name}: the paired objective needs the same tokens in the teacher and "
                        f"student passes (teacher {None if x is None else tuple(x.shape)}, student "
                        f"{tuple(frozen.shape)} / {tuple(updated.shape)})"
                    )
                diagnosis.projection(name, is_paired).add(
                    reference[name], before[name], after[name], frozen, updated, x
                )
    finally:
        for handle in handles:
            handle.remove()
    return diagnosis


@contextlib.contextmanager
def observe_blocks(*, windows: int = 4, layers: Optional[Iterable[int]] = None, sink: Optional[list] = None):
    """Diagnose the blocks a calibration run quantizes, while it runs.

    Wraps the per-block functions of ``auto_quant.calibration.driver`` for the
    duration of the context (rank 0 only, the first ``windows`` calibration
    windows of its shard) and appends one ``RefinementDiagnosis.as_dict()``
    per block to ``sink`` (yielded). The run itself is unchanged: the wrappers
    read the incoming activations, keep CPU copies of the block's original
    and RTN weights, and after the block is finished replay the three weight
    sets through the run's own block context.

    * RTN + ReQuant: ``initial`` is the block as RTN left it, ``refined`` the
      block after ReQuant.
    * Other runs (plain RTN, the GPTQ family): there is no intermediate
      state; ``initial`` equals ``refined`` and only the single-state errors
      (``increment_after``, ``output_after``, ``cross_after``) are meaningful.
    * GPTQ family: before every statistics collection the same windows run
      through the block as it is at that moment, and the inputs of the
      projections about to be collected are kept (CPU). ``collected_inputs``
      of the entry holds :func:`input_staleness` of every solved projection
      against the finished block, ``stale_inputs`` the number whose
      ``statistics_gap`` exceeds ``1e-6``.

    The teacher states are the run's full-precision bank when it keeps one;
    otherwise the observer advances its own copy from block 0 (so it cannot be
    used on a resumed run that keeps no reference bank). Each entry records
    ``seconds`` spent here and whether this work raised the CUDA peak
    (``raised_peak``), so wall time and peak memory of the run stay readable.
    """
    from auto_quant.algorithms.quantization.act import ActQuantWrapper, unwrap_weight_module
    from auto_quant.calibration import driver
    from auto_quant.config import resolve_requant_policy

    results = [] if sink is None else sink
    wanted = None if layers is None else set(layers)
    state = {"pending": None, "teacher": None, "next": None, "watch": None}
    real = {
        name: getattr(driver, name)
        for name in ("_quantize_rtn_block", "_quantize_gptq_block", "requant_layer", "_collect_statistics")
    }

    def snapshot(modules):
        return {name: module.weight.data.detach().to("cpu", copy=True) for name, module in modules.items()}

    def student_inputs(session, block, modules, names, hidden):
        """Inputs of ``names`` when ``hidden`` runs through the block as it is now."""
        captured = {name: [] for name in names}
        handles = [
            modules[name].register_forward_pre_hook(
                lambda _module, args, name=name: captured[name].append(_flat(args[0]).to("cpu").to(torch.float32))
            )
            for name in names
        ]
        size = session.ctx.batch_size
        try:
            for start in range(0, hidden.shape[0], size):
                bank = hidden[start : start + size].clone()
                driver._forward_bank_batch(
                    block.layer, bank, list(range(bank.shape[0])), session.ctx, block.index, block.dev, update=False
                )
        finally:
            for handle in handles:
                handle.remove()
        return {name: torch.cat(parts) for name, parts in captured.items() if parts}

    def collect_statistics(session, block, group_states, **kwargs):
        watch = state["watch"]
        if watch is not None and watch["block"] is block:
            names = [name for group, *_ in group_states for name in group if name in watch["modules"]]
            watch["collected"].update(student_inputs(session, block, watch["modules"], names, watch["student_in"]))
        return real["_collect_statistics"](session, block, group_states, **kwargs)

    def requant_layer(layer, full, *args, **kwargs):
        pending = state["pending"]
        if pending is not None and pending["initial"] is None:
            pending["initial"] = snapshot(pending["modules"])
        return real["requant_layer"](layer, full, *args, **kwargs)

    def peak(dev) -> int:
        return torch.cuda.max_memory_allocated(dev) if torch.device(dev).type == "cuda" else 0

    def observed(kind: str, refines: bool):
        def run(session, policy, block):
            if not session.dpc.is_main:
                return real[kind](session, policy, block)
            started = time.time()
            rows = list(session.local_rows[:windows])
            if session.fp_inps is not None:
                teacher_in = session.fp_inps[rows].detach().to("cpu", copy=True)
            elif state["teacher"] is not None and state["next"] == block.index:
                teacher_in = state["teacher"]
            elif block.index == 0:
                teacher_in = session.inps[rows].detach().to("cpu", copy=True)
            else:
                raise RuntimeError(
                    f"residual diagnostics: block {block.index} is the first one observed and the run "
                    "keeps no full-precision bank; start the run at block 0 (no resume)."
                )
            student_in = session.inps[rows].detach().to("cpu", copy=True)
            modules = {
                name: unwrap_weight_module(module)
                for name, module in block.linears.items()
                if not driver._skip(name, session.config)
            }
            pending = {"modules": modules, "initial": None, "teacher": snapshot(modules)}
            state["pending"] = pending if refines else None
            watch = {"block": block, "modules": modules, "student_in": student_in, "collected": {}}
            state["watch"] = None if refines else watch
            spent = time.time() - started
            try:
                result = real[kind](session, policy, block)
            finally:
                state["pending"] = state["watch"] = None
            started = time.time()
            peak_before = peak(block.dev)
            staleness = []
            if watch["collected"]:
                final = student_inputs(session, block, modules, list(watch["collected"]), student_in)
                for name, collected in watch["collected"].items():
                    if name not in final:
                        continue
                    row = input_staleness(
                        pending["teacher"][name], modules[name].weight.data, collected, final[name], device=block.dev
                    )
                    staleness.append({"name": name, **row})
                watch["collected"].clear()
            rq = resolve_requant_policy(session.config)
            beta = float(rq.beta_eff) if rq.enabled else 0.0
            pairs = bool(rq.enabled and rq.paired)
            act_quantizers = [
                quantizer
                for module in block.layer.modules()
                if isinstance(module, ActQuantWrapper)
                for quantizer in (module.quantizer, module.out_quantizer)
                if quantizer.bits < 16
            ]

            def forward(layer, hidden, role):
                bank = hidden.clone()
                bits = [quantizer.bits for quantizer in act_quantizers]
                try:
                    if role == "teacher":
                        for quantizer in act_quantizers:
                            quantizer.bits = 16
                    driver._forward_bank_batch(
                        layer, bank, list(range(bank.shape[0])), session.ctx, block.index, block.dev, update=True
                    )
                finally:
                    for quantizer, value in zip(act_quantizers, bits):
                        quantizer.bits = value
                return bank

            size = session.ctx.batch_size
            batches = [
                (student_in[start : start + size], teacher_in[start : start + size])
                for start in range(0, len(rows), size)
            ]
            diagnosis = diagnose_block(
                block.layer,
                {"teacher": pending["teacher"], "initial": pending["initial"], "refined": None},
                batches,
                beta=beta,
                forward=forward,
                paired=lambda name: pairs and beta != 0.0 and not driver._is_routed_expert_group([name]),
                linears=modules,
                projections=refines and pending["initial"] is not None,
                layer=block.index,
                keep_teacher_outputs=True,
            )
            state["teacher"], state["next"] = torch.cat(diagnosis.teacher_outputs), block.index + 1
            if wanted is None or block.index in wanted:
                entry = diagnosis.as_dict()
                entry.update(
                    kind=kind.strip("_"),
                    refined=bool(refines and pending["initial"] is not None),
                    windows=len(rows),
                    seconds=spent + time.time() - started,
                    raised_peak=peak(block.dev) > peak_before,
                    collected_inputs=staleness,
                    stale_inputs=sum((row["statistics_gap"] or 0.0) > 1e-6 for row in staleness),
                )
                results.append(entry)
            return result

        return run

    patches = {
        "_quantize_rtn_block": observed("_quantize_rtn_block", True),
        "_quantize_gptq_block": observed("_quantize_gptq_block", False),
        "requant_layer": requant_layer,
        "_collect_statistics": collect_statistics,
    }
    try:
        for name, replacement in patches.items():
            setattr(driver, name, replacement)
        yield results
    finally:
        for name, original in real.items():
            setattr(driver, name, original)
