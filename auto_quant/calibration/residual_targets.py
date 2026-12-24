"""Targets of the projections whose output is added to the residual stream.

Phase-2 refines a linear against a target ``T`` for its output on fresh
quantized-stream inputs ``D``. For a projection inside a branch that is the
paired reference output ``W X``. A projection that *writes the residual
stream* is different: its output lands on top of whatever the quantized stream
already carries, so the reference to match is the residual *sum*. With
``h`` / ``r`` / ``y`` the block input, the stored attention sum (the input of
the post-attention norm) and the block output of the reference stream, and a
hat for the quantized stream:

==================  =========================  ============================
projection          ``D``                      ``T``
==================  =========================  ============================
attention output    its input                  ``r - h_hat``
dense MLP down      its input                  ``y - r_hat``
shared-expert down  ``V * g_hat`` per token    ``y - r_hat - Z_hat``
==================  =========================  ============================

(``V`` the shared expert's down-projection input, ``g_hat`` its scalar sigmoid
gate, ``Z_hat`` the weighted routed sum before the gated shared output is
added in place; a bias is subtracted where the model adds it.) Minimising
``|Q D - T|^2`` would minimise the error of the stored residual sum itself;
no skip is subtracted twice. The statistics collected here describe that full
target; the solve compensates the share ``requant.compensation`` of it and
fits ``W D + compensation (T - W D)`` (:mod:`auto_quant.config`).

The mismatch ``T - W D`` is the sum of the writer's own (``W X - W D`` of a dense
writer) and of the error of what its output is added to (:meth:`ResidualTargets.stream_gap`:
``h - h_hat``, ``r - r_hat``, ``r - r_hat + Z - Z_hat``). A solve may compensate
different shares of the two (:meth:`ResidualTargets.compensated`).

Under hyper-connections (Qwen4) the stream holds several copies ``b`` of the
hidden size, and an output ``o`` is added to each of them with a weight of its
own per token, ``end_b = start_b + a_b o``. The weights are computed from the
stream before the branch runs, so for a writer they are constants of the
quantized stream, and the summed error of all copies is again a least-squares
problem of one projection:

    sum_b |a_b_hat Q V - (end_b - start_b_hat)|^2
        = | Q (V |a_hat|) - sum_b u_b (end_b - start_b_hat) |^2 + const,   u = a_hat / |a_hat|.

It is the table above with ``D`` scaled by ``|a_hat|``, the difference of the
states taken along ``u``, and ``Z_hat`` scaled by ``|a_hat|``. The constant is
the part of the difference that no output of the writer can reach. ``h`` and
``r`` are what the two hyper-connections of the block read. With ``a`` the weights
of the reference stream the error of what the output is added to becomes

    sum_b u_b (start_b - start_b_hat) + (u . a) Z - |a_hat| Z_hat,

and the writer's own mismatch is the rest, ``(u . a) g W V - |a_hat| g_hat W V_hat``.

Nothing here assumes the table: a site is used only after one forward of the
block confirmed the identity ``end = start + gate * output (+ parallel)`` on
real tensors (:meth:`ResidualTargets.probe`). A site that fails it (an output
wrapper, a scaled or gated residual this module does not know) is dropped and
its projection keeps the direct paired target.
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import os
from typing import Callable, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from auto_quant.modeling.dependency import projection_site
from auto_quant.algorithms.quantization.act import unwrap_weight_module
from auto_quant.kernels.hessian import target_residual
from auto_quant.utils.host_memory import stored_copy

logger = logging.getLogger("auto_quant")

#: Largest relative error ``|end - (start + ...)| / |end|`` of a verified site.
PROBE_TOLERANCE = 1e-3


@dataclasses.dataclass(frozen=True)
class ResidualSite:
    """One projection that writes the residual stream (see the module docstring)."""

    name: str
    #: ``"attention"``, ``"mlp"`` or ``"shared_expert"``.
    kind: str
    #: Quantized-stream state the output is added to: ``"h"`` or ``"r"``.
    start: str
    #: Reference state holding the sum to match: ``"r"`` or ``"y"``.
    end: str
    #: The output is multiplied by a per-token scalar gate before the addition.
    gated: bool = False
    #: A parallel branch (the weighted routed sum) lands in the same sum.
    parallel: bool = False
    #: Hyper-connections: the state holding the per-token weights the output is added to the copies of the
    #: stream with (``"a"`` attention, ``"m"`` MLP); ``None`` for a plain residual stream.
    inject: Optional[str] = None

    @property
    def scaled(self) -> bool:
        """The output enters the sum times a per-token scalar: the solve has a Hessian of its own."""
        return self.gated or self.inject is not None

    @property
    def target(self) -> str:
        text = f"{self.end} - {self.start}_hat"
        text = text + " - Z_hat" if self.parallel else text
        return text if self.inject is None else f"{text} (hyper-connections)"


#: Diagnostic control of the reader weights (experimental): ``AQ_EXP_READER_WEIGHT_CLASS=<factor>`` replaces
#: ``b / (b + m_t^2)`` by 1 for a token on the same side of ``factor * b`` in both streams and 0 otherwise.
READER_CLASS_ENV = "AQ_EXP_READER_WEIGHT_CLASS"


def reader_class_factor() -> Optional[float]:
    """The factor of :data:`READER_CLASS_ENV`, or ``None`` when the diagnostic is off."""
    raw = os.environ.get(READER_CLASS_ENV, "").strip()
    if not raw:
        return None
    try:
        factor = float(raw)
    except ValueError:
        raise ValueError(f"{READER_CLASS_ENV}: expected a number above 1, got {raw!r}") from None
    if not factor > 1.0:
        raise ValueError(f"{READER_CLASS_ENV}: expected a number above 1, got {raw!r}")
    return factor


def _strip(name: str) -> str:
    return name[: -len(".module")] if name.endswith(".module") else name


def _child_name(parent: nn.Module, child: Optional[nn.Module]) -> Optional[str]:
    for name, module in parent.named_children():
        if module is child:
            return name
    return None


def find_residual_sites(analyzer, layer: nn.Module, names: Sequence[str]) -> dict:
    """Candidate sites among the refined linears ``names`` of ``layer`` (unverified).

    Needs the post-attention norm (its input is the stored attention sum) or
    the block's two hyper-connections. An attention branch or dense MLP
    contributes its single output projection;
    a sparse MoE block with a gated shared expert (``shared_expert``,
    ``shared_expert_gate``, ``experts_forward``) contributes the shared
    expert's ``down_proj``. Routed experts never are sites: their token
    subsets differ between the streams.
    """
    norms = analyzer.get_layernorms(layer)
    hyper = analyzer.get_hyper_connections(layer) is not None
    if not hyper and (len(norms) < 2 or norms[1] is None):
        return {}
    attn_inject, mlp_inject = ("a", "m") if hyper else (None, None)
    sites: dict = {}
    by_branch: dict = {}
    for name in names:
        site = projection_site(name)
        if site.role == "out":
            by_branch.setdefault(site.branch, []).append(name)
    attn_attr, attn = analyzer.get_attn_module(layer)
    if attn is not None and len(by_branch.get(attn_attr, ())) == 1:
        name = by_branch[attn_attr][0]
        sites[name] = ResidualSite(name, "attention", "h", "r", inject=attn_inject)
    mlp = analyzer._mlp(layer)
    mlp_attr = _child_name(layer, mlp) if mlp is not None else None
    if mlp_attr is None:
        return sites
    shared = f"{mlp_attr}.shared_expert"
    if (
        isinstance(getattr(mlp, "shared_expert", None), nn.Module)
        and isinstance(getattr(mlp, "shared_expert_gate", None), nn.Module)
        and callable(getattr(mlp, "experts_forward", None))
    ):
        if len(by_branch.get(shared, ())) == 1:
            name = by_branch[shared][0]
            sites[name] = ResidualSite(name, "shared_expert", "r", "y", gated=True, parallel=True, inject=mlp_inject)
    elif len(by_branch.get(mlp_attr, ())) == 1:
        name = by_branch[mlp_attr][0]
        sites[name] = ResidualSite(name, "mlp", "r", "y", inject=mlp_inject)
    return sites


def _hidden(value):
    """The hidden-state tensor of a block input / output (tensor, tuple or ``ModelOutput``)."""
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    elif not torch.is_tensor(value):
        value = getattr(value, "last_hidden_state", None)
    return value if torch.is_tensor(value) else None


class ResidualTargets:
    """Residual-sum targets of one decoder block (see the module docstring).

    The object owns light hooks on the block (input, post-attention norm
    input, output and, for a gated shared expert, the routed sum and the
    gate). They record only inside :meth:`teacher` (a reference forward: the
    sums ``r`` / ``y``) and :meth:`student` (a quantized-stream forward:
    ``h_hat`` / ``r_hat`` / ``Z_hat`` / ``g_hat``). :meth:`target` then turns
    the input a site's linear saw in that student forward into ``(D, T)``.

    Reference batches are paired with student forwards by position.
    ``keep=False`` (streamed reference: the reference forward of a batch runs
    right before its statistics forward) holds one batch; ``keep=True``
    (cached reference: one reference pass over the shard up front) holds all
    of them on ``store_device`` and :meth:`rewind` restarts the pairing for
    each new collection pass. With ``compute_device`` the kept states are
    measured and read there, so their token energies and weights have the bits
    of a streamed reference; without it, where they are stored.

    ``inputs=True`` (experimental reader weights) also keeps, per reference
    batch, the state every site's output is added to: the state the branch
    reads (:meth:`input_state`, :meth:`input_weights`).

    ``stream_only=True`` (the solves of the writers need the incoming stream
    error by itself: ``requant.reference_scope`` ``writers_stream`` /
    ``stream_and_readers``, ``requant.residual_compensation``) keeps what that
    error is measured from: the state every site's output is added to, the
    routed sum of a parallel site and the weight it is injected with
    (:meth:`stream_gap`).

    ``work_dtype`` is the dtype the differences, projections and energies are
    formed in: float32, or float64 for ``requant.precision=high`` (casting a
    float32 difference afterwards would not make it a float64 one).
    ``label`` names the block in errors.
    """

    stream_only: bool = False
    work_dtype: torch.dtype = torch.float32
    label: str = ""
    compute_device = None

    def __init__(
        self,
        analyzer,
        layer: nn.Module,
        linears: Mapping[str, nn.Module],
        names: Sequence[str],
        *,
        keep: bool = False,
        store_device=None,
        compute_device=None,
        inputs: bool = False,
        stream_only: bool = False,
        work_dtype: torch.dtype = torch.float32,
        label: str = "",
    ):
        self.work_dtype = work_dtype
        self.label = label
        self.layer = layer
        self.linears = linears
        self.sites: dict = find_residual_sites(analyzer, layer, [_strip(n) for n in names])
        self.keep = keep
        self.store_device = store_device
        self.compute_device = compute_device if keep else None
        #: Kept states of the current batch, on ``compute_device``.
        self._loaded: dict = {}
        #: :meth:`probe` has verified the sites.
        self.probed = False
        self.inputs = bool(inputs)
        self.stream_only = bool(stream_only)
        self.dropped: dict = {}
        self._role: Optional[str] = None
        self._now: dict = {}
        self._student: dict = {}
        self._teacher: list = []
        self._cursor = 0
        self._handles: list = []
        #: Called with the key of every state a forward of that role records.
        self.on_state: dict = {"teacher": None, "student": None}
        self._mlp = analyzer._mlp(layer)
        self._hyper = analyzer.get_hyper_connections(layer) if self.sites else None
        if self._hyper is not None and self.inputs:
            raise NotImplementedError(f"{label}reader weights are not implemented for hyper-connections.")
        #: Hyper-connections, per site: energy of the difference of the end states that no output of the site reaches.
        self._unreached: dict = {}
        self._wrapped = False
        self._norm = None
        self.norm_eps: float = 1e-6
        #: Calibration-wide median of the per-token mean square of each
        #: reference end state (experimental token weights; see
        #: :meth:`token_weights`). Empty until :meth:`finish_end_energy`.
        self.median_energy: dict = {}
        self._energy: dict = {}
        #: Diagnostic of :data:`READER_CLASS_ENV`: state -> [tokens dropped, tokens seen] of this block.
        self.class_counts: dict = {}
        if self.sites:
            norms = analyzer.get_layernorms(layer)
            self._norm = norms[1]
            for _nm in reversed(norms):
                if _nm is None:
                    continue
                for _attr in ("variance_epsilon", "eps"):
                    _v = getattr(_nm, _attr, None)
                    if _v is not None:
                        self.norm_eps = float(_v)
                        break
                else:
                    continue
                break
            self._attach()

    # -- hooks ---------------------------------------------------------
    def _attach(self) -> None:
        layer = self.layer
        self._handles.append(layer.register_forward_hook(self._on_block_output))
        if self._hyper is None:
            self._handles.append(layer.register_forward_pre_hook(self._on_block_input, with_kwargs=True))
            self._handles.append(self._norm.register_forward_pre_hook(self._on_norm_input))
        else:
            for module, state, inject in zip(self._hyper, ("h", "r"), ("a", "m")):
                self._handles.append(module.register_forward_pre_hook(functools.partial(self._on_stream, state)))
                self._handles.append(module.register_forward_hook(functools.partial(self._on_injection, inject)))
        if any(site.parallel or site.gated for site in self.sites.values()):
            mlp = self._mlp
            self._handles.append(mlp.shared_expert_gate.register_forward_hook(self._on_gate))
            #: The wrapper of a collector opened earlier on the same block, restored by :meth:`close`.
            self._outer_experts_forward = vars(mlp).get("experts_forward")
            inner = mlp.experts_forward

            def experts_forward(*args, **kwargs):
                out = inner(*args, **kwargs)
                if self._role is not None:
                    # Before the gated shared output is added to it in place.
                    self._record_state("Z", out.clone())
                return out

            mlp.experts_forward = experts_forward  # instance attribute over the method
            self._wrapped = True

    def _record_state(self, key: str, value: torch.Tensor) -> None:
        self._now[key] = value.detach()
        if self.on_state[self._role] is not None:
            self.on_state[self._role](key)

    def _on_block_input(self, _module, args, kwargs):
        if self._role is not None:
            hidden = _hidden(args[0]) if args else _hidden(kwargs.get("hidden_states"))
            if hidden is not None:
                self._record_state("h", hidden)

    def _on_block_output(self, _module, _args, output):
        if self._role is not None:
            hidden = _hidden(output)
            if hidden is not None:
                self._record_state("y", hidden)

    def _on_norm_input(self, _module, args):
        if self._role is not None and args:
            self._record_state("r", args[0])

    def _on_stream(self, key, _module, args):
        if self._role is not None:
            self._record_state(key, args[0])

    def _on_injection(self, key, _module, _args, output):
        # The weights of the quantized stream scale the problem; the reference's scale its routed sum.
        if self._role == "student" or (self._role == "teacher" and self.stream_only):
            self._record_state(key, output[2])

    def _on_gate(self, _module, _args, output):
        if self._role is not None:
            self._now["g"] = torch.sigmoid(output.detach())

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._wrapped:
            if self._outer_experts_forward is None:
                del self._mlp.experts_forward
            else:
                self._mlp.experts_forward = self._outer_experts_forward
            self._wrapped = False
        self._teacher.clear()
        self._loaded.clear()
        self._student.clear()
        self._now.clear()

    # -- recording -----------------------------------------------------
    @property
    def needs_reference(self) -> bool:
        return bool(self.sites)

    def site_for(self, names: Sequence[str]) -> Optional[ResidualSite]:
        """The site refined by the sequential group ``names`` (single-linear groups only)."""
        if len(names) != 1:
            return None
        return self.sites.get(_strip(names[0]))

    @contextlib.contextmanager
    def _recording(self, role: str):
        if self._role is not None:
            raise RuntimeError("nested residual-target recordings")
        self._role, self._now = role, {}
        try:
            yield
        finally:
            self._role = None

    @contextlib.contextmanager
    def teacher(self, states: Optional[Sequence[str]] = None, stored: Optional[Mapping[str, torch.Tensor]] = None):
        """Record the reference sums of one reference forward of the block.

        ``states``: the ones the statistics forward it is paired with reads
        (:meth:`states_read`); ``None``: all of them. ``stored``: tensors that
        hold a state once the forward is over and until the block is done (the
        caller's bank with the outputs of the block), so that a kept batch
        refers to them instead of a second copy.
        """
        with self._recording("teacher"):
            yield
        entry = {}
        for key in self._kept_states() if states is None else sorted(states):
            if key not in self._now:
                raise RuntimeError(f"reference forward did not expose the residual state {key!r}")
            value = self._now[key]
            if self.compute_device is not None:
                self._energy.setdefault(key, []).append(self._token_energy(value, self.work_dtype).cpu())
            if self.keep and self.store_device is not None:
                there = (stored or {}).get(key)
                same = there is not None and (there.shape, there.dtype) == (value.shape, value.dtype)
                value = there if same and there.device.type == torch.device(self.store_device).type else stored_copy(value, self.store_device)
            entry[key] = value
        self._now = {}
        if self.keep:
            self._teacher.append(entry)
        else:
            self._teacher = [entry]

    @contextlib.contextmanager
    def student(self):
        """Record the quantized-stream states of one statistics forward of the block."""
        with self._recording("student"):
            yield
        self._student, self._now = self._now, {}

    def _kept_states(self) -> list:
        """Reference states a recorded batch holds: every site's end, with ``inputs`` its start, with
        ``stream_only`` everything its output is added to."""
        keys = {site.end for site in self.sites.values()}
        if self.inputs:
            keys |= {site.start for site in self.sites.values()}
        if self.stream_only:
            keys |= {key for site in self.sites.values() for key in self._added_to(site)}
        return sorted(keys)

    @staticmethod
    def _added_to(site: ResidualSite) -> tuple:
        """States ``site``'s output is added to: the residual state and, for a parallel site, the routed sum (with the
        weights it is injected with under hyper-connections)."""
        if not site.parallel:
            return (site.start,)
        return (site.start, "Z") if site.inject is None else (site.start, "Z", site.inject)

    def states_read(self, groups: Sequence[Sequence[str]]) -> set:
        """Reference states that targets and token weights of the sequential groups ``groups`` may read."""
        keys = set()
        for names in groups:
            site = self.site_for(names)
            keys.add(site.end if site is not None else self.input_state(names) if self.inputs else None)
            if site is not None and self.stream_only:
                keys.update(self._added_to(site))
        return keys - {None}

    def rewind(self) -> None:
        """Pair the next student forward with the first kept reference batch again."""
        self._cursor = 0
        self._loaded = {}

    def advance(self) -> None:
        """The current student forward is consumed: move on to the next reference batch."""
        self._student = {}
        self._loaded = {}
        self._unreached = {}
        if self.keep:
            self._cursor += 1
        else:
            self._teacher = []

    # -- targets -------------------------------------------------------
    def _reference(self, key: str, like: torch.Tensor) -> torch.Tensor:
        index = self._cursor if self.keep else 0
        if index >= len(self._teacher):
            raise RuntimeError(
                "no reference batch is paired with this statistics forward "
                f"({len(self._teacher)} recorded, position {index})."
            )
        value = self._read(index, key)
        if tuple(value.shape) != tuple(like.shape):
            raise ValueError(
                f"reference state {key!r} is shaped {tuple(value.shape)}, the quantized stream's "
                f"{tuple(like.shape)}: the two streams do not cover the same tokens."
            )
        return value.to(like.device)

    def _read(self, index: int, key: str) -> torch.Tensor:
        """State ``key`` of the kept reference batch ``index``; on ``compute_device``, copied there once per batch."""
        value = self._teacher[index][key]
        if self.compute_device is None:
            return value
        if key not in self._loaded:
            self._loaded[key] = value.to(self.compute_device)
        return self._loaded[key]

    def _gate(self, site: ResidualSite, tokens: int) -> Optional[torch.Tensor]:
        if not site.gated:
            return None
        gate = self._student.get("g")
        if gate is None:
            raise RuntimeError(f"{site.name}: the statistics forward did not run the shared-expert gate")
        gate = gate.reshape(-1, gate.shape[-1])
        if gate.shape != (tokens, 1):
            raise ValueError(f"{site.name}: gate shaped {tuple(gate.shape)}, expected ({tokens}, 1)")
        return gate.to(self.work_dtype)

    def _injection(self, site: ResidualSite) -> tuple[torch.Tensor, torch.Tensor]:
        """``(|a|, a / |a|)`` per token (``[tokens, 1]``, ``[tokens, copies]``) of the injection weights ``a``."""
        weights = self._student.get(site.inject)
        if weights is None:
            raise RuntimeError(f"{site.name}: the statistics forward did not run its hyper-connection")
        weights = weights.reshape(-1, weights.shape[-1]).to(self.work_dtype)
        size = weights.norm(dim=-1, keepdim=True)
        return size, weights / size.clamp_min(torch.finfo(size.dtype).tiny)

    def target(self, site: ResidualSite, feat: torch.Tensor):
        """``(D, T)`` of ``site`` for the last student forward (``[tokens, in]`` / ``[tokens, out]``).

        ``feat`` is the input the site's linear saw in that forward. Stored
        operands are cast to :attr:`work_dtype` before any subtraction.
        """
        work = self.work_dtype
        student = self._student
        if site.start not in student:
            raise RuntimeError(f"{site.name}: the statistics forward did not expose {site.start!r}")
        start = student[site.start]
        target = self._reference(site.end, start).to(work) - start.to(work)
        size = None
        if site.inject is None:
            target = target.reshape(-1, target.shape[-1])
        else:
            size, unit = self._injection(site)
            difference = target.reshape(*unit.shape, -1)
            target = (difference * unit.unsqueeze(-1)).sum(dim=1)
            if self.median_energy:  # token weights are asked for: they read the whole difference
                energy = difference.square().sum(dim=(1, 2)) - target.square().sum(dim=-1)
                self._unreached[site.name] = energy.clamp_min_(0)
            del difference
        feat = feat.reshape(-1, feat.shape[-1]).to(work)
        if feat.shape[0] != target.shape[0]:
            raise ValueError(
                f"{site.name}: {feat.shape[0]} input tokens, {target.shape[0]} residual tokens."
            )
        if site.parallel:
            routed = student.get("Z")
            if routed is None:
                raise RuntimeError(f"{site.name}: the statistics forward did not run the routed experts")
            routed = routed.reshape(-1, routed.shape[-1]).to(work)
            target = target - (routed if size is None else size * routed)
        gate = self._gate(site, feat.shape[0])
        if size is not None:
            gate = size if gate is None else size * gate
        if gate is not None:
            feat = feat * gate
        bias = getattr(unwrap_weight_module(self._module(site)), "bias", None)
        if bias is not None:
            bias = bias.detach().to(device=target.device, dtype=work)
            target = target - (bias if gate is None else gate * bias)
        return feat, target

    def stream_gap(self, site: ResidualSite) -> torch.Tensor:
        """``T_t - W D_t`` of a writer solved against the incoming stream error only (``[tokens, out]``).

        Its target is its own output on the quantized input plus the error of
        what that output is added to, so the residual is that error itself:
        ``start - start_hat``, plus ``Z - Z_hat`` for a parallel site (see the
        module docstring for hyper-connections). Formed
        from the recorded states it is exactly 0 where the streams agree. The
        difference ``end - start_hat - W X`` of the full target and the
        writer's own reference output would leave the rounding of the stored
        reference sum and of two projections there.
        """
        work = self.work_dtype
        errors = {}
        for key in self._added_to(site):
            if key not in self._student:
                raise RuntimeError(f"{site.name}: the statistics forward did not expose {key!r}")
            state = self._student[key]
            error = self._reference(key, state).to(work) - state.to(work)
            errors[key] = error.reshape(-1, error.shape[-1])
        gap = errors[site.start]
        if site.inject is None:
            return gap + errors["Z"] if site.parallel else gap
        size, unit = self._injection(site)
        gap = (gap.reshape(*unit.shape, -1) * unit.unsqueeze(-1)).sum(dim=1)
        if site.parallel:
            # (u . a) Z - |a_hat| Z_hat = |a_hat| (Z - Z_hat) + u . (a - a_hat) Z, which is 0 where the streams agree.
            routed = self._reference("Z", self._student["Z"]).to(work).reshape(gap.shape)
            gap = gap + size * errors["Z"] + (unit * errors[site.inject]).sum(dim=-1, keepdim=True) * routed
        return gap

    def compensated(self, site: ResidualSite, gap: torch.Tensor, own: float, stream: float) -> torch.Tensor:
        """The mismatch ``gap = T_t - W D_t`` of ``site`` with the shares its solve compensates (in place).

        ``own`` of the writer's part of it and ``stream`` of the incoming error (:meth:`stream_gap`):
        ``own (gap - s_t) + stream s_t``.
        """
        return gap.mul_(own).add_(self.stream_gap(site), alpha=stream - own)

    # -- experimental token weights ------------------------------------
    @staticmethod
    def _token_energy(state: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Mean square over the features of every token of a residual state (``[tokens]``)."""
        return state.to(dtype).square().mean(dim=-1).reshape(-1)

    def zero_scale(self, key: str) -> bool:
        """The calibration-wide median token energy ``b`` of the reference state ``key`` is 0.

        At least half of the calibration tokens then carry no energy there, and
        ``b / (b + m_t^2)`` / ``b / r_t^2`` have no scale (0/0 for a token whose
        streams agree). Their limit for ``b -> 0`` is still defined where it
        matters: ``omega_t |m_t| <= sqrt(b) / 2`` and ``omega_t m_t^2 <= b``
        vanish for every token, so no compensation is left, while ``H`` would
        keep only the tokens with ``m_t = 0`` (possibly none). The projections
        weighted by ``key`` are therefore refined H-only: unweighted ``H``, no
        cross statistic, no row energy. The statistics collection does that and
        records it; the weights returned for such a state are all 1.
        """
        return key in self.median_energy and not self.median_energy[key] > 0.0

    def observe_end_energy(self) -> None:
        """Add the reference end states of the last reference forward to the median's sample."""
        if not self._teacher:
            raise RuntimeError("no reference forward was recorded")
        for key, value in self._teacher[-1].items():
            self._energy.setdefault(key, []).append(self._token_energy(value, self.work_dtype).cpu())

    def observe_kept_end_energy(self) -> None:
        """As :meth:`observe_end_energy` for every kept reference batch (``keep=True``)."""
        if self.compute_device is not None:
            return  # measured while they were recorded
        for entry in self._teacher:
            for key, value in entry.items():
                self._energy.setdefault(key, []).append(self._token_energy(value, self.work_dtype).cpu())

    def finish_end_energy(self, gather: Optional[Callable] = None) -> dict:
        """Set :attr:`median_energy` from everything observed (on every rank, with ``gather``).

        ``gather(tensor)`` returns the tensors of all ranks; the median is
        taken over their union, so every rank gets the same value whatever
        its shard. The lower median of the sorted sample is used: it does not
        depend on the order the tokens were seen in.
        """
        for key in self._kept_states():
            parts = self._energy.get(key, [])
            values = torch.cat(parts) if parts else torch.empty(0)
            if gather is not None:
                values = torch.cat([torch.as_tensor(part).reshape(-1) for part in gather(values)])
            if values.numel() == 0:
                raise RuntimeError(f"no reference token was observed for the residual state {key!r}")
            broken = int((~torch.isfinite(values)).sum())
            if broken:
                raise FloatingPointError(
                    f"{self.label}reference residual state {key!r}: {broken} of {values.numel()} "
                    "calibration tokens have a NaN or infinite energy, so no token can be weighted "
                    "against it."
                )
            self.median_energy[key] = float(values.double().median())
        self._energy = {}
        return dict(self.median_energy)

    def token_weights(
        self,
        site: ResidualSite,
        mode: str,
        *,
        feat: Optional[torch.Tensor] = None,
        target: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
        gap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Weights ``omega_t`` of the tokens of the current reference batch for ``site`` (``[tokens]``).

        ``gap`` (``[tokens, out]``): the mismatch ``T_t - W D_t`` where the caller
        already formed it for the statistics; the weights and the statistics
        then read one and the same residual. A state without a scale
        (:meth:`zero_scale`) gives weight 1 for every token.

        ``r_t^2`` is the mean square of the reference residual sum the site's
        projection writes into (``site.end``) and ``b`` its calibration-wide
        median: ``mode="rmsnorm"`` gives ``b / (b + r_t^2)``, ``mode="rms"``
        ``b / r_t^2``. These weights depend on the reference stream only,
        never on the batch a token happens to share.

        The symmetric modes (``*_sym``) replace ``r_t^2`` by the larger of the
        two streams' energies, ``max(r_t^2, rhat_t^2)``: ``rhat_t`` is the
        quantized stream's value of the same residual sum under the original
        weight, ``reference end - (T_t - W D_t)``, i.e. the state the mismatch
        of the solve is measured from. They need ``feat``, ``target`` (the
        residual-sum target of :meth:`target`) and the original ``weight``,
        and are again a function of the token alone: ``b`` stays the
        reference median. A writer scored against its paired output is
        weighted the same way (its residual-sum target is then read for the
        weights only).

        ``mode="mismatch"`` gives ``b / (b + m_t^2)`` with ``m_t^2`` the mean
        square of that mismatch itself (reference sum minus the quantized
        stream's sum under the original weight, over every copy of the stream
        under hyper-connections): the weights of one Cauchy
        reweighting step whose scale is the median token energy. A token keeps
        its weight unless its two streams differ by about a typical token's
        whole energy, and no token's weighted mismatch energy exceeds ``b``.
        """
        base = self.weight_base(mode)
        if base is None:
            return None
        if site.end not in self.median_energy:
            raise RuntimeError(
                f"{site.name}: the calibration-wide median of {site.end!r} was not computed "
                "(finish_end_energy) before its token weights were requested."
            )
        end = self._reference_end(site)
        work = self.work_dtype
        energy = self._token_energy(end, work)
        if self.zero_scale(site.end):
            return torch.ones_like(energy)
        if self.reads_student(mode):
            if gap is None and (feat is None or target is None or weight is None):
                raise ValueError(
                    f"{site.name}: the token weights ({mode}) need the projection's input, "
                    "residual-sum target and original weight (the quantized stream's residual sum is "
                    "read from its mismatch)."
                )
            mismatch = target_residual(feat, target, weight, work) if gap is None else gap.to(work)
            if site.inject is not None:
                if base != "mismatch":
                    raise NotImplementedError(f"{site.name}: token weights {mode!r} are not implemented for hyper-connections.")
                # The difference of the end states over all copies: what the writer reaches and what it does not.
                reached = mismatch.square().sum(dim=-1)
                energy = (reached + self._unreached[site.name].to(reached.device)) / end.shape[-1]
            elif base == "mismatch":
                energy = self._token_energy(mismatch, work)
            else:
                student_end = end.reshape(-1, end.shape[-1]).to(device=mismatch.device, dtype=work) - mismatch
                energy = torch.maximum(energy.to(mismatch.device), self._token_energy(student_end, work))
        median = self.median_energy[site.end]
        if base in ("rmsnorm", "mismatch"):
            return median / (median + energy)
        # ``rms`` is unbounded in 1 / r_t: a token without any energy has no scale of its own and counts once.
        return torch.where(energy > 0, median / energy.clamp_min(1e-30), torch.ones_like(energy))

    def input_state(self, names: Sequence[str]) -> Optional[str]:
        """Residual state the linears ``names`` read through their branch's norm, or ``None``.

        Defined for the input-side projections (attention ``q/k/v`` /
        ``in_proj_*``, MLP ``gate/up``) of a branch whose output projection is
        a verified site: they read the state that site's output is added to
        (``site.start``). A writer, a routed expert, a projection the declared
        structure does not know and a branch whose site failed the probe have
        none; their statistics stay unweighted.
        """
        readers = [projection_site(_strip(name)) for name in names]
        if not readers or any(reader.role != "in" for reader in readers):
            return None
        branches = {reader.branch for reader in readers}
        if len(branches) != 1:
            return None
        branch = next(iter(branches))
        for name, site in self.sites.items():
            if projection_site(name).branch == branch:
                return site.start
        return None

    def input_weights(self, key: str, mode: str = "mismatch") -> torch.Tensor:
        """Weights ``omega_t`` of the tokens of the running statistics forward for readers of ``key``.

        ``mode="energy_ratio"``: ``min(e_t, ehat_t) / max(e_t, ehat_t)`` with the
        token energies of the reference and the quantized state ``key``; 1 for
        a token without energy in either stream. ``mode="mismatch"``:

        ``omega_t = b / (b + m_t^2)`` (``[tokens]``): ``m_t^2`` the mean square
        of the difference between the reference state ``key`` and the
        quantized stream's (recorded by this forward before any projection of
        the branch read it), ``b`` the calibration-wide median token energy of
        the reference state. The weight of ``mode="mismatch"`` in
        :meth:`token_weights`, measured at the branch input: a function of the
        token alone, ``1`` where the two streams agree (the first block's
        input), and no token's weighted stream difference exceeds ``b``. A
        state without a scale (:meth:`zero_scale`) gives weight 1 throughout.
        """
        if key not in self.median_energy:
            raise RuntimeError(
                f"the calibration-wide median of {key!r} was not computed (finish_end_energy) "
                "before its reader weights were requested."
            )
        if self._role != "student" or key not in self._now:
            raise RuntimeError(
                f"reader weights of {key!r} are defined inside a recorded statistics forward, "
                "after the block exposed that state."
            )
        if mode not in ("mismatch", "energy_ratio"):
            raise ValueError(f"unknown reader weight mode {mode!r}")
        student = self._now[key]
        work = self.work_dtype
        reference = self._reference(key, student).to(work)
        if mode == "energy_ratio":
            ours, theirs = self._token_energy(reference, work), self._token_energy(student, work)
            high = torch.maximum(ours, theirs)
            return torch.where(high > 0, torch.minimum(ours, theirs) / high.clamp_min(1e-30), torch.ones_like(high))
        median = self.median_energy[key]
        factor = reader_class_factor()
        if factor is not None:
            # Diagnostic control: drop exactly the tokens that are massive (above ``factor * b``) in one
            # stream only; every other token, the ones massive in both streams included, keeps weight 1.
            threshold = factor * median
            keep = (self._token_energy(reference, work) > threshold) == (self._token_energy(student, work) > threshold)
            counts = self.class_counts.setdefault(key, [0, 0])
            counts[0] += int((~keep).sum())
            counts[1] += int(keep.numel())
            return keep.to(torch.float32)
        energy = self._token_energy(reference - student.to(work), work)
        if self.zero_scale(key):
            return torch.ones_like(energy)
        return median / (median + energy)

    @staticmethod
    def symmetric(mode: str) -> bool:
        """Whether ``mode`` reads the quantized stream's energy next to the reference's."""
        base = mode[: -len("_radial")] if mode.endswith("_radial") else mode
        return base.endswith("_sym")

    @staticmethod
    def is_norm_residual(mode: str) -> bool:
        """Whether ``mode`` replaces residual MSE with the RMSNorm-aware residual objective."""
        return mode in ("norm_residual", "norm_residual_sym")

    @staticmethod
    def reads_student(mode: str) -> bool:
        """Whether the weights of ``mode`` need the quantized stream's state (``*_sym``, ``mismatch``, ``norm_residual*``)."""
        return ResidualTargets.symmetric(mode) or mode == "mismatch" or ResidualTargets.is_norm_residual(mode)

    @staticmethod
    def weight_base(mode: str) -> Optional[str]:
        """``rmsnorm`` / ``rms`` / ``mismatch`` / ``norm_residual`` or ``None`` (``radial``: no weight)."""
        if ResidualTargets.is_norm_residual(mode):
            return mode
        base = mode[: -len("_radial")] if mode.endswith("_radial") else mode
        if base == "radial":
            return None
        if base.endswith("_sym"):
            base = base[: -len("_sym")]
        if base not in ("rmsnorm", "rms", "mismatch") or (base == "mismatch" and mode != "mismatch"):
            raise ValueError(f"unknown token weight mode {mode!r}")
        return base

    def norm_residual_target_and_weights(
        self,
        site: ResidualSite,
        mode: str,
        *,
        feat: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact row-separable Gauss-Newton target and scale-invariant token weights
        for the RMSNorm-aware residual objective L_norm(Q).
        """
        work = self.work_dtype
        feat_2d = feat.reshape(-1, feat.shape[-1]).to(work)
        projected = feat_2d @ weight.detach().to(device=feat_2d.device, dtype=work).t()
        mismatch = target.reshape(-1, target.shape[-1]).to(work) - projected
        gap, omega = self.norm_residual_gap_and_weights(site, mode, mismatch)
        return (projected + gap).reshape_as(target).to(target.dtype), omega

    def norm_residual_gap_and_weights(
        self, site: ResidualSite, mode: str, mismatch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """As :meth:`norm_residual_target_and_weights` with the residual ``U_t - W D_t`` itself.

        ``mismatch`` (``[tokens, out]``) is ``T_t - W D_t``. The Gauss-Newton
        residual is small next to ``W D_t``; adding it to the projection only
        for the statistics to subtract the projection again would round it to
        the projection's precision.
        """
        work = self.work_dtype
        if site.end not in self.median_energy:
            raise RuntimeError(
                f"{site.name}: calibration-wide median of {site.end!r} was not computed before norm_residual."
            )
        mismatch = mismatch.to(work)
        end = self._reference_end(site).reshape(-1, mismatch.shape[-1]).to(device=mismatch.device, dtype=work)
        y_w = end - mismatch
        d = float(mismatch.shape[-1])
        e2 = d * float(self.norm_eps)
        # The floor only matters for a zero state under a norm without epsilon (direction 0, not 0/0).
        r_w2 = (y_w.pow(2).sum(dim=-1, keepdim=True) + e2).clamp_min(1e-30)
        r_w = r_w2.sqrt()
        nu_w = y_w / r_w
        r_f2 = (end.pow(2).sum(dim=-1, keepdim=True) + e2).clamp_min(1e-30)
        nu_f = end / r_f2.sqrt()
        e_dir = nu_f - nu_w
        e_tan = e_dir - (e_dir * nu_w).sum(dim=-1, keepdim=True) * nu_w
        b_norm2 = max(float(self.median_energy[site.end]) * d + e2, 1e-12)
        if mode == "norm_residual_sym":
            denom = torch.maximum(r_w2, r_f2).squeeze(-1)
        else:
            denom = r_w2.squeeze(-1)
        omega = b_norm2 / denom.clamp_min(1e-30)
        return r_w * e_tan, omega

    @staticmethod
    def projects(mode: str) -> bool:
        """Whether ``mode`` removes the radial component of a residual-target mismatch."""
        return mode == "radial" or mode.endswith("_radial")

    def _reference_end(self, site: ResidualSite) -> torch.Tensor:
        index = self._cursor if self.keep else 0
        if index >= len(self._teacher):
            raise RuntimeError("no reference batch is paired with this statistics forward")
        return self._read(index, site.end)

    def radial_direction(self, site: ResidualSite) -> torch.Tensor:
        """Unit vectors along the reference residual sum ``site`` writes into (``[tokens, d]``, float32)."""
        end = self._reference_end(site).float()
        end = end.reshape(-1, end.shape[-1])
        return end / end.norm(dim=-1, keepdim=True).clamp_min(1e-30)

    def states(self, site: ResidualSite):
        """``(reference end state, quantized start state)`` of ``site`` for the last student forward."""
        start = self._student[site.start]
        return self._reference(site.end, start), start

    def _module(self, site: ResidualSite) -> nn.Module:
        module = self.linears.get(site.name)
        if module is None:
            module = self.linears.get(site.name + ".module")
        return module

    # -- verification --------------------------------------------------
    def probe(self, forward: Callable[[], None], *, label: str = "") -> dict:
        """Check every candidate site on one forward of the block; drop the ones that fail.

        ``forward()`` runs one quantized-stream batch through the block. For
        each site the stored sum is rebuilt from the recorded pieces in the
        model's own dtype and order, ``start + [parallel +] gate * output``,
        and compared with the state the block produced. Returns the relative
        errors; sites above :data:`PROBE_TOLERANCE` are removed (their
        projections keep the direct paired target) and listed in
        :attr:`dropped`.
        """
        self.probed = True
        if not self.sites:
            return {}
        outputs: dict = {}
        handles = []
        for name, site in self.sites.items():
            module = unwrap_weight_module(self._module(site))
            handles.append(
                module.register_forward_hook(
                    lambda _m, _inp, out, name=name: outputs.__setitem__(name, out.detach())
                )
            )
        try:
            with self.student():
                forward()
        finally:
            for handle in handles:
                handle.remove()
        student, errors = self._student, {}
        for name, site in list(self.sites.items()):
            error = float("inf")
            out = outputs.get(name)
            if out is not None and site.start in student and site.end in student:
                start, end = student[site.start], student[site.end]
                inner = out.reshape(-1, out.shape[-1])
                if site.gated and "g" in student:
                    inner = student["g"].reshape(-1, 1).to(inner.dtype) * inner
                if site.parallel and "Z" in student:
                    inner = student["Z"].reshape(-1, inner.shape[-1]) + inner
                if (site.gated and "g" not in student) or (site.parallel and "Z" not in student):
                    inner = None
                if inner is not None and site.inject is not None:
                    weights = student.get(site.inject)
                    inner = None if weights is None else (
                        inner.unsqueeze(-2) * weights.reshape(inner.shape[0], -1, 1).to(inner.dtype)
                    ).flatten(-2)
                if inner is not None and inner.numel() == end.numel():
                    rebuilt = start + inner.reshape(start.shape)
                    scale = float(end.float().norm())
                    error = float((rebuilt.float() - end.float()).norm()) / max(scale, 1e-30)
            errors[name] = error
            if not error <= PROBE_TOLERANCE:
                self.dropped[name] = error
                del self.sites[name]
                logger.warning(
                    "%s%s: its output is not a direct addition to the residual stream "
                    "(relative error %.3g rebuilding %s = %s + output); Phase-2 keeps the "
                    "direct paired target for it.",
                    label, name, error, site.end, site.start,
                )
        self._student = {}
        return errors
