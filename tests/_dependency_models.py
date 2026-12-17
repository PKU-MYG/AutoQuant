"""Toy decoders and independent references for the calibration-order tests.

The decoder mirrors what the calibration order depends on in Qwen3.5-MoE:

* ``linear_attn.out_proj`` is *registered* before ``in_proj_qkv`` /
  ``in_proj_z`` / ``in_proj_b`` / ``in_proj_a`` but *runs* after them
  (``reverse=True`` registers every output projection first: ``o_proj``,
  ``down_proj``, the experts' and the shared expert's ``down_proj``);
* blocks mix linear and full attention, which receive different attention
  masks, and take a positional argument and extra keywords from the model;
* the MoE runs its shared expert before the routed ones, keeps a
  full-precision ``shared_expert_gate`` and has one expert no token reaches.

Every output projection reads a nonlinear function of what its input
projections produce, so quantizing a predecessor changes its input.

The references below never use the calibration driver: activations come from
plain forward hooks on whole-model forwards, statistics from the closed forms
in float64.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return (self.weight * (x.float() * scale)).to(x.dtype)


class LinearAttention(nn.Module):
    """GatedDeltaNet-shaped: four input projections, a causal state, one output projection."""

    def __init__(self, d, heads, reverse):
        super().__init__()
        self.k_dim, self.v_dim = d // 2, d
        width = 2 * self.k_dim + self.v_dim
        if reverse:
            self.out_proj = nn.Linear(self.v_dim, d, bias=False)
        self.in_proj_qkv = nn.Linear(d, width, bias=False)
        self.in_proj_z = nn.Linear(d, self.v_dim, bias=False)
        self.in_proj_b = nn.Linear(d, heads, bias=False)
        self.in_proj_a = nn.Linear(d, heads, bias=False)
        self.conv1d = nn.Conv1d(width, width, kernel_size=3, groups=width, padding=2, bias=False)
        if not reverse:
            self.out_proj = nn.Linear(self.v_dim, d, bias=False)

    def forward(self, x, attention_mask=None):
        steps = x.shape[1]
        if attention_mask is not None and attention_mask.dim() == 2:
            x = x * attention_mask[:, :, None].to(x.dtype)
        mixed = self.in_proj_qkv(x).transpose(1, 2)
        mixed = F.silu(self.conv1d(mixed)[..., :steps].transpose(1, 2))
        q, k, v = mixed.split([self.k_dim, self.k_dim, self.v_dim], dim=-1)
        z = self.in_proj_z(x)
        write = torch.sigmoid(self.in_proj_b(x)).mean(-1, keepdim=True)
        decay = torch.sigmoid(self.in_proj_a(x)).mean(-1, keepdim=True)
        state = torch.cumsum(write * torch.tanh((q * k).sum(-1, keepdim=True)) * v, dim=1) * decay
        return self.out_proj(state * torch.sigmoid(z))


class FullAttention(nn.Module):
    def __init__(self, d, heads, reverse):
        super().__init__()
        self.heads, self.head_dim = heads, d // heads
        if reverse:
            self.o_proj = nn.Linear(d, d, bias=False)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        if not reverse:
            self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, attention_mask=None, position_embeddings=None):
        batch, steps, d = x.shape
        shape = (batch, steps, self.heads, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = (t[:, None].to(x.dtype) for t in position_embeddings)
            q = q * cos + q.roll(1, dims=-1) * sin
            k = k * cos + k.roll(1, dims=-1) * sin
        scores = (q @ k.transpose(-1, -2)) / self.head_dim ** 0.5
        if attention_mask is not None:
            scores = scores + attention_mask.to(scores.dtype)
        out = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(batch, steps, d)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, d, h, reverse):
        super().__init__()
        if reverse:
            self.down_proj = nn.Linear(h, d, bias=False)
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        if not reverse:
            self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class UnnamedMLP(nn.Module):
    """A two-linear branch whose names say nothing about which one runs first."""

    def __init__(self, d, h, reverse):
        super().__init__()
        if reverse:
            self.fc_b = nn.Linear(h, d, bias=False)
        self.fc_a = nn.Linear(d, h, bias=False)
        if not reverse:
            self.fc_b = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.fc_b(F.silu(self.fc_a(x)))


class Router(nn.Module):
    """Top-k router with a raw weight (not an ``nn.Linear``) and unreachable experts."""

    def __init__(self, d, n_exp, top_k, blocked):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_exp, d))
        self.top_k = top_k
        bias = torch.zeros(n_exp)
        for index in blocked:
            bias[index] = float("-inf")
        self.register_buffer("bias", bias)

    def forward(self, x):
        probs = torch.softmax(F.linear(x.float(), self.weight.float()) + self.bias, dim=-1)
        weights, index = probs.topk(self.top_k, dim=-1)
        return (weights / weights.sum(-1, keepdim=True)).to(x.dtype), index


class MoE(nn.Module):
    def __init__(self, d, h, n_exp, top_k, reverse, blocked):
        super().__init__()
        self.gate = Router(d, n_exp, top_k, blocked)
        self.experts = nn.ModuleList([MLP(d, h, reverse) for _ in range(n_exp)])
        self.shared_expert = MLP(d, 2 * h, reverse)
        self.shared_expert_gate = nn.Linear(d, 1, bias=False)

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        # Like Qwen3.5: the shared expert runs first although it is registered last.
        shared = self.shared_expert(flat)
        weights, index = self.gate(flat)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (index == e).nonzero(as_tuple=True)
            if token.numel():
                out.index_add_(0, token, weights[token, slot].unsqueeze(-1) * expert(flat[token]))
        out = out + torch.sigmoid(self.shared_expert_gate(flat)) * shared
        return out.reshape(x.shape)


class Block(nn.Module):
    def __init__(self, layer_type, mlp, d, h, n_exp, top_k, heads, reverse, blocked):
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = Norm(d)
        if layer_type == "linear_attention":
            self.linear_attn = LinearAttention(d, heads, reverse)
        else:
            self.self_attn = FullAttention(d, heads, reverse)
        self.post_attention_layernorm = Norm(d)
        if mlp == "moe":
            self.mlp = MoE(d, h, n_exp, top_k, reverse, blocked)
        else:
            self.mlp = (UnnamedMLP if mlp == "unnamed" else MLP)(d, h, reverse)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None,
                cache_position=None, residual_gain=None, **_unused):
        # ``position_embeddings`` arrives positionally; the keywords all change the output.
        x = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, attention_mask=attention_mask)
        else:
            x = self.self_attn(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        if position_ids is not None:
            x = x * (1.0 + 0.05 * torch.cos(position_ids.to(x.dtype))[..., None])
        if cache_position is not None:
            x = x + 0.01 * torch.sin(cache_position.to(x.dtype))[None, :, None]
        if residual_gain is not None:
            x = x * residual_gain.to(x.dtype)
        hidden_states = hidden_states + x
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Decoder(nn.Module):
    def __init__(self, layer_types, mlp, d, h, n_exp, top_k, heads, vocab, reverse, blocked):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(
            [Block(t, mlp, d, h, n_exp, top_k, heads, reverse, blocked) for t in layer_types]
        )
        self.norm = Norm(d)
        self.layer_types = list(layer_types)
        self.head_dim = d // heads
        self.register_buffer("residual_gain", torch.tensor(0.9))

    def forward(self, input_ids, use_cache=False, **_unused):
        h = self.embed_tokens(input_ids)
        steps = h.shape[1]
        causal = torch.triu(torch.full((steps, steps), float("-inf"), device=h.device), 1)[None, None]
        position_ids = torch.arange(steps, device=h.device)[None]
        angle = position_ids[..., None].float() / (1.0 + torch.arange(self.head_dim, device=h.device))
        position_embeddings = (angle.cos(), angle.sin())
        for layer_type, block in zip(self.layer_types, self.layers):
            h = block(
                h,
                position_embeddings,
                attention_mask=causal if layer_type == "full_attention" else None,
                position_ids=position_ids,
                cache_position=torch.arange(steps, device=h.device),
                residual_gain=self.residual_gain,
            )
        return self.norm(h)


class DependencyLM(nn.Module):
    def __init__(self, layer_types, mlp, d, h, n_exp, top_k, heads, vocab, reverse, blocked):
        super().__init__()
        self.model = Decoder(layer_types, mlp, d, h, n_exp, top_k, heads, vocab, reverse, blocked)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.config = SimpleNamespace(
            hidden_size=d, num_attention_heads=heads, head_dim=d // heads,
            layer_types=list(layer_types), tie_word_embeddings=False, use_cache=False,
        )

    def forward(self, input_ids, use_cache=False, **_unused):
        return self.lm_head(self.model(input_ids))


VOCAB = 48


def build_model(layer_types=("linear_attention", "full_attention"), *, mlp="moe", d=32, h=16,
                n_exp=4, top_k=2, heads=4, reverse=True, blocked=(3,), seed=0, dtype=torch.float32):
    """A deterministic toy decoder; ``blocked`` experts never receive a token."""
    torch.manual_seed(seed)
    model = DependencyLM(layer_types, mlp, d, h, n_exp, top_k, heads, VOCAB, reverse, blocked).eval()
    for module in model.modules():
        if isinstance(module, Norm):
            nn.init.normal_(module.weight, mean=1.0, std=0.1)
        elif isinstance(module, Router):
            nn.init.normal_(module.weight, std=0.5)
    for name, param in model.named_parameters():
        if param.dim() >= 2 and not name.endswith("gate.weight"):
            nn.init.normal_(param, std=1.0 / param.shape[-1] ** 0.5)
    return model.to(dtype)


def calibration_batches(windows=5, steps=6, batch=2, seed=1):
    """``windows`` token windows in batches of ``batch`` (an uneven last batch by default)."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (windows, steps), generator=generator)
    return [ids[i : i + batch] for i in range(0, windows, batch)]


def block_linears(block):
    """``{name: linear}`` of the plain linears of ``block``, in registration order."""
    return {name: m for name, m in block.named_modules() if isinstance(m, nn.Linear)}


@torch.no_grad()
def linear_inputs(model, batches):
    """Inputs of every block linear in whole-model forwards: ``{(layer, name): [tokens, features]}``.

    Batches are concatenated in order; a routed expert holds the tokens routed
    to it (possibly none).
    """
    seen: dict = {}
    handles = []
    for index, block in enumerate(model.model.layers):
        for name, linear in block_linears(block).items():
            seen[(index, name)] = []

            def hook(_module, args, key=(index, name)):
                seen[key].append(args[0].detach().reshape(-1, args[0].shape[-1]).to(torch.float64))

            handles.append(linear.register_forward_pre_hook(hook))
    try:
        for batch in batches:
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return {
        key: torch.cat(parts) if parts else torch.zeros(0, model.model.layers[key[0]].get_submodule(key[1]).in_features, dtype=torch.float64)
        for key, parts in seen.items()
    }


@torch.no_grad()
def execution_order(model, batch):
    """First-call order of every block linear in one forward: ``{layer: [name, ...]}``."""
    order: dict = {}
    handles = []
    for index, block in enumerate(model.model.layers):
        order[index] = []
        for name, linear in block_linears(block).items():

            def hook(_module, _args, index=index, name=name):
                if name not in order[index]:
                    order[index].append(name)

            handles.append(linear.register_forward_pre_hook(hook))
    try:
        model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return order


def closed_form(U, X=None, W=None):
    """``H = (2/n) U^T U``, ``C = (2/n) (X - U)^T U`` and the row energy, in float64.

    ``U`` / ``X`` are ``[tokens, features]``; ``C[i, j] = (2/n) sum_t (x_ti - u_ti) u_tj``
    is the orientation the kernels store as ``dXXT``. The row energy is
    ``(2/n) |w_i (X - U)|^2`` per output row of ``W``.
    """
    n = U.shape[0]
    if n == 0:
        zeros = torch.zeros(U.shape[1], U.shape[1], dtype=torch.float64)
        return zeros, None, None
    H = (2.0 / n) * U.T @ U
    if X is None:
        return H, None, None
    delta = X - U
    C = (2.0 / n) * delta.T @ U
    energy = None if W is None else (2.0 / n) * (delta @ W.to(torch.float64).T).pow(2).sum(0)
    return H, C, energy


def relative_error(got, want):
    """``|got - want|_F / max(|want|_F, tiny)`` in float64."""
    got, want = got.to(torch.float64), want.to(torch.float64)
    return float((got - want).norm() / want.norm().clamp_min(1e-30))


def clone(model):
    return copy.deepcopy(model)


@torch.no_grad()
def block_outputs(model, batches):
    """Hidden states after every block in whole-model forwards: ``{layer: [windows, steps, d]}``."""
    seen: dict = {index: [] for index in range(len(model.model.layers))}
    handles = [
        block.register_forward_hook(lambda _m, _args, out, index=index: seen[index].append(out.detach().clone()))
        for index, block in enumerate(model.model.layers)
    ]
    try:
        for batch in batches:
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return {index: torch.cat(parts) for index, parts in seen.items()}


@torch.no_grad()
def _batch_inputs(model, batch, linear):
    """What ``linear`` receives in one whole-model forward of ``batch`` (``[]`` if not called)."""
    grabbed = []
    handle = linear.register_forward_pre_hook(lambda _m, args: grabbed.append(args[0].detach()))
    try:
        model(batch)
    finally:
        handle.remove()
    return grabbed


def merged_execution_order(model, batches):
    """Per layer: the block linears in first-call order over all batches."""
    merged: dict = {}
    for batch in batches:
        for layer, names in execution_order(model, batch).items():
            known = merged.setdefault(layer, [])
            known.extend(name for name in names if name not in known)
    return merged


@torch.no_grad()
def block_states(model, batch, layer):
    """Residual states of block ``layer`` in one whole-model forward of ``batch`` (stored dtype).

    ``h`` (block input), ``r`` (input of the post-attention norm), ``y`` (block
    output) and, for an MoE with an ``experts_forward`` method, ``Z`` (the
    routed sum, copied before anything is added to it in place) and ``g``
    (the sigmoid of the shared-expert gate).
    """
    block = model.model.layers[layer]
    seen: dict = {}
    handles = [
        block.register_forward_pre_hook(lambda _m, args: seen.__setitem__("h", args[0].detach().clone())),
        block.post_attention_layernorm.register_forward_pre_hook(
            lambda _m, args: seen.__setitem__("r", args[0].detach().clone())
        ),
        block.register_forward_hook(lambda _m, _args, out: seen.__setitem__("y", out.detach().clone())),
    ]
    routed = getattr(block.mlp, "experts_forward", None)
    if routed is not None:
        def experts_forward(*args, **kwargs):
            out = routed(*args, **kwargs)
            seen["Z"] = out.detach().clone()
            return out

        block.mlp.experts_forward = experts_forward
        handles.append(
            block.mlp.shared_expert_gate.register_forward_hook(
                lambda _m, _args, out: seen.__setitem__("g", torch.sigmoid(out.detach()))
            )
        )
    try:
        model(batch)
    finally:
        for handle in handles:
            handle.remove()
        if routed is not None:
            del block.mlp.experts_forward
    return seen


@torch.no_grad()
def reference_rtn_requant(original, batches, *, schedule="dependency", bits=4, group_size=-1,
                          mismatch="paired", threshold="exact", min_gain_eps=0.2, sweeps=4,
                          candidates=2, skip=("shared_expert_gate",), sites=None):
    """RTN + ReQuant written out without the calibration driver.

    Layers are processed in order with whole-model forwards (every earlier
    layer is final), so no activation bank exists here. Per layer every
    quantized linear is first rounded to nearest. Then

    * ``schedule="dependency"`` (what the driver does): the linears are
      refined one at a time in the order the forward runs them, each on the
      inputs it receives at that moment (all its predecessors refined);
    * ``schedule="block_wide"`` (the collection of earlier releases, kept
      here only as a negative control): the statistics of every linear are
      collected on the rounded block first, then all are refined.

    ``sites`` maps a layer to ``{name: kind}`` for the linears that write the
    residual stream (``kind``: ``"attention"``, ``"mlp"`` or
    ``"shared_expert"``). Such a linear is refined against the reference
    residual sum minus what the student already carries, read with plain
    hooks from whole-model forwards of ``original`` and of the model as
    refined so far (:func:`block_states`); the shared expert is refined after
    every routed expert, because its target subtracts their committed sum.
    Every other linear outside the routed experts is refined against its
    paired reference output, routed experts on shared inputs.

    Statistics are accumulated batch by batch with the shared kernels
    ``accumulate_hessian_`` / ``accumulate_target_`` and solved with
    ``requant_from_config``, so the result can be compared bit for bit;
    teacher inputs come from ``original``. Returns ``(model, quantizers,
    records)`` with ``records[(layer, name)] = {"H", "dXXT", "cross",
    "energy", "n", "start"}`` (``start``: the rounded weight).
    """
    from auto_quant.kernels.hessian import accumulate_hessian_, accumulate_target_
    from auto_quant.kernels.quant_primitives import WeightQuantizer
    from auto_quant.kernels.requant import ReQuantConfig, _phase2_statistics, requant_from_config

    model = clone(original)
    paired_run = mismatch == "paired"
    exact = paired_run and threshold == "exact" and min_gain_eps != 0.0
    order = merged_execution_order(original, batches)
    quantizers, records = {}, {}
    for layer, block in enumerate(model.model.layers):
        teacher_block = original.model.layers[layer]
        layer_sites = dict((sites or {}).get(layer, {})) if paired_run else {}
        linears = {
            name: linear for name, linear in block_linears(block).items()
            if not any(part in name for part in skip)
        }
        originals = {}
        for name, linear in linears.items():
            originals[name] = linear.weight.data.clone()
            quantizer = WeightQuantizer()
            quantizer.configure(bits, perchannel=True, sym=True, clip_scale_search=False,
                                weight_groupsize=group_size, clip_scale_search_chunk=16)
            quantizer.find_params(linear.weight.data)
            rounded, _, _ = quantizer.fake_quantize(linear.weight.data)
            linear.weight.data = rounded.to(linear.weight.dtype)
            quantizers[f"model.layers.{layer}.{name}"] = quantizer

        def collect_site(name, kind):
            linear = linears[name]
            H = torch.zeros(linear.in_features, linear.in_features)
            cross = torch.zeros(linear.out_features, linear.in_features)
            energy = torch.zeros(linear.out_features)
            n = 0
            for batch in batches:
                teacher = block_states(original, batch, layer)
                seen = []
                handle = linear.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach()))
                try:
                    student = block_states(model, batch, layer)
                finally:
                    handle.remove()
                (feat,) = seen
                feat = feat.reshape(-1, feat.shape[-1]).float()
                if kind == "attention":
                    target = teacher["r"].float() - student["h"].float()
                else:
                    target = teacher["y"].float() - student["r"].float()
                target = target.reshape(-1, target.shape[-1])
                if kind == "shared_expert":
                    target = target - student["Z"].reshape(-1, target.shape[-1]).float()
                    feat = feat * student["g"].reshape(-1, 1).float()
                n = accumulate_target_(H, cross, energy, n, feat, target, originals[name])
            return {"H": H, "dXXT": None, "cross": cross, "energy": energy, "n": n,
                    "start": linear.weight.data.clone()}

        def collect(name):
            if name in layer_sites:
                return collect_site(name, layer_sites[name])
            linear = linears[name]
            pair = paired_run and ".experts." not in name
            cols = linear.in_features
            H = torch.zeros(cols, cols)
            C = torch.zeros(cols, cols) if pair else None
            energy = torch.zeros(linear.out_features) if exact and pair else None
            n = 0
            for batch in batches:
                teacher = _batch_inputs(original, batch, teacher_block.get_submodule(name)) if pair else []
                for index, u in enumerate(_batch_inputs(model, batch, linear)):
                    x = teacher[index] if pair else None
                    n = accumulate_hessian_(
                        H, n, u, dXXT=C,
                        fp_inp=None if x is None else x.reshape(-1, x.shape[-1]).t(),
                        row_energy=[(energy, originals[name])] if energy is not None else None,
                    )
            return {"H": H, "dXXT": C, "cross": None, "energy": energy, "n": n,
                    "start": linear.weight.data.clone()}

        def refine(name, stats):
            records[(layer, name)] = stats
            if stats["n"] == 0:
                return  # no calibration token reached it: the rounded weight stays
            linear, quantizer = linears[name], quantizers[f"model.layers.{layer}.{name}"]
            Q = linear.weight.data.to(torch.float32, copy=True)
            scale, _zero = quantizer.expanded_params(Q.shape[-1])
            scale = scale.float().expand_as(Q)
            maxq = int(quantizer.maxq.item())
            codes = torch.clamp(torch.round(Q / scale), -(maxq + 1), maxq)
            H, C = _phase2_statistics(stats["H"], stats["dXXT"])
            config = ReQuantConfig(num_sweeps=sweeps, num_candidates=candidates, lambda_anchor=0.0,
                                   min_gain_eps=min_gain_eps, quiet=True, strategy="parallel_greedy",
                                   threshold=threshold)
            refined, _, _ = requant_from_config(
                originals[name].to(torch.float32), Q, codes, scale, torch.zeros_like(Q), H, C,
                -(maxq + 1), maxq, config, weight_dtype=linear.weight.dtype, row_energy=stats["energy"],
                cross=stats["cross"],
            )
            linear.weight.data = refined.to(linear.weight.dtype)

        names = [name for name in order[layer] if name in linears]
        waiting = [name for name in names if layer_sites.get(name) == "shared_expert"]
        names = [name for name in names if name not in waiting] + waiting
        if schedule == "block_wide":
            collected = {name: collect(name) for name in names}
            for name in names:
                refine(name, collected[name])
        else:
            for name in names:
                refine(name, collect(name))
        for name in linears:
            if name not in names:  # never called: unobserved
                records[(layer, name)] = {"H": None, "dXXT": None, "cross": None, "energy": None, "n": 0,
                                          "start": linears[name].weight.data.clone()}
    return model, quantizers, records


def paired_loss(W, Q, U, X=None):
    """``(2/n) |W X - Q U|^2`` per output row in float64 (``X=None``: the shared-input ``W U``)."""
    W, Q = W.to(torch.float64), Q.to(torch.float64)
    target = X if X is not None else U
    residual = target @ W.T - U @ Q.T
    return (2.0 / U.shape[0]) * residual.pow(2).sum(0)
