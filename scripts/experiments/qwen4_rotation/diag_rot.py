"""What candidate changes of basis do to the quantized linears of Qwen4, on real activations of the original model.

For every block the original stream is advanced; the inputs of all quantized linears are recorded on a few windows of the calibration set (they
give the energies of the equalized transform) and on a few of the validation set (they are what is reported). For a site with activations x and
a weight W the script reports, per transform S (x' = S x, W' = W S^-1):
  a4      ||Q4(x') - x'||^2 / ||x'||^2            the activation quantizer of the study (per token, asymmetric, clip 0.9)
  out_a   ||W'(Q4(x') - x')||^2 / ||W x||^2       its effect on the output
  out_w   ||(Q(W') - W') x'||^2 / ||W x||^2       effect of the weight error (RTN, 4 bits, groups of 128, clip search)
  out_wa  ||Q(W') Q4(x') - W x||^2 / ||W x||^2    both
and the predictions of the white-noise model. Also: size of the obstruction (gate against rotation) and the rows of the gate's weight.
usage: diag_rot.py FITTED VALIDATED [BLOCKS] -> WORK/results/layers.json
"""

import json
import os
import sys
import time

import torch
from chunk_eval import say
from original import original, quant_act, quant_w, windows
from settings import RESULTS
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from auto_quant.algorithms.transforms.rotation.hadamard import matmul_hadU
from auto_quant.modeling.block_replay import block_hidden_states
from auto_quant.modeling.disk_layerwise import hydrate_module_, release_module_

dev = torch.device("cuda:0")
RESULTS.mkdir(parents=True, exist_ok=True)
OUT = RESULTS / "layers.json"
NF, NV = int(sys.argv[1]), int(sys.argv[2])
LAST = int(sys.argv[3]) if len(sys.argv) > 3 else 40
EVERY = int(os.environ.get("EXPERTS_EVERY", "8"))
torch.set_grad_enabled(False)

tokens = windows(NF, NV)
N = len(tokens)
it = original(tokens, dev)
model, analyzer, layers, types, loader, states, per_window, common, masks = (
    it.model,
    it.analyzer,
    it.layers,
    it.types,
    it.loader,
    it.states,
    it.per_window,
    it.common,
    it.masks,
)
gen = torch.Generator().manual_seed(0)
signs = {n: (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).float().to(dev) for n in (512, 2048, 4096)}


class Site:
    """Activations of one input and the linears that read it."""

    def __init__(self, name, x, split, weights, writer=False):
        self.name, self.x, self.split, self.weights, self.writer = name, x, split, weights, writer


def balance(cols, energies):
    c = (cols.clamp_min(1e-30) / energies.clamp_min(cols.new_tensor(1e-30))).pow(0.25)  # (||W_j|| / rms_j)^(1/2)
    return c / c.log().mean().exp()


def transforms(site, energies, cols, prior):
    """tag -> (diagonal, rotate the output too)"""
    n = site.x.shape[-1]
    s = signs[n]
    one = torch.ones(n, device=dev)
    eq = balance(cols, energies)
    out = {
        "none": (None, False),
        "had": (one, False),
        "hads": (s, False),
        "eq": ((s * eq).float(), False),
        "eq_plain": (eq.float(), False),
    }
    if prior is not None:
        out["eq_free"] = ((s * balance(cols, prior)).float(), False)
    if site.writer:
        out["hads_out"] = (s, True)
        out["eq_out"] = ((s * eq).float(), True)
    return out


def measure(site, energies, cols, prior=None):
    """energies: E[x_j^2] on the calibration windows, cols: sum over the readers of ||W_:j||^2, prior: energies guessed from weights alone."""
    out = {}
    x = site.x[site.split :]  # validation tokens
    if len(x) > 2048:
        x = x[torch.linspace(0, len(x) - 1, 2048).long().to(dev)]
    if len(x) < 8:
        return out
    refs = {name: x.float() @ W.float().T for name, W in site.weights.items()}

    def sq(t):
        return float(t.pow(2).sum())

    for tag, (d, rotate_out) in transforms(site, energies, cols, prior).items():
        y = x if d is None else matmul_hadU(x.float() * d).to(x.dtype)
        yq = quant_act(y).float()
        y = y.float()
        e = yq - y
        m2 = y.pow(2).mean(-1)
        peak = y.abs().amax(-1) / m2.sqrt().clamp_min(1e-20)
        kurt = y.pow(4).mean(-1) / m2.pow(2).clamp_min(1e-30)
        out[tag] = {
            "a4": sq(e) / sq(y),
            "peak": float(peak.mean()),
            "peak99": float(peak.quantile(0.99)),
            "kurt": float(kurt.mean()),
            "w": {},
        }
        for name, W in site.weights.items():
            Wd = W if d is None else matmul_hadU(W.float() / d).to(W.dtype)
            if rotate_out:
                Wd = matmul_hadU(Wd.float().T).T.contiguous().to(W.dtype)
            Wq = quant_w(Wd).float()
            Wd = Wd.float()
            ref = matmul_hadU(refs[name]) if rotate_out else refs[name]
            norm = sq(ref)
            line = {"w4": sq(Wq - Wd) / sq(Wd), "round": sq(y @ Wd.T - ref) / norm, "out_a": sq(e @ Wd.T) / norm}
            line["out_w"] = sq(y @ (Wq - Wd).T) / norm
            del Wd
            line["out_wa"] = sq(yq @ Wq.T - ref) / norm
            out[tag]["w"][name] = line
            del Wq, ref
        del y, yq, e
    return out


def predicted(x_fit, weights):
    """The functional J of the white-noise model for the readers of one input together: orthogonal, scaled Hadamard, best invertible matrix."""
    n = x_fit.shape[-1]
    S = torch.zeros(n, n, dtype=torch.float64, device=dev)
    G = torch.zeros_like(S)
    for part in x_fit.split(1024):
        part = part.double()
        S += part.T @ part
    S /= len(x_fit)
    for W in weights.values():
        for part in W.split(1024):
            part = part.double()
            G += part.T @ part
    e, w = S.diagonal(), G.diagonal()
    orth = float(e.sum() * w.sum())
    diag = float((e * w).sqrt().sum() ** 2)
    val, vec = torch.linalg.eigh(S)
    root = (vec * val.clamp_min(0).sqrt()) @ vec.T
    nuc = float(torch.linalg.eigvalsh(root @ G @ root).clamp_min(0).sqrt().sum() ** 2)
    return {"diag_over_orth": diag / orth, "best_over_orth": nuc / orth, "true_out": float((S * G).sum()) / orth}


results, started = [], time.time()
for i in range(min(LAST, len(layers))):
    layer = layers[i]
    hydrate_module_(layer, loader, f"{analyzer.block_path}.{i}.", dev, torch.bfloat16)
    linear = types[i] == "linear_attention"
    attn = layer.linear_attn if linear else layer.self_attn
    mlp = layer.mlp
    seen = {k: [] for k in ("z_attn", "attn_out", "z_mlp", "shared_u")}
    pairs = []

    def keep(key):
        return lambda _m, args, kwargs=None: seen[key].append(args[0].detach().reshape(-1, args[0].shape[-1])) or None

    hooks = [
        (attn.in_proj_qkv if linear else attn.q_proj).register_forward_pre_hook(keep("z_attn")),
        (attn.out_proj if linear else attn.o_proj).register_forward_pre_hook(keep("attn_out")),
        mlp.shared_expert.gate_proj.register_forward_pre_hook(keep("z_mlp")),
        mlp.shared_expert.down_proj.register_forward_pre_hook(keep("shared_u")),
    ]
    original = M.Qwen4MoeTextExperts.forward

    def experts(self, hidden_states, top_k_index, top_k_weights):
        pairs.append(top_k_index.detach())
        return original(self, hidden_states, top_k_index, top_k_weights)

    M.Qwen4MoeTextExperts.forward = experts
    gates = {}
    if i % 4 in (0, 3):  # the obstruction, on one window of the validation set
        for part, hc in (("attn", layer.attn_hyper_connection), ("mlp", layer.mlp_hyper_connection)):

            def grab(module, args, output, part=part):
                gates.setdefault(part, []).append(args[0].detach())

            hooks.append(hc.register_forward_hook(grab))
    new = []
    for a in range(N):
        kwargs = {**common, "attention_mask": masks[types[i]], **{n: tokens[a : a + 1].to(dev) for n in per_window}}
        new.append(block_hidden_states(layer(states[a : a + 1].to(dev), **kwargs), states[a : a + 1].shape).cpu())
    for h in hooks:
        h.remove()
    M.Qwen4MoeTextExperts.forward = original
    line = {"block": i, "type": types[i], "gate": {}}
    for part, hc in (("attn", layer.attn_hyper_connection), ("mlp", layer.mlp_hyper_connection)):
        U = hc.input_mix_weight_up.weight.float().cpu()
        D = torch.cdist(U, U, compute_mode="donot_use_mm_for_euclid_dist")
        D.fill_diagonal_(1e9)
        line["gate"][part] = {"min_row_distance": float(D.min()), "row_norm_median": float(U.norm(dim=1).median())}
        if part in gates:
            x = gates[part][N - 1]
            h = hc.hc_norm(x)
            g = torch.sigmoid(
                hc.input_mix_weight_up(torch.nn.functional.silu(hc.input_mix_weight_down(h) / hc.hc_count))
            )
            size = (hc.hc_count, hc.hidden_size)
            h, g = h.unflatten(-1, size).double(), g.unflatten(-1, size).double()
            z = (g * h).mean(-2)
            wrong = (g * matmul_hadU(h * signs[2048].double())).mean(-2)
            right = matmul_hadU(z * signs[2048].double())
            line["gate"][part].update(
                commutator=float((wrong - right).norm() / right.norm()),
                gate_mean=float(g.mean()),
                gate_std_over_coordinates=float(g.std(-1).mean()),
            )
            del x, h, g, z, wrong, right
    cut = NF * 2048
    cat = {k: torch.cat(v) for k, v in seen.items()}
    seen = None
    readers = {
        n: getattr(attn, n).weight.data
        for n in (("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a") if linear else ("q_proj", "k_proj", "v_proj"))
    }
    writer = {("out_proj" if linear else "o_proj"): (attn.out_proj if linear else attn.o_proj).weight.data}
    shared = mlp.shared_expert
    sites = [
        Site("z_attn", cat["z_attn"], cut, readers),
        Site("attn_out", cat["attn_out"], cut, writer, True),
        Site(
            "z_mlp_shared",
            cat["z_mlp"],
            cut,
            {"gate_proj": shared.gate_proj.weight.data, "up_proj": shared.up_proj.weight.data},
        ),
        Site("shared_u", cat["shared_u"], cut, {"down_proj": shared.down_proj.weight.data}, True),
    ]

    # Energies guessed from the weights: gates constant, normalized copies white; hidden features of an expert from the rows of its two readers.
    def guess(hc):
        return (1 + hc.hc_norm.weight.data.double().reshape(hc.hc_count, -1)).pow(2).mean(0)

    def rows2(W):
        return W.float().pow(2).sum(1).double()

    prior = {
        "z_attn": guess(layer.attn_hyper_connection),
        "z_mlp_shared": guess(layer.mlp_hyper_connection),
        "shared_u": rows2(shared.gate_proj.weight.data) * rows2(shared.up_proj.weight.data),
    }
    if linear:
        nw = attn.norm.weight.data.double().reshape(-1)
        prior["attn_out"] = nw.pow(2).repeat(writer["out_proj"].shape[1] // len(nw))
    ex = mlp.experts
    top = torch.cat(pairs)
    inter = ex.down_proj.shape[-1]
    counts = torch.bincount(top[:cut].reshape(-1), minlength=len(ex.down_proj)).double()
    cols = (
        (counts[:, None] / counts.sum() * torch.stack([w.float().pow(2).sum(0) for w in ex.gate_up_proj]).double()).sum(
            0
        )
        * 8
        + shared.gate_proj.weight.double().pow(2).sum(0)
        + shared.up_proj.weight.double().pow(2).sum(0)
    )
    energy_z = cat["z_mlp"][:cut].float().pow(2).double().mean(0)
    line["sites"] = {}
    for site in sites:
        e = site.x[: site.split].float().pow(2).double().mean(0)
        w = sum(W.double().pow(2).sum(0) for W in site.weights.values())
        if site.name == "z_mlp_shared":
            w = cols
        line["sites"][site.name] = {
            "measured": measure(site, e, w, prior.get(site.name)),
            "model": predicted(site.x[: site.split], site.weights),
        }
    # routed experts
    found = {"z": {}, "u": {}}
    for k in range(0, len(ex.down_proj), EVERY):
        rows = (top == k).any(-1).nonzero()[:, 0]
        before = int((rows < cut).sum())
        if before < 64 or len(rows) - before < 64:
            continue
        x = cat["z_mlp"][rows]
        W = ex.gate_up_proj[k]
        Wg, Wu = W[:inter], W[inter:]
        gate, up = torch.nn.functional.linear(x, W).chunk(2, -1)
        u = ex.act_fn(gate) * up
        found["z"][k] = {
            "tokens": len(rows) - before,
            "measured": measure(
                Site("z", x, before, {"gate_proj": Wg.contiguous(), "up_proj": Wu.contiguous()}),
                energy_z,
                cols,
                prior["z_mlp_shared"],
            ),
        }
        d = ex.down_proj[k].contiguous()
        found["u"][k] = {
            "tokens": len(rows) - before,
            "measured": measure(
                Site("u", u, before, {"down_proj": d}, True),
                u[:before].double().pow(2).mean(0),
                d.double().pow(2).sum(0),
                rows2(Wg) * rows2(Wu),
            ),
        }
    line["experts"] = found
    results.append(line)
    json.dump(results, open(OUT, "w"))
    states = torch.cat(new)
    del new, cat, sites, readers, writer, shared, ex, top
    pairs.clear()
    release_module_(layer)
    torch.cuda.empty_cache()
    m = line["sites"]

    def mean(kind, tag, key):
        return sum(
            v["measured"][tag]["w"][n][key] for v in found[kind].values() for n in v["measured"][tag]["w"]
        ) / max(1, sum(len(v["measured"][tag]["w"]) for v in found[kind].values()))

    say(
        f"block {i} ({time.time() - started:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)",
        " | ".join(
            f"{s} {t} a4 {m[s]['measured'][t]['a4']:.4f} wa "
            + "/".join(f"{v['out_wa']:.4f}" for v in m[s]["measured"][t]["w"].values())
            for s in m
            for t in ("none", "hads", "eq", "eq_free", "eq_out")
            if t in m[s]["measured"]
        ),
        "| experts z",
        {
            t: round(mean("z", t, "out_wa"), 4)
            for t in ("none", "had", "hads", "eq", "eq_free", "eq_out")
            if any(t in v["measured"] for v in found["z"].values())
        },
        "u",
        {
            t: round(mean("u", t, "out_wa"), 4)
            for t in ("none", "had", "hads", "eq", "eq_free", "eq_out")
            if any(t in v["measured"] for v in found["u"].values())
        },
        "gate",
        {p: round(v.get("commutator", -1), 3) for p, v in line["gate"].items()},
    )
