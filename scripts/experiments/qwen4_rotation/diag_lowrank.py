"""Beyond a diagonal: does taking the mean out, or whitening a few directions, lower the error of the quantized linears of Qwen4?

A linear stays exact for every invertible S and every fixed vector m:  W x = (W S^-1) S (x - m) + W m.  Compared on tokens that were not used to
choose S (validation windows), with the study's quantizers (weights RTN g128 with clip search, activations per token, asymmetric, clip 0.9):
  eq        S = H diag(s c)                       what LocalRotation does now
  c...      the same after subtracting the calibration mean m
  lrR       S = H diag(s) (I + U (diag(t) - I) U') diag(c)   U: top R principal directions of the scaled input, t: closed form
  full      the best invertible S of the white-noise model, SS = (moment^-1 # gram), then signs and H
usage: diag_lowrank.py FITTED VALIDATED BLOCKS(comma)   sequences that choose S and sequences the errors are measured on -> WORK/results/lowrank.json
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
OUT = RESULTS / "lowrank.json"
NF, NV = int(sys.argv[1]), int(sys.argv[2])
BLOCKS = [int(b) for b in sys.argv[3].split(",")]
LAST = max(BLOCKS) + 1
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

RANKS = (1, 16, 64)


def rootm(A):
    return (lambda v, V: (V * v.clamp_min(0).sqrt()) @ V.T)(*torch.linalg.eigh(A))


def H(x):
    return matmul_hadU(x)


def moments(x, w=None):
    n = x.shape[-1]
    S = torch.zeros(n, n, dtype=torch.float64, device=dev)
    for part in x.split(2048):
        part = part.double()
        S += part.T @ part
    return S / len(x)


def candidates(x, G, per_token):
    """Yields tag, (mean, S acting on the right: y = (x - mean) @ S, its inverse)"""
    n = x.shape[-1]
    s = signs[n].double()
    x = x.float()
    if per_token:
        x = x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
    zero, mean = torch.zeros(n, device=dev, dtype=torch.float64), x.double().mean(0)
    M0 = moments(x)
    eyeH = H(torch.diag(s))  # row vectors: y = x diag(s) H
    for centred, m in ((False, zero), (True, mean)):
        M = M0 - torch.outer(mean, mean) if centred else M0
        e, w = M.diagonal(), G.diagonal()
        c = (w / e.clamp_min(1e-12 * e.mean())).pow(0.25)
        c = c / c.log().mean().exp()
        pre = "c" if centred else ""
        Mc = c[:, None] * M * c
        Gc = G / c[:, None] / c
        lam, U = torch.linalg.eigh(Mc)
        lam, U = lam.flip(0), U.flip(1)
        yield pre + "eq", (m, c[:, None] * eyeH, (eyeH.T / c))
        for r in RANKS:
            if r >= n:
                continue
            u, kept = U[:, :r], lam[:r].clamp_min(0)
            g = ((Gc @ u) * u).sum(0)
            A, B = lam.clamp_min(0).sum() - kept.sum(), Gc.diagonal().sum() - g.sum()
            t = (g / kept.clamp_min(1e-30)).pow(0.25) * (A / B).pow(0.25)
            t = t.clamp(1 / 256, 256)
            up, down = (
                torch.eye(n, device=dev, dtype=torch.float64) + (u * (t - 1)) @ u.T,
                torch.eye(n, device=dev, dtype=torch.float64) + (u * (1 / t - 1)) @ u.T,
            )
            yield f"{pre}lr{r}", (m, c[:, None] * (up @ eyeH), (eyeH.T @ down) / c)
        del Mc, Gc, lam, U
        if per_token:
            continue
        reg = M + torch.eye(n, device=dev, dtype=torch.float64) * (1e-3 * e.mean())
        root = rootm(reg)
        inv = torch.linalg.inv(root)
        P = inv @ rootm(root @ G @ root) @ inv  # S'S
        del root, inv, reg
        S = rootm(P)
        del P
        yield pre + "full", (m, S @ eyeH, eyeH.T @ torch.linalg.inv(S))
        del S


def facts_of(x):
    x = x.float()
    M0, mean = moments(x), x.double().mean(0)
    top = torch.linalg.eigvalsh(M0).flip(0)
    return {
        "mean_share": float(mean.pow(2).sum() / M0.diagonal().sum()),
        "top": [float(v) for v in (top[:16].cumsum(0) / top.sum())],
    }


def measure(x, weights, S, G, xv=None):
    m, fwd, inv = S
    y = ((x.double() - m) @ fwd).to(x.dtype)
    yq = quant_act(y).float()
    y32 = y.float()
    e = yq - y32

    def sq(t):
        return float(t.pow(2).sum())

    out = {"a4": sq(e) / sq(y32), "w": {}}
    out["J"] = float(((x.double() - m) @ fwd).pow(2).sum() / len(x)) * float(((inv @ G) * inv).sum())
    for name, W in weights.items():
        Wd = (W.double() @ inv.T).to(W.dtype)
        Wq = quant_w(Wd).float()
        Wd = Wd.float()
        bias = (W.double() @ m).float()
        ref = (x.double() @ W.double().T).float()
        norm = sq(ref)
        err = yq @ Wq.T + bias - ref
        out["w"][name] = {
            "w4": sq(Wq - Wd) / sq(Wd),
            "round": sq(y32 @ Wd.T + bias - ref) / norm,
            "out_a": sq(e @ Wd.T) / norm,
            "out_w": sq(y32 @ (Wq - Wd).T) / norm,
            "out_wa": sq(err) / norm,
            "token_median": float((err.pow(2).sum(1) / ref.pow(2).sum(1).clamp_min(1e-20)).median()),
        }
        del Wd, Wq, ref, err
    return out


def gram(weights, factor=1.0):
    return sum(
        (factor * (W.double().T @ W.double()) for W in weights), torch.zeros((), dtype=torch.float64, device=dev)
    )


results, started = [], time.time()
for i in range(LAST):
    layer = layers[i]
    hydrate_module_(layer, loader, f"{analyzer.block_path}.{i}.", dev, torch.bfloat16)
    want = i in BLOCKS
    linear = types[i] == "linear_attention"
    attn = layer.linear_attn if linear else layer.self_attn
    mlp = layer.mlp
    seen = {k: [] for k in ("z_attn", "attn_out", "z_mlp", "shared_u")}
    pairs, hooks = [], []
    if want:

        def keep(key):
            return lambda _m, args, kwargs=None: (
                seen[key].append(args[0].detach().reshape(-1, args[0].shape[-1])) or None
            )

        hooks = [
            (attn.in_proj_qkv if linear else attn.q_proj).register_forward_pre_hook(keep("z_attn")),
            (attn.out_proj if linear else attn.o_proj).register_forward_pre_hook(keep("attn_out")),
            mlp.shared_expert.gate_proj.register_forward_pre_hook(keep("z_mlp")),
            mlp.shared_expert.down_proj.register_forward_pre_hook(keep("shared_u")),
        ]
    original = M.Qwen4MoeTextExperts.forward

    def experts(self, hidden_states, top_k_index, top_k_weights):
        if want:
            pairs.append(top_k_index.detach())
        return original(self, hidden_states, top_k_index, top_k_weights)

    M.Qwen4MoeTextExperts.forward = experts
    new = []
    for a in range(N):
        kwargs = {**common, "attention_mask": masks[types[i]], **{n: tokens[a : a + 1].to(dev) for n in per_window}}
        new.append(block_hidden_states(layer(states[a : a + 1].to(dev), **kwargs), states[a : a + 1].shape).cpu())
    for h in hooks:
        h.remove()
    M.Qwen4MoeTextExperts.forward = original
    states = torch.cat(new)
    del new
    if want:
        cut = NF * 2048
        cat = {k: torch.cat(v).cpu() for k, v in seen.items()}
        seen = None
        top = torch.cat(pairs)
        del pairs
        torch.cuda.empty_cache()
        mlp.experts.to("cpu")
        torch.cuda.empty_cache()
        ex, shared = mlp.experts, mlp.shared_expert
        inter = ex.down_proj.shape[-1]
        counts = torch.bincount(top[:cut].reshape(-1), minlength=len(ex.down_proj)).double()
        share = counts / cut
        readers = {
            n: getattr(attn, n).weight.data
            for n in (
                ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a") if linear else ("q_proj", "k_proj", "v_proj")
            )
        }
        sites = {
            "z_attn": (readers, gram(readers.values())),
            "attn_out": ({"out": (attn.out_proj if linear else attn.o_proj).weight.data},) * 2,
            "z_mlp": ({"gate_proj": shared.gate_proj.weight.data, "up_proj": shared.up_proj.weight.data},) * 2,
            "shared_u": ({"down_proj": shared.down_proj.weight.data},) * 2,
        }
        line = {"block": i, "type": types[i], "sites": {}}
        for name, (weights, G) in sites.items():
            G = gram(weights.values())
            if name == "z_mlp":
                for k in range(len(share)):
                    G += share[k] * gram([ex.gate_up_proj[k].to(dev)])
            xf, xv = cat[name][:cut].to(dev), cat[name][cut:].to(dev)
            xv = xv[torch.linspace(0, len(xv) - 1, 4096).long().to(dev)]
            entry = {}
            for per_token in (False,):
                if not per_token:
                    entry["facts"] = facts_of(xf)
                for tag, S in candidates(xf, G, per_token):
                    if per_token and tag not in ("lr64", "clr64", "eq"):
                        continue
                    tag += "_n" if per_token else ""
                    entry[tag] = measure(xv, weights, S, G)
                    if name == "z_mlp":  # the same transform for the experts with the most calibration tokens
                        for k in counts.topk(4).indices.tolist():
                            rows = (top[cut:] == k).any(-1).nonzero()[:, 0].cpu()
                            x = cat[name][cut:][rows][:2048].to(dev)
                            if len(x) >= 64:
                                entry[tag]["w"].update(
                                    measure(x, {f"expert{k}": ex.gate_up_proj[k].contiguous().to(dev)}, S, G)["w"]
                                )
                    del S
            line["sites"][name] = entry
            torch.cuda.empty_cache()
            best = {
                t: round(sum(v["out_wa"] for v in e["w"].values()) / len(e["w"]), 5)
                for t, e in entry.items()
                if t != "facts"
            }
            say(
                f"block {i} {types[i][:6]} {name}: mean {entry['facts']['mean_share']:.3f} top1 {entry['facts']['top'][0]:.3f} top16 {entry['facts']['top'][15]:.3f} | out_wa",
                " ".join(f"{k} {v}" for k, v in best.items()),
            )
        # hidden features of routed experts, each with a mean and a diagonal of its own; experts of high, medium and low use
        order = counts.argsort(descending=True).tolist()
        entry = {}
        for place in (0, 5, 20, 60, 120, 180):
            k = order[place]
            W = ex.gate_up_proj[k].to(dev)
            u = {}
            for part, sel in (("fit", slice(0, cut)), ("val", slice(cut, None))):
                rows = (top[sel] == k).any(-1).nonzero()[:, 0].cpu()
                x = cat["z_mlp"][sel][rows][:16384].to(dev)
                a, b = torch.nn.functional.linear(x, W).chunk(2, -1)
                u[part] = ex.act_fn(a) * b
            if len(u["fit"]) < 16 or len(u["val"]) < 32:
                continue
            d = {"down_proj": ex.down_proj[k].contiguous().to(dev)}
            G = gram(d.values())
            got = {t: measure(u["val"], d, S, G) for t, S in candidates(u["fit"], G, False)}
            entry[k] = {"rows": [len(u["fit"]), len(u["val"])], "facts": facts_of(u["fit"]), **got}
            say(
                f"block {i} expert {k} ({len(u['fit'])} rows) u: mean {entry[k]['facts']['mean_share']:.3f} | a4 eq {got['eq']['a4']:.4f} ceq {got['ceq']['a4']:.4f} | out_wa",
                " ".join(f"{t} {v['w']['down_proj']['out_wa']:.5f}" for t, v in got.items()),
            )
        line["sites"]["expert_u"] = entry
        results.append(line)
        json.dump(results, open(OUT, "w"))
        del cat, sites, readers, ex, shared, top
    release_module_(layer)
    torch.cuda.empty_cache()
    if want or i % 8 == 0:
        say(f"block {i} done ({time.time() - started:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)")
