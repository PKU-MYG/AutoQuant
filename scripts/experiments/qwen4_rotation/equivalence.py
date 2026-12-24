"""Rotated Qwen4 blocks against the original ones without quantization, on the CPU, block by block: equivalence.py WINDOWS TOKENS [LAST]

Six models in lock-step: {original, rotated} x {float64, float32, bfloat16}. "float64" also computes the norms, gates and recurrences in float64, which
the model code always runs in float32; it is the mathematical reference. Three kinds of measurements, all in WORK/results/equivalence.json:
  isolated   every module gets the reference's input: linears, attention, shared expert, routed experts, hyper-connections, the whole block
  stream     every model runs on its own states: errors after 1, 2, ... 40 blocks, router decisions, gates; logits, KL, perplexity
  decode     the same tokens as one prefill and then one token at a time with a cache, against the full forward
"""

import contextlib
import copy
import json
import math
import sys
import time

import torch
from chunk_eval import model_skeleton, say, write_json
from settings import MODEL, RESULTS, WINDOWS, WORK
from transformers import DynamicCache

from auto_quant.algorithms.transforms.rotation import LocalRotation
from auto_quant.modeling.disk_layerwise import hydrate_module_

state, out, windows, tokens = (
    WORK / "rotation" / "both",
    RESULTS / "equivalence.json",
    int(sys.argv[1]),
    int(sys.argv[2]),
)
last = int(sys.argv[3]) if len(sys.argv) > 3 else None
RESULTS.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)
torch.set_num_threads(24)
F64, F32, B16 = torch.float64, torch.float32, torch.bfloat16
TYPES = {"fp64": F64, "fp32": F32, "bf16": B16}
NAMES = [f"{v}_{p}" for p in TYPES for v in ("original", "rotated")]
PAIRS = [
    ("rotated_fp64", "original_fp64"),
    ("original_fp32", "original_fp64"),
    ("rotated_fp32", "original_fp64"),
    ("rotated_fp32", "original_fp32"),
    ("original_bf16", "original_fp64"),
    ("rotated_bf16", "original_fp64"),
    ("rotated_bf16", "original_bf16"),
]
PREFILL = tokens * 3 // 4
STEPS = min(32, tokens - PREFILL)


@contextlib.contextmanager
def precision(p):
    """In float64 also what the model code asks for in float32."""
    if p != "fp64":
        yield
        return
    kept = torch.float32, torch.float, torch.Tensor.float
    torch.float32 = torch.float = torch.float64
    torch.Tensor.float = torch.Tensor.double
    try:
        yield
    finally:
        torch.float32, torch.float, torch.Tensor.float = kept


def compare(a, b):
    a, b = a.double().flatten(0, -2), b.double().flatten(0, -2)
    d = a - b
    cos = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-300)
    return {
        "max_abs": d.abs().max().item(),
        "rel_l2": (d.norm() / b.norm().clamp_min(1e-300)).item(),
        "one_minus_cos": (1 - cos).clamp_min(0).max().item(),
        "equal": bool(torch.equal(a, b)),
    }


class Cast(torch.nn.Module):
    """The pinned n-gram table with its rows in the precision of the block."""

    def __init__(self, inner, dtype):
        super().__init__()
        self.inner, self.dtype = [inner], dtype

    def forward(self, *a, **k):
        return self.inner[0](*a, **k).to(self.dtype)

    @property
    def weight(self):
        return self.inner[0].weight


model, analyzer, disk = model_skeleton(MODEL)
layers = analyzer.get_layers()
count = min(len(layers), last or 1000)
text = next(m for m in model.modules() if hasattr(m, "hyper_connection_mixer") and hasattr(m, "rotary_emb"))
config = text.config
every = torch.load(WINDOWS)["wt2_val"]
ids = every[:: max(1, len(every) // windows)][:windows, :tokens].long()
positions = torch.arange(tokens).view(1, 1, -1).expand(3, windows, -1)
rotations = {p: LocalRotation.load(analyzer, state) for p in TYPES}


def arguments(p, start, stop, cache=None):
    with precision(p):
        around = text.rotary_emb(torch.zeros(1, dtype=TYPES[p]), positions[:, :, start:stop])
    return dict(
        position_embeddings=around,
        attention_mask=torch.arange(stop + 1).expand(windows, -1).contiguous(),
        conv_mask=None,
        cache=cache,
        ple_input_ids=ids[:, start:stop],
    )


def pair_up(outputs):
    return {f"{a} : {b}": compare(outputs[a], outputs[b]) for a, b in PAIRS}


embedded = text.embed_tokens(ids)
streams = {n: embedded.to(TYPES[n[-4:]]).repeat(1, 1, config.hc_count) for n in NAMES}
decoded = {n: streams[n].clone() for n in NAMES if n.endswith("fp32") or n.endswith("bf16")}
record = {
    "windows": windows,
    "tokens": tokens,
    "prefill": PREFILL,
    "steps": STEPS,
    "rotation": rotations["fp32"].digest(),
    "blocks": {},
}
for i in range(count):
    t0 = time.time()
    base = copy.deepcopy(
        layers[i], {id(t): t for m in layers[i].modules() for t in getattr(m, "shards", ()) if torch.is_tensor(t)}
    )
    hydrate_module_(base, disk.loader, f"{disk.block_prefix}.{i}.", torch.device("cpu"), B16)
    pinned = [(n, m) for n, m in base.named_modules() if getattr(m, "shards", None) is not None]
    models, entry = {}, {"type": base.layer_type, "linears": {}, "modules": {}, "stream": {}}
    for name, inner in pinned:
        parent, _, leaf = name.rpartition(".")
        setattr(base.get_submodule(parent), leaf, torch.nn.Identity())
    for p, dtype in TYPES.items():
        for variant in ("original", "rotated"):
            layer = copy.deepcopy(base).to(dtype)
            if variant == "rotated":
                if p != "bf16":
                    rotations[p]._fit_offsets(layer, i)
                rotations[p].rotate_weights(layer, i)
                rotations[p].wrap(layer, i)
            for name, inner in pinned:
                parent, _, leaf = name.rpartition(".")
                setattr(layer.get_submodule(parent), leaf, Cast(inner, dtype))
            models[f"{variant}_{p}"] = layer
    built = time.time() - t0
    reference = streams["original_fp64"]
    linears = [n for n in rotations["fp64"].groups(models["original_fp64"]).values()]
    names = [
        n
        for group in linears
        for n in group
        if ".experts." not in n or n.split(".experts.")[1].split(".")[0] in ("0", "100", "255")
    ]
    names += [
        n.replace("gate_proj", "up_proj")
        for n in names
        if n.endswith("gate_proj") and n.replace("gate_proj", "up_proj") not in names
    ]
    # -- isolated: the inputs of the reference
    seen, hooks, original = {}, [], models["original_fp64"]

    def keep(key):
        return lambda _m, args, kwargs, _o: (
            seen.setdefault(key, (args[0] if args else kwargs["hidden_states"]).detach()),
            None,
        )[1]  # a value would replace the output

    for n in names:
        hooks.append(original.get_submodule(n).register_forward_hook(keep(n), with_kwargs=True))
    attention = "linear_attn" if base.layer_type == "linear_attention" else "self_attn"
    for n in (attention, "mlp", "mlp_hyper_connection"):
        hooks.append(original.get_submodule(n).register_forward_hook(keep(n), with_kwargs=True))
    with precision("fp64"):
        original(reference, **arguments("fp64", 0, tokens))
    for h in hooks:
        h.remove()
    for n in names:
        if n not in seen:
            seen[n] = (
                seen[n.replace("up_proj", "gate_proj")]
                if n.replace("up_proj", "gate_proj") in seen
                else (
                    seen["mlp"].flatten(0, 1)[:256]
                    if not n.endswith("down_proj")
                    else torch.randn(256, base.get_submodule(n).in_features, dtype=F64)
                )
            )
        folded = {p: rotations[p]._folded(models[f"original_{p}"], i) for p in TYPES}
        outputs = {}
        for name, layer in models.items():
            p = name[-4:]
            x = seen[n].to(TYPES[p])
            rotated = name.startswith("rotated")
            d = rotations[p].scales[i].get(n)
            if rotated and n.endswith("down_proj") and d is not None:
                x = (seen[n] * d.double()).to(TYPES[p])
            with precision(p):
                y = layer.get_submodule(n)(x).double()
            outputs[name] = y / folded[p][n].double() if rotated and n in folded[p] else y
        entry["linears"][n] = pair_up(outputs)
    results = {name: {} for name in NAMES}
    for name, layer in models.items():
        p = name[-4:]
        dtype = TYPES[p]
        kwargs = arguments(p, 0, tokens)
        with precision(p):
            y = layer.get_submodule(attention)(
                seen[attention].to(dtype),
                **(
                    {"attention_mask": None}
                    if attention == "linear_attn"
                    else {k: kwargs[k] for k in ("position_embeddings", "attention_mask")}
                ),
            )
            results[name]["attention"] = y[0] if isinstance(y, tuple) else y
            z = seen["mlp"].to(dtype)
            flat = z.flatten(0, 1)
            results[name]["moe"], results[name]["shared_expert"] = layer.mlp(z), layer.mlp.shared_expert(flat)
            _, weights, chosen = layer.mlp.gate(flat)
            results[name]["routed_experts"] = layer.mlp.experts_forward(flat, chosen, weights)
            for hyper, x in (
                ("attn_hyper_connection", reference),
                ("mlp_hyper_connection", seen["mlp_hyper_connection"]),
            ):
                z, _, a = layer.get_submodule(hyper)(x.to(dtype))
                results[name][hyper + ".z"], results[name][hyper + ".injection"] = z, a
            results[name]["block"] = layer(reference.to(dtype), **kwargs)
    entry["modules"] = {q: pair_up({n: r[q] for n, r in results.items()}) for q in results["original_fp64"]}
    del results
    seen.clear()
    # -- stream: every model on its own states
    routes, gates = {}, {}
    for name, layer in models.items():
        p = name[-4:]
        handles = [
            layer.mlp.gate.register_forward_hook(
                lambda _m, _a, o, n=name: routes.__setitem__(n, o[2].reshape(-1, o[2].shape[-1]))
            )
        ]
        for h in ("attn_hyper_connection", "mlp_hyper_connection"):
            handles.append(
                layer.get_submodule(h).input_mix_weight_up.register_forward_hook(
                    lambda _m, _a, o, n=name: gates.setdefault(n, []).append(o.double().sigmoid())
                )
            )
        with precision(p):
            streams[name] = layer(streams[name], **arguments(p, 0, tokens))
        for h in handles:
            h.remove()
    entry["stream"] = pair_up(streams)

    def same(a, b):
        return (routes[a][:, :, None] == routes[b][:, None, :]).any(-1).double().mean().item()

    entry["routing"] = {f"{a} : {b}": same(a, b) for a, b in PAIRS}
    entry["gates"] = {
        f"{a} : {b}": max((x - y).abs().max().item() for x, y in zip(gates[a], gates[b])) for a, b in PAIRS
    }
    # -- decode
    for name in decoded:
        p = name[-4:]
        layer, cache, parts = models[name], DynamicCache(config=config), []
        for start, stop in [(0, PREFILL)] + [(PREFILL + s, PREFILL + s + 1) for s in range(STEPS)]:
            with precision(p):
                parts.append(layer(decoded[name][:, start:stop], **arguments(p, start, stop, cache)))
        decoded[name] = torch.cat(parts, 1)
    entry["decode"] = {n: compare(decoded[n], streams[n][:, : PREFILL + STEPS]) for n in decoded}
    entry["seconds"] = time.time() - t0
    record["blocks"][i] = entry
    write_json(out, record)
    del models, base
    s = entry["stream"]
    say(
        f"block {i} ({entry['type'][:6]}) {entry['seconds']:.0f} s (built {built:.0f}): block rel "
        + " ".join(
            f"{k.replace('original', 'o').replace('rotated', 'r')} {v['rel_l2']:.1e}"
            for k, v in entry["modules"]["block"].items()
        )
        + " | stream "
        + " ".join(f"{v['rel_l2']:.1e}" for v in s.values())
        + f" | routes {min(entry['routing'].values()):.4f} | decode {max(v['rel_l2'] for v in entry['decode'].values()):.1e}"
    )
# -- logits
if count == len(layers):
    head, logits = analyzer.get_lm_head(), {}
    final = analyzer.get_final_module()

    def finish(name, states):
        p = name[-4:]
        f, h = copy.deepcopy(final).to(TYPES[p]), copy.deepcopy(head).to(TYPES[p])
        with precision(p):
            return h(f(states)).double()

    for name in NAMES:
        logits[name] = finish(name, streams[name])
    target = ids[:, 1:]
    scores = {
        n: {"nll": -(each[:, :-1].log_softmax(-1).gather(-1, target[..., None]).mean().item())}
        for n, each in logits.items()
    }
    for n in scores:
        scores[n]["ppl"] = math.exp(scores[n]["nll"])

    def against(a, b):
        la, lb = a.log_softmax(-1), b.log_softmax(-1)
        return {
            **compare(a, b),
            "kl": (lb.exp() * (lb - la)).sum(-1).mean().item(),
            "top1": (a.argmax(-1) == b.argmax(-1)).double().mean().item(),
        }

    record["logits"] = {f"{a} : {b}": against(logits[a], logits[b]) for a, b in PAIRS}
    record["scores"] = scores
    part = slice(PREFILL - 1, PREFILL + STEPS)
    steps = {n: finish(n, decoded[n])[:, part] for n in decoded}
    record["decode_logits"] = {
        **{f"{n} decode : full": against(steps[n], logits[n][:, part]) for n in steps},
        **{
            f"rotated_{p} decode : original_{p} decode": against(steps[f"rotated_{p}"], steps[f"original_{p}"])
            for p in ("fp32", "bf16")
        },
    }
    write_json(out, record)
    print(json.dumps({k: record[k] for k in ("scores", "logits", "decode_logits")}, indent=1))
say("done")
