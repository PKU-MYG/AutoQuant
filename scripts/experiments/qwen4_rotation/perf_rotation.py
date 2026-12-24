"""Time and memory of the online transforms, block by block on one GPU: perf_rotation.py [REPEATS] -> WORK/results/cost.json

An original and a rotated copy of a block see the same hidden states of real text in turns, so that the load of other jobs hits both alike; the
smallest and the median time of the turns are kept. Prefill: 1 and 4 sequences of 2048 tokens. Decoding: single tokens behind a prefix of
1024, 1 and 4 sequences. A model of 40 blocks is 30 with linear and 10 with indexed attention.
"""

import json
import os
import statistics
import sys
import time

import chunk_eval as ce
import torch
from settings import HERE, RESULTS, WINDOWS
from transformers import DynamicCache

from auto_quant.algorithms.quantization.act import configure_block_actquant, wrap_block_actquant
from auto_quant.modeling.disk_layerwise import hydrate_module_

torch.set_grad_enabled(False)
RESULTS.mkdir(parents=True, exist_ok=True)
out = str(RESULTS / "cost.json")
repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 12
PREFIX, STEPS = 1024, 24
plan = ce.Plan(HERE / "controls.json")
w = ce.Worker(plan)
dev = w.dev
text = next(m for m in w.model.modules() if hasattr(m, "hyper_connection_mixer") and hasattr(m, "rotary_emb"))
ids = torch.load(WINDOWS)["wt2_val"][:4].long()
rows = list(range(4))
state = w.first[0:4].to(dev)[:, :, None].expand(-1, -1, w.copies, -1).flatten(2)


def now():
    return (torch.cuda.synchronize(), time.perf_counter())[1]


def arguments(count, start, stop, cache):
    where = torch.arange(start, stop, device=dev).view(1, 1, -1).expand(3, count, -1)
    return dict(
        position_embeddings=text.rotary_emb.to(dev)(torch.zeros(1, dtype=ce.BF16, device=dev), where),
        attention_mask=torch.arange(stop + 1, device=dev).expand(count, -1).contiguous(),
        conv_mask=None,
        cache=cache,
        ple_input_ids=ids[:count, start:stop].to(dev),
    )


def prefill(layer, i, x):
    return w.forward(layer, i, x, rows[: len(x)])


def decode(layer, i, x):
    """Seconds per token of STEPS single tokens behind PREFIX tokens."""
    cache = DynamicCache(config=text.config)
    count = len(x)
    layer(x[:, :PREFIX], **arguments(count, 0, PREFIX, cache))
    marks = [arguments(count, s, s + 1, cache) for s in range(PREFIX, PREFIX + STEPS)]
    t = now()
    for s, kwargs in enumerate(marks):
        layer(x[:, PREFIX + s : PREFIX + s + 1], **kwargs)
    return (now() - t) / STEPS


record = {
    "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "repeats": repeats,
    "at": time.strftime("%F %T", time.gmtime()),
    "blocks": {},
}
for i in range(4):
    original = w.build(i, "BF16")
    if i >= 2:
        fresh = w.skeleton(i)
        hydrate_module_(fresh, w.disk.loader, f"{w.disk.block_prefix}.{i}.", torch.device("cpu"), ce.BF16)
        fresh.to(dev)
        rotation = w.rotation("F_R7")
        t = now()
        rotation.rotate_weights(fresh, i)
        weights = now() - t
        rotation.wrap(fresh, i)
        layers, entry = (
            {"original": original, "rotated": fresh},
            {"type": original.layer_type, "rotate_weights_s": weights, "prefill": {}, "decode": {}, "peak": {}},
        )
        for bits in (16, 4):
            if bits < 16:
                for layer in layers.values():
                    wrap_block_actquant(layer)
                    configure_block_actquant(layer, a_bits=bits, a_asym=True, a_clip_ratio=0.9)
            for count in (1, 4):
                times = {k: [] for k in layers}
                for n in range(repeats + 1):
                    for name in list(layers) if n % 2 else list(layers)[::-1]:
                        torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                        t = now()
                        prefill(layers[name], i, state[:count])
                        spent = now() - t
                        if n:
                            times[name].append(spent)
                        entry["peak"][f"{name}_A{bits}_{count}"] = torch.cuda.max_memory_allocated() - base
                for name, v in times.items():
                    entry["prefill"][f"{name}_A{bits}_{count}"] = {"min": min(v), "median": statistics.median(v)}
                times = {k: [] for k in layers}
                for n in range(max(3, repeats // 3) + 1):
                    for name in list(layers) if n % 2 else list(layers)[::-1]:
                        spent = decode(layers[name], i, state[:count])
                        if n:
                            times[name].append(spent)
                for name, v in times.items():
                    entry["decode"][f"{name}_A{bits}_{count}"] = {"min": min(v), "median": statistics.median(v)}
        record["blocks"][i] = entry
        print(json.dumps(entry), flush=True)
        json.dump(record, open(out + ".part", "w"))
        layer = None
        del fresh, layers, original
        torch.cuda.empty_cache()
        original = w.build(i, "BF16")
    state = torch.cat([prefill(original, i, state[a : a + 2]) for a in (0, 2)])
    del original
    torch.cuda.empty_cache()
linear, full = record["blocks"][2], record["blocks"][3]
record["model"] = {}
for kind in ("prefill", "decode"):
    for key in linear[kind]:
        for how in ("min", "median"):
            seconds = 30 * linear[kind][key][how] + 10 * full[kind][key][how]
            count = int(key.rsplit("_", 1)[1])
            record["model"][f"{kind}_{key}_{how}"] = {
                "seconds": seconds,
                "tokens_per_s": count * (2048 if kind == "prefill" else 1) / seconds,
            }
json.dump(record, open(out, "w"), indent=1)
print(json.dumps(record["model"], indent=0))
