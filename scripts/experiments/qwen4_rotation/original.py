"""What the single-layer diagnostics share: the original model in front of its first block, and the quantizers of the study."""

import os
from types import SimpleNamespace

import torch
from settings import CALIBRATION, MODEL, WINDOWS

from auto_quant.algorithms.quantization.act import ActQuantizer
from auto_quant.kernels.quant_primitives import WeightQuantizer
from auto_quant.modeling.analyzer import ModelAnalyzer
from auto_quant.modeling.block_replay import block_layer_types, capture_per_type_kwargs
from auto_quant.modeling.disk_layerwise import ShardedSafetensorsLoader, build_meta_model, hydrate_non_block_modules_
from auto_quant.modeling.ngram_embedding import stream_ngram_tables_


def windows(fitted, validated):
    """``fitted`` calibration sequences, which choose the transforms, and behind them ``validated`` ones, on which the errors are measured."""
    fit = torch.stack(torch.load(CALIBRATION)[:fitted])
    validation = torch.load(WINDOWS)["wt2_val"]
    return torch.cat([fit, validation[torch.linspace(0, len(validation) - 1, validated).long()]]).long()


def original(tokens, dev):
    """The model without its blocks, the states block 0 reads (on the host) and the keyword arguments of the blocks (on the device)."""
    model, loader = build_meta_model(MODEL, torch.bfloat16), ShardedSafetensorsLoader(MODEL)
    stream_ngram_tables_(model, loader)
    hydrate_non_block_modules_(model, loader, "cpu", torch.bfloat16)
    analyzer = ModelAnalyzer(model)
    if os.environ.get("USE_FLA", "1") == "1":  # the fast kernel of the gated delta rule; the reference is only slower
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fast
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M

        taken = ("use_qk_l2norm_in_kernel", "output_final_state", "initial_state")
        M.torch_chunk_gated_delta_rule = lambda q, k, v, g, beta, **kw: fast(
            q, k, v, g=g, beta=beta, **{a: b for a, b in kw.items() if a in taken}
        )
    types = block_layer_types(analyzer)

    class Stop(Exception):
        pass

    first = {}

    def hook(_m, args, kwargs):
        first["h"] = args[0] if args else kwargs.pop("hidden_states")
        first["kw"] = dict(kwargs)
        raise Stop

    handle = analyzer.get_layers()[0].register_forward_pre_hook(hook, with_kwargs=True)
    states, common = [], None
    for ids in tokens.split(1):
        try:
            model(input_ids=ids, use_cache=False)
        except Stop:
            pass
        states.append(first["h"].clone())
        kw = first["kw"]
        common = common or {k: v for k, v in kw.items() if k in ("position_embeddings", "position_ids")}
        per_window = [k for k, v in kw.items() if torch.is_tensor(v) and v.shape == ids.shape and torch.equal(v, ids)]
    handle.remove()
    masks, _, _ = capture_per_type_kwargs(model, analyzer, tokens[:1], torch.device("cpu"), types)

    def move(v):
        return tuple(map(move, v)) if isinstance(v, tuple) else v.to(dev) if torch.is_tensor(v) else v

    return SimpleNamespace(
        model=model,
        analyzer=analyzer,
        layers=analyzer.get_layers(),
        types=types,
        loader=loader,
        states=torch.cat(states),
        per_window=per_window,
        common={k: move(v) for k, v in common.items()},
        masks={k: move(v) for k, v in masks.items()},
    )


_activations = ActQuantizer()
_activations.configure(4, -1, False, 0.9)


def quant_act(x):
    """4 bits per token, asymmetric, clip ratio 0.9."""
    _activations.find_params(x)
    y = _activations(x).to(x.dtype)
    _activations.free()
    return y


def quant_w(W):
    """RTN, 4 bits, symmetric, groups of 128, clip-scale search."""
    q = WeightQuantizer()
    q.configure(4, perchannel=True, sym=True, clip_scale_search=True, weight_groupsize=128, clip_scale_search_chunk=4)
    q.to(W.device)
    q.find_params(W)
    return q.fake_quantize(W)[0].to(W.dtype)
