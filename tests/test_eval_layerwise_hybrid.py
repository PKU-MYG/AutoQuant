"""Layer-wise eval must reproduce the true forward on hybrid decoders.

``eval.layerwise.get_hidden_states`` replays decoder blocks one at a time. On a
hybrid stack (linear + full attention) each layer type receives a different
``attention_mask``; replaying block 0's mask everywhere silently changes the
evaluated model. These checks compare against a normal unquantized forward.

Tolerance: CPU float32, identical weights and inputs -> ``atol=1e-6``.

Runs on CPU; no download.
"""

from __future__ import annotations

import pytest
import torch

from eval.layerwise import get_hidden_states
from test_hybrid_requant import Qwen35Like, TextModel, _init

ATOL = 1e-6
SEQ_LEN = 6


def _build_with_types(layer_types, seed):
    torch.manual_seed(seed)
    model = Qwen35Like(n_layers=len(layer_types))
    text_cfg = model.config.text_config
    model.model.language_model = TextModel(
        layer_types,
        text_cfg.hidden_size,
        8,
        text_cfg.num_experts,
        2,
        text_cfg.num_attention_heads,
        text_cfg.head_dim,
        32,
    )
    text_cfg.layer_types = list(layer_types)
    model.layer_types = list(layer_types)
    _init(model)
    return model.eval()


def _inputs(seed, windows=2):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 32, (1, windows * SEQ_LEN), generator=generator)


@pytest.mark.parametrize(
    "layer_types",
    [
        # Block 0 is linear attention: its mask is None, full blocks need causal.
        ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        # Block 0 is full attention: linear blocks must not receive its causal mask.
        ["full_attention", "linear_attention", "full_attention", "linear_attention"],
        # Homogeneous control: the shared block-0 context path.
        ["full_attention"] * 4,
    ],
    ids=["linear-first", "full-first", "homogeneous"],
)
def test_layerwise_hidden_matches_normal_forward(layer_types):
    model = _build_with_types(layer_types, seed=19)
    ids = _inputs(seed=9)
    windows = ids.view(-1, SEQ_LEN)
    with torch.no_grad():
        expected = model.model.language_model(windows)

    hidden, got_windows = get_hidden_states(
        model, ids, seq_len=SEQ_LEN, device=torch.device("cpu")
    )

    assert torch.equal(got_windows, windows)
    max_diff = (hidden - expected).abs().max().item()
    assert max_diff <= ATOL, f"{layer_types}: layerwise diverged by {max_diff:.3e}"


def test_layerwise_does_not_swallow_model_errors():
    """A real model error must propagate and leave no capture wrapper behind."""
    model = _build_with_types(["linear_attention", "full_attention"], seed=3)
    text_model = model.model.language_model
    first_block = text_model.layers[0]

    def broken_embedding(_module, _args, _output):
        raise ValueError("embedding failure unrelated to block capture")

    handle = text_model.embed_tokens.register_forward_hook(broken_embedding)
    try:
        with pytest.raises(ValueError, match="unrelated to block capture"):
            get_hidden_states(
                model, _inputs(seed=1), seq_len=SEQ_LEN, device=torch.device("cpu")
            )
    finally:
        handle.remove()
    assert text_model.layers[0] is first_block
