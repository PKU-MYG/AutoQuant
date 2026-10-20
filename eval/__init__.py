"""In-tree evaluation for AutoQuant (PPL, top-20 KL, lm-eval QA, inference speed).

Aligned with ReQuant's eval stack; auto-detects rotation / act-quant from
``config.yaml`` beside quantized HF checkpoints.

The public names below load lazily, so a worker that imports one submodule
(e.g. :mod:`eval.qa_vllm_worker` under another environment's interpreter) does
not import the model-loading stack.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "DEFAULT_QA_TASKS": "eval.qa",
    "QAConfig": "eval.qa",
    "run_qa_eval": "eval.qa",
    "EvalCheckpointConfig": "eval.checkpoint",
    "load_eval_checkpoint_config": "eval.checkpoint",
    "load_eval_model": "eval.model_loader",
    "get_hidden_states": "eval.layerwise",
    "eval_ppl_datasets": "eval.ppl",
    "eval_wikitext2_ppl": "eval.ppl",
    "eval_kl_ppl": "eval.kl",
    "run_kl_ppl": "eval.kl",
    "run_benchmark": "eval.runner",
    "run_vllm_qa": "eval.qa_vllm",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'eval' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
