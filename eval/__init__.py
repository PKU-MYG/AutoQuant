"""In-tree evaluation for AutoQuant (PPL, top-20 KL, lm-eval QA).

Aligned with ReQuant's eval stack; auto-detects rotation / act-quant from
``config.yaml`` beside quantized HF checkpoints.
"""

from eval.checkpoint import EvalCheckpointConfig, load_eval_checkpoint_config
from eval.layerwise import get_hidden_states
from eval.model_loader import load_eval_model
from eval.qa import DEFAULT_QA_TASKS, run_qa_eval
from eval.ppl import eval_ppl_datasets, eval_wikitext2_ppl
from eval.kl import eval_kl_ppl, run_kl_ppl
from eval.runner import run_benchmark

__all__ = [
    "DEFAULT_QA_TASKS",
    "EvalCheckpointConfig",
    "load_eval_checkpoint_config",
    "load_eval_model",
    "get_hidden_states",
    "run_qa_eval",
    "eval_ppl_datasets",
    "eval_wikitext2_ppl",
    "eval_kl_ppl",
    "run_kl_ppl",
    "run_benchmark",
]
