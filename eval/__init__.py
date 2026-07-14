"""In-tree evaluation for AutoQuant-MoE (PPL, top-20 KL, lm-eval QA).

Ported from the historical GPTQ_plus eval stack, reworked to use AutoQuant's
dataset mirrors (``dataset_root`` / ``~/dataset``) and HF ``device_map``
dispatch — no external checkout required.
"""

from eval.qa import DEFAULT_QA_TASKS, run_qa_eval
from eval.ppl import eval_ppl_datasets, eval_wikitext2_ppl
from eval.kl import eval_kl_ppl
from eval.runner import run_benchmark

__all__ = [
    "DEFAULT_QA_TASKS",
    "run_qa_eval",
    "eval_ppl_datasets",
    "eval_wikitext2_ppl",
    "eval_kl_ppl",
    "run_benchmark",
]
