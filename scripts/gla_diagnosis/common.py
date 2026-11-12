"""Shared helpers of the GLA Q/K refinement diagnosis (``scripts/gla_diagnosis``).

Paths come from the environment (``run_all.sh`` sets them):

  GLA_FP    the full-precision GLA model directory (teacher)
  GLA_RUN   directory holding the arm checkpoints as subdirectories (``gptq_w3g128``,
            ``independent_requant_qk``, ``gla_readout_mse``, ...); arm names are subdirectory names
  GLA_DATA  dataset root with a ``wikitext`` mirror (optional; unset: the Hugging Face Hub)
  GLA_OUT   output directory (default ``$GLA_RUN/diagnosis``)

Aliases: ``start`` = ``gptq_w3g128``, ``indep`` = ``independent_requant_qk``, ``gla`` = ``gla_readout_mse``.
"""

from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import auto_quant  # noqa: E402,F401  (registers model_type "gla")
from auto_quant.calibration.qk_refinement import load_checkpoint_tensors  # noqa: E402


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"set {name} (see scripts/gla_diagnosis/common.py)")
    return value


FP = _env("GLA_FP")
RUN = _env("GLA_RUN")
DATA = os.environ.get("GLA_DATA") or None
OUT = os.environ.get("GLA_OUT") or os.path.join(RUN, "diagnosis")
ALIASES = {"start": "gptq_w3g128", "indep": "independent_requant_qk", "gla": "gla_readout_mse"}


def arm_dir(arm: str) -> str:
    """Checkpoint directory of an arm name (alias, subdirectory of ``GLA_RUN``) or an absolute path."""
    return arm if os.path.isabs(arm) else os.path.join(RUN, ALIASES.get(arm, arm))


def n_layers() -> int:
    from transformers import AutoConfig

    return int(AutoConfig.from_pretrained(FP).num_hidden_layers)


def qk_key(layer: int, side: str) -> str:
    return f"model.layers.{layer}.attn.{side}_proj.weight"


def load_tensors(arm: str):
    return load_checkpoint_tensors(arm_dir(arm))


def default_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(path: str, device="cpu"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()
    model.config.use_cache = False
    return model


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(FP)


def test_ids(tok=None, split: str = "test") -> torch.Tensor:
    """All WikiText-2 token ids ``[1, N]`` of ``split``, exactly as the pipeline's PPL evaluator builds them."""
    from datasets import load_dataset

    from auto_quant.calibration.data import resolve_data_root, resolve_datasets_dir

    tok = tok or tokenizer()
    root = resolve_datasets_dir(resolve_data_root(DATA))
    wiki = root / "wikitext" if root is not None else None
    data = load_dataset(str(wiki) if wiki is not None and wiki.is_dir() else "Salesforce/wikitext",
                        "wikitext-2-raw-v1", split=split)
    return tok("\n\n".join(data["text"]), return_tensors="pt").input_ids


def refinement_record(arm: str):
    """The arm's ``gla_qk_refinement.json`` (``None`` for checkpoints without one, e.g. the GPTQ start)."""
    return load_json(os.path.join(arm_dir(arm), "gla_qk_refinement.json"))


def calibration_batches(settings: dict, tok=None):
    """The calibration windows a refinement with ``settings`` (its recorded settings) used."""
    from auto_quant.calibration.data import get_calibration_batches

    if settings.get("calibration_file"):
        tokens = torch.load(settings["calibration_file"], map_location="cpu", weights_only=True)
        return list(tokens.to(torch.int64).split(1))
    return get_calibration_batches(tok or tokenizer(), nsamples=settings["nsamples"], seqlen=settings["seqlen"],
                                   seed=settings["seed"], dataset=settings["dataset"], dataset_root=DATA)


def windows(n=None, seqlen=2048, tok=None):
    """Non-overlapping test windows ``[1, seqlen]`` (the first ``n``, or all). Windows 0..7: the held-out set."""
    ids = test_ids(tok)
    total = ids.shape[1] // seqlen
    n = total if n is None else min(n, total)
    return [ids[:, i * seqlen:(i + 1) * seqlen] for i in range(n)]


def set_qk(model, tensors: dict, layers, sides="qk"):
    """Copy the q/k weights of ``layers`` from ``tensors`` into ``model`` (in place)."""
    sd = model.state_dict()
    with torch.no_grad():
        for li in layers:
            for s in sides:
                key = qk_key(li, s)
                sd[key].copy_(tensors[key].to(sd[key].device, torch.float32))


@torch.no_grad()
def window_nll(model, wins, device) -> torch.Tensor:
    """Per-token next-token NLL ``[W, T-1]`` (float64, CPU); its mean is the pipeline's log PPL."""
    out = []
    for w in wins:
        ids = w.to(device)
        logits = model(ids).logits[0, :-1].float()
        out.append(F.cross_entropy(logits, ids[0, 1:], reduction="none").to("cpu").to(torch.float64))
    return torch.stack(out)


def paired(nll_a: torch.Tensor, nll_b: torch.Tensor, n_boot=10000, seed=0) -> dict:
    """``b - a`` mean NLL per token with a window-level paired bootstrap 95% interval."""
    d = (nll_b - nll_a).mean(1)  # per window
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, d.numel(), (n_boot, d.numel()), generator=gen)
    boot = d[idx].mean(1)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=boot.dtype)).tolist()
    return dict(delta_nll=float(d.mean()), ci95=[lo, hi], windows=int(d.numel()),
                frac_windows_worse=float((d > 0).double().mean()))


def ppl(nll: torch.Tensor) -> float:
    return float(torch.exp(nll.mean()))


def dump(name: str, obj) -> str:
    path = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    return path


def load_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
