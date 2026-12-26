"""CPU test double of the vLLM offline API, for the accuracy-backend tests only.

Implements what lm-eval's ``vllm`` adapter uses (``LLM.generate`` with
``prompt_logprobs`` and greedy generation with stop strings, ``SamplingParams``,
``TokensPrompt``, ``llm_engine`` configuration) with the checkpoint's
transformers model on the CPU, so the real adapter and evaluator run end to
end without a GPU. It is not vLLM: its numbers say nothing about vLLM's
kernels, scheduling or speed.

``AUTOQUANT_FAKE_VLLM_BOOM`` (a token id) makes ``generate`` raise for any
prompt containing it; ``AUTOQUANT_FAKE_VLLM_LOG`` (a directory) receives one
JSON line per ``LLM`` construction with its arguments and the process id.

The quantization method comes from the checkpoint's ``config.json``, where
``hf_overrides["quantization_config"]`` takes its place; an unknown one is an error, as in vLLM.
The one known method is AutoQuant's: a stand-in for ``auto_quant.serving.vllm_plugin``, whose
import needs vLLM's own layers, applies the plan of that section to the transformers model with
the tensor operations of ``auto_quant.serving.rows``, and answers ``collective_rpc`` like the plugin.
``AUTOQUANT_FAKE_VLLM_FORGET`` makes it leave the module of that name out of the computation.
"""

from __future__ import annotations

import json
import os
import sys
from types import ModuleType, SimpleNamespace

__version__ = "0.8.0+autoquant.test.double"


class SamplingParams:
    def __init__(self, temperature=1.0, max_tokens=16, prompt_logprobs=None, stop=None, ignore_eos=False, **kwargs):
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_logprobs = prompt_logprobs
        self.stop = list(stop or [])
        self.ignore_eos = ignore_eos
        self.extra = kwargs


def TokensPrompt(prompt_token_ids):  # noqa: N802 - mirrors vLLM's TypedDict constructor
    return {"prompt_token_ids": list(prompt_token_ids)}


class Logprob:
    def __init__(self, logprob, rank=None):
        self.logprob = logprob
        self.rank = rank


def _quantization_config(model, quantization: str | None, hf_overrides: dict) -> dict | None:
    """The quantization section of the checkpoint's configuration, behind the overrides; ``None`` without one."""
    section = hf_overrides.get("quantization_config") or getattr(model.config, "quantization_config", None)
    if section is None:
        return None if quantization is None else {"quant_method": quantization}
    if quantization not in (None, section["quant_method"]):
        raise ValueError(
            f"Quantization method specified in the model config ({section['quant_method']}) does not match the "
            f"quantization method specified in the `quantization` argument ({quantization})."
        )
    return section


def _install_quantization(model, section: dict) -> list[dict]:
    """Apply the plan in ``section`` to the decoder; the sites, whose ``rows`` count."""
    from auto_quant.serving.plan import Plan
    from auto_quant.serving.rows import Rows

    if section["quant_method"] not in _METHODS:
        raise ValueError(f"Invalid quantization method: {section['quant_method']}")
    plan, sites = Plan.from_json(section["plan"]), []
    forgotten = os.environ.get("AUTOQUANT_FAKE_VLLM_FORGET")

    def site(name, role, spec):
        entry = {"name": name, "role": role, "kernel": False, "rows": 0}
        sites.append(entry)
        rows = Rows(spec)

        def run(x):
            if name == forgotten:
                return x
            entry["rows"] += x.numel() // x.shape[-1]
            return rows(x)

        return run

    for name, spec in plan.linears.items():
        run = site(name, "row_parallel", spec)
        model.get_submodule(f"model.{name}").register_forward_pre_hook(lambda _m, args, run=run: (run(args[0]), *args[1:]))
    if plan.keys:
        raise NotImplementedError("the test double has no K cache")
    return sites


_METHODS = ("auto_quant_online_hadamard", "auto_quant_input_quantizers")
_plugin = ModuleType("auto_quant.serving.vllm_plugin")
_plugin.register = lambda: None
_plugin.AutoQuantConfig = SimpleNamespace(method=_METHODS[0])
sys.modules[_plugin.__name__] = _plugin


class LLM:
    def __init__(self, model, tokenizer=None, dtype="auto", max_model_len=None, max_num_seqs=None, seed=0,
                 tensor_parallel_size=1, **kwargs):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = {"auto": torch.float32, "float32": torch.float32, "bfloat16": torch.bfloat16,
                       "float16": torch.float16}[str(dtype)]
        self._torch = torch
        self._model = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype).eval()
        section = _quantization_config(self._model, kwargs.get("quantization"), kwargs.get("hf_overrides") or {})
        self._section, self._sites = section, []
        if section is not None:
            self._sites = _install_quantization(self._model, section)
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer or model)
        self._eos = self._model.config.eos_token_id
        boom = os.environ.get("AUTOQUANT_FAKE_VLLM_BOOM")
        self._boom = int(boom) if boom else None
        model_config = SimpleNamespace(quantization=section and section["quant_method"], dtype=torch_dtype,
                                       max_model_len=max_model_len or 512)
        self.llm_engine = SimpleNamespace(
            model_config=model_config,
            cache_config=SimpleNamespace(enable_prefix_caching=bool(kwargs.get("enable_prefix_caching", False))),
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs or 256,
                                             max_num_batched_tokens=kwargs.get("max_num_batched_tokens") or 8192),
            parallel_config=SimpleNamespace(tensor_parallel_size=tensor_parallel_size),
        )
        log_dir = os.environ.get("AUTOQUANT_FAKE_VLLM_LOG")
        if log_dir:
            args = dict(model=model, tokenizer=tokenizer, dtype=dtype, max_model_len=max_model_len,
                        max_num_seqs=max_num_seqs, seed=seed, tensor_parallel_size=tensor_parallel_size, **kwargs)
            line = {"pid": os.getpid(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "flashinfer_sampler": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
                    "args": {k: v if isinstance(v, (str, int, float, bool, type(None), dict, list)) else repr(v)
                             for k, v in args.items()}}
            with open(os.path.join(log_dir, f"llm-{os.getpid()}.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")

    def collective_rpc(self, method):
        from auto_quant.serving.plan import Plan

        assert method == "auto_quant_report"
        plan = Plan.from_json(self._section["plan"])
        return [{"plan": plan.digest, "verified": True, "sites": [dict(site) for site in self._sites]}]

    def _logits(self, ids):
        torch = self._torch
        with torch.no_grad():
            return self._model(torch.tensor([ids])).logits[0].float()

    def _score(self, ids):
        torch = self._torch
        logprobs = torch.log_softmax(self._logits(ids), dim=-1)
        out = [None]
        for position in range(1, len(ids)):
            row = logprobs[position - 1]
            actual, top = ids[position], int(row.argmax())
            out.append({actual: Logprob(float(row[actual])), top: Logprob(float(row[top]), rank=1)})
        return out

    def _generate(self, ids, params):
        tokens: list[int] = []
        text = ""
        for _ in range(params.max_tokens):
            token = int(self._logits(ids + tokens)[-1].argmax())
            tokens.append(token)
            if token == self._eos and not params.ignore_eos:
                break
            text = self._tokenizer.decode(tokens, skip_special_tokens=True)
            hit = [text.index(s) for s in params.stop if s and s in text]
            if hit:
                text = text[: min(hit)]
                break
        return text, tokens

    def generate(self, prompts, sampling_params=None, use_tqdm=False, lora_request=None):
        from tqdm.auto import tqdm

        params = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(prompts)
        outputs, bar, tokens_in = [], tqdm(total=len(prompts), desc="Processed prompts") if use_tqdm else None, 0
        for prompt, p in zip(prompts, params):
            ids = list(prompt["prompt_token_ids"])
            if self._boom is not None and self._boom in ids:
                raise RuntimeError(f"vLLM test double: refused a prompt containing token {self._boom}")
            if p.prompt_logprobs is not None:
                completion = SimpleNamespace(text="", token_ids=[int(self._logits(ids)[-1].argmax())])
                outputs.append(SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=self._score(ids),
                                               outputs=[completion]))
            else:
                text, tokens = self._generate(ids, p)
                outputs.append(SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=None,
                                               outputs=[SimpleNamespace(text=text, token_ids=tokens)]))
            if bar is not None:  # as in vLLM, which cannot do this with a disabled bar
                tokens_in += len(ids)
                bar.postfix = f"est. speed input: {tokens_in / bar.format_dict['elapsed']:.2f} toks/s"
                bar.update(1)
        return outputs
