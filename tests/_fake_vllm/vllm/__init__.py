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

``quantization=<a registered method>`` builds that method's config from
``hf_overrides["quantization_config_dict_json"]`` and runs the model's
projections through it as vLLM's Llama / Qwen models do: the row-parallel
``o_proj`` and ``down_proj`` compute through their method, and the fused
``qkv_proj`` and ``gate_up_proj`` are declared to the config under those names
(the transformers model keeps computing them, unfused). An unknown method name
is an error, as in vLLM.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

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


def _install_quantization(model, method: str, hf_overrides: dict) -> None:
    """Route the decoder's projections through the registered quantization method ``method``."""
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.quantization import get_quantization_config

    config = get_quantization_config(method).from_config_dict_json(hf_overrides["quantization_config_dict_json"])
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"],
                                     "gate_up_proj": ["gate_proj", "up_proj"]}
    hidden = model.config.hidden_size
    for index, block in enumerate(model.model.layers):
        prefix = f"model.layers.{index}"
        attn, mlp = block.self_attn, block.mlp
        QKVParallelLinear(hidden, attn.q_proj.out_features + attn.k_proj.out_features + attn.v_proj.out_features,
                          quant_config=config, prefix=f"{prefix}.self_attn.qkv_proj")
        attn.o_proj = RowParallelLinear(attn.o_proj.in_features, hidden, weight=attn.o_proj.weight,
                                        bias=attn.o_proj.bias, quant_config=config,
                                        prefix=f"{prefix}.self_attn.o_proj")
        MergedColumnParallelLinear(hidden, 2 * mlp.gate_proj.out_features, quant_config=config,
                                   prefix=f"{prefix}.mlp.gate_up_proj")
        mlp.down_proj = RowParallelLinear(mlp.down_proj.in_features, hidden, weight=mlp.down_proj.weight,
                                          bias=mlp.down_proj.bias, quant_config=config,
                                          prefix=f"{prefix}.mlp.down_proj")


class LLM:
    def __init__(self, model, tokenizer=None, dtype="auto", max_model_len=None, max_num_seqs=None, seed=0,
                 tensor_parallel_size=1, **kwargs):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = {"auto": torch.float32, "float32": torch.float32, "bfloat16": torch.bfloat16,
                       "float16": torch.float16}[str(dtype)]
        self._torch = torch
        self._model = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype).eval()
        if kwargs.get("quantization"):
            _install_quantization(self._model, kwargs["quantization"], kwargs.get("hf_overrides") or {})
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer or model)
        self._eos = self._model.config.eos_token_id
        boom = os.environ.get("AUTOQUANT_FAKE_VLLM_BOOM")
        self._boom = int(boom) if boom else None
        model_config = SimpleNamespace(quantization=kwargs.get("quantization"), dtype=torch_dtype,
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
        params = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(prompts)
        outputs = []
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
        return outputs
