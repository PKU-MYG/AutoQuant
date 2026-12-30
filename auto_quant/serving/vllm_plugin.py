"""The vLLM quantization method of AutoQuant's checkpoints: online transforms and the quantizers of activations and keys.

vLLM calls :func:`register` through the entry point ``vllm.general_plugins`` of this package, in every process it starts.
A checkpoint names the method in its ``config.json``, so ``LLM(path)`` and ``vllm serve path`` need no further argument. What
to do where is the :class:`~auto_quant.serving.plan.Plan` of the checkpoint. It is made once, in the process that reads the
configuration, and travels with it to the workers.

Where the plan takes effect, all of it through interfaces of vLLM:

* **linears**: :class:`RowsLinearMethod`, the ``UnquantizedLinearMethod`` of vLLM behind the transform and the quantizer of
  the input. An MLP that offers its SwiGLU for fusion (``maybe_fused_act_quant``) gets all three in one kernel;
* **experts**: :class:`RowsMoEMethod` runs vLLM's Triton experts with the input quantized once in front, and the operations
  of the ``down_proj`` input fused with the SwiGLU between the two grouped GEMMs;
* **constants** ``W m`` behind the linears of a local rotation: the ``bias`` of vLLM's linear, which the architecture does
  not have. vLLM's own loaders split it over the ranks and its layers add it, on one rank only if their outputs are summed.
  The experts have one each, which the kernel between the two GEMMs adds to the row of every expert;
* **K cache**: a :class:`KeyCacheMethod` on vLLM's ``Attention``, which every model calls with queries and keys behind the
  position embedding. Linear attention has no such layer and no quantizer.

Each operation is one opaque custom op to ``torch.compile``. In a CUDA graph it is a launch of a kernel (and of NCCL) like any
other, with a counter in GPU memory that the graph increments too.

A linear that vLLM would merge with one that reads another input (Qwen4's token index with q, k and v: only the latter read
the transformed activation) keeps a method of another type, which is what vLLM goes by.

Nothing is left out silently: a checkpoint without a plan, a planned place that the model does not have, a layer type or an
engine setting that the method cannot serve stop the engine while it loads. Every engine also compares each kind of operation,
collectives included, with the tensor operations on the CPU before it runs (:meth:`Site.check`).
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import set_default_quant_scales
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.oracle.unquantized import UnquantizedMoeBackend
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fusion import fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod, VocabParallelEmbedding
from vllm.utils.torch_utils import direct_register_custom_op

from auto_quant.algorithms.transforms.rotation.record import ONLINE_HADAMARD_METHOD, QUANT_METHOD, QUANTIZERS_METHOD
from auto_quant.serving import rows_triton
from auto_quant.serving.plan import Plan, layer_name, serving_plan
from auto_quant.serving.rows import Rows, Spec, is_plain

logger = logging.getLogger("vllm.auto_quant")

METHODS = (ONLINE_HADAMARD_METHOD, QUANTIZERS_METHOD, QUANT_METHOD)
_FUSED = "auto_quant_rows"  # what a linear advertises to the SwiGLU in front of it


# -- the operation -----------------------------------------------------------------------------------------------------


def _exchange(x: torch.Tensor) -> torch.Tensor:
    """All-to-all over the first dimension, whose entries go to one rank each."""
    group, y, sizes = get_tp_group(), torch.empty_like(x), [1] * x.shape[0]
    pynccl = getattr(group.device_communicator, "pynccl_comm", None)
    if pynccl is None or pynccl.disabled:
        torch.distributed.all_to_all_single(y, x, group=group.device_group)
        return y
    pynccl.all_to_all_single(y, x, sizes, sizes)
    return y


def _maximum(x: torch.Tensor) -> torch.Tensor:
    group = get_tp_group()
    pynccl = getattr(group.device_communicator, "pynccl_comm", None)
    if pynccl is None or pynccl.disabled:
        torch.distributed.all_reduce(x, torch.distributed.ReduceOp.MAX, group=group.device_group)
        return x
    return pynccl.all_reduce(x, op=torch.distributed.ReduceOp.MAX)


def _gather(x: torch.Tensor, ranks: int) -> torch.Tensor:
    """The slices of all ranks side by side (for checks)."""
    if ranks == 1:
        return x
    parts = [torch.empty_like(x) for _ in range(ranks)]
    torch.distributed.all_gather(parts, x, group=get_tp_group().device_group)
    return torch.cat(parts, 1)


class Site:
    """One place of the model where rows are processed, with its constants and its counter on the GPU."""

    def __init__(self, name: str, role: str, spec: Spec, ranks: int = 1, rank: int = 0, scale=None, shift=None) -> None:
        self.name, self.role, self.spec = name, role, spec
        self.vectors = {"scale": scale, "shift": shift}  # of all features, on the CPU
        self.rows = Rows(spec, ranks, rank, _exchange, _maximum, **self.vectors)
        self.rows.require_vectors()
        #: Constants added to ``[gate, up]`` in front of the SwiGLU, one line per expert.
        self.offsets: torch.Tensor | None = None
        self.kernel = rows_triton.supported(self.rows)
        self.count: torch.Tensor | None = None
        self.id = -1

    def to(self, device: torch.device) -> None:
        """Before any CUDA graph is captured: what is created inside of one is created again by every replay."""
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if self.count is None or self.count.device != device:
            self.rows.to(device)
            self.count = torch.zeros((), dtype=torch.int64, device=device)
            if self.offsets is not None:
                self.offsets = self.offsets.to(device)

    def __call__(
        self, x: torch.Tensor, swiglu: bool = False, out: torch.Tensor | None = None, experts: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``experts``: the expert of every row, for the constants behind its first two linears."""
        self.to(x.device)
        if swiglu and (self.offsets is None) != (experts is None):
            raise RuntimeError(f"{self.name} ({self.role}): the constants of the experts and the experts of the rows go together")
        offsets = None if experts is None else (self.offsets, experts)
        if self.kernel and x.is_cuda:
            return rows_triton.process(self.rows, x, self.count, swiglu=swiglu, out=out, offsets=offsets)
        if swiglu:
            if offsets is not None:
                table = self.offsets.float()[experts.reshape(-1).long()]
                x = (x.reshape(-1, x.shape[-1]).float() + table).to(x.dtype).view(x.shape)
            gate, up = x.chunk(2, -1)
            x = (torch.nn.functional.silu(gate.float()).to(x.dtype).float() * up.float()).to(x.dtype)
        self.count.add_(x.numel() // x.shape[-1])
        y = self.rows(x)
        return y if out is None else out.view(y.shape).copy_(y)

    def check(self, dtype: torch.dtype) -> None:
        """Compare the operation on this GPU, with its collectives, with the tensor operations on the whole rows on the CPU."""
        rows = self.rows
        x = torch.randn(9, self.spec.features, generator=torch.Generator("cpu").manual_seed(26), device="cpu")
        x = (x * torch.logspace(-2, 2, 9, device="cpu")[:, None]).to(dtype)
        expected = Rows(self.spec, **self.vectors)(x)
        if (columns := rows.columns()) is not None:
            expected = expected[:, columns]
        expected = expected.chunk(rows.ranks, 1)[rows.rank].float()
        before = self.count.clone()
        found = self(x.chunk(rows.ranks, 1)[rows.rank].contiguous().to(self.count.device)).cpu().float()
        self.count.copy_(before)
        # The largest feature of a row where the transform reads it, behind the shift and the scales.
        read = x.float()
        if self.vectors["shift"] is not None:
            read = read - self.vectors["shift"].float()
        if self.vectors["scale"] is not None:
            read = read * self.vectors["scale"].float()
        self._compare(found, expected, read.abs().amax(1, keepdim=True), "")
        if self.offsets is not None:
            self._check_offsets(dtype)

    def _check_offsets(self, dtype: torch.dtype) -> None:
        """The same for the constants of the experts and the SwiGLU behind them, with rows of the first and the last ones."""
        rows, table = self.rows, self.offsets
        experts = (torch.arange(9, device="cpu") * 5 - 4) % table.shape[0]
        x = torch.randn(9, 2, self.spec.features, generator=torch.Generator("cpu").manual_seed(27), device="cpu").to(dtype)
        local = x.chunk(rows.ranks, 2)[rows.rank].reshape(9, -1)
        before = self.count.clone()
        found = self(local.contiguous().to(self.count.device), swiglu=True, experts=experts.to(self.count.device)).cpu().float()
        self.count.copy_(before)
        # every rank has the constants of its own features only: the product is formed here, and put together over the ranks
        gate, up = (local.float() + table.cpu().float()[experts]).to(dtype).chunk(2, 1)
        product = (torch.nn.functional.silu(gate.float()).to(dtype).float() * up.float()).to(dtype)
        whole = _gather(product.contiguous().to(self.count.device), rows.ranks).cpu()
        expected = Rows(self.spec, **self.vectors)(whole)
        if (columns := rows.columns()) is not None:
            expected = expected[:, columns]
        expected = expected.chunk(rows.ranks, 1)[rows.rank].float()
        self._compare(found, expected, whole.float().abs().amax(1, keepdim=True), " with the constants of the experts")

    def _compare(self, found: torch.Tensor, expected: torch.Tensor, largest: torch.Tensor, what: str) -> None:
        # Sums in another order round differently, which moves a few values to the next code of the quantizer.
        wrong = (found - expected).abs() / largest
        quantizer = self.spec.quantizer
        limit = 0.02 if quantizer is None else 0.02 + 2.2 / quantizer.levels
        if not (wrong.max() <= limit and (wrong > 0.02).float().mean() < 0.02):
            raise RuntimeError(
                f"{self.name} ({self.role}){what}: {self.rows.describe()} computes something else on this GPU than the tensor operations "
                f"on the CPU: features differ by up to {float(wrong.max()):.3g} of the largest one of their row."
            )

    def describe(self) -> dict:
        constants = {} if self.offsets is None else {"offsets": self.offsets.shape[0]}
        return {"name": self.name, "role": self.role, "kernel": self.kernel, **self.rows.describe(), **constants}


#: The sites of this process. Their numbers are part of compiled graphs, which vLLM keeps on disk: a number stands for the
#: plan, the rank and the place, so that a graph of another checkpoint finds no site instead of the wrong one.
_SITES: dict[int, Site] = {}


def _rows_op(x: torch.Tensor, site: int) -> torch.Tensor:
    return _SITES[site](x)


def _rows_fake(x: torch.Tensor, site: int) -> torch.Tensor:
    return torch.empty_like(x)


def _swiglu_op(x: torch.Tensor, site: int) -> torch.Tensor:
    return _SITES[site](x, swiglu=True)


def _swiglu_fake(x: torch.Tensor, site: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


# -- where it happens ----------------------------------------------------------------------------------------------------


class _Checked:
    """Quantization methods that make sure, before the engine runs, that the whole plan is in the model."""

    config: "AutoQuantConfig"
    sites: tuple[Site, ...] = ()

    def _ready(self) -> None:
        self.config.verify()
        device = torch.device(self.config.device)
        for site in self.sites:
            site.to(device)
            self.config.check(site)


def _permuted(loader, columns: torch.Tensor):
    """``loader`` for a weight whose columns (the last dimension) every rank has to see in another order."""

    def load(param, loaded_weight, *args, **kwargs):
        if loaded_weight.shape[-1] != columns.numel():
            raise ValueError(f"a weight with {loaded_weight.shape[-1]} columns for a transform of {columns.numel()} features")
        return loader(param, loaded_weight.index_select(-1, columns.to(loaded_weight.device)), *args, **kwargs)

    return load


@register_weight_loader_v2_supported_method
class RowsLinearMethod(_Checked, UnquantizedLinearMethod):
    """Dense weights behind the transform and the quantizer of the input. Without a site: vLLM's linear as it is.

    ``offsets``: the checkpoint linears whose constants are added to the output, in the order vLLM has them in this one.
    """

    def __init__(self, config: "AutoQuantConfig", site: Site | None, offsets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.config, self.site, self.sites, self.offsets = config, site, () if site is None else (site,), offsets

    def create_weights(self, layer, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        if self.site is None:
            return
        if (columns := self.site.rows.columns()) is not None:
            layer.weight.weight_loader = _permuted(layer.weight.weight_loader, columns)
        if self.site.kernel and self.site.role == "row_parallel":
            layer._input_quant_key = _FUSED

    def process_weights_after_loading(self, layer) -> None:
        if self.offsets:
            self._load_offsets(layer)  # first: vLLM picks the GEMM by whether there is a bias
        super().process_weights_after_loading(layer)
        self._ready()

    def _load_offsets(self, layer) -> None:
        """Give ``layer`` the constants as its bias, split over the ranks by the loader it has for one."""
        if layer.bias is not None and not getattr(layer.bias, "auto_quant", False):
            raise RuntimeError(f"{layer.prefix}: this linear has a bias of its own, the plan adds another one")
        weight = layer.weight
        bias = torch.nn.Parameter(torch.full((weight.shape[0],), torch.nan, dtype=weight.dtype, device=weight.device), requires_grad=False)
        # ``output_dim`` is what vLLM's column-parallel linears set for a bias; the other loaders copy all of it
        bias.output_dim, bias.weight_loader, bias.auto_quant = 0, layer.weight_loader, True
        layer.bias = bias
        vectors = [self.config.plan.offsets_of(name)[0] for name in self.offsets]
        for shard, vector in zip(_shards(layer, vectors), vectors, strict=True):
            layer.weight_loader(bias, vector, *shard)
        if bias.isnan().any():
            raise RuntimeError(f"{layer.prefix}: the constants of {', '.join(self.offsets)} do not cover its outputs")
        self.config.loaded_offsets.update(self.offsets)

    def apply(self, layer, x, bias=None) -> torch.Tensor:
        if isinstance(x, QuantizedActivation):  # the SwiGLU in front has done it
            assert x.quant_key == _FUSED
            x = x.data
        elif self.site is not None:
            x = torch.ops.vllm.auto_quant_rows(x, self.site.id)
        return super().apply(layer, x, bias)


@register_weight_loader_v2_supported_method
class PlainLinearMethod(RowsLinearMethod):
    """A linear outside the plan. The type of its own keeps vLLM from merging it with one whose input is transformed."""


@register_weight_loader_v2_supported_method
class IndexerLinearMethod(RowsLinearMethod):
    """Qwen4's token index, whose input is another one than that of q, k and v even if it is quantized as well."""


def _shards(layer, vectors: list[torch.Tensor]) -> list[tuple]:
    """For each of the vectors that make up the bias of ``layer``: what its loader calls the place."""
    if isinstance(layer, QKVParallelLinear):
        if len(vectors) != 3:
            raise ValueError(f"{layer.prefix}: {len(vectors)} constants for q, k and v")
        return [("q",), ("k",), ("v",)]
    if not isinstance(layer, MergedColumnParallelLinear):
        if len(vectors) != 1:
            raise ValueError(f"{layer.prefix}: {len(vectors)} constants for one linear")
        return [()]
    shards, at = [], 0
    for vector in vectors:  # a checkpoint linear can be several of vLLM's outputs (q, k and v of a linear attention)
        first, size = at, 0
        while size < vector.numel() and at < len(layer.output_sizes):
            size, at = size + layer.output_sizes[at], at + 1
        if size != vector.numel():
            raise ValueError(f"{layer.prefix}: {vector.numel()} constants do not fit the outputs {layer.output_sizes}")
        shards.append((first,) if at == first + 1 else (tuple(range(first, at)),))
    if at != len(layer.output_sizes):
        raise ValueError(f"{layer.prefix}: no constants for the outputs from {at} of {layer.output_sizes}")
    return shards


def _fused_swiglu(x: torch.Tensor, linear) -> QuantizedActivation:
    y = torch.ops.vllm.auto_quant_swiglu_rows(x, linear.quant_method.site.id)
    return QuantizedActivation(data=y, scale=y, orig_dtype=x.dtype, orig_shape=y.shape, quant_key=_FUSED)


class _EmbeddingMethod(_Checked, UnquantizedEmbeddingMethod):
    """Embeddings and the output head stay as they are, as in the evaluation."""

    def __init__(self, config: "AutoQuantConfig") -> None:
        super().__init__()
        self.config = config

    def process_weights_after_loading(self, layer) -> None:
        super().process_weights_after_loading(layer)
        self._ready()


class RowsExperts(TritonExperts):
    """vLLM's Triton experts with quantized inputs and transformed (and quantized) products of the SwiGLU."""

    reads: Site | None = None
    product: Site | None = None
    _experts: torch.Tensor | None = None

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, *args, **kwargs):
        if self.reads is not None:  # per token, so once for all experts that read it
            hidden_states = self.reads(hidden_states)
        # The first GEMM writes the row of the k-th expert of token t to t * top_k + k, in the order of the ids.
        self._experts = topk_ids if self.product is not None and self.product.offsets is not None else None
        try:
            return super().apply(output, hidden_states, w1, w2, topk_weights, topk_ids, *args, **kwargs)
        finally:
            self._experts = None

    def activation(self, activation, output, input, **kwargs) -> None:
        if self.product is None:
            return super().activation(activation, output, input, **kwargs)
        if activation != MoEActivation.SILU or self.activation_config.clamp_limit is not None:
            raise NotImplementedError(f"{self.product.name}: experts with the activation {activation} are not supported")
        self.product(input, swiglu=True, out=output, experts=self._experts)


class RowsMoEMethod(_Checked, UnquantizedFusedMoEMethod):
    """The routed experts of a layer, computed by :class:`RowsExperts`."""

    def __init__(self, config: "AutoQuantConfig", moe, reads: Site | None, product: Site | None) -> None:
        super().__init__(moe)
        self.config, self.reads, self.product = config, reads, product
        self.sites = tuple(site for site in (reads, product) if site is not None)
        self.unquantized_backend, self.experts_cls = UnquantizedMoeBackend.TRITON, RowsExperts
        self.offsets: tuple[str, ...] = ()

    def create_weights(self, layer, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        columns = None if self.product is None else self.product.rows.columns()
        if columns is not None:
            layer.w2_weight.weight_loader = _permuted(layer.w2_weight.weight_loader, columns)

    def _init_moe_kernel(self, layer) -> None:
        super()._init_moe_kernel(layer)
        experts = self.moe_kernel.fused_experts
        if type(experts) is not RowsExperts:
            raise RuntimeError(f"{layer.layer_name}: vLLM built {type(experts).__name__} instead of the experts with the plan")
        experts.reads, experts.product = self.reads, self.product

    def process_weights_after_loading(self, layer) -> None:
        super().process_weights_after_loading(layer)
        if self.offsets:
            self._load_offsets()
        self._ready()

    def _load_offsets(self) -> None:
        """``[gate, up]`` constants of every expert for the features of this rank, the lines numbered as the router does."""
        rows, tables = self.product.rows, []
        for name in self.offsets:
            table = torch.stack(self.config.plan.offsets_of(name))
            if table.shape != (self.moe.num_logical_experts, rows.spec.features):
                raise ValueError(
                    f"{name}: constants {tuple(table.shape)} for {self.moe.num_logical_experts} experts of {rows.spec.features} features"
                )
            tables.append(table.chunk(rows.ranks, 1)[rows.rank])
        self.product.offsets = torch.cat(tables, 1).contiguous().to(self.config.device)
        self.config.loaded_offsets.update(self.offsets)


class _KeyCacheAttention(Attention):
    """vLLM's attention, given ``H q`` and ``Q(H k)``."""

    def forward(self, query, key, value, *args, **kwargs):
        if key is None:
            raise NotImplementedError(f"{self.layer_name}: keys shared with another layer cannot be quantized here")
        method = self.quant_method
        if method.queries is not None:
            query = torch.ops.vllm.auto_quant_rows(query.reshape(query.shape[0], -1), method.queries.id).view(query.shape)
        key = torch.ops.vllm.auto_quant_rows(key.reshape(key.shape[0], -1), method.keys.id).view(key.shape)
        return super().forward(query, key, value, *args, **kwargs)


class KeyCacheMethod(_Checked, BaseKVCacheMethod):
    """The quantizer of the keys on their way into the cache, which keeps its type."""

    def __init__(self, config: "AutoQuantConfig", queries: Site | None, keys: Site) -> None:
        super().__init__(config)
        self.config, self.queries, self.keys = config, queries, keys
        self.sites = tuple(site for site in (queries, keys) if site is not None)

    def create_weights(self, layer) -> None:
        if type(layer) is not Attention:
            raise NotImplementedError(f"{layer.layer_name}: the keys of a {type(layer).__name__} cannot be quantized here")
        layer.__class__ = _KeyCacheAttention

    def process_weights_after_loading(self, layer) -> None:
        set_default_quant_scales(layer, register_buffer=False)  # those of a cache that is not in FP8
        self._ready()

    def apply(self, layer) -> torch.Tensor:
        raise RuntimeError("the attention applies the quantizer of its keys itself")


class _PlannedReplicatedLinear(ReplicatedLinear):
    """vLLM builds the gate of the shared expert without a quantization configuration, but its input is quantized too."""

    def __init__(self, *args, quant_config=None, prefix: str = "", **kwargs) -> None:
        if quant_config is None:
            vllm_config = get_current_vllm_config_or_none()
            config = getattr(vllm_config, "quant_config", None)
            if isinstance(config, AutoQuantConfig) and layer_name(prefix) in config.plan.linears:
                quant_config = config
        super().__init__(*args, quant_config=quant_config, prefix=prefix, **kwargs)


# -- the configuration ---------------------------------------------------------------------------------------------------


def _checkpoint_directory(config: dict, hf_config) -> str:
    path = getattr(hf_config, "_name_or_path", None)
    if not path or not (Path(path) / "config.json").is_file():
        raise ValueError(
            f"the online transforms and quantizers of an AutoQuant checkpoint are read from its directory, and {path!r} is "
            "none. Download the checkpoint and give vLLM the directory."
        )
    return path


class AutoQuantConfig(QuantizationConfig):
    """The plan of a checkpoint and the sites it has in the model of this process."""

    method = ONLINE_HADAMARD_METHOD

    def __init__(self, payload: dict) -> None:
        super().__init__()
        if "plan" not in payload:
            raise ValueError(
                "this checkpoint needs online transforms or quantizers, and vLLM has not asked its plugin which: update "
                "AutoQuant, or pass the plan (auto_quant.serving.plan.serving_plan) as quantization_config['plan'] in hf_overrides"
            )
        self.plan = Plan.from_json(payload["plan"])
        self._forget()

    def _forget(self) -> None:
        self.sites: dict[tuple[str, str], Site] = {}
        self.placed: set[str] = set()
        self.placed_offsets: set[str] = set()
        self.loaded_offsets: set[str] = set()
        self.verified = False
        self.checked: set = set()

    def __getstate__(self) -> dict:
        return {**self.__dict__, "sites": {}, "placed": set(), "placed_offsets": set(), "loaded_offsets": set(), "verified": False, "checked": set()}

    # -- what vLLM asks ----------------------------------------------------------------------------------------------

    def get_name(self) -> str:
        return self.method

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AutoQuantConfig":
        return cls(config)

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        """Put the plan into the configuration of a checkpoint of ours, where the workers and the hash of compiled graphs see it."""
        if not isinstance(hf_quant_cfg, dict) or hf_quant_cfg.get("quant_method") != cls.method:
            return None
        if user_quant not in (None, cls.method):
            raise ValueError(f"the checkpoint needs the quantization method {cls.method}, not {user_quant}")
        if "plan" not in hf_quant_cfg:
            directory = _checkpoint_directory(hf_quant_cfg, hf_config)
            plan = serving_plan(directory).to_json()
            logger.info("%s: the online transforms and quantizers are those the evaluation restores", directory)
            for config in (hf_quant_cfg, *(getattr(c, "quantization_config", None) for c in (hf_config, getattr(hf_config, "text_config", None)))):
                if isinstance(config, dict) and config.get("quant_method") == cls.method:
                    config["plan"] = plan
        return cls.method

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        self._engine()
        if isinstance(layer, VocabParallelEmbedding):
            return _EmbeddingMethod(self)
        if "mtp" in prefix.split("."):
            raise NotImplementedError(
                f"{prefix}: draft heads (speculative decoding) are not supported with this checkpoint, whose hidden states are rotated"
            )
        name = layer_name(prefix)
        if isinstance(layer, LinearBase):
            return self._linear_method(layer, name)
        if isinstance(layer, RoutedExperts):
            return self._experts(layer, name)
        if isinstance(layer, Attention):
            return self._keys(layer, name)
        if name is not None and any(planned.startswith(name.removesuffix(".attn")) for planned in self.plan.keys):
            raise NotImplementedError(f"{prefix}: the keys of a {type(layer).__name__} cannot be quantized here")
        return None

    # -- placing the plan --------------------------------------------------------------------------------------------

    def _engine(self) -> None:
        """What the engine must not do with such a checkpoint, before the first layer."""
        if self.placed or self.verified:
            return
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return
        if vllm_config.lora_config is not None:
            raise NotImplementedError("LoRA adapters are not supported with this checkpoint: they were not made for rotated weights")
        if vllm_config.speculative_config is not None:
            raise NotImplementedError("speculative decoding is not supported with this checkpoint")
        if self.plan.offsets and vllm_config.parallel_config.enable_eplb:
            raise NotImplementedError("expert load balancing is not supported with this checkpoint: its experts have constants of their own")
        if vllm_config.parallel_config.tensor_parallel_size > 1:
            # Two collectives of one communicator on two streams may replay in another order on every rank and deadlock.
            os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
            import vllm.envs as envs

            if not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM:
                raise RuntimeError("set VLLM_DISABLE_SHARED_EXPERTS_STREAM=1: with tensor parallelism the shared experts communicate")

    def _site(self, name: str, role: str, spec: Spec, ranks: int, rank: int) -> Site | None:
        if is_plain(spec):
            return None
        site = Site(name, role, spec, ranks, rank, self.plan.vector(spec.scale), self.plan.vector(spec.shift))
        key = f"{self.plan.digest}/{ranks}/{rank}/{name}/{role}"
        site.id = int.from_bytes(hashlib.sha256(key.encode()).digest()[:7], "big")
        _SITES[site.id] = self.sites[name, role] = site
        return site

    def _planned(self, names: list[str], where: str) -> Spec | None:
        """What all of the checkpoint linears ``names``, which vLLM fuses into one, do to their input."""
        specs = {self.plan.linears.get(name) for name in names}
        if len(specs) != 1:
            raise ValueError(f"{where} fuses {names}, which do not all have the same input")
        self.placed.update(name for name in names if name in self.plan.linears)
        return specs.pop()

    def _constants(self, names: list[str], where: str) -> tuple[str, ...]:
        """Those of the checkpoint linears ``names`` that have a constant behind them: all or none."""
        planned = tuple(name for name in names if name in self.plan.offsets)
        if planned and len(planned) != len(names):
            raise ValueError(f"{where} fuses {names}, and only {planned} have a constant behind them")
        self.placed_offsets.update(planned)
        return planned

    def _parts(self, name: str) -> list[str]:
        """The linears of the checkpoint that vLLM's linear ``name`` consists of."""
        parent, _, leaf = name.rpartition(".")
        return [f"{parent}.{part}" for part in self.packed_modules_mapping.get(leaf) or [leaf]]

    def _linear_method(self, layer, name: str | None) -> RowsLinearMethod:
        if type(layer).__name__ == "Qwen4ExpQSAQKVIndexerLinear":
            raise RuntimeError(f"{name}: vLLM merged the token index into q, k and v, which read another input")
        site = None if name is None else self._linear(layer, name)
        offsets = () if name is None else self._constants(self._parts(name), name)
        if name is not None and name.endswith(".indexer.index_qk_proj"):
            return IndexerLinearMethod(self, site, offsets)
        return PlainLinearMethod(self, None) if site is None and not offsets else RowsLinearMethod(self, site, offsets)

    def _linear(self, layer, name: str) -> Site | None:
        spec = self._planned(self._parts(name), name)
        if spec is None:
            return None
        if int(layer.input_size) != spec.features:
            raise ValueError(f"{name} has {layer.input_size} input features, the plan {spec.features}")
        sharded = isinstance(layer, RowParallelLinear) and layer.tp_size > 1
        return self._site(
            name, "row_parallel" if isinstance(layer, RowParallelLinear) else "linear", spec,
            layer.tp_size if sharded else 1, layer.tp_rank if sharded else 0,
        )

    def _experts(self, layer, name: str) -> RowsMoEMethod:
        moe = layer.moe_config
        reads = self._planned([f"{name}.*.gate_proj", f"{name}.*.up_proj"], name)
        product = self._planned([f"{name}.*.down_proj"], name)
        parallel = moe.moe_parallel_config
        # With expert parallelism every rank holds whole experts, otherwise a slice of each.
        ranks, rank = int(parallel.tp_size), int(parallel.tp_rank)
        if product is not None and moe.intermediate_size_per_partition * ranks != product.features:
            raise NotImplementedError(
                f"{name}: {ranks} ranks hold {moe.intermediate_size_per_partition} features of each expert, which has {product.features}"
            )
        method = RowsMoEMethod(
            self, moe, None if reads is None else self._site(name, "expert_input", reads, 1, 0),
            None if product is None else self._site(name, "expert_product", product, ranks, rank),
        )
        method.offsets = self._constants([f"{name}.*.gate_proj", f"{name}.*.up_proj"], name)
        if method.offsets and method.product is None:
            raise NotImplementedError(f"{name}: constants behind experts whose products are not transformed are not supported")
        return method

    def _keys(self, layer, name: str | None) -> KeyCacheMethod | None:
        name = None if name is None else name.removesuffix(".attn")
        planned = self.plan.keys.get(name)
        if planned is None:
            return None
        ranks, rank = 1, 0
        heads = planned.features // planned.head
        if layer.head_size != planned.head:
            raise ValueError(f"{name}: heads of {layer.head_size} features, the plan has {planned.head}")
        if (group := get_tp_group()).world_size > 1:
            ranks, rank = group.world_size, group.rank_in_group
        local = layer.num_kv_heads
        # With fewer heads than ranks several ranks hold the same head. The maximum over all of them is still that of the row.
        if local * ranks != heads and not (local == 1 and ranks % heads == 0):
            raise ValueError(f"{name}: {local} heads of keys on each of {ranks} ranks, the plan has {heads}")
        keys = planned.keys(local * ranks)
        if ranks > 1 and local * ranks != heads and 0 < keys.quantizer.groupsize < planned.features and keys.quantizer.groupsize > planned.head:
            raise ValueError(f"{name}: groups of {keys.quantizer.groupsize} features span heads that lie on different ranks")
        self.placed.add(name)
        return KeyCacheMethod(
            self, self._site(name, "queries", planned.queries(layer.num_heads), 1, 0), self._site(name, "keys", keys, ranks, rank)
        )

    # -- checks ------------------------------------------------------------------------------------------------------

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _local_layers(self) -> set[int]:
        vllm_config = get_current_vllm_config_or_none() or getattr(self, "vllm_config", None)
        if vllm_config is None or vllm_config.parallel_config.pipeline_parallel_size == 1:
            return self.plan.layers
        start, end = vllm_config.model_config.get_layers_start_end_indices(vllm_config.parallel_config)
        return self.plan.layers & set(range(start, end))

    def verify(self) -> None:
        """The model is complete now. Every place of the plan in the layers of this process must have been found in it."""
        if self.verified:
            return
        local = self._local_layers()
        missing = sorted(
            name for name in {*self.plan.linears, *self.plan.keys} - self.placed if int(name.split(".")[1]) in local
        )
        if missing:
            raise RuntimeError(
                f"vLLM's model has no place for {len(missing)} of the inputs that the checkpoint needs transformed or quantized: "
                f"{', '.join(missing[:6])}{', ...' if len(missing) > 6 else ''}. Running it would compute another function."
            )
        missing = sorted(name for name in self.plan.offsets.keys() - self.placed_offsets if int(name.split(".")[1]) in local)
        if missing:
            raise RuntimeError(f"vLLM's model has no place for the constants behind {len(missing)} linears: {', '.join(missing[:6])}")
        self.verified = True
        kinds = sorted({"fused kernel" if site.kernel else "tensor operations" for site in self.sites.values()})
        logger.info(
            "AutoQuant plan %s: %d operations in %d layers (%s). The weights and activations are fake-quantized values in "
            "floating point: this is no low-bit acceleration.", self.plan.digest, len(self.sites), len(local), ", ".join(kinds),
        )

    @property
    def complete(self) -> bool:
        """Whether every place of the plan was found and every constant behind a linear of this process was loaded."""
        return self.verified and self.loaded_offsets == self.placed_offsets

    def check(self, site: Site) -> None:
        kind = site.spec, site.rows.ranks, None if site.offsets is None else site.name
        if kind not in self.checked:
            self.checked.add(kind)
            site.check(torch.bfloat16)


class QuantizersConfig(AutoQuantConfig):
    """The same for a checkpoint without online transforms, which only names the quantizers of its activations or keys."""

    method = QUANTIZERS_METHOD


class LocalRotationConfig(AutoQuantConfig):
    """The same for a checkpoint with a local rotation, whose transforms have scales, shifts and constants."""

    method = QUANT_METHOD


class WorkerExtension:
    """``worker_extension_cls``: lets ``collective_rpc("auto_quant_report")`` ask every rank what it applied."""

    def auto_quant_report(self) -> dict:
        config = self.model_runner.vllm_config.quant_config if hasattr(self.model_runner, "vllm_config") else self.vllm_config.quant_config
        if not isinstance(config, AutoQuantConfig):
            return {"plan": None, "sites": []}
        sites = [{**s.describe(), "rows": 0 if s.count is None else int(s.count)} for s in config.sites.values()]
        return {"plan": config.plan.digest, "verified": config.complete, "offsets": len(config.loaded_offsets), "sites": sites}


def register() -> None:
    """The entry point. vLLM may call it more than once in a process."""
    if hasattr(torch.ops.vllm, "auto_quant_rows"):
        return
    direct_register_custom_op("auto_quant_rows", _rows_op, fake_impl=_rows_fake)
    direct_register_custom_op("auto_quant_swiglu_rows", _swiglu_op, fake_impl=_swiglu_fake)
    register_quantization_config(ONLINE_HADAMARD_METHOD)(AutoQuantConfig)
    register_quantization_config(QUANTIZERS_METHOD)(QuantizersConfig)
    register_quantization_config(QUANT_METHOD)(LocalRotationConfig)
    ReplicatedLinear.register_oot(_PlannedReplicatedLinear)
    fused_act_quant._FUSED_ACT_QUANT[SiluAndMul, _FUSED] = _fused_swiglu


register()
