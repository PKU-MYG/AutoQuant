"""vLLM plugin for checkpoints of ``rotation.mode=online_hadamard`` with fused input scales (``--fuse-input-scales``).

Such a checkpoint has the tensors of its original and needs one more thing at run time: a normalised Hadamard transform in
front of the quantized linears. ``config.json`` says so (``quant_method: auto_quant_online_hadamard``), and vLLM refuses to
load it without this plugin. The plugin adds the transforms and nothing else:

* :mod:`.config` registers the quantization method. All weights stay dense, as in an unquantized model.
* :mod:`.models` puts the transforms into Qwen3 and Qwen3.5-MoE and compares them with the list in the checkpoint.
* The transform is vLLM's own kernel (``hadacore_transform``), once per vector: after a norm it serves attention, router and
  all experts at the same time. Only a width that is no power of two needs one more small product (:class:`Hadamard`).

vLLM finds plugins through the entry point group ``vllm.general_plugins``, in every process it starts. Installing this
package provides the entry point; so does :data:`ENTRY_POINT_PATH` on ``PYTHONPATH``, which the eval workers use.

This file needs torch only: the eval process imports it from environments without vLLM.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

#: ``quant_method`` in ``config.json`` (``FUSED_HADAMARD_METHOD`` of the exporter, which vLLM's environment cannot import).
METHOD = "auto_quant_online_hadamard"
#: Releases in which every transform was seen to run. Others may call a norm or a linear in a way that skips its hooks: the
#: Qwen3.5 classes of vLLM 0.35 do, through ``Qwen3_5RMSNorm.forward_fused``.
VERIFIED_VLLM = ("0.31",)
#: A directory whose package metadata declares the plugin, for ``PYTHONPATH``.
ENTRY_POINT_PATH = Path(__file__).resolve().parent / "entry_point"


def register() -> None:
    """The entry point: make the quantization method and the models known to vLLM. Loads no model code."""
    from vllm.model_executor.models import ModelRegistry

    from eval.vllm_hadamard.config import MODELS, renamed

    known = ModelRegistry.get_supported_archs()
    for name in MODELS:
        if renamed(name) not in known:
            ModelRegistry.register_model(renamed(name), f"eval.vllm_hadamard.models:{renamed(name)}")


def read_record(model_path: str | Path) -> dict | None:
    """The transforms a checkpoint asks for (``config.json``), or ``None`` if it is not one of these."""
    try:
        config = json.loads((Path(str(model_path)) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    marker = config.get("quantization_config")
    if not isinstance(marker, dict) or marker.get("quant_method") != METHOD:
        return None
    return check_record(marker.get("rotation"))


def check_record(record) -> dict:
    """``record`` if this version can apply all of it."""
    if not isinstance(record, dict) or record.get("format") != 1 or not record.get("sites"):
        raise ValueError(f"{METHOD}: the checkpoint describes its transforms in a way this version does not know: {record!r}")
    if int(record.get("a_bits", 16)) < 16:
        raise ValueError(
            f"{METHOD}: the checkpoint quantizes activations to {record['a_bits']} bits, which this plugin does not do. "
            "Evaluate it with the hf backend."
        )
    for site in record["sites"].values():
        split_width(site["width"])
    return record


def check_version(version: str) -> None:
    """Refuse a vLLM whose model code was not checked: a transform it skips would only show as wrong output."""
    if ".".join(version.split(".")[:2]) not in VERIFIED_VLLM:
        raise RuntimeError(f"{METHOD}: the transforms were verified with vLLM {', '.join(VERIFIED_VLLM)}, not with {version}.")


def split_width(width: int) -> tuple[int, int]:
    """``(K, 2^m)`` with ``K * 2^m == width``: the factors of the transform the weights were rotated with (``get_hadK``)."""
    if width & (width - 1) == 0:
        return 1, width
    for k in sorted(_matrices()):
        if width % k == 0 and (width // k) & (width // k - 1) == 0:
            return k, width // k
    raise ValueError(f"There is no Hadamard matrix of size {width}.")


def _matrices() -> dict[int, torch.Tensor]:
    # Found without importing the package, which needs more than vLLM's environment has.
    package = importlib.util.find_spec("auto_quant")
    if package is None or not package.submodule_search_locations:
        raise RuntimeError(f"{METHOD}: the auto_quant package is not on the path of this process")
    path = Path(package.submodule_search_locations[0]) / "algorithms" / "transforms" / "rotation" / "had_mat.pt"
    return torch.load(path, map_location="cpu", weights_only=True)


def _native(x: torch.Tensor, inplace: bool) -> torch.Tensor:
    from vllm._custom_ops import hadacore_transform

    return hadacore_transform(x, inplace)


class Hadamard(nn.Module):
    """``x @ H`` along the last dimension, with the matrix the exporter used (``matmul_hadU``).

    ``H`` is ``H_K (x) H_(2^m)`` with vLLM's native transform for the second factor. ``K`` is 1 for every width of
    Qwen3.5-35B-A3B and 12 for the 12288 channels in the MLP of Qwen3-8B.
    """

    def __init__(self, width: int, device=None, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.width = width
        self.k, self.block = split_width(width)
        if self.k > 1:
            signs = _matrices()[self.k].to(device=device, dtype=dtype)  # 1 and -1: exact in every type
            self.register_buffer("signs", signs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.k == 1:
            return _native(x, False)
        blocks = _native(x.reshape(*x.shape[:-1], self.k, self.block), False)
        # The factor stays a Python number: rounded to bfloat16 it would be off by up to 0.4 %.
        return (torch.matmul(self.signs, blocks) * (1.0 / math.sqrt(self.k))).reshape(x.shape)
