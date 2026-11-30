from auto_quant.modeling.qwen35_mtp import install_qwen35_mtp_support

install_qwen35_mtp_support()

# Registers model_type "gla" (fla Gated Linear Attention checkpoints) unless fla already did.
import auto_quant.modeling.gla  # noqa: E402,F401

from auto_quant.auto_quant import AutoQuant
from auto_quant.algorithms.quantization.gptaq import GPTAQConfig
from auto_quant.algorithms.quantization.gptq import GPTQConfig
from auto_quant.algorithms.quantization.requant import ReQuantConfig
from auto_quant.algorithms.quantization.rtn import RTNConfig
from auto_quant.algorithms.transforms.rotation import RotationConfig
from auto_quant.config import CalibrationConfig, QKRefineHParams, QuantConfig, ReQuantHParams
from auto_quant.version import __version__

__all__ = [
    "__version__",
    "AutoQuant",
    "CalibrationConfig",
    "GPTAQConfig",
    "GPTQConfig",
    "QKRefineHParams",
    "QuantConfig",
    "ReQuantConfig",
    "ReQuantHParams",
    "RotationConfig",
    "RTNConfig",
]
