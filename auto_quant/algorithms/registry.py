from __future__ import annotations

from auto_quant.algorithms.base import BaseQuantizer

_QUANTIZER_REGISTRY: dict[str, type[BaseQuantizer]] = {}


def register_quantizer(name: str):
    def decorator(cls: type[BaseQuantizer]) -> type[BaseQuantizer]:
        _QUANTIZER_REGISTRY[name.lower()] = cls
        return cls

    return decorator


def resolve_quantizer(name: str) -> type[BaseQuantizer]:
    _ensure_builtin_quantizers_registered()
    key = name.lower()
    if key not in _QUANTIZER_REGISTRY:
        supported = ", ".join(sorted(_QUANTIZER_REGISTRY))
        raise ValueError(f"Unknown quantization algorithm '{name}'. Supported algorithms: {supported}")
    return _QUANTIZER_REGISTRY[key]


def list_quantizers() -> list[str]:
    _ensure_builtin_quantizers_registered()
    return sorted(_QUANTIZER_REGISTRY)


def _ensure_builtin_quantizers_registered() -> None:
    import auto_quant.algorithms.quantization.gptaq.quantizer  # noqa: F401
    import auto_quant.algorithms.quantization.gptq.quantizer  # noqa: F401
    import auto_quant.algorithms.quantization.requant.quantizer  # noqa: F401
    import auto_quant.algorithms.quantization.rtn.quantizer  # noqa: F401
