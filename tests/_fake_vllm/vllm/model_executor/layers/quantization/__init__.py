"""Registry of quantization configs by method name, as in vLLM."""

from __future__ import annotations

_CONFIGS: dict[str, type] = {}


def register_quantization_config(name: str):
    def decorator(cls):
        _CONFIGS[name] = cls
        return cls

    return decorator


def get_quantization_config(name: str) -> type:
    if name not in _CONFIGS:
        raise ValueError(f"Invalid quantization method: {name}")
    return _CONFIGS[name]
