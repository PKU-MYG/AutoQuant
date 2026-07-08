from auto_quant.modeling.fused_moe.replace_modules import (
    ReplacementModuleBase,
    apply_replacements,
    materialize_model_,
    release_original_module_,
)

__all__ = [
    "ReplacementModuleBase",
    "apply_replacements",
    "materialize_model_",
    "release_original_module_",
]
