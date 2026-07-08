from __future__ import annotations

__all__ = ["AutoQuantError", "AutoQuantConfigurationError"]


class AutoQuantError(Exception):
    """Base class for all AutoQuant errors."""


class AutoQuantConfigurationError(AutoQuantError):
    """Raised when a config is constructed or loaded with invalid values."""
