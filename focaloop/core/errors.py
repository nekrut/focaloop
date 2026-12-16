"""Exceptions shared by the engine/backend infrastructure.

Raise sites must name the registry or capability that failed, the missing
key, and the available options (RFC §11).
"""

from __future__ import annotations


class ConfigError(ValueError):
    """Invalid engine configuration or input combination."""


class QueryUnsupported(ValueError):
    """Raised when an engine does not declare a requested query mode."""


class UnknownEngineError(LookupError):
    """Raised when a name is not registered in the engine registry."""


class UnknownBackendError(LookupError):
    """Raised when a name is not registered for a backend category."""
