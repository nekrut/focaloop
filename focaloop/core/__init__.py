"""Shared engine/backend infrastructure for Focaloop (Phase 0 scaffolding).

See ``docs/SHARED_INFRA_REFACTOR.md``. Phase 0 introduces declarative
``EngineManifest`` records, the engine/backend protocols, and the registry.
No dispatch paths consume it yet; everything here is additive.
"""

from __future__ import annotations

from .errors import ConfigError, QueryUnsupported, UnknownBackendError, UnknownEngineError
from .manifest import (
    BackendBinding,
    EngineManifest,
    ParamSpec,
    ParamType,
    ResourceRequirement,
    StateRequirement,
)

__all__ = [
    "BackendBinding",
    "ConfigError",
    "EngineManifest",
    "ParamSpec",
    "ParamType",
    "QueryUnsupported",
    "ResourceRequirement",
    "StateRequirement",
    "UnknownBackendError",
    "UnknownEngineError",
]
