"""Engine protocol and lifecycle types (RFC §4.3).

Phase 0: the protocol is declared so manifests, the registry, and tests have a
stable contract. Existing runner functions are NOT routed through it yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

from .context import RunContext
from .manifest import EngineManifest


class EngineConfig(SimpleNamespace):
    """Typed config namespace produced by the CLI layer from a manifest.

    A ``SimpleNamespace`` (RFC §4.3) with mapping-style ``config["x"]``
    access, so engines migrated from argparse namespaces keep working with
    minimal edits. Namespace-backed rather than ``dict``-backed so a
    parameter name can never collide with ``dict`` methods (``keys``,
    ``items``, ``get``, ...) — every attribute is always the param.
    """

    def __init__(self, params: dict[str, Any] | None = None, /, **kwargs: Any) -> None:
        super().__init__(**dict(params or {}, **kwargs))

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key) from None

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __delitem__(self, key: str) -> None:
        try:
            delattr(self, key)
        except AttributeError:
            raise KeyError(key) from None

    def __contains__(self, key: object) -> bool:
        return key in vars(self)


@dataclass
class RunResult:
    """Result of an engine run: typed output roles + resolved identities."""

    outputs: dict[str, Path] = field(default_factory=dict)  # role -> path
    state_dir: Path | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)
    # category -> structured identity dict {name, version, metadata_hash, ...}
    # (or legacy "name@version" string) per RFC §4.5.5
    backend_identities: dict[str, dict[str, Any] | str] = field(default_factory=dict)
    resource_identities: dict[str, dict[str, Any]] = field(default_factory=dict)  # key -> identity


@dataclass
class QueryResult:
    """Result of one warm-state query (see ops.py verdict dicts)."""

    table: Path | None = None
    verdict: dict[str, Any] = field(default_factory=dict)
    out_state_archive: Path | None = None
    backend_identities: dict[str, dict[str, Any]] = field(default_factory=dict)
    resource_identities: dict[str, dict[str, Any]] = field(default_factory=dict)


class Engine(Protocol):
    manifest: EngineManifest

    def validate_inputs(self, config: EngineConfig, ctx: "RunContext") -> None:
        """Raise ConfigError with actionable message on bad input combinations."""
        ...

    def run(self, config: EngineConfig, ctx: "RunContext") -> RunResult:
        """Execute the full pipeline. MUST NOT parse argv or exit the process."""
        ...

    def query(self, mode: str, state_dir: Path, ctx: "RunContext", **kw: Any) -> QueryResult:
        """Handle one warm-state query mode. Only called for declared query_modes."""
        ...

    def preflight(self, ctx: "RunContext") -> list[str]:
        """Return list of missing native deps / external tools / reference data."""
        ...


__all__ = ["Engine", "EngineConfig", "QueryResult", "RunResult", "RunContext"]
