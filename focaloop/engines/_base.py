"""Shared scaffolding for built-in engine declarations (Phase 0)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, ClassVar

from ..core.engine import EngineConfig, QueryResult, RunContext, RunResult
from ..core.manifest import EngineManifest, ResourceRequirement
from ..data_assets import DATA_ASSETS, DATA_BUNDLE_VERSION, asset_resource_param

_NC_LICENSE_RE = re.compile(
    r"(?:non[- ]?commercial|academic|cc-by-nc|by-nc|(?<![a-z0-9])nc(?![a-z0-9]))",
    re.IGNORECASE,
)


def _is_redistribution_restricted(license_text: str) -> bool:
    """Return True if a license string denotes NC or academic-only restrictions."""
    return bool(_NC_LICENSE_RE.search(license_text or ""))


class UnmigratedEngine:
    """Phase-0 engine shell: manifest declared; pipeline not yet migrated.

    Methods raise until the engine's migration phase lands (RFC §5, §8).
    Existing ``focaloop/runners_*.py`` code paths remain the live dispatch.
    """

    manifest: ClassVar[EngineManifest]

    def _unmigrated(self, method: str) -> None:
        raise NotImplementedError(
            f"{self.manifest.name}.{method}() lands during this engine's migration "
            f"phase (RFC §8); existing runners remain the live code path."
        )

    def validate_inputs(self, config: EngineConfig, ctx: RunContext) -> None:
        self._unmigrated("validate_inputs")

    def run(self, config: EngineConfig, ctx: RunContext) -> RunResult:
        self._unmigrated("run")

    def query(self, mode: str, state_dir: Path, ctx: RunContext, **kw: Any) -> QueryResult:
        self._unmigrated("query")

    def preflight(self, ctx: RunContext) -> list[str]:
        self._unmigrated("preflight")


def resources_for_group(group: str, *, kind: str) -> tuple[ResourceRequirement, ...]:
    """Declare one ResourceRequirement per DATA_ASSETS entry in ``group``.

    Derived from the registry rather than hand-copied so declarations cannot
    drift from DATA_ASSETS/DATA_LICENSES.md. ``default_release`` pins the data
    bundle version; assets carry user-facing override params named
    ``--resource-<stem>`` where ``stem`` is the filename base (dashes for
    underscores).
    """
    reqs: list[ResourceRequirement] = []
    for key in sorted(DATA_ASSETS):
        spec = DATA_ASSETS[key]
        if spec.group != group:
            continue
        reqs.append(
            ResourceRequirement(
                key=spec.key,
                kind=kind,
                param=asset_resource_param(spec),
                default_release=DATA_BUNDLE_VERSION,
                license=spec.license,
                redistribution_restricted=_is_redistribution_restricted(spec.license),
            )
        )
    return tuple(reqs)
