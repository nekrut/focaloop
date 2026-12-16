"""RunContext: per-invocation services bundle (RFC §4.4).

Constructor injection is the point: engines receive services rather than
importing singletons, which is what makes backend substitution and testing
possible.

Phase 0 note: several services declared in the RFC do not exist as types yet
(holdout planner, reference resolver, telemetry/report wrappers, byte budget).
They are declared here as ``Any``-typed slots with the phase in which they
arrive, so the context shape is stable while implementations land.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from ..state import FocaloopStateStore
    from ..data_assets import DataAssetResolver


@dataclass
class RunContext:
    workdir: Path

    # Existing services (concrete types land as engines migrate)
    state_store: "FocaloopStateStore | None" = None
    data_assets: "DataAssetResolver | None" = None   # extended resolver, §4.5.4 (Phase 0)

    # Future services — typed slots, implementations arrive in later phases
    native: Any = None            # NativeCache wrapper — existing _native_cache.py
    holdouts: Any = None          # HoldoutPlanner — extracted holdout partitioning
    references: Any = None        # ReferenceResolver — unified NCBI/CVMFS resolution
    telemetry: Any = None         # TelemetryWriter — telemetry table helpers
    report: Any = None            # ReportBuilder — HTML report helpers
    byte_budget: Any = None       # ByteBudget — streaming layer, §4.6 (Phase 1)

    threads: int = 1
    log: logging.Logger = field(default_factory=lambda: logging.getLogger("focaloop"))
