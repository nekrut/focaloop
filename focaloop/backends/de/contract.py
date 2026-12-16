"""DE backend contract (RFC §4.5.3).

DE is not a fit-once-at-the-end seam: ExpressionLoop uses per-gene dispersion
and boundary uncertainty inside the adaptive loop, and Stage-5 Zoom refits
zoomed genes with Pass-1 dispersions + per-gene depth offsets.

- Tier A (full integration): implements ``dispersions()`` and
  ``refit_with_depth_offsets()``.
- Tier B (terminal-only fit): declares ``capabilities()["terminal_only"]=True``;
  the engine enforces ``adaptive_stop=False`` and disables Stage-5 zoom at CLI
  validation time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from ..base import Backend

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd
    from ...core.context import RunContext

# Required DEResult.table columns — downstream reporting, holdout concordance,
# and the query ledger must stay backend-agnostic.
DERESULT_REQUIRED_COLUMNS: tuple[str, ...] = ("gene", "log2fc", "lfc_se", "stat", "pvalue", "padj")


@dataclass(frozen=True)
class DesignSpec:
    """Typed design: column, contrast, covariates."""

    column: str
    contrast: tuple[str, str]           # (numerator level, denominator level)
    covariates: tuple[str, ...] = ()


@dataclass
class DEResult:
    table: "pd.DataFrame"               # MUST carry DERESULT_REQUIRED_COLUMNS
    backend_metadata: dict[str, Any] = field(default_factory=dict)  # dispersion method, fit type, versions


class DEBackend(Backend, Protocol):
    """DE backend: generic Backend surface + category-specific fit/refit calls.

    ``capabilities()["terminal_only"]=True`` marks a Tier-B backend that only
    implements ``fit`` (Tier-A methods may then be absent)."""

    def fit(self, counts: "pd.DataFrame", design: DesignSpec, ctx: "RunContext") -> DEResult:
        """Fit DE model on a genes x samples integer count matrix."""
        ...

    # Tier-A only (terminal-only backends need not implement these):
    def dispersions(self, ctx: "RunContext") -> "pd.Series":
        """Per-gene dispersion estimates used by wave stopping."""
        ...

    def refit_with_depth_offsets(
        self, genes: list[str], offsets: "pd.Series", ctx: "RunContext"
    ) -> DEResult:
        """Zoom refit: Pass-1 dispersions + per-gene log(zoom/global depth)
        offsets + Cook's outlier replacement parity."""
        ...
