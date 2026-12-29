"""DE backend contract (RFC §4.5.3).

DE is not a fit-once-at-the-end seam: ExpressionLoop uses per-gene dispersion
and boundary uncertainty inside the adaptive loop, and Stage-5 Zoom refits
zoomed genes with Pass-1 dispersions, per-sample depth offsets, and Cook's
outlier replacement parity (see ``focaloop/panexpr/solver.py``). ChromatinLoop
likewise fits PyDESeq2 on ``samples x features`` count matrices with optional
custom size factors (spike-in / library depth) and ``refit_cooks=False`` (see
``focaloop/chromatinloop/diff_peaks.py``).

- Tier A (full integration): declares ``DECapabilities(supports_dispersions=True,
  supports_offset_zoom=True, supports_cooks_replacement=..., terminal_only=False)``
  and implements stateless ``dispersions()`` and ``refit_with_depth_offsets()``.
- Tier B (terminal-only fit): declares ``DECapabilities(terminal_only=True)``;
  the engine enforces ``adaptive_stop=False`` and disables Stage-5 zoom at CLI
  validation time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from ..base import Backend

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd
    from ...core.context import RunContext

# Required DEResult.table columns — downstream reporting, holdout concordance,
# and the query ledger must stay backend-agnostic.
DERESULT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "gene",
    "base_mean",
    "log2fc",
    "lfc_se",
    "stat",
    "pvalue",
    "padj",
)

# Typed capability flag keys for DEBackend.capabilities()
CAP_SUPPORTS_DISPERSIONS = "supports_dispersions"
CAP_SUPPORTS_OFFSET_ZOOM = "supports_offset_zoom"
CAP_SUPPORTS_COOKS_REPLACEMENT = "supports_cooks_replacement"
CAP_TERMINAL_ONLY = "terminal_only"


@dataclass(frozen=True)
class DECapabilities:
    """Typed capability declaration for a DE backend (Tier A vs Tier B)."""

    supports_dispersions: bool = False
    supports_offset_zoom: bool = False
    supports_cooks_replacement: bool = False
    terminal_only: bool = True

    @property
    def is_tier_a(self) -> bool:
        return (
            not self.terminal_only
            and self.supports_dispersions
            and self.supports_offset_zoom
        )

    def to_dict(self) -> dict[str, bool]:
        return {
            CAP_SUPPORTS_DISPERSIONS: self.supports_dispersions,
            CAP_SUPPORTS_OFFSET_ZOOM: self.supports_offset_zoom,
            CAP_SUPPORTS_COOKS_REPLACEMENT: self.supports_cooks_replacement,
            CAP_TERMINAL_ONLY: self.terminal_only,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> DECapabilities:
        supports_disp = bool(raw.get(CAP_SUPPORTS_DISPERSIONS, False))
        supports_zoom = bool(raw.get(CAP_SUPPORTS_OFFSET_ZOOM, False))
        supports_cooks = bool(raw.get(CAP_SUPPORTS_COOKS_REPLACEMENT, False))
        default_terminal = not (supports_disp and supports_zoom)
        return cls(
            supports_dispersions=supports_disp,
            supports_offset_zoom=supports_zoom,
            supports_cooks_replacement=supports_cooks,
            terminal_only=bool(raw.get(CAP_TERMINAL_ONLY, default_terminal)),
        )


@dataclass(frozen=True)
class DesignSpec:
    """Typed additive design: contrast column, (numerator, denominator), covariates."""

    column: str
    contrast: tuple[str, str]           # (numerator level, denominator level)
    covariates: tuple[str, ...] = ()


@dataclass
class DEResult:
    """Backend-agnostic DE fit output plus optional Tier-A diagnostic artifacts.

    ``table`` MUST carry ``DERESULT_REQUIRED_COLUMNS`` (one row per gene or
    genomic feature). Tier-A backends also populate ``size_factors`` (indexed by
    sample), ``dispersions`` (indexed by gene/feature), and ``replaced_counts``
    (``samples x genes`` matrix after Cook's outlier replacement/zeroing,
    matching ``solver.run_pydeseq2(..., return_replaced_counts=True)``) so wave
    stopping and Stage-5 zoom refits require zero hidden mutable backend state.
    """

    table: "pd.DataFrame"
    backend_metadata: dict[str, Any] = field(default_factory=dict)  # dispersion method, fit type, versions
    size_factors: "pd.Series | None" = None
    dispersions: "pd.Series | None" = None
    replaced_counts: "pd.DataFrame | None" = None


class DEBackend(Backend, Protocol):
    """DE backend: generic Backend surface + stateless fit/refit calls.

    Implementations expose capability flags via ``capabilities()`` using
    ``DECapabilities.to_dict()`` (parsed via ``DECapabilities.from_mapping()``).
    A Tier-B backend declaring ``terminal_only=True`` only needs ``fit()``.
    """

    def fit(
        self,
        counts: "pd.DataFrame",
        meta: "pd.DataFrame",
        design: DesignSpec,
        ctx: "RunContext",
        *,
        custom_sf: "pd.Series | None" = None,
        refit_cooks: bool = True,
        cooks_filter: bool = True,
    ) -> DEResult:
        """Fit DE model on a ``samples x genes`` (or ``samples x features``) count matrix.

        Parameters
        ----------
        counts:
            ``samples x genes`` count DataFrame (rows indexed by sample ID,
            columns by gene/group/peak ID), matching ``panexpr/solver.py`` and
            ``chromatinloop/diff_peaks.py``.
        meta:
            Sample metadata DataFrame indexed by sample ID containing
            ``design.column`` and any ``design.covariates``.
        design:
            Typed additive design and two-level contrast specification.
        ctx:
            Per-invocation ``RunContext``.
        custom_sf:
            Optional per-sample library/spike-in size factors indexed by sample
            (used by ChromatinLoop spike-in and library-depth normalization).
        refit_cooks:
            Whether to perform DESeq2-style Cook's outlier replacement when
            replicates permit (``True`` for ExpressionLoop, ``False`` for
            ChromatinLoop).
        cooks_filter:
            Whether to mask Cook's outlier p-values during multiple testing.
        """
        ...

    # Tier-A only (terminal-only backends need not implement these):
    def dispersions(
        self,
        counts: "pd.DataFrame",
        meta: "pd.DataFrame",
        design: DesignSpec,
        ctx: "RunContext",
        *,
        custom_sf: "pd.Series | None" = None,
    ) -> "pd.Series":
        """Stateless per-gene dispersion estimation for adaptive wave stopping.

        ``counts`` is oriented ``samples x genes``. Callers that already invoked
        ``fit()`` should reuse ``DEResult.dispersions`` rather than refitting.
        """
        ...

    def refit_with_depth_offsets(
        self,
        zoomed_counts: "pd.DataFrame",
        meta: "pd.DataFrame",
        design: DesignSpec,
        genes: Sequence[str],
        depth_scale: "pd.Series | pd.DataFrame",
        dispersions: "pd.Series",
        size_factors: "pd.Series",
        ctx: "RunContext",
        *,
        counts_global: "pd.DataFrame | None" = None,
    ) -> DEResult:
        """Stateless Stage-5 zoom refit with Pass-1 dispersions and depth offsets.

        All state is passed explicitly so one backend instance is safe across
        multi-contrast warm queries without mutable instance attributes.

        Parameters
        ----------
        zoomed_counts:
            ``samples x genes`` combined (global + zoom) count matrix covering
            at least ``genes``.
        meta:
            Sample metadata DataFrame indexed by sample ID.
        design:
            Typed additive design and contrast specification.
        genes:
            Ordered gene/feature IDs to refit.
        depth_scale:
            Per-sample depth scaling factor ``global_bytes_s / (global_bytes_s +
            zoom_bytes_s)`` as a ``pd.Series`` indexed by sample (giving per-sample
            log-offset ``log(size_factors[s] / depth_scale[s])``), or a
            ``samples x genes`` ``pd.DataFrame`` where per-(sample, gene) depth
            offsets apply.
        dispersions:
            Pass-1 per-gene NB dispersion estimates indexed by gene/feature.
        size_factors:
            Pass-1 per-sample size factors indexed by sample.
        ctx:
            Per-invocation ``RunContext``.
        counts_global:
            Optional ``samples x genes`` global count matrix if the backend
            needs global background context alongside ``zoomed_counts``.
        """
        ...
