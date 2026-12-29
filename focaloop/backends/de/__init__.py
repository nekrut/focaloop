"""Differential-expression backend category (RFC §4.5.3).

Two capability tiers: Tier A supplies dispersions + offset-aware zoom refits
(full engine integration); Tier B declares ``terminal_only`` and forces
full-depth mode at CLI validation time.
"""

from .contract import (
    CAP_SUPPORTS_COOKS_REPLACEMENT,
    CAP_SUPPORTS_DISPERSIONS,
    CAP_SUPPORTS_OFFSET_ZOOM,
    CAP_TERMINAL_ONLY,
    DEBackend,
    DECapabilities,
    DERESULT_REQUIRED_COLUMNS,
    DEResult,
    DesignSpec,
)

__all__ = [
    "CAP_SUPPORTS_COOKS_REPLACEMENT",
    "CAP_SUPPORTS_DISPERSIONS",
    "CAP_SUPPORTS_OFFSET_ZOOM",
    "CAP_TERMINAL_ONLY",
    "DEBackend",
    "DECapabilities",
    "DERESULT_REQUIRED_COLUMNS",
    "DEResult",
    "DesignSpec",
]
