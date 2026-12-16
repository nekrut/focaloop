"""Differential-expression backend category (RFC §4.5.3).

Two capability tiers: Tier A supplies dispersions + offset-aware zoom refits
(full engine integration); Tier B declares ``terminal_only`` and forces
full-depth mode at CLI validation time.
"""

from .contract import DEBackend, DEResult, DesignSpec

__all__ = ["DEBackend", "DEResult", "DesignSpec"]
