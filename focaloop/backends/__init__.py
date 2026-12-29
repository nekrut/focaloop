"""Substitutable component backends (RFC §4.5).

Built-in backend registrations happen at import time here. Phase 0 ships only
the contracts and placeholder registrations for the declared defaults
(``pydeseq2``, ``maaslin3``); real implementations are extracted from engine
code during each engine's migration.
"""

from __future__ import annotations

from ..core.registry import register_backend
from .base import Availability, Backend, UnavailableBackend

__all__ = ["Availability", "Backend", "UnavailableBackend"]

# Placeholder registrations for declared engine defaults so manifests are
# internally consistent in Phase 0 (contract tests can resolve them).
# Real implementations land in Phase 2+ (see RFC §5 step 4 and Phase 4).
register_backend("de", "pydeseq2", lambda: UnavailableBackend("de", "pydeseq2"), overwrite=False)
register_backend("association", "maaslin3", lambda: UnavailableBackend("association", "maaslin3"), overwrite=False)
