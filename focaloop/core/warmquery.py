"""WarmQueryHelper: shared warm-state query machinery (RFC §4.7).

Phase 0 skeleton: the real implementation lands in Phase 1, when
``ops.py``'s shared ``run_warm_engine_query`` logic moves here and each
engine's ``query()`` delegates to it with its engine-specific parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .context import RunContext


class WarmQueryHelper:
    """Shared zero-new-byte warm query over an extracted state directory.

    Phase 1 will port the common ledger/contrast/report bookkeeping from
    ``focaloop.galaxy_runners.run_warm_engine_query``; engines keep their own
    mode-specific record semantics.
    """

    def run(self, state_dir: Path, meta: dict[str, Any], ctx: RunContext, **kw: Any) -> dict[str, Any]:
        raise NotImplementedError(
            "WarmQueryHelper lands in Phase 1 (port of run_warm_engine_query); "
            "existing ops.py dispatch is unchanged until then."
        )
