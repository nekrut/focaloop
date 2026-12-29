"""BackfillLoop engine declaration (Phase 0).

Declares BackfillLoop's archive requirements (matching ``archive.py``) and
warm query modes (matching ``ops.py``). Uses the external MIT-licensed
``squint`` Rust binary rather than an in-tree C shared library.
"""

from __future__ import annotations

from ... import __version__
from ...core.manifest import EngineManifest, StateRequirement
from .._base import UnmigratedEngine


class BackfillLoopEngine(UnmigratedEngine):
    manifest = EngineManifest(
        name="backfillloop",
        version=__version__,
        summary="closed-loop RNA-seq Dark Exome backfilling powered by SQUINT",
        description=(
            "Five-stage closed-loop RNA-seq Dark Exome backfilling engine using "
            "live ENA tissue/sex discovery, bandit wave scheduling, three-tier "
            "SRA quarantine, SQUINT v0.2.5 consensus polishing, and Good-Turing "
            "adaptive stopping."
        ),
        params=(),
        state_requirements={
            "backfillloop": (
                StateRequirement("provenance.parquet", "parquet-table"),
                StateRequirement("sra_runs.parquet", "parquet-table"),
                StateRequirement("wave_telemetry.parquet", "parquet-table"),
            ),
        },
        query_modes={"backfillloop": ("auto", "backfill")},
        native_deps=(),
        backends=(),
        resources=(),
        aliases=(),
    )
