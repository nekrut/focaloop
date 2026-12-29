"""ChromatinLoop engine declaration (Phase 0).

Query rejects ``fst`` (see ``run_warm_engine_query``). Consumes the shared
``asm_hic_core`` artifact plus its own ``chrom_core`` executable. The DE binding
covers its differential-peaks stats (PyDESeq2 today, RFC §4.5.2).
"""

from __future__ import annotations

from ... import __version__
from ...core.manifest import BackendBinding, EngineManifest
from .._base import UnmigratedEngine


class ChromatinLoopEngine(UnmigratedEngine):
    manifest = EngineManifest(
        name="chromatinloop",
        version=__version__,
        summary="unified 1D (ATAC/ChIP/CUT&RUN) and 3D (Hi-C) zero-BAM chromatin engine",
        description=(
            "Zero-BAM chromatin loop: streamed-interval peak calling for 1D assays "
            "(ATAC/ChIP/CUT&RUN) and Hi-C contact analysis, with differential "
            "peaks via the DE backend category."
        ),
        params=(),
        state_requirements={"chromatinloop": ()},
        query_modes={"chromatinloop": ("auto", "contrast")},
        native_deps=("assemblyloop_asm_hic_core", "chromatinloop_chrom_core"),
        backends=(
            BackendBinding(category="de", param="de-backend", default="pydeseq2"),
        ),
        resources=(),
        aliases=(),
    )
