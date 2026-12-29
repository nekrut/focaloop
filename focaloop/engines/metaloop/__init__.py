"""MetaLoop engine declaration (Phase 0).

The asset-heavy engine: all 13 ``metaloop/*`` DATA_ASSETS entries are declared
as ResourceRequirements via ``resources_for_group`` (SILVA/UNITE/ITSoneDB
taxonomy panels, CARD-ARGNorm AMR, VFDB, MetaPhlAn markers, GTDB bridge,
BUSCO SCG, plasmid replicons, host-depletion sketch). Query modes normalize
``auto``/``contrast``→``meta_assoc`` inside ``run_warm_engine_query``.
"""

from __future__ import annotations

from ... import __version__
from ...core.manifest import BackendBinding, EngineManifest
from .._base import UnmigratedEngine, resources_for_group


class MetaLoopEngine(UnmigratedEngine):
    manifest = EngineManifest(
        name="metaloop",
        version=__version__,
        summary="unified streaming amplicon, shotgun metagenomics, and MAG engine",
        description=(
            "Streaming metagenomics loop: amplicon/shotgun profiling against "
            "external reference panels, MAG reconstruction, and association "
            "testing via a pluggable association backend (default: MaAsLin-style "
            "statsmodels)."
        ),
        params=(),
        state_requirements={"metaloop": ()},
        query_modes={
            "metaloop": ("auto", "contrast", "meta_assoc", "diversity", "strain_sharing"),
        },
        native_deps=("metaloop_libmeta_core", "metaloop_meta_depth_stream"),
        backends=(
            BackendBinding(category="association", param="association-backend", default="maaslin3"),
        ),
        resources=resources_for_group("metaloop", kind="reference-panel"),
        aliases=(),
    )
