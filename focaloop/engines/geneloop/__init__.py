"""GeneLoop engine declaration (Phase 0).

Query is explicitly unsupported — ``ops.py`` rejects ``geneloop`` state bundles
with a message explaining they store annotation telemetry. Declared here as
empty ``query_modes`` so the rejection becomes declarative (RFC §4.7).
"""

from __future__ import annotations

from ... import __version__
from ...core.manifest import EngineManifest
from .._base import UnmigratedEngine


class GeneLoopEngine(UnmigratedEngine):
    manifest = EngineManifest(
        name="geneloop",
        version=__version__,
        summary="adaptive eukaryotic structural genome annotation",
        description=(
            "Adaptive eukaryotic structural genome annotation loop: ab-initio gene "
            "prediction conditioned on streamed transcript/protein evidence, with "
            "clade-specific Tiberius weight packs."
        ),
        params=(),
        state_requirements={"geneloop": ()},
        query_modes={"geneloop": ()},
        native_deps=("geneloop_glcore", "geneloop_orf_scout"),
        backends=(),
        resources=(),
        aliases=(),
    )
