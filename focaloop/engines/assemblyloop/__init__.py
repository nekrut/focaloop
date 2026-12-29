"""AssemblyLoop engine declaration (Phase 0).

Query modes map to ``_normalize_assemblyloop_query`` domains: ``curate``→agp,
``decon``, ``gaps`` (``auto`` defaults to agp:summary). ``asm_hic_core`` is
shared with ChromatinLoop (built once by scripts/build_native.py).
"""

from __future__ import annotations

from ... import __version__
from ...core.manifest import EngineManifest
from .._base import UnmigratedEngine, resources_for_group


class AssemblyLoopEngine(UnmigratedEngine):
    manifest = EngineManifest(
        name="assemblyloop",
        version=__version__,
        summary="adaptive closed-loop genome assembly (HiFi/ONT + wave Hi-C + UL-ONT zoom)",
        description=(
            "Adaptive closed-loop genome assembly: hifiasm contigging, wave-based "
            "Hi-C/Logan trio phasing, UL-ONT zoom gap closing (minimap2+seqkit), "
            "and contaminant decontamination with AGP curation."
        ),
        params=(),
        state_requirements={"assemblyloop": ()},
        query_modes={"assemblyloop": ("auto", "curate", "decon", "gaps")},
        native_deps=(
            "assemblyloop_asm_hic_core",
            "assemblyloop_asm_trim_core",
            "assemblyloop_asm_decon_core",
            "assemblyloop_asm_logan_yak_core",
        ),
        backends=(),
        resources=resources_for_group("assemblyloop", kind="marker-sketch"),
        aliases=(),
    )
