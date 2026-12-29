"""VariationLoop engine declaration (Phase 0).

State requirements mirror ``archive.py._verify_required_engine_members``:
``variationloop`` archives need ``variants.parquet``; ``malariavar`` archives
(cohort-built via the pf3d7 path) need ``cohort/warm/samples.parquet`` +
``cohort/warm/wsaf_u8.npy``. Both reject ``contrast`` query mode (population
genetics engines; see ``run_warm_engine_query``). ``malariavar`` is a confirmed
legacy alias (RFC §10.1).
"""

from __future__ import annotations

from ... import __version__
from ...core.manifest import EngineManifest, StateRequirement
from .._base import UnmigratedEngine

_VAR_STATE_REQS = (
    StateRequirement("variants.parquet", kind="parquet-table"),
)

_MAL_STATE_REQS = (
    StateRequirement("cohort/warm/samples.parquet", kind="parquet-table"),
    StateRequirement("cohort/warm/wsaf_u8.npy", kind="file"),
)

_VAR_QUERY_MODES = ("auto", "fst")

_VAR_NATIVE_DEPS = (
    "malariavar_libpla_sieve",
    "malariavar_libdothash",
    "malariavar_libisland_pc",
    "malariavar_libust",
    "malariavar_varloop_core",
    "malariavar_prep_unitigs_filt_adapt",
    "malariavar_logan_var_pileup",
)


class VariationLoopEngine(UnmigratedEngine):
    manifest = EngineManifest(
        name="variationloop",
        version=__version__,
        summary="organism-agnostic variant calling from FASTQ, BAM, CRAM, or Logan unitigs",
        description=(
            "Adaptive population-genetics loop: variant calling and allele-frequency "
            "inference from streamed reads or Logan unitigs, with haploid/diploid "
            "calling models and a pf3d7 surveillance path (malariavar modules)."
        ),
        params=(),
        state_requirements={
            "variationloop": _VAR_STATE_REQS,
            "malariavar": _MAL_STATE_REQS,
        },
        query_modes={
            "variationloop": _VAR_QUERY_MODES,
            "malariavar": _VAR_QUERY_MODES,
        },
        native_deps=_VAR_NATIVE_DEPS,
        backends=(),
        resources=(),
        aliases=("malariavar",),
    )
