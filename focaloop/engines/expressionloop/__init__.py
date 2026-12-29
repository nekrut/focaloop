"""ExpressionLoop engine declaration (Phase 0).

State requirements mirror ``archive.py._verify_required_engine_members`` for
``panexpr``/``expressionloop`` verbatim: ``catalog/`` prefix +
``panexpr_state/target_counts.parquet``. Query modes reject ``fst`` (see
``run_warm_engine_query``). ``panexpr`` is a confirmed legacy alias (RFC §10.1).
"""

from __future__ import annotations

from ... import __version__
from ...core.manifest import BackendBinding, EngineManifest, StateRequirement
from .._base import UnmigratedEngine

_EXPR_STATE_REQS = (
    StateRequirement("panexpr_state/target_counts.parquet", kind="parquet-table"),
    StateRequirement("catalog/", kind="prefix"),
)

_EXPR_QUERY_MODES = ("auto", "contrast")

_EXPR_NATIVE_DEPS = (
    "panexpr_fast_c",
    "panexpr_island_pc",
    "panexpr_ust",
    "panexpr_sam_unordered",
    "panexpr_dothash",
    "panexpr_prep_expr_unitigs",
    "panexpr_expr_sam_ec_v2",
)


class ExpressionLoopEngine(UnmigratedEngine):
    manifest = EngineManifest(
        name="expressionloop",
        version=__version__,
        summary="adaptive RNA-seq differential gene and isoform expression",
        description=(
            "Adaptive RNA-seq differential expression loop: byte-budgeted streaming "
            "with empirical aligner selection (Stage-1 tournament), wave-based "
            "adaptive stopping, and differential expression via a pluggable DE "
            "backend (default: PyDESeq2)."
        ),
        params=(),  # ported from cli.py verbatim during migration (RFC §5 step 3)
        state_requirements={
            "expressionloop": _EXPR_STATE_REQS,
            "panexpr": _EXPR_STATE_REQS,
        },
        query_modes={
            "expressionloop": _EXPR_QUERY_MODES,
            "panexpr": _EXPR_QUERY_MODES,
        },
        native_deps=_EXPR_NATIVE_DEPS,
        backends=(
            BackendBinding(category="de", param="de-backend", default="pydeseq2"),
        ),
        resources=(),
        aliases=("panexpr",),
    )
