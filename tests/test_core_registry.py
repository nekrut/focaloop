"""Unit tests for focaloop.core registries and Phase-0 engine manifests.

Covers: built-in engine/backend registration, alias resolution, entry-point
loading (injected synthetic entry points), and manifest internal consistency
(RFC §9 contract tests).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import inspect
import sys

import pytest

from focaloop import data_assets as da
from focaloop.core import registry as reg
from focaloop.core.engine import QueryResult, RunResult
from focaloop.core.errors import UnknownBackendError, UnknownEngineError
from focaloop.core.manifest import EngineManifest

CANONICAL_ENGINES = {
    "expressionloop",
    "variationloop",
    "geneloop",
    "assemblyloop",
    "chromatinloop",
    "metaloop",
    "backfillloop",
}
EXPECTED_ALIASES = {"panexpr": "expressionloop", "malariavar": "variationloop"}


class _FakeEntryPoint:
    """Minimal stand-in for importlib.metadata.EntryPoint (group/name/load)."""

    def __init__(self, group: str, name: str, factory) -> None:
        self.group = group
        self.name = name
        self._factory = factory

    def load(self):
        return self._factory


class _ToyEngine:
    manifest = EngineManifest(name="toy", version="0.0.0", summary="toy", description="toy")


def test_builtin_engines_registered_with_aliases() -> None:
    assert set(reg.engines()) == CANONICAL_ENGINES
    assert reg.engine_aliases() == EXPECTED_ALIASES


def test_resolve_engine_canonical_and_alias() -> None:
    el = reg.resolve_engine("expressionloop")
    assert type(el).__name__ == "ExpressionLoopEngine"
    assert el.manifest.name == "expressionloop"
    # Legacy aliases resolve to the same engine class (RFC §10.1).
    assert type(reg.resolve_engine("panexpr")) is type(el)
    assert type(reg.resolve_engine("malariavar")) is type(reg.resolve_engine("variationloop"))


def test_resolve_engine_unknown_lists_registered() -> None:
    with pytest.raises(UnknownEngineError, match="expressionloop"):
        reg.resolve_engine("notanengine")


def test_resolve_backend_registered_and_unknown() -> None:
    b = reg.resolve_backend("de", "pydeseq2")
    assert b.name == "pydeseq2"
    with pytest.raises(UnknownBackendError, match="pydeseq2"):
        reg.resolve_backend("de", "nosuchbackend")
    with pytest.raises(UnknownBackendError):
        reg.resolve_backend("nosuchcategory", "pydeseq2")


def test_entry_point_loading_engine_and_backend() -> None:
    reg._reset_for_tests()
    try:
        eps = [
            _FakeEntryPoint("focaloop.engines", "toyengine", _ToyEngine),
            _FakeEntryPoint("focaloop.backends.de", "toyde", lambda: object()),
            _FakeEntryPoint("unrelated.group", "ignored", object),
        ]
        reg.load_entry_points(eps=eps)  # type: ignore[arg-type]
        assert isinstance(reg.resolve_engine("toyengine"), _ToyEngine)
        assert reg.resolve_backend("de", "toyde") is not None
        with pytest.raises(UnknownEngineError):
            reg.resolve_engine("ignored")
    finally:
        reg._reset_for_tests()


def test_builtin_loads_after_reset() -> None:
    reg._reset_for_tests()
    assert set(reg.engines()) == CANONICAL_ENGINES


def test_manifests_internally_consistent() -> None:
    """Contract check (RFC §9): backend defaults resolvable, asset keys known,
    capability maps keyed by name-or-alias, unique param names."""
    for name, factory in reg.engines().items():
        m = factory().manifest
        assert m.name == name
        known_names = {m.name, *m.aliases}
        assert set(m.state_requirements) <= known_names
        assert set(m.query_modes) <= known_names
        assert len({p.name for p in m.params}) == len(m.params)
        for binding in m.backends:
            assert binding.default in reg.backends(binding.category), (
                f"{name}: default backend {binding.default!r} unregistered "
                f"for category {binding.category!r}"
            )
        for req in m.resources:
            assert req.key in da.DATA_ASSETS, f"{name}: unknown asset {req.key!r}"
            spec = da.DATA_ASSETS[req.key]
            assert req.license == spec.license


def test_manifest_state_requirements_match_archive_checks() -> None:
    """Declarations must mirror archive.py._verify_required_engine_members."""
    el = reg.resolve_engine("expressionloop").manifest
    for archive_name in ("expressionloop", "panexpr"):
        reqs = el.state_requirements_for(archive_name)
        kinds = {r.member: r.kind for r in reqs}
        assert kinds["panexpr_state/target_counts.parquet"] == "parquet-table"
        assert kinds["catalog/"] == "prefix"

    vl = reg.resolve_engine("variationloop").manifest
    assert [r.member for r in vl.state_requirements_for("variationloop")] == ["variants.parquet"]
    assert {r.member for r in vl.state_requirements_for("malariavar")} == {
        "cohort/warm/samples.parquet",
        "cohort/warm/wsaf_u8.npy",
    }

    bf = reg.resolve_engine("backfillloop").manifest
    assert {r.member for r in bf.state_requirements_for("backfillloop")} == {
        "provenance.parquet",
        "sra_runs.parquet",
        "wave_telemetry.parquet",
    }


def test_manifest_query_modes_match_dispatch() -> None:
    """Declarations must mirror ops.py's per-engine query routing."""
    modes = {name: f().manifest.query_modes for name, f in reg.engines().items()}
    assert modes["geneloop"].get("geneloop") == ()
    assert set(modes["assemblyloop"]["assemblyloop"]) == {"auto", "curate", "decon", "gaps"}
    assert set(modes["metaloop"]["metaloop"]) == {
        "auto", "contrast", "meta_assoc", "diversity", "strain_sharing",
    }
    # Engines that reject one mode family on the warm path declare only the other.
    assert set(modes["expressionloop"]["expressionloop"]) == {"auto", "contrast"}
    assert set(modes["variationloop"]["variationloop"]) == {"auto", "fst"}
    assert set(modes["backfillloop"]["backfillloop"]) == {"auto", "backfill"}


def test_unmigrated_engine_stubs_raise() -> None:
    eng = reg.resolve_engine("expressionloop")
    with pytest.raises(NotImplementedError, match="migration"):
        eng.run({}, None)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        eng.preflight(None)  # type: ignore[arg-type]


def test_engineconfig_namespace() -> None:
    from focaloop.core.engine import EngineConfig

    cfg = EngineConfig({"de_backend": "pydeseq2", "threads": 4})
    assert cfg.de_backend == "pydeseq2"
    assert cfg["threads"] == 4
    cfg.new_flag = True
    assert cfg["new_flag"] is True
    assert "threads" in cfg and "absent" not in cfg
    with pytest.raises(AttributeError):
        cfg.missing
    with pytest.raises(KeyError):
        cfg["missing"]
    del cfg["new_flag"]
    assert "new_flag" not in cfg
    # param names colliding with dict methods must not be shadowed — the
    # reason EngineConfig is namespace- rather than dict-backed (RFC §4.3)
    cfg2 = EngineConfig({"items": "x", "get": 7})
    assert cfg2.items == "x" and cfg2.get == 7


def test_entry_point_loading_via_dist_info(tmp_path, monkeypatch) -> None:
    """Entry points actually discovered through importlib.metadata (RFC:
    'toy external package fixture' — a real dist-info on sys.path), including
    external engine manifest aliases and broken-plugin isolation."""
    toy = tmp_path / "toyext.py"
    toy.write_text(
        "from focaloop.core.manifest import EngineManifest\n"
        "class ToyEngine:\n"
        "    manifest = EngineManifest(\n"
        "        name='toyext', version='0.0.0',\n"
        "        summary='toy', description='toy',\n"
        "        aliases=('toyalias',),\n"
        "    )\n"
        "class ToyBackend:\n"
        "    name = 'toyde'\n"
        "    version = '0.0.0'\n"
    )
    dist = tmp_path / "toyext-0.0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: toyext\nVersion: 0.0.0\n")
    (dist / "entry_points.txt").write_text(
        "[focaloop.engines]\n"
        "toyext = toyext:ToyEngine\n"
        "brokenext = nonexistent_mod_xyz:BrokenEngine\n"
        "[focaloop.backends.de]\n"
        "toyde = toyext:ToyBackend\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    reg._reset_for_tests()
    try:
        assert type(reg.resolve_engine("toyext")).__name__ == "ToyEngine"
        assert type(reg.resolve_engine("toyalias")).__name__ == "ToyEngine"
        assert reg.engine_aliases()["toyalias"] == "toyext"
        assert type(reg.resolve_backend("de", "toyde")).__name__ == "ToyBackend"
        # Broken plugin must not break healthy engines and must fail only when resolved
        assert type(reg.resolve_engine("expressionloop")).__name__ == "ExpressionLoopEngine"
        with pytest.raises(ModuleNotFoundError):
            reg.resolve_engine("brokenext")
    finally:
        reg._reset_for_tests()
        sys.modules.pop("toyext", None)
        importlib.invalidate_caches()


def test_de_backend_contract_surface() -> None:
    """M1: DE contract matches production solver.py and chromatinloop diff_peaks.py."""
    from focaloop.backends import de as de_pkg
    from focaloop.backends.de import (
        CAP_SUPPORTS_COOKS_REPLACEMENT,
        CAP_SUPPORTS_DISPERSIONS,
        CAP_SUPPORTS_OFFSET_ZOOM,
        CAP_TERMINAL_ONLY,
        DEBackend,
        DECapabilities,
        DERESULT_REQUIRED_COLUMNS,
        DEResult,
        DesignSpec,
    )

    assert "DERESULT_REQUIRED_COLUMNS" in de_pkg.__all__
    assert DERESULT_REQUIRED_COLUMNS == (
        "gene",
        "base_mean",
        "log2fc",
        "lfc_se",
        "stat",
        "pvalue",
        "padj",
    )

    # Typed capabilities round-trip cleanly
    tier_a = DECapabilities(
        supports_dispersions=True,
        supports_offset_zoom=True,
        supports_cooks_replacement=True,
        terminal_only=False,
    )
    assert tier_a.is_tier_a is True
    assert DECapabilities.from_mapping(tier_a.to_dict()) == tier_a
    tier_b = DECapabilities.from_mapping({CAP_TERMINAL_ONLY: True})
    assert tier_b.is_tier_a is False
    assert tier_b.terminal_only is True
    assert DECapabilities.from_mapping({}).terminal_only is True
    assert {
        CAP_SUPPORTS_DISPERSIONS,
        CAP_SUPPORTS_OFFSET_ZOOM,
        CAP_SUPPORTS_COOKS_REPLACEMENT,
        CAP_TERMINAL_ONLY,
    } == set(tier_a.to_dict())

    # DEResult holds stateless diagnostic outputs
    res = DEResult(table=None)  # type: ignore[arg-type]
    assert res.size_factors is None
    assert res.dispersions is None
    assert res.replaced_counts is None
    assert res.backend_metadata == {}
    spec = DesignSpec(column="condition", contrast=("treated", "control"), covariates=("batch",))
    assert spec.contrast == ("treated", "control")

    # fit() includes meta, custom_sf, refit_cooks, cooks_filter
    fit_params = inspect.signature(DEBackend.fit).parameters
    assert list(fit_params)[:5] == ["self", "counts", "meta", "design", "ctx"]
    assert "custom_sf" in fit_params
    assert "refit_cooks" in fit_params
    assert "cooks_filter" in fit_params
    assert "samples x genes" in (DEBackend.fit.__doc__ or "")

    # refit_with_depth_offsets() is completely stateless
    refit_params = inspect.signature(DEBackend.refit_with_depth_offsets).parameters
    for required_param in (
        "zoomed_counts",
        "meta",
        "design",
        "genes",
        "depth_scale",
        "dispersions",
        "size_factors",
        "ctx",
        "counts_global",
    ):
        assert required_param in refit_params


def test_native_deps_namespaced_and_collision_free() -> None:
    """M6: zero colliding native_deps between distinct C sources, 23 unique keys total."""
    by_engine = {name: set(factory().manifest.native_deps) for name, factory in reg.engines().items()}
    assert by_engine["expressionloop"] & by_engine["variationloop"] == set()
    assert all(d.startswith("panexpr_") for d in by_engine["expressionloop"])
    assert all(d.startswith("malariavar_") for d in by_engine["variationloop"])

    # Only genuinely shared artifact across engines is assemblyloop_asm_hic_core
    for e1 in sorted(by_engine):
        for e2 in sorted(by_engine):
            if e1 >= e2:
                continue
            overlap = by_engine[e1] & by_engine[e2]
            if {e1, e2} == {"assemblyloop", "chromatinloop"}:
                assert overlap == {"assemblyloop_asm_hic_core"}
            else:
                assert overlap == set(), f"unexpected native_deps overlap between {e1} and {e2}: {overlap}"

    all_deps = set().union(*by_engine.values())
    assert len(all_deps) == 23


def test_registry_programmatic_precedence_alias_cleanup_validation_and_threads() -> None:
    """M7: programmatic registrations survive lazy init, stale aliases cleaned, validation & RLock."""

    class _CustomExpr:
        manifest = EngineManifest(
            name="expressionloop", version="9.9.9", summary="custom", description="custom"
        )

    class _CustomPanExpr:
        manifest = EngineManifest(
            name="panexpr", version="9.9.9", summary="standalone", description="standalone"
        )

    class _CustomDE:
        name = "pydeseq2"
        version = "custom-9.9.9"

    reg._reset_for_tests()
    try:
        # Validation: empty names and self-aliases rejected
        with pytest.raises(ValueError, match="non-empty"):
            reg.register_engine("", _ToyEngine)
        with pytest.raises(ValueError, match="non-empty"):
            reg.register_engine("   ", _ToyEngine)
        with pytest.raises(ValueError, match="non-empty"):
            reg.register_engine("goodeng", _ToyEngine, aliases=("",))
        with pytest.raises(ValueError, match="itself as an alias"):
            reg.register_engine("selfeng", _ToyEngine, aliases=("selfeng",))
        with pytest.raises(ValueError, match="non-empty"):
            reg.register_backend("", "foo", object)
        with pytest.raises(ValueError, match="non-empty"):
            reg.register_backend("de", "  ", object)

        # Programmatic registrations BEFORE lazy init must not be overwritten by built-ins
        reg.register_engine("expressionloop", _CustomExpr)
        reg.register_backend("de", "pydeseq2", _CustomDE)
        assert isinstance(reg.resolve_engine("expressionloop"), _CustomExpr)
        assert isinstance(reg.resolve_engine("panexpr"), _CustomExpr)
        assert isinstance(reg.resolve_backend("de", "pydeseq2"), _CustomDE)
        # Other built-ins still loaded alongside
        assert set(reg.engines()) == CANONICAL_ENGINES

        # Registering a canonical engine under a former alias cleans up _ENGINE_ALIASES
        assert "panexpr" in reg.engine_aliases()
        reg.register_engine("panexpr", _CustomPanExpr)
        assert "panexpr" not in reg.engine_aliases()
        assert isinstance(reg.resolve_engine("panexpr"), _CustomPanExpr)
    finally:
        reg._reset_for_tests()

    # Thread safety: concurrent cold initialization resolves consistently
    reg._reset_for_tests()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: set(reg.engines()), range(16)))
    assert all(r == CANONICAL_ENGINES for r in results)


def test_manifest_immutability_result_identities_and_nc_license_detection() -> None:
    """M7 + minors: MappingProxyType manifest immutability, QueryResult/RunResult identities, NC license check."""
    from focaloop.engines._base import _is_redistribution_restricted

    raw_qm = {"toy": ("auto",)}
    raw_sr = {"toy": ()}
    m = EngineManifest(
        name="toy",
        version="0.1.0",
        summary="toy",
        description="toy",
        state_requirements=raw_sr,
        query_modes=raw_qm,
    )
    # Mutating caller's input dicts must not mutate the manifest
    raw_qm["toy"] = ("mutated",)
    raw_sr["extra"] = ()
    assert m.query_modes["toy"] == ("auto",)
    assert "extra" not in m.state_requirements
    # Direct item assignment on manifest maps must raise TypeError
    with pytest.raises(TypeError):
        m.query_modes["toy"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        m.state_requirements["toy"] = ()  # type: ignore[index]

    # QueryResult and RunResult carry structured identity dicts
    qr = QueryResult()
    rr = RunResult()
    assert qr.backend_identities == {}
    assert qr.resource_identities == {}
    assert rr.backend_identities == {}
    assert rr.resource_identities == {}

    # Case-insensitive NC / academic license detection
    assert _is_redistribution_restricted("CC-BY-NC-4.0") is True
    assert _is_redistribution_restricted("cc-by-nc-sa-4.0") is True
    assert _is_redistribution_restricted("Academic/Non-Commercial Attribution (VFDB)") is True
    assert _is_redistribution_restricted("noncommercial research only") is True
    assert _is_redistribution_restricted("Public Domain / CC0-1.0 (NCBI RefSeq)") is False
    assert _is_redistribution_restricted("CC-BY-4.0 (SILVA 138.2)") is False
    assert _is_redistribution_restricted("Apache-2.0 (PlasmidFinder) + Public Domain (INSDC)") is False
