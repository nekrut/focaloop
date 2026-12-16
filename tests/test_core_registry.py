"""Unit tests for focaloop.core registries and Phase-0 engine manifests.

Covers: built-in engine/backend registration, alias resolution, entry-point
loading (injected synthetic entry points), and manifest internal consistency
(RFC §9 contract tests).
"""

from __future__ import annotations

import pytest

from focaloop import data_assets as da
from focaloop.core import registry as reg
from focaloop.core.errors import UnknownBackendError, UnknownEngineError
from focaloop.core.manifest import EngineManifest

CANONICAL_ENGINES = {
    "expressionloop",
    "variationloop",
    "geneloop",
    "assemblyloop",
    "chromatinloop",
    "metaloop",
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
        assert "toyengine" in reg._ENGINES
        assert "toyde" in reg._BACKENDS["de"]
        assert "ignored" not in reg._ENGINES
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
    'toy external package fixture' — a real dist-info on sys.path)."""
    import importlib
    import sys

    toy = tmp_path / "toyext.py"
    toy.write_text(
        "from focaloop.core.manifest import EngineManifest\n"
        "class ToyEngine:\n"
        "    manifest = EngineManifest(name='toyext', version='0.0.0',"
        " summary='toy', description='toy')\n"
        "class ToyBackend:\n"
        "    name = 'toyde'\n"
        "    version = '0.0.0'\n"
    )
    dist = tmp_path / "toyext-0.0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: toyext\nVersion: 0.0.0\n")
    (dist / "entry_points.txt").write_text(
        "[focaloop.engines]\ntoyext = toyext:ToyEngine\n"
        "[focaloop.backends.de]\ntoyde = toyext:ToyBackend\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    reg._reset_for_tests()
    try:
        assert type(reg.resolve_engine("toyext")).__name__ == "ToyEngine"
        assert type(reg.resolve_backend("de", "toyde")).__name__ == "ToyBackend"
    finally:
        reg._reset_for_tests()
