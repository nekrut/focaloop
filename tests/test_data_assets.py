"""Unit tests for external reference data asset resolution, SHA-256 verification, and `focaloop fetch-data`."""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pytest

from focaloop import data_assets as da
from focaloop.cli import main as cli_main


def _make_tar_zst(dest: Path, members: list[tuple[str, bytes, int | None]]) -> Path:
    """Create a .tar.zst archive with arbitrary member paths and optional tarfile type."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, payload, mtype in members:
            ti = tarfile.TarInfo(name=name)
            if mtype is not None:
                ti.type = mtype
                ti.linkname = "/etc/passwd"
                ti.size = 0
                tf.addfile(ti)
            else:
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
    raw_tar = buf.getvalue()
    try:
        import zstandard as zstd  # type: ignore[import-not-found]
        dest.write_bytes(zstd.ZstdCompressor(level=3).compress(raw_tar))
    except ImportError:
        zstd_bin = shutil.which("zstd")
        assert zstd_bin is not None, "zstd CLI required when python zstandard is absent"
        subprocess.run([zstd_bin, "-q", "-f", "-o", str(dest)], input=raw_tar, check=True)
    return dest


def _isolate_data_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("FOCALOOP_DATA_DIR", raising=False)
    monkeypatch.delenv("FOCALOOP_DATA_URL", raising=False)
    monkeypatch.delenv("FOCALOOP_DATA_BASE_URL", raising=False)
    monkeypatch.delenv("FOCALOOP_DATA_VERIFY", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FOCALOOP_OFFLINE", "1")
    monkeypatch.setattr(da, "candidate_data_dirs", lambda version=None: [
        *([Path(da.os.environ["FOCALOOP_DATA_DIR"])] if da.os.environ.get("FOCALOOP_DATA_DIR") else []),
        Path(da.os.environ["XDG_DATA_HOME"]) / "focaloop" / "data" / f"v{version or da.DATA_BUNDLE_VERSION}",
        Path(da.os.environ["XDG_CACHE_HOME"]) / "focaloop" / "data" / f"v{version or da.DATA_BUNDLE_VERSION}",
    ])


def test_offline_missing_and_required_false_graceful(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_data_env(monkeypatch, tmp_path)
    assert da.resolve_data_asset("assemblyloop/hallmark_microbial_organelle.syncmers.bin", required=False) is None
    with pytest.raises(da.DataAssetMissingError, match="focaloop fetch-data"):
        da.resolve_data_asset("metaloop/silva_ssu_compact.tsv.gz", required=True)


def test_env_override_nested_flat_and_checksum_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_data_env(monkeypatch, tmp_path)
    payload = b"synthetic-silva-ssu-bytes\n"
    expected_sha = hashlib.sha256(payload).hexdigest()
    fake_spec = da.DataAssetSpec(
        key="metaloop/silva_ssu_compact.tsv.gz",
        group="metaloop",
        filename="silva_ssu_compact.tsv.gz",
        size_bytes=len(payload),
        sha256=expected_sha,
        license="CC-BY-4.0",
    )
    monkeypatch.setitem(da.DATA_ASSETS, fake_spec.key, fake_spec)

    # 1. Nested layout inside FOCALOOP_DATA_DIR
    ddir = tmp_path / "staged"
    nested = ddir / "metaloop" / "silva_ssu_compact.tsv.gz"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(payload)
    monkeypatch.setenv("FOCALOOP_DATA_DIR", str(ddir))
    assert da.resolve_data_asset("metaloop/silva_ssu_compact.tsv.gz") == nested
    assert da.resolve_data_asset("silva_ssu_compact.tsv.gz") == nested

    # 2. Tampered bytes trigger DataAssetChecksumError
    nested.write_bytes(b"corrupted-bytes")
    with pytest.raises(da.DataAssetChecksumError, match="SHA-256 mismatch"):
        da.resolve_data_asset("metaloop/silva_ssu_compact.tsv.gz")

    # 3. Flat layout works cleanly when checksum matches
    nested.unlink()
    flat = ddir / "silva_ssu_compact.tsv.gz"
    flat.write_bytes(payload)
    assert da.resolve_data_asset("metaloop/silva_ssu_compact.tsv.gz") == flat


def test_extract_bundle_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    bad_trav = _make_tar_zst(tmp_path / "trav.tar.zst", [("../evil.txt", b"boom", None)])
    with pytest.raises(da.DataAssetError, match="Unsafe archive member path"):
        da.extract_data_bundle(bad_trav, tmp_path / "out1")

    bad_sym = _make_tar_zst(tmp_path / "sym.tar.zst", [("metaloop/silva_ssu_compact.tsv.gz", b"", tarfile.SYMTYPE)])
    with pytest.raises(da.DataAssetError, match="non-regular tar member"):
        da.extract_data_bundle(bad_sym, tmp_path / "out2")


def test_on_demand_http_download_and_cli_fetch_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _isolate_data_env(monkeypatch, tmp_path)
    monkeypatch.setenv("FOCALOOP_OFFLINE", "0")

    p1 = b"asm-hallmark-sketch-v054"
    p2 = b"meta-cutoffs-v054"
    spec1 = da.DataAssetSpec(
        key="assemblyloop/hallmark_microbial_organelle.syncmers.bin",
        group="assemblyloop",
        filename="hallmark_microbial_organelle.syncmers.bin",
        size_bytes=len(p1),
        sha256=hashlib.sha256(p1).hexdigest(),
        license="Public Domain",
    )
    spec2 = da.DataAssetSpec(
        key="metaloop/prokaryote_scg_cutoffs.tsv",
        group="metaloop",
        filename="prokaryote_scg_cutoffs.tsv",
        size_bytes=len(p2),
        sha256=hashlib.sha256(p2).hexdigest(),
        license="MIT",
    )
    test_assets = {spec1.key: spec1, spec2.key: spec2}
    monkeypatch.setattr(da, "DATA_ASSETS", test_assets)
    monkeypatch.setattr(da, "_FILENAME_TO_KEY", {s.filename: k for k, s in test_assets.items()})
    monkeypatch.setattr(da, "VALID_GROUPS", frozenset({"assemblyloop", "metaloop"}))

    arc_path = _make_tar_zst(
        tmp_path / "focaloop-data-v0.5.4.tar.zst",
        [(spec1.key, p1, None), (spec2.key, p2, None)],
    )
    arc_bytes = arc_path.read_bytes()
    monkeypatch.setattr(da, "DATA_BUNDLE_SHA256", hashlib.sha256(arc_bytes).hexdigest())

    seen_urls: list[str] = []

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 1 << 20):
            yield arc_bytes

    import requests

    def _fake_get(url: str, stream: bool = True, timeout: float = 300.0) -> _FakeResp:
        seen_urls.append(url)
        return _FakeResp()

    monkeypatch.setattr(requests, "get", _fake_get)

    # On-demand resolve downloads from GitHub release URL into XDG data cache
    resolved = da.resolve_data_asset(spec1.key)
    assert resolved is not None and resolved.read_bytes() == p1
    assert seen_urls == [f"https://github.com/nekrut/focaloop/releases/download/v{da.DATA_BUNDLE_VERSION}/focaloop-data-v{da.DATA_BUNDLE_VERSION}.tar.zst"]

    # Second call uses cache with zero extra HTTP requests
    resolved2 = da.resolve_data_asset(spec1.key)
    assert resolved2 == resolved
    assert len(seen_urls) == 1

    # CLI `focaloop fetch-data --archive ... --dest-dir ...` installs offline cleanly
    cli_dest = tmp_path / "cli_staged"
    monkeypatch.setenv("FOCALOOP_OFFLINE", "1")
    rc = cli_main(["fetch-data", "--archive", str(arc_path), "--dest-dir", str(cli_dest)])
    assert rc == 0
    assert (cli_dest / spec1.key).read_bytes() == p1
    assert (cli_dest / spec2.key).read_bytes() == p2

    # CLI `--status --verify` passes when FOCALOOP_DATA_DIR points to cli_dest
    monkeypatch.setenv("FOCALOOP_DATA_DIR", str(cli_dest))
    rc_st = cli_main(["fetch-data", "--status", "--verify"])
    assert rc_st == 0
    out_txt = capsys.readouterr().out
    assert "verified" in out_txt
    assert spec1.key in out_txt
    assert spec2.key in out_txt


# ---------------------------------------------------------------------------
# DataAssetResolver (engine-facing override + identity layer, RFC §4.5.4)
# ---------------------------------------------------------------------------


def _isolate_resolver_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Confine the resolver's tier walk and cache targets to labeled test roots, fully offline.

    Isolates HOME/XDG dirs alongside patching ``_iter_candidate_roots`` and
    ``candidate_data_dirs`` so no test can touch real user directories.
    Yields the same tiers the production chain walks:
    env-dir -> cache -> prefix/cvmfs -> legacy-package.
    """
    monkeypatch.delenv("FOCALOOP_DATA_DIR", raising=False)
    monkeypatch.delenv("FOCALOOP_DATA_URL", raising=False)
    monkeypatch.delenv("FOCALOOP_DATA_BASE_URL", raising=False)
    monkeypatch.delenv("FOCALOOP_DATA_VERIFY", raising=False)
    monkeypatch.delenv("FOCALOOP_DATA_AUTO_DOWNLOAD", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FOCALOOP_OFFLINE", "1")

    def _roots(version=None):
        env_dir = da.os.environ.get("FOCALOOP_DATA_DIR", "")
        if env_dir:
            yield "env-dir", Path(env_dir)
        ver = version or da.DATA_BUNDLE_VERSION
        yield "cache", tmp_path / "xdg" / "focaloop" / "data" / f"v{ver}"
        yield "cache", tmp_path / "xdg_cache" / "focaloop" / "data" / f"v{ver}"
        yield "prefix/cvmfs", tmp_path / "prefix" / "share" / "focaloop" / "data"
        yield "prefix/cvmfs", tmp_path / "cvmfs" / "focaloop" / "data"
        yield "legacy-package", tmp_path / "legacy"

    monkeypatch.setattr(da, "_iter_candidate_roots", _roots)


def _register_fake_asset(
    monkeypatch: pytest.MonkeyPatch, payload: bytes, key: str = "metaloop/synthetic_panel.tsv.gz"
) -> da.DataAssetSpec:
    spec = da.DataAssetSpec(
        key=key,
        group=key.split("/", 1)[0],
        filename=key.split("/", 1)[1],
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        license="CC-BY-4.0 (synthetic)",
    )
    monkeypatch.setitem(da.DATA_ASSETS, key, spec)
    monkeypatch.setitem(da._FILENAME_TO_KEY, spec.filename, key)
    return spec


def test_resolver_anonymous_override_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_resolver_roots(monkeypatch, tmp_path)
    spec = _register_fake_asset(monkeypatch, b"synthetic-panel\n")
    sub = tmp_path / "custom_panel.tsv.gz"
    sub.write_bytes(b"custom-panel\n")
    resolver = da.DataAssetResolver(
        overrides={spec.key: da.AssetOverride(path=sub, release="")}
    )
    with pytest.raises(
        da.DataAssetOverrideError,
        match=r"release identity.*--resource-synthetic-panel-release",
    ):
        resolver.resolve(spec.key)


def test_resolver_override_missing_file_and_override_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_resolver_roots(monkeypatch, tmp_path)
    payload = b"registry-panel\n"
    spec = _register_fake_asset(monkeypatch, payload)

    with pytest.raises(da.DataAssetMissingError):
        da.DataAssetResolver(
            overrides={spec.key: da.AssetOverride(path=tmp_path / "nope.tsv", release="r9")}
        ).resolve(spec.key)

    # Stage the registry asset under env-dir AND supply an override: override wins.
    env_dir = tmp_path / "envdir"
    (env_dir / spec.group).mkdir(parents=True)
    (env_dir / spec.key).write_bytes(payload)
    monkeypatch.setenv("FOCALOOP_DATA_DIR", str(env_dir))

    sub = tmp_path / "custom.tsv.gz"
    sub.write_bytes(b"custom-panel\n")
    resolver = da.DataAssetResolver(
        overrides={spec.key: da.AssetOverride(path=sub, release="custom-r9")}
    )
    got = resolver.resolve(spec.key)
    assert got.provenance == "user-override"
    assert got.release == "custom-r9"
    assert got.license == "user-supplied"
    assert got.sha256 == hashlib.sha256(b"custom-panel\n").hexdigest()
    assert got.path == sub

    rec = resolver.identity_record()[spec.key]
    assert rec["provenance"] == "user-override"
    assert rec["release"] == "custom-r9"


def test_resolver_registry_tiers_provenance_and_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_resolver_roots(monkeypatch, tmp_path)
    payload = b"registry-panel\n"
    spec = _register_fake_asset(monkeypatch, payload)

    # cache-tier hit when env-dir is unset
    cache_root = tmp_path / "xdg" / "focaloop" / "data" / f"v{da.DATA_BUNDLE_VERSION}"
    (cache_root / spec.group).mkdir(parents=True)
    (cache_root / spec.key).write_bytes(payload)
    got = da.DataAssetResolver().resolve(spec.key)
    assert got.provenance == "cache"
    assert got.release == da.DATA_BUNDLE_VERSION
    assert got.sha256 == spec.sha256
    assert got.license == spec.license

    # env-dir tier beats cache
    env_dir = tmp_path / "envdir"
    (env_dir / spec.group).mkdir(parents=True)
    (env_dir / spec.key).write_bytes(payload)
    monkeypatch.setenv("FOCALOOP_DATA_DIR", str(env_dir))
    assert da.DataAssetResolver().resolve(spec.key).provenance == "env-dir"

    # wrong bytes at a registry path -> hard checksum failure, never silent use
    (env_dir / spec.key).write_bytes(b"corrupted\n")
    with pytest.raises(da.DataAssetChecksumError):
        da.DataAssetResolver().resolve(spec.key)


def test_resolver_missing_offline_and_identity_accumulates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_resolver_roots(monkeypatch, tmp_path)
    spec = _register_fake_asset(monkeypatch, b"panel\n")
    resolver = da.DataAssetResolver()
    with pytest.raises(da.DataAssetMissingError, match="focaloop fetch-data"):
        resolver.resolve(spec.key)
    assert resolver.identity_record() == {}

    cache_root = tmp_path / "xdg" / "focaloop" / "data" / f"v{da.DATA_BUNDLE_VERSION}"
    (cache_root / spec.group).mkdir(parents=True)
    (cache_root / spec.key).write_bytes(b"panel\n")
    resolver.resolve(spec.key)
    keys = list(resolver.identity_record())
    assert keys == [spec.key]


def test_resolver_prefix_legacy_and_download_tiers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RFC ordering: env -> cache -> prefix/cvmfs -> legacy-package -> download."""
    _isolate_resolver_roots(monkeypatch, tmp_path)
    payload = b"panel-bytes\n"
    spec = _register_fake_asset(monkeypatch, payload)
    resolver = da.DataAssetResolver()

    prefix_root = tmp_path / "prefix" / "share" / "focaloop" / "data"
    legacy_root = tmp_path / "legacy"
    for root in (prefix_root, legacy_root):
        (root / spec.group).mkdir(parents=True)
        (root / spec.key).write_bytes(payload)

    # prefix/cvmfs beats legacy-package
    got = resolver.resolve(spec.key)
    assert got.provenance == "prefix/cvmfs"
    assert got.path.is_relative_to(prefix_root)

    # legacy only
    (prefix_root / spec.key).unlink()
    got = da.DataAssetResolver().resolve(spec.key)
    assert got.provenance == "legacy-package"

    # nothing local -> download tier when not offline; mock requests.get so NO live HTTPS call occurs
    (legacy_root / spec.key).unlink()
    monkeypatch.delenv("FOCALOOP_OFFLINE", raising=False)
    import requests

    attempted_urls: list[str] = []

    def _fail_get(url: str, *args: Any, **kwargs: Any) -> Any:
        attempted_urls.append(url)
        raise requests.ConnectionError("mocked offline transport")

    monkeypatch.setattr(requests, "get", _fail_get)
    with pytest.raises(da.DataAssetError, match="mocked offline transport"):
        da.DataAssetResolver().resolve(spec.key)
    assert len(attempted_urls) == 1

    # mocked fetch proves resolver consults the download tier last
    fetched_dir = tmp_path / "fetched"
    (fetched_dir / spec.group).mkdir(parents=True)
    fetched_path = fetched_dir / spec.key
    fetched_path.write_bytes(payload)
    monkeypatch.setattr(
        da, "fetch_data_assets", lambda groups, version, verify_sha256: {spec.key: fetched_path}
    )
    got = da.DataAssetResolver().resolve(spec.key)
    assert got.provenance == "download"
    assert got.path == fetched_path
    assert got.sha256 == spec.sha256


def test_resolver_override_validation_normalization_and_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """M2 + M5: fail-fast unknown/duplicate override keys, filename normalization, note propagation."""
    _isolate_resolver_roots(monkeypatch, tmp_path)
    spec = _register_fake_asset(monkeypatch, b"registry-bytes\n")
    sub = tmp_path / "custom.tsv.gz"
    sub.write_bytes(b"override-bytes\n")

    # Unknown asset key fails fast at __init__
    with pytest.raises(KeyError, match="Unknown Focaloop reference data asset"):
        da.DataAssetResolver(
            overrides={"metaloop/does_not_exist.tsv.gz": da.AssetOverride(path=sub, release="r1")}
        )

    # Duplicate keys normalizing to the same canonical asset key are rejected
    with pytest.raises(da.DataAssetOverrideError, match="Duplicate override"):
        da.DataAssetResolver(
            overrides={
                spec.key: da.AssetOverride(path=sub, release="r1"),
                spec.filename: da.AssetOverride(path=sub, release="r2"),
            }
        )

    # Filename shorthand normalizes cleanly to canonical key and preserves note
    resolver = da.DataAssetResolver(
        overrides={spec.filename: da.AssetOverride(path=sub, release="r9", note="IRB-2026-42")}
    )
    got = resolver.resolve(spec.key)
    assert got.key == spec.key
    assert got.provenance == "user-override"
    assert got.release == "r9"
    assert got.note == "IRB-2026-42"
    rec = resolver.identity_record()[spec.key]
    assert rec["note"] == "IRB-2026-42"


def test_resolver_version_provenance_symlink_ancestor_and_single_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3 + M4: custom version release, symlink/ancestor provenance accuracy, single SHA-256 pass."""
    _isolate_resolver_roots(monkeypatch, tmp_path)
    payload = b"panel-for-m3-m4\n"
    spec = _register_fake_asset(monkeypatch, payload)

    # 1. Symlink inside env-dir pointing outside all declared roots keeps provenance "env-dir"
    external_dir = tmp_path / "external_store"
    external_dir.mkdir()
    real_file = external_dir / "real_panel.tsv.gz"
    real_file.write_bytes(payload)
    env_dir = tmp_path / "env_symlink"
    (env_dir / spec.group).mkdir(parents=True)
    link_path = env_dir / spec.key
    link_path.symlink_to(real_file)
    monkeypatch.setenv("FOCALOOP_DATA_DIR", str(env_dir))

    hash_calls: list[Path] = []
    real_sha256 = da.sha256_file

    def _counting_sha256(path: Path) -> str:
        hash_calls.append(path)
        return real_sha256(path)

    monkeypatch.setattr(da, "sha256_file", _counting_sha256)
    got = da.DataAssetResolver(version="0.5.9").resolve(spec.key)
    assert got.provenance == "env-dir"
    assert got.release == "0.5.9"
    assert got.sha256 == spec.sha256
    assert len(hash_calls) == 1, f"expected single SHA-256 hash pass, got {len(hash_calls)}"

    # 2. Ancestor FOCALOOP_DATA_DIR containing cache dir does NOT mislabel a cache hit as env-dir
    monkeypatch.setenv("FOCALOOP_DATA_DIR", str(tmp_path))
    cache_root = tmp_path / "xdg" / "focaloop" / "data" / "v0.5.9"
    (cache_root / spec.group).mkdir(parents=True)
    (cache_root / spec.key).write_bytes(payload)
    got_cache = da.DataAssetResolver(version="0.5.9").resolve(spec.key)
    assert got_cache.provenance == "cache"
    assert got_cache.release == "0.5.9"
    assert got_cache.path == cache_root / spec.key


def test_resolver_required_false_optional_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DataAssetResolver.resolve(..., required=False) returns None when missing offline or download fails."""
    _isolate_resolver_roots(monkeypatch, tmp_path)
    spec = _register_fake_asset(monkeypatch, b"optional-panel\n")
    resolver = da.DataAssetResolver()
    assert resolver.resolve(spec.key, required=False) is None
    assert resolver.identity_record() == {}

    # Download failure also returns None when required=False
    monkeypatch.delenv("FOCALOOP_OFFLINE", raising=False)
    import requests

    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **kw: (_ for _ in ()).throw(requests.ConnectionError("mocked fail")),
    )
    assert resolver.resolve(spec.key, required=False) is None
    assert resolver.identity_record() == {}

    # Corrupted local registry file still fails hard even when required=False
    cache_root = tmp_path / "xdg" / "focaloop" / "data" / f"v{da.DATA_BUNDLE_VERSION}"
    (cache_root / spec.group).mkdir(parents=True)
    (cache_root / spec.key).write_bytes(b"tampered\n")
    with pytest.raises(da.DataAssetChecksumError):
        resolver.resolve(spec.key, required=False)


def test_auto_download_allowed_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Download gating: OFFLINE > explicit per-call flag > AUTO_DOWNLOAD env
    opt-out > default on."""
    monkeypatch.delenv("FOCALOOP_DATA_AUTO_DOWNLOAD", raising=False)
    monkeypatch.delenv("FOCALOOP_OFFLINE", raising=False)

    assert da._auto_download_allowed(None) is True
    monkeypatch.setenv("FOCALOOP_DATA_AUTO_DOWNLOAD", "0")
    assert da._auto_download_allowed(None) is False
    # an explicit per-call flag overrides the env opt-out
    assert da._auto_download_allowed(True) is True
    # offline wins unconditionally, even over an explicit flag
    monkeypatch.setenv("FOCALOOP_OFFLINE", "1")
    assert da._auto_download_allowed(True) is False
