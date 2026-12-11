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
