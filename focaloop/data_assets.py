"""Centralized external reference data asset resolver and fetcher for Focaloop.

Starting with v0.5.4, compact optional reference panels (MetaLoop catalogs and the
AssemblyLoop hallmark organelle/microbial syncmer sketch, ~50 MiB total) are
distributed as a separate GitHub Release archive (`focaloop-data-v<version>.tar.zst`)
rather than bundled inside the MIT-licensed Python package or git source tree.

Resolution order for every asset:
1. ``FOCALOOP_DATA_DIR`` environment variable (supports ``<dir>/<group>/<file>``,
   ``<dir>/<file>``, or legacy ``<dir>/<group>/data/<file>`` layouts)
2. User data / cache directories (``XDG_DATA_HOME``, ``XDG_CACHE_HOME``,
   ``~/.local/share/focaloop/data/v<version>``, ``~/.cache/focaloop/data/v<version>``)
3. Prefix, container, and CVMFS system directories
   (``<sys.prefix>/share/focaloop/data``, ``/opt/focaloop/data``,
   ``/cvmfs/data.galaxyproject.org/byhand/focaloop/data``)
4. Legacy in-package paths (``focaloop/<group>/data/<file>``) if manually staged
5. Optional on-demand download from GitHub Releases with SHA-256 verification
   (disabled when ``FOCALOOP_OFFLINE=1`` or ``FOCALOOP_DATA_AUTO_DOWNLOAD=0``)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from contextlib import contextmanager
from typing import Any, Iterator, Literal, Sequence, overload

from . import __version__


DATA_BUNDLE_VERSION = "0.5.4"
DATA_BUNDLE_FILENAME = f"focaloop-data-v{DATA_BUNDLE_VERSION}.tar.zst"
DATA_BUNDLE_SHA256 = "b98eb51418ec3ef1e131cd96b7a37b6411e6e69b2f6d0035615b12d2ba322eb7"
DEFAULT_RELEASE_BASE_URL = "https://github.com/nekrut/focaloop/releases/download/v{version}"


class DataAssetError(RuntimeError):
    """Base error for external Focaloop reference data assets."""


class DataAssetMissingError(FileNotFoundError, DataAssetError):
    """Raised when a required external reference data asset cannot be located."""


class DataAssetChecksumError(ValueError, DataAssetError):
    """Raised when a reference data asset fails SHA-256 verification."""


@dataclass(frozen=True)
class DataAssetSpec:
    key: str
    group: str
    filename: str
    size_bytes: int
    sha256: str
    license: str


DATA_ASSETS: dict[str, DataAssetSpec] = {
    "assemblyloop/hallmark_microbial_organelle.syncmers.bin": DataAssetSpec(
        key="assemblyloop/hallmark_microbial_organelle.syncmers.bin",
        group="assemblyloop",
        filename="hallmark_microbial_organelle.syncmers.bin",
        size_bytes=1027920,
        sha256="0ef5230299db0630c004fe2f0259c496b4e9a22328983681ba08b8d92fb0470d",
        license="Public Domain / CC0-1.0 (NCBI RefSeq)",
    ),
    "metaloop/amr_argnorm_compact.fasta.gz": DataAssetSpec(
        key="metaloop/amr_argnorm_compact.fasta.gz",
        group="metaloop",
        filename="amr_argnorm_compact.fasta.gz",
        size_bytes=305712,
        sha256="962a17d7b3484d8f6f460c3d20b4b7f8c75758450b9a88a18b621e20a43c479e",
        license="Public Domain (NCBI) + MIT (argNorm) + Academic/Non-Commercial (CARD ARO)",
    ),
    "metaloop/functional_pathways_compact.fasta.gz": DataAssetSpec(
        key="metaloop/functional_pathways_compact.fasta.gz",
        group="metaloop",
        filename="functional_pathways_compact.fasta.gz",
        size_bytes=627697,
        sha256="b00435732c290b90d237504a975b5f0e30aa08598dd04791486bea5994fc9315",
        license="Public Domain / CC0-1.0 (NCBI RefSeq)",
    ),
    "metaloop/gtdb_ncbi_bridge.tsv.gz": DataAssetSpec(
        key="metaloop/gtdb_ncbi_bridge.tsv.gz",
        group="metaloop",
        filename="gtdb_ncbi_bridge.tsv.gz",
        size_bytes=3615,
        sha256="f59b23938654de14866e06e94e32e5db4fcbe098a2b654626d9c9c95c4ef8157",
        license="MIT (MetaPhlAn 4) + CC-BY-SA-4.0 (GTDB) + Public Domain (NCBI)",
    ),
    "metaloop/host_phix_human_compact.msync": DataAssetSpec(
        key="metaloop/host_phix_human_compact.msync",
        group="metaloop",
        filename="host_phix_human_compact.msync",
        size_bytes=43515936,
        sha256="917db06d1abd301882bfa214b2829e99f04e44365bed420a6a83889032d63012",
        license="Public Domain / CC0-1.0 (NCBI RefSeq)",
    ),
    "metaloop/itsonedb_compact.tsv.gz": DataAssetSpec(
        key="metaloop/itsonedb_compact.tsv.gz",
        group="metaloop",
        filename="itsonedb_compact.tsv.gz",
        size_bytes=59429,
        sha256="2463810972b59acfbbb6c110299788f3018f5924f08e424419f43d34f9bcd0d7",
        license="CC-BY-4.0 (ITSoneDB)",
    ),
    "metaloop/plasmid_replicons_compact.fasta.gz": DataAssetSpec(
        key="metaloop/plasmid_replicons_compact.fasta.gz",
        group="metaloop",
        filename="plasmid_replicons_compact.fasta.gz",
        size_bytes=80593,
        sha256="b61f05dcd59514c2ded8e016adf9f06b88425f4025c9acbb878558733d187eea",
        license="Apache-2.0 (PlasmidFinder) + Public Domain (INSDC)",
    ),
    "metaloop/prokaryote_scg.hmm.gz": DataAssetSpec(
        key="metaloop/prokaryote_scg.hmm.gz",
        group="metaloop",
        filename="prokaryote_scg.hmm.gz",
        size_bytes=2506997,
        sha256="65bd15ff8ac742cf6c9f7b30aacb4f0de456ef282797208ca6f00beab5e56769",
        license="MIT (BUSCO) + CC-BY-4.0 (OrthoDB v10.1)",
    ),
    "metaloop/prokaryote_scg_cutoffs.tsv": DataAssetSpec(
        key="metaloop/prokaryote_scg_cutoffs.tsv",
        group="metaloop",
        filename="prokaryote_scg_cutoffs.tsv",
        size_bytes=2184,
        sha256="a107c0dfa33d643d6e61c1bfe46a6ad1c8adad1d6acd04226ada4b2bf2f50a1d",
        license="MIT (BUSCO) + CC-BY-4.0 (OrthoDB v10.1)",
    ),
    "metaloop/shotgun_species_markers.fasta.gz": DataAssetSpec(
        key="metaloop/shotgun_species_markers.fasta.gz",
        group="metaloop",
        filename="shotgun_species_markers.fasta.gz",
        size_bytes=2043191,
        sha256="f0ba3b79b641583a6cbd3c534993bb68c21b1eff8b1ecc36e08aa41d3988eef4",
        license="MIT (MetaPhlAn 4 / ChocoPhlAn) + CC-BY-SA-4.0 (GTDB)",
    ),
    "metaloop/silva_lsu_compact.tsv.gz": DataAssetSpec(
        key="metaloop/silva_lsu_compact.tsv.gz",
        group="metaloop",
        filename="silva_lsu_compact.tsv.gz",
        size_bytes=478706,
        sha256="c3c6bb25187fad7791c29875723d01ba6ec52e6c16123cfab2240a7d6e05051d",
        license="CC-BY-4.0 (SILVA 138.2)",
    ),
    "metaloop/silva_ssu_compact.tsv.gz": DataAssetSpec(
        key="metaloop/silva_ssu_compact.tsv.gz",
        group="metaloop",
        filename="silva_ssu_compact.tsv.gz",
        size_bytes=779698,
        sha256="4dd8f7173208c73f12fcaf9192268416e7ca50749d6764dbee081aeb96b43dfa",
        license="CC-BY-4.0 (SILVA 138.2)",
    ),
    "metaloop/unite_its_compact.tsv.gz": DataAssetSpec(
        key="metaloop/unite_its_compact.tsv.gz",
        group="metaloop",
        filename="unite_its_compact.tsv.gz",
        size_bytes=111676,
        sha256="ddb41a92a57420aa94e2de722fc52acfa1d76cba08f7025fee4b41858fc16dbc",
        license="CC-BY-SA-4.0 (UNITE 10.0)",
    ),
    "metaloop/vfdb_core_compact.fasta.gz": DataAssetSpec(
        key="metaloop/vfdb_core_compact.fasta.gz",
        group="metaloop",
        filename="vfdb_core_compact.fasta.gz",
        size_bytes=750277,
        sha256="8748e2faf919140cc1cc5f7a2b68f3635296b5db2f5c9d5c1ec5daf77ec1d290",
        license="Academic/Non-Commercial Attribution (VFDB)",
    ),
}

_FILENAME_TO_KEY: dict[str, str] = {spec.filename: key for key, spec in DATA_ASSETS.items()}
VALID_GROUPS = frozenset({spec.group for spec in DATA_ASSETS.values()})


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_falsy(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in ("0", "false", "no", "off")


def _auto_download_allowed(auto_download: bool | None) -> bool:
    """Whether a missing asset may be fetched from the bundle URL.

    ``FOCALOOP_OFFLINE`` wins unconditionally; an explicit per-call
    ``auto_download`` flag overrides the ``FOCALOOP_DATA_AUTO_DOWNLOAD``
    env opt-out (downloads default ON otherwise).
    """
    if _env_truthy("FOCALOOP_OFFLINE"):
        return False
    if auto_download is not None:
        return bool(auto_download)
    return not _env_falsy("FOCALOOP_DATA_AUTO_DOWNLOAD")


def _effective_version(version: str | None = None) -> str:
    return (version or DATA_BUNDLE_VERSION).strip()


def get_asset_spec(key_or_name: str) -> DataAssetSpec:
    norm = str(key_or_name).strip().lstrip("./")
    if norm in DATA_ASSETS:
        return DATA_ASSETS[norm]
    if norm in _FILENAME_TO_KEY:
        return DATA_ASSETS[_FILENAME_TO_KEY[norm]]
    raise KeyError(
        f"Unknown Focaloop reference data asset: {key_or_name!r}; "
        f"registered keys: {sorted(DATA_ASSETS)}"
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_asset_checksum(path: Path, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    return sha256_file(path).lower() == expected_sha256.strip().lower()


def get_data_cache_dir(explicit_dir: str | Path | None = None, *, version: str | None = None) -> Path:
    """Return the writable target directory for Focaloop external reference data."""
    if explicit_dir is not None and str(explicit_dir).strip():
        return Path(explicit_dir).expanduser()
    env_dir = os.environ.get("FOCALOOP_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    ver = _effective_version(version)
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return Path(xdg_data).expanduser() / "focaloop" / "data" / f"v{ver}"
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "focaloop" / "data" / f"v{ver}"
    return Path.home() / ".local" / "share" / "focaloop" / "data" / f"v{ver}"


def _iter_candidate_roots(*, version: str | None = None) -> Iterator[tuple[str, Path]]:
    """Yield ``(provenance_label, root)`` in the documented resolution order.

    Labels correspond to the resolved-asset provenance vocabulary used by
    ``DataAssetResolver`` and recorded in state/query-ledger identities.
    """
    ver = _effective_version(version)

    env_dir = os.environ.get("FOCALOOP_DATA_DIR", "").strip()
    if env_dir:
        yield "env-dir", Path(env_dir).expanduser()

    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        base = Path(xdg_data).expanduser() / "focaloop" / "data"
        yield "cache", base / f"v{ver}"
        yield "cache", base

    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        base = Path(xdg_cache).expanduser() / "focaloop" / "data"
        yield "cache", base / f"v{ver}"
        yield "cache", base

    home = Path.home()
    yield "cache", home / ".local" / "share" / "focaloop" / "data" / f"v{ver}"
    yield "cache", home / ".local" / "share" / "focaloop" / "data"
    yield "cache", home / ".cache" / "focaloop" / "data" / f"v{ver}"
    yield "cache", home / ".cache" / "focaloop" / "data"
    yield "prefix/cvmfs", Path(sys.prefix) / "share" / "focaloop" / "data"
    yield "prefix/cvmfs", Path("/opt/focaloop/data")
    yield "prefix/cvmfs", Path("/cvmfs/data.galaxyproject.org/byhand/focaloop/data")
    yield "legacy-package", Path(__file__).resolve().parent


def asset_resource_param(spec: DataAssetSpec) -> str:
    """Return the canonical CLI resource override parameter stem for an asset.

    Matches ``ResourceRequirement.param`` (e.g. ``resource-silva-ssu-compact``
    for ``metaloop/silva_ssu_compact.tsv.gz``).
    """
    stem = spec.filename.split(".", 1)[0].replace("_", "-")
    return f"resource-{stem}"


def candidate_data_dirs(*, version: str | None = None) -> list[Path]:
    """Return ordered search roots for locating external Focaloop data assets."""
    seen: set[str] = set()
    out: list[Path] = []
    for _label, p in _iter_candidate_roots(version=version):
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


_DEFAULT_CANDIDATE_DATA_DIRS = candidate_data_dirs


def _iter_effective_labeled_roots(*, version: str | None = None) -> Iterator[tuple[str, Path]]:
    """Yield deduplicated ``(provenance_label, root)`` pairs in search order.

    If a caller or test monkeypatches ``candidate_data_dirs`` directly, honors
    that patched root list while preserving provenance labels for any root
    matching ``_iter_candidate_roots``.
    """
    if candidate_data_dirs is _DEFAULT_CANDIDATE_DATA_DIRS:
        seen: set[str] = set()
        for label, p in _iter_candidate_roots(version=version):
            key = str(p)
            if key not in seen:
                seen.add(key)
                yield label, p
        return

    label_by_root: dict[str, str] = {}
    for label, p in _iter_candidate_roots(version=version):
        label_by_root.setdefault(str(p), label)
    seen = set()
    for p in candidate_data_dirs(version=version):
        key = str(p)
        if key not in seen:
            seen.add(key)
            yield label_by_root.get(key, "local"), p


def _candidate_paths_for_spec(root: Path, spec: DataAssetSpec) -> tuple[Path, ...]:
    return (
        root / spec.key,
        root / spec.filename,
        root / spec.group / "data" / spec.filename,
    )


def _find_local_data_asset_detailed(
    key_or_name: str,
    *,
    verify_sha256: bool = True,
    version: str | None = None,
) -> tuple[Path, str, str | None] | None:
    """Search local data roots and return ``(path, provenance_label, actual_sha256)``.

    ``actual_sha256`` is populated whenever checksum verification ran so callers
    such as ``DataAssetResolver`` avoid hashing large files twice, and provenance
    is captured directly from the matching ``(label, root)`` iteration rather
    than inferred post-hoc from resolved symlink targets or ancestor paths.
    """
    spec = get_asset_spec(key_or_name)
    do_verify = verify_sha256 and not _env_falsy("FOCALOOP_DATA_VERIFY")
    for label, root in _iter_effective_labeled_roots(version=version):
        if not root.exists():
            continue
        for cand in _candidate_paths_for_spec(root, spec):
            if cand.is_file():
                actual: str | None = None
                if do_verify:
                    actual = sha256_file(cand)
                    if actual != spec.sha256:
                        raise DataAssetChecksumError(
                            f"SHA-256 mismatch for Focaloop data asset {spec.key} at {cand}: "
                            f"expected {spec.sha256}, got {actual}"
                        )
                return cand, label, actual
    return None


def find_local_data_asset(
    key_or_name: str,
    *,
    verify_sha256: bool = True,
    version: str | None = None,
) -> Path | None:
    """Search local data directories for an asset without triggering network I/O."""
    hit = _find_local_data_asset_detailed(
        key_or_name, verify_sha256=verify_sha256, version=version
    )
    return hit[0] if hit is not None else None


def bundle_download_url(*, version: str | None = None, url: str | None = None) -> str:
    """Build the release archive URL for `focaloop-data-v<version>.tar.zst`."""
    if url and url.strip():
        return url.strip()
    env_url = os.environ.get("FOCALOOP_DATA_URL", "").strip()
    if env_url:
        return env_url
    ver = _effective_version(version)
    base_url = os.environ.get("FOCALOOP_DATA_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        base_url = DEFAULT_RELEASE_BASE_URL.format(version=ver)
    return f"{base_url}/focaloop-data-v{ver}.tar.zst"


def _normalize_member_key(name: str) -> str | None:
    raw = name.strip()
    if not raw or raw.startswith("/") or "\\" in raw:
        raise DataAssetError(f"Unsafe archive member path: {name!r}")
    posix = PurePosixPath(raw)
    if any(part in ("", ".", "..") for part in posix.parts):
        clean_parts = [p for p in posix.parts if p not in ("", ".")]
        if not clean_parts or any(p == ".." for p in clean_parts):
            raise DataAssetError(f"Unsafe archive member path: {name!r}")
        posix = PurePosixPath(*clean_parts)
    rel = posix.as_posix()
    if rel in DATA_ASSETS:
        return rel
    # Also accept a single leading top-level folder such as focaloop-data-v0.5.4/metaloop/...
    if len(posix.parts) >= 3:
        tail = PurePosixPath(*posix.parts[1:]).as_posix()
        if tail in DATA_ASSETS:
            return tail
    return None


@contextmanager
def _open_zst_stream(arc_p: Path) -> Iterator[Any]:
    """Stream-decompress a `.tar.zst` archive via Python `zstandard` or the `zstd` CLI."""
    try:
        import zstandard as zstd  # type: ignore[import-not-found]
    except ImportError:
        zstd_bin = shutil.which("zstd")
        if not zstd_bin:
            raise DataAssetError("Neither Python 'zstandard' nor the 'zstd' CLI executable is available to extract data bundles")
        proc = subprocess.Popen([zstd_bin, "-dc", str(arc_p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        try:
            yield proc.stdout
        finally:
            proc.stdout.close()
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            if proc.stderr is not None:
                proc.stderr.close()
            rc = proc.wait()
            if rc != 0:
                raise DataAssetError(f"zstd decompression failed for {arc_p}: {stderr_bytes.decode('utf-8', errors='replace').strip()}")
        return

    dctx = zstd.ZstdDecompressor()
    with open(arc_p, "rb") as raw_fh:
        with dctx.stream_reader(raw_fh) as z_reader:
            yield z_reader


def extract_data_bundle(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    groups: Sequence[str] | None = None,
    verify_sha256: bool = True,
) -> dict[str, Path]:
    """Safely extract and SHA-256 verify assets from a `focaloop-data-*.tar.zst` bundle."""
    arc_p = Path(archive_path)
    if not arc_p.is_file():
        raise DataAssetMissingError(f"Focaloop data archive not found: {arc_p}")

    target_groups = set(groups) if groups else set(VALID_GROUPS)
    unknown = target_groups - VALID_GROUPS
    if unknown:
        raise ValueError(f"Unknown Focaloop data asset group(s): {sorted(unknown)}")

    dest_root = Path(dest_dir).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    expected_keys = {k for k, s in DATA_ASSETS.items() if s.group in target_groups}
    extracted: dict[str, Path] = {}

    with _open_zst_stream(arc_p) as z_reader:
        with tarfile.open(fileobj=z_reader, mode="r|") as tf:
            for member in tf:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise DataAssetError(f"Refusing non-regular tar member in data bundle: {member.name!r}")
                asset_key = _normalize_member_key(member.name)
                if asset_key is None or asset_key not in expected_keys:
                    continue
                spec = DATA_ASSETS[asset_key]
                out_path = (dest_root / spec.key).resolve()
                if dest_root not in out_path.parents:
                    raise DataAssetError(f"Archive member escaped destination root: {member.name!r}")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    raise DataAssetError(f"Could not read tar member payload: {member.name!r}")

                h = hashlib.sha256()
                fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.filename}.", suffix=".tmp", dir=str(out_path.parent))
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as dst_fh:
                        while True:
                            buf = src_fh.read(1 << 20)
                            if not buf:
                                break
                            h.update(buf)
                            dst_fh.write(buf)
                    actual_sha = h.hexdigest()
                    if verify_sha256 and actual_sha != spec.sha256:
                        raise DataAssetChecksumError(
                            f"SHA-256 mismatch extracting {spec.key}: expected {spec.sha256}, got {actual_sha}"
                        )
                    os.chmod(tmp_path, 0o644)
                    os.replace(tmp_path, out_path)
                    extracted[asset_key] = out_path
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    raise

    missing = sorted(expected_keys - set(extracted))
    if missing:
        raise DataAssetMissingError(f"Data bundle {arc_p} is missing expected asset(s): {missing}")
    return extracted


def fetch_data_assets(
    *,
    dest_dir: str | Path | None = None,
    groups: Sequence[str] | None = None,
    force: bool = False,
    url: str | None = None,
    archive_path: str | Path | None = None,
    version: str | None = None,
    verify_sha256: bool = True,
    timeout: float = 300.0,
) -> dict[str, Path]:
    """Ensure Focaloop external reference data assets are installed and SHA-256 verified."""
    target_groups = set(groups) if groups else set(VALID_GROUPS)
    unknown = target_groups - VALID_GROUPS
    if unknown:
        raise ValueError(f"Unknown Focaloop data asset group(s): {sorted(unknown)}")

    dest_root = get_data_cache_dir(dest_dir, version=version)
    dest_root.mkdir(parents=True, exist_ok=True)
    needed_specs = [s for s in DATA_ASSETS.values() if s.group in target_groups]

    if not force:
        existing: dict[str, Path] = {}
        all_ok = True
        for spec in needed_specs:
            cand = dest_root / spec.key
            if cand.is_file() and (not verify_sha256 or verify_asset_checksum(cand, spec.sha256)):
                existing[spec.key] = cand
            else:
                all_ok = False
                break
        if all_ok:
            return existing

    if archive_path is not None and str(archive_path).strip():
        return extract_data_bundle(archive_path, dest_root, groups=sorted(target_groups), verify_sha256=verify_sha256)

    if _env_truthy("FOCALOOP_OFFLINE"):
        raise DataAssetMissingError(
            "FOCALOOP_OFFLINE is enabled and Focaloop reference data assets are not present locally. "
            "Set FOCALOOP_DATA_DIR to a staged data directory or pass --archive to 'focaloop fetch-data'."
        )

    import requests

    ver = _effective_version(version)
    dl_url = bundle_download_url(version=ver, url=url)
    fd, tmp_arc_name = tempfile.mkstemp(prefix=".focaloop-data-", suffix=".tar.zst", dir=str(dest_root))
    tmp_arc = Path(tmp_arc_name)
    try:
        h = hashlib.sha256()
        with requests.get(dl_url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with os.fdopen(fd, "wb") as out_fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        h.update(chunk)
                        out_fh.write(chunk)
        if verify_sha256 and ver == DATA_BUNDLE_VERSION and not url and not os.environ.get("FOCALOOP_DATA_URL"):
            actual_arc_sha = h.hexdigest()
            if actual_arc_sha != DATA_BUNDLE_SHA256:
                raise DataAssetChecksumError(
                    f"SHA-256 mismatch for downloaded bundle {dl_url}: "
                    f"expected {DATA_BUNDLE_SHA256}, got {actual_arc_sha}"
                )
        return extract_data_bundle(tmp_arc, dest_root, groups=sorted(target_groups), verify_sha256=verify_sha256)
    except DataAssetError:
        raise
    except Exception as exc:
        raise DataAssetMissingError(
            f"Failed downloading Focaloop reference data bundle from {dl_url}: {exc}. "
            "Run 'focaloop fetch-data' when online, set FOCALOOP_DATA_DIR, or supply an explicit database."
        ) from exc
    finally:
        tmp_arc.unlink(missing_ok=True)


def resolve_data_asset(
    key_or_name: str,
    *,
    auto_download: bool | None = None,
    verify_sha256: bool = True,
    required: bool = True,
    version: str | None = None,
) -> Path | None:
    """Resolve an external Focaloop reference data asset, optionally downloading on demand."""
    spec = get_asset_spec(key_or_name)
    local = find_local_data_asset(spec.key, verify_sha256=verify_sha256, version=version)
    if local is not None:
        return local

    if _auto_download_allowed(auto_download):
        try:
            fetched = fetch_data_assets(groups=[spec.group], version=version, verify_sha256=verify_sha256)
            hit = fetched.get(spec.key)
            if hit is not None and hit.is_file():
                return hit
        except DataAssetError:
            if required:
                raise
            return None

    if not required:
        return None

    raise _missing_asset_error(spec)


def list_data_assets_status(*, verify_sha256: bool = False, version: str | None = None) -> list[dict[str, Any]]:
    """Return local availability and checksum status for every registered external asset."""
    rows: list[dict[str, Any]] = []
    for key in sorted(DATA_ASSETS):
        spec = DATA_ASSETS[key]
        status = "missing"
        found_path: str = ""
        try:
            hit = find_local_data_asset(key, verify_sha256=verify_sha256, version=version)
            if hit is not None:
                found_path = str(hit)
                status = "verified" if verify_sha256 else "present"
        except DataAssetChecksumError:
            status = "checksum_mismatch"
        rows.append(
            {
                "key": spec.key,
                "group": spec.group,
                "size_bytes": spec.size_bytes,
                "sha256": spec.sha256,
                "license": spec.license,
                "status": status,
                "path": found_path,
            }
        )
    return rows


def get_metaloop_data_dir(*, auto_download: bool = False) -> Path | None:
    """Locate a directory containing MetaLoop reference assets (if available)."""
    try:
        p = resolve_data_asset("metaloop/silva_ssu_compact.tsv.gz", auto_download=auto_download, verify_sha256=False, required=False)
        if p is not None:
            return p.parent
    except DataAssetError:
        pass
    return None


# ---------------------------------------------------------------------------
# Engine-facing resolver layer (RFC §4.5.4)
#
# Wraps the functions above with two things engines need:
#   1. a user-override tier in front of the standard chain — overrides MUST
#      carry user-declared release identity (anonymous overrides are refused),
#      and the substituted file's own SHA-256 is what gets recorded;
#   2. resolved-identity capture (key/release/hash/license/provenance) for
#      focaloop_state.json and the query ledger.
# ---------------------------------------------------------------------------


def _missing_asset_error(spec: DataAssetSpec) -> DataAssetMissingError:
    """Remediation message shared by ``resolve_data_asset`` and the resolver.

    Kept as one construction site so the 'fetch-data / FOCALOOP_DATA_DIR /
    explicit path' hint cannot drift between the two entry points.
    """
    return DataAssetMissingError(
        f"Optional Focaloop reference data asset {spec.key!r} is not installed locally. "
        "Run 'focaloop fetch-data' to download and verify the external reference bundle, "
        "set FOCALOOP_DATA_DIR to a staged directory, or provide an explicit database path."
    )


class DataAssetOverrideError(ValueError, DataAssetError):
    """Raised when a user-supplied asset override lacks required identity metadata."""


@dataclass(frozen=True)
class AssetOverride:
    """User-supplied substitute for one registry asset (RFC §4.5.4)."""

    path: Path
    release: str                   # REQUIRED user-supplied version/release identity
    note: str = ""                 # free-form user annotation (e.g. internal ticket)


@dataclass(frozen=True)
class ResolvedAsset:
    """Resolved identity of one reference data asset for audit recording."""

    key: str
    path: Path
    release: str                   # bundle release for registry assets; override-supplied otherwise
    sha256: str                    # actual file hash (== spec hash whenever verification ran)
    license: str                   # spec license, or "user-supplied" for overrides
    provenance: str                # "user-override" | "env-dir" | "cache" | "prefix/cvmfs"
                                   # | "legacy-package" | "download" | "local" (unlabeled)
    note: str = ""                 # optional user annotation from AssetOverride


class DataAssetResolver:
    """Per-run asset resolver: overrides in front of the standard chain.

    Constructed once per invocation (attached to ``RunContext.data_assets``).
    ``overrides`` maps asset key (or filename shorthand) → ``AssetOverride``;
    keys are validated and normalized via ``get_asset_spec()`` at construction.
    Every resolution is recorded; ``identity_record()`` returns the mapping to
    persist in ``focaloop_state.json``/query ledger.
    """

    def __init__(
        self,
        overrides: dict[str, AssetOverride] | None = None,
        *,
        auto_download: bool | None = None,
        verify_sha256: bool = True,
        version: str | None = None,
    ) -> None:
        normalized: dict[str, AssetOverride] = {}
        if overrides:
            for raw_key, ov in overrides.items():
                canonical = get_asset_spec(raw_key).key
                if canonical in normalized:
                    raise DataAssetOverrideError(
                        f"Duplicate override for Focaloop data asset {canonical!r} "
                        f"(conflicting key {raw_key!r})"
                    )
                normalized[canonical] = ov
        self._overrides = normalized
        self._auto_download = auto_download
        self._verify_sha256 = verify_sha256
        self._version = version
        self._resolved: dict[str, ResolvedAsset] = {}

    @overload
    def resolve(
        self,
        key_or_name: str,
        override: AssetOverride | None = None,
        *,
        required: Literal[True] = True,
    ) -> ResolvedAsset: ...

    @overload
    def resolve(
        self,
        key_or_name: str,
        override: AssetOverride | None = None,
        *,
        required: bool = True,
    ) -> ResolvedAsset | None: ...

    def resolve(
        self,
        key_or_name: str,
        override: AssetOverride | None = None,
        *,
        required: bool = True,
    ) -> ResolvedAsset | None:
        spec = get_asset_spec(key_or_name)
        ov = override if override is not None else self._overrides.get(spec.key)

        if ov is not None:
            asset: ResolvedAsset | None = self._resolve_override(spec, ov)
        else:
            asset = self._resolve_registry(spec, required=required)

        if asset is not None:
            self._resolved[spec.key] = asset
        return asset

    def _resolve_override(self, spec: DataAssetSpec, ov: AssetOverride) -> ResolvedAsset:
        release = str(ov.release or "").strip()
        if not release:
            param = asset_resource_param(spec)
            raise DataAssetOverrideError(
                f"override for data asset {spec.key!r} is missing required release identity; "
                f"pass --{param}-release <id> so the audit trail records what was substituted"
            )
        p = Path(ov.path).expanduser()
        if not p.is_file():
            raise DataAssetMissingError(
                f"override for data asset {spec.key!r} does not exist: {p}"
            )
        return ResolvedAsset(
            key=spec.key,
            path=p,
            release=release,
            sha256=sha256_file(p),
            license="user-supplied",
            provenance="user-override",
            note=str(ov.note or "").strip(),
        )

    def _resolve_registry(self, spec: DataAssetSpec, *, required: bool = True) -> ResolvedAsset | None:
        eff_version = _effective_version(self._version)
        hit = _find_local_data_asset_detailed(
            spec.key, verify_sha256=self._verify_sha256, version=self._version
        )
        if hit is not None:
            local, provenance, actual_sha = hit
            return ResolvedAsset(
                key=spec.key,
                path=local,
                release=eff_version,
                sha256=actual_sha if actual_sha is not None else sha256_file(local),
                license=spec.license,
                provenance=provenance,
            )

        if _auto_download_allowed(self._auto_download):
            try:
                fetched = fetch_data_assets(
                    groups=[spec.group], version=self._version, verify_sha256=self._verify_sha256
                )
                dl_hit = fetched.get(spec.key)
                if dl_hit is not None and dl_hit.is_file():
                    return ResolvedAsset(
                        key=spec.key,
                        path=dl_hit,
                        release=eff_version,
                        sha256=sha256_file(dl_hit),
                        license=spec.license,
                        provenance="download",
                    )
            except DataAssetError:
                if required:
                    raise
                return None

        if not required:
            return None

        raise _missing_asset_error(spec)

    def identity_record(self) -> dict[str, dict[str, Any]]:
        """Resolved-asset identities for state/query-ledger recording."""
        out: dict[str, dict[str, Any]] = {}
        for key, a in sorted(self._resolved.items()):
            rec: dict[str, Any] = {
                "path": str(a.path),
                "release": a.release,
                "sha256": a.sha256,
                "license": a.license,
                "provenance": a.provenance,
            }
            if a.note:
                rec["note"] = a.note
            out[key] = rec
        return out
