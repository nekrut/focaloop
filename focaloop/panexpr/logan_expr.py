"""ExpressionLoop 0.4.0 Logan unitig streaming engine (operon-aware equivalence-class EM)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..logan import _ipv4_session, fetch_ena_run_lengths, is_insdc_run, logan_unitigs_url
from ._medvedev_compile import ensure_user_native_cache_dir
from .catalog import Catalog, _strip_feature_prefix, effective_length, iter_features
from .manifest import StudyManifest
from .regime import available_ram_bytes
from .state import TARGET_COUNTS_SCHEMA

_DECOY_SENTINEL = "__FOCALOOP_DECOY__"
_COMPILE_LOCK = threading.Lock()
_INDEX_LOCK = threading.Lock()
_CURL_HTTP_RE = re.compile(r"__CURL_HTTP_STATUS__:(\d{3})")
_LOGAN_HEADER_KA_RE = re.compile(r"^>\S+.*\b(?:ka:f:|km:f:|KC:i:)[0-9]", re.ASCII)

# Minimum mean pre-error k-mer coverage per accession in at least one contrasted arm for Logan DE quantification.
LOGAN_MIN_QUANTIFIABLE_KMER_COV: float = 0.5
# Smooth lower floor on mu in 1 / (1 - exp(-max(mu, mu_floor))) so single-unitig noise is bounded at <=5.52x.
LOGAN_POISSON_MU_FLOOR: float = 0.20
LOGAN_GENE_COVERAGE_SCHEMA = pa.schema([
    ("sample", pa.string()),
    ("group_id", pa.string()),
    ("gene_id", pa.string()),
    ("kmer_coverage", pa.float64()),
    ("antisense_overlap", pa.bool_()),
])


def invert_logan_poisson_ge2(y_arr: np.ndarray) -> np.ndarray:
    """Invert ``y = mu * (1 - exp(-mu))`` (exact expected surviving mass of ``Poisson(mu)`` truncated at ``X >= 2``)."""
    y = np.maximum(0.0, np.asarray(y_arr, dtype=np.float64))
    mu = np.where(y < 1.0, np.sqrt(y), y + np.exp(-y))
    for _ in range(8):
        em = np.exp(-mu)
        f_val = mu * (1.0 - em) - y
        fp_val = 1.0 - em + mu * em
        step = np.where(fp_val > 1e-12, f_val / fp_val, 0.0)
        mu = np.maximum(0.0, mu - step)
    return np.where(y > 0.0, mu, 0.0)


def is_logan_unitig_fasta(path: str | Path) -> bool:
    """Return True if *path* is a readable local FASTA(.gz/.zst) file whose first header carries Logan abundance tags."""
    try:
        p = Path(path)
        if not p.is_file() or p.stat().st_size == 0:
            return False
        with open(p, "rb") as raw_fh:
            magic = raw_fh.read(4)
        chunk = b""
        if magic[:2] == b"\x1f\x8b":
            with gzip.open(p, "rb") as gz_fh:
                chunk = gz_fh.read(2048)
        elif magic == b"\x28\xb5\x2f\xfd":
            try:
                import zstandard as zstd

                with open(p, "rb") as zfh:
                    dctx = zstd.ZstdDecompressor()
                    with dctx.stream_reader(zfh) as reader:
                        chunk = reader.read(2048)
            except Exception:
                zbin = shutil.which("zstd")
                if not zbin:
                    return False
                proc = subprocess.Popen([zbin, "-dc", str(p)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                try:
                    assert proc.stdout is not None
                    chunk = proc.stdout.read(2048)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        proc.kill()
        else:
            with open(p, "rb") as fh:
                chunk = fh.read(2048)
        if not chunk:
            return False
        text = chunk.decode("ascii", errors="ignore")
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            return bool(_LOGAN_HEADER_KA_RE.match(s))
        return False
    except OSError:
        return False


class LoganZeroMappingError(RuntimeError):
    """Raised when Logan unitig streaming yields 0 unitigs, 0 mapped segments, or cannot fit RAM."""


class _AlignerSignalError(RuntimeError):
    def __init__(self, acc: str, aligner_rc: int, message: str) -> None:
        super().__init__(message)
        self.acc = acc
        self.aligner_rc = aligner_rc


def _bin_cache_dir() -> Path:
    cache_dir, _ = ensure_user_native_cache_dir(
        explicit_build_dir=os.environ.get("FOCALOOP_BUILD_NATIVE_DIR"),
        explicit_cache_root=os.environ.get("FOCALOOP_BIN_CACHE"),
        subdir_stem="focaloop_bins",
    )
    return cache_dir


def _ensure_c_binary(name: str, src_path: Path, *, force: bool = False) -> Path:
    """Locate a verified prebuilt binary in native_cache / sys.prefix, or compile into an 0700 user cache."""
    from .._native_cache import ensure_compiled_artifact

    return ensure_compiled_artifact(
        name,
        sources=(src_path,),
        shared=False,
        use_openmp=False,
        libs=("-lm",),
        prebuilt_names=(name,),
        cache_subdir="logan_expr_bins",
        cache_env_vars=("FOCALOOP_BIN_CACHE",),
        force=force,
    )


def ensure_expr_logan_bins() -> tuple[Path, Path]:
    csrc_dir = Path(__file__).resolve().parent / "csrc"
    prep = _ensure_c_binary("prep_expr_unitigs", csrc_dir / "prep_expr_unitigs.c")
    ec = _ensure_c_binary("expr_sam_ec_v2", csrc_dir / "expr_sam_ec_v2.c")
    return prep, ec


def detect_antisense_genes(gtf_path: Path) -> set[str]:
    """Identify genes with opposite-strand coding/exonic/gene overlap (>=20 bp) in the annotation."""
    id_to_parents: dict[str, list[str]] = {}
    id_to_aliases: dict[str, set[str]] = {}
    gene_level_ids: set[str] = set()
    all_feats = list(iter_features(gtf_path))
    for feat in all_feats:
        fid = feat.attrs.get("ID")
        if fid:
            parents = [p.strip() for p in (feat.attrs.get("Parent") or "").split(",") if p.strip()]
            if parents:
                id_to_parents[fid] = parents
            if feat.ftype in ("gene", "pseudogene", "ncRNA_gene"):
                gene_level_ids.add(fid)
            aliases = id_to_aliases.setdefault(fid, set())
            for attr_k in ("gene_id", "locus_tag", "old_locus_tag", "Name", "gene"):
                av = (feat.attrs.get(attr_k) or "").strip()
                if av:
                    aliases.add(_strip_feature_prefix(av))
            stripped_hyphen = re.sub(r"^(?:gene|rna|cds|exon)[-_:]", "", _strip_feature_prefix(fid), flags=re.IGNORECASE)
            if stripped_hyphen:
                aliases.add(stripped_hyphen)

    def _resolve_gids(feat) -> list[str]:
        if feat.attrs.get("gene_id"):
            g0 = _strip_feature_prefix(feat.attrs["gene_id"].strip())
            g1 = re.sub(r"^(?:gene|rna|cds|exon)[-_:]", "", g0, flags=re.IGNORECASE)
            return list(dict.fromkeys([x for x in (g0, g1) if x]))
        parents = [p.strip() for p in (feat.attrs.get("Parent") or "").split(",") if p.strip()]
        if not parents:
            raw_id = feat.attrs.get("ID") or feat.attrs.get("locus_tag") or ""
            if not raw_id:
                return []
            c0 = _strip_feature_prefix(raw_id)
            c1 = re.sub(r"^(?:gene|rna|cds|exon)[-_:]", "", c0, flags=re.IGNORECASE)
            res = [x for x in (c0, c1, *(id_to_aliases.get(raw_id) or ())) if x]
            return list(dict.fromkeys(res))
        out: list[str] = []
        for par in parents:
            cur = par
            seen: set[str] = set()
            while cur in id_to_parents and cur not in gene_level_ids and cur not in seen:
                seen.add(cur)
                nxt = id_to_parents[cur]
                if not nxt:
                    break
                cur = nxt[0]
            clean = _strip_feature_prefix(cur)
            clean2 = re.sub(r"^(?:gene|rna|cds|exon)[-_:]", "", clean, flags=re.IGNORECASE)
            for cand_id in (clean, clean2, *(id_to_aliases.get(cur) or ())):
                if cand_id and cand_id not in out:
                    out.append(cand_id)
        return out

    sub_ivs_by_gene: dict[str, set[tuple[str, int, int, str]]] = {}
    fallback_ivs_by_gene: dict[str, set[tuple[str, int, int, str]]] = {}
    for feat in all_feats:
        if feat.strand not in ("+", "-"):
            continue
        if feat.ftype in ("exon", "CDS"):
            for gid in _resolve_gids(feat):
                if gid:
                    sub_ivs_by_gene.setdefault(gid, set()).add((feat.contig, feat.start, feat.end, feat.strand))
        elif feat.ftype in (
            "gene", "pseudogene", "ncRNA_gene",
            "ncRNA", "lnc_RNA", "lncRNA", "rRNA", "tRNA", "snRNA", "snoRNA", "miRNA", "tmRNA",
        ):
            for gid in _resolve_gids(feat):
                if gid:
                    fallback_ivs_by_gene.setdefault(gid, set()).add((feat.contig, feat.start, feat.end, feat.strand))

    exons_by_chr: dict[str, list[tuple[int, int, str, str]]] = {}
    for gid in set(sub_ivs_by_gene) | set(fallback_ivs_by_gene):
        chosen = sub_ivs_by_gene.get(gid) or fallback_ivs_by_gene.get(gid) or set()
        for contig, s, e, st in chosen:
            exons_by_chr.setdefault(contig, []).append((s, e, st, gid))

    antisense: set[str] = set()
    for ivs in exons_by_chr.values():
        plus = sorted((s, e, g) for s, e, st, g in ivs if st == "+")
        minus = sorted((s, e, g) for s, e, st, g in ivs if st == "-")
        if not plus or not minus:
            continue
        j = 0
        for ps, pe, pg in plus:
            while j < len(minus) and minus[j][1] < ps:
                j += 1
            k = j
            while k < len(minus) and minus[k][0] <= pe:
                ms, me, mg = minus[k]
                if mg != pg and (min(pe, me) - max(ps, ms) + 1) >= 20:
                    antisense.add(pg)
                    antisense.add(mg)
                k += 1
    return antisense


def _predict_logan_index_ram(aligner_name: str, targets_bp: int) -> int:
    bp = max(0, int(targets_bp))
    if aligner_name == "bwa-mem2":
        return int(25.0 * bp + (256 << 20))
    if aligner_name == "bwa":
        return int(2.5 * bp + (128 << 20))
    return int(4.0 * bp + (128 << 20))


def _predict_logan_worker_ram(aligner_name: str, targets_bp: int) -> int:
    bp = max(0, int(targets_bp))
    if aligner_name == "bwa-mem2":
        return int(6.0 * bp + (128 << 20))
    if aligner_name == "bwa":
        return int(3.5 * bp + (256 << 20))
    return int(4.0 * bp + (128 << 20))


def _select_unitig_aligner(
    targets_bp: int = 0,
    ram_budget_bytes: int | None = None,
    log: Callable[[str], None] = lambda msg: None,
) -> tuple[str, str]:
    """Choose bwa-mem2 when RAM allows, falling back cleanly to classic bwa or minimap2 (#17)."""
    budget = int(ram_budget_bytes if ram_budget_bytes is not None else available_ram_bytes())
    installed: list[tuple[str, str]] = []
    for name in ("bwa-mem2", "bwa", "minimap2"):
        p = shutil.which(name)
        if p:
            installed.append((name, p))
    if not installed:
        raise RuntimeError("Logan ExpressionLoop requires bwa-mem2, bwa, or minimap2 on PATH")
    if targets_bp <= 0:
        return installed[0]
    max_idx_ram = int(0.80 * budget)
    skipped: list[str] = []
    for name, p in installed:
        need = _predict_logan_index_ram(name, targets_bp)
        if need <= max_idx_ram:
            if skipped:
                log(
                    f"Selected {name} for {targets_bp:,}-bp catalog within {budget / (1 << 30):.2f} GiB RAM budget "
                    f"(skipped {', '.join(skipped)})"
                )
            return name, p
        skipped.append(f"{name} (~{need / (1 << 30):.2f} GiB)")
    raise LoganZeroMappingError(
        f"Insufficient available RAM ({budget / (1 << 30):.2f} GiB) to index {targets_bp:,} bp Logan catalog "
        f"(predicted index RAM: {', '.join(skipped)})"
    )


def _build_aligner_index(aligner_name: str, aligner_bin: str, tx_fa: Path, log: Callable[[str], None]) -> None:
    if aligner_name == "bwa-mem2":
        marker = Path(str(tx_fa) + ".bwt.2bit.64")
        if marker.is_file() and marker.stat().st_size > 0:
            return
        with _INDEX_LOCK:
            if not (marker.is_file() and marker.stat().st_size > 0):
                t0 = time.time()
                log(f"Building bwa-mem2 transcriptome index ({tx_fa.stat().st_size / 1e6:.1f} MB)...")
                res = subprocess.run(
                    [aligner_bin, "index", str(tx_fa)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if res.returncode != 0:
                    err_tail = " | ".join((res.stderr or "").strip().splitlines()[-4:])
                    raise RuntimeError(
                        f"bwa-mem2 index failed with exit code {res.returncode}"
                        + (f": {err_tail}" if err_tail else "")
                    )
                log(f"bwa-mem2 index ready in {time.time() - t0:.1f}s")
    elif aligner_name == "bwa":
        marker = Path(str(tx_fa) + ".sa")
        if marker.is_file() and marker.stat().st_size > 0:
            return
        with _INDEX_LOCK:
            if not (marker.is_file() and marker.stat().st_size > 0):
                t0 = time.time()
                log(f"Building bwa transcriptome index ({tx_fa.stat().st_size / 1e6:.1f} MB)...")
                res = subprocess.run(
                    [aligner_bin, "index", str(tx_fa)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if res.returncode != 0:
                    err_tail = " | ".join((res.stderr or "").strip().splitlines()[-4:])
                    raise RuntimeError(
                        f"bwa index failed with exit code {res.returncode}"
                        + (f": {err_tail}" if err_tail else "")
                    )
                log(f"bwa index ready in {time.time() - t0:.1f}s")


def _aligner_cmd(aligner_name: str, aligner_bin: str, tx_fa: Path, threads: int) -> list[str]:
    if aligner_name == "bwa-mem2":
        return [aligner_bin, "mem", "-k", "15", "-T", "22", "-a", "-t", str(max(1, threads)), str(tx_fa), "-"]
    if aligner_name == "bwa":
        return [aligner_bin, "mem", "-k", "15", "-T", "22", "-a", "-t", str(max(1, threads)), str(tx_fa), "-"]
    # minimap2 fallback: retain near-equal paralog/ortholog secondary alignments for EM (L16)
    return [
        aligner_bin, "-x", "sr", "-k", "15", "-w", "5",
        "--secondary=yes", "-p", "0.95", "-N", "20", "-a",
        "-t", str(max(1, threads)), str(tx_fa), "-",
    ]


def _zstd_decompress_cmd(input_path: Path | None = None) -> list[str]:
    if shutil.which("zstd"):
        return ["zstd", "-dc", str(input_path)] if input_path is not None else ["zstd", "-dc"]
    if input_path is not None:
        return [
            sys.executable,
            "-c",
            (
                "import sys, zstandard\n"
                "with open(sys.argv[1], 'rb') as fh:\n"
                "    zstandard.ZstdDecompressor().copy_stream(fh, sys.stdout.buffer)\n"
            ),
            str(input_path),
        ]
    return [
        sys.executable,
        "-c",
        "import sys, zstandard; zstandard.ZstdDecompressor().copy_stream(sys.stdin.buffer, sys.stdout.buffer)",
    ]


def _resolve_logan_redirect_url(initial_url: str, max_hops: int = 5) -> str:
    from ..runners_expression import _check_remote_url_ssrf

    disallow_lb = os.environ.get("FOCALOOP_ALLOW_PRIVATE_URLS", "").strip() != "1"
    cur = _check_remote_url_ssrf(initial_url, disallow_loopback=disallow_lb, strict_allowlist=False)
    sess = _ipv4_session()
    for _ in range(max_hops):
        resp = sess.get(cur, stream=True, timeout=30.0, allow_redirects=False)
        try:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                if not loc:
                    break
                cur = _check_remote_url_ssrf(
                    urllib.parse.urljoin(cur, loc),
                    disallow_loopback=disallow_lb,
                    strict_allowlist=False,
                )
                continue
            return cur
        finally:
            resp.close()
    raise ValueError(f"Logan stream URL exceeded {max_hops} HTTP redirects: {initial_url}")


def _parse_curl_status(curl_err_path: Path) -> tuple[int, str]:
    if not curl_err_path.is_file():
        return 0, ""
    txt = curl_err_path.read_text(encoding="utf-8", errors="replace").strip()
    m = _CURL_HTTP_RE.search(txt)
    code = int(m.group(1)) if m else 0
    cleaned = _CURL_HTTP_RE.sub("", txt).strip()
    tail = " | ".join(ln.strip() for ln in cleaned.splitlines() if ln.strip())[-500:]
    return code, tail


def stream_logan_expression_run(
    acc: str,
    *,
    tx_fa: Path,
    tx2gene: Path,
    out_dir: Path,
    prep_bin: Path,
    ec_bin: Path,
    aligner_name: str,
    aligner_bin: str,
    threads: int = 2,
    min_ka: float = 0.0,
    local_unitigs_path: Path | None = None,
    log: Callable[[str], None] = lambda msg: None,
) -> dict[str, Any]:
    """Stream one run's Logan unitigs through prep_expr_unitigs -> aligner -> expr_sam_ec_v2."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_bp = out_dir / f"{acc}.bp.tsv"
    curl_err = out_dir / f"{acc}.curl.err"
    prep_err = out_dir / f"{acc}.prep.err"
    aln_err = out_dir / f"{acc}.aln.err"
    ec_err = out_dir / f"{acc}.ec.err"

    active_url = logan_unitigs_url(acc) if local_unitigs_path is None else ""

    def _run_once(a_name: str, a_bin: str, fetch_url: str) -> tuple[list[int], int]:
        wbytes = 0
        procs: list[subprocess.Popen] = []
        p_curl: subprocess.Popen | None = None
        p_decomp: subprocess.Popen | None = None
        curl_err.unlink(missing_ok=True)

        def _pipe_and_count(src_stream, dst_stream) -> None:
            nonlocal wbytes
            try:
                while True:
                    chunk = src_stream.read(1 << 18)
                    if not chunk:
                        break
                    wbytes += len(chunk)
                    dst_stream.write(chunk)
            except (BrokenPipeError, OSError):
                pass
            finally:
                for st in (dst_stream, src_stream):
                    try:
                        st.close()
                    except Exception:
                        pass

        with open(curl_err, "wb") as f_cerr, open(prep_err, "wb") as f_perr, open(aln_err, "wb") as f_aerr, open(ec_err, "wb") as f_eerr:
            if local_unitigs_path is not None:
                lp = Path(local_unitigs_path)
                wbytes = lp.stat().st_size
                with open(lp, "rb") as fh:
                    magic = fh.read(4)
                if magic == b"\x28\xb5\x2f\xfd":
                    p_decomp = subprocess.Popen(_zstd_decompress_cmd(lp), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    prep_stdin = p_decomp.stdout
                    procs.append(p_decomp)
                elif magic[:2] == b"\x1f\x8b":
                    p_decomp = subprocess.Popen(["gzip", "-dc", str(lp)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    prep_stdin = p_decomp.stdout
                    procs.append(p_decomp)
                else:
                    prep_stdin = open(lp, "rb")
                feeder = None
            else:
                p_curl = subprocess.Popen(
                    [
                        "curl", "-4", "-sS", "--max-redirs", "0", "--fail",
                        "--connect-timeout", "30",
                        "--speed-limit", "1024",
                        "--speed-time", "120",
                        "-w", "%{stderr}\n__CURL_HTTP_STATUS__:%{http_code}\n",
                        fetch_url,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=f_cerr,
                )
                p_decomp = subprocess.Popen(_zstd_decompress_cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                procs.extend([p_curl, p_decomp])
                feeder = threading.Thread(target=_pipe_and_count, args=(p_curl.stdout, p_decomp.stdin), daemon=True)
                feeder.start()
                prep_stdin = p_decomp.stdout

            p_prep = subprocess.Popen(
                [str(prep_bin), str(min_ka)],
                stdin=prep_stdin,
                stdout=subprocess.PIPE,
                stderr=f_perr,
            )
            p_aln = subprocess.Popen(
                _aligner_cmd(a_name, a_bin, tx_fa, threads),
                stdin=p_prep.stdout,
                stdout=subprocess.PIPE,
                stderr=f_aerr,
            )
            p_ec = subprocess.Popen(
                [str(ec_bin), str(tx2gene), str(out_bp)],
                stdin=p_aln.stdout,
                stdout=subprocess.DEVNULL,
                stderr=f_eerr,
            )
            procs.extend([p_prep, p_aln, p_ec])

            if p_decomp is not None and p_decomp.stdout is not None:
                p_decomp.stdout.close()
            elif local_unitigs_path is not None and hasattr(prep_stdin, "close"):
                prep_stdin.close()
            if p_prep.stdout is not None:
                p_prep.stdout.close()
            if p_aln.stdout is not None:
                p_aln.stdout.close()

            if feeder is not None:
                feeder.join()
            rcs_rev = []
            for proc in reversed(procs):
                if proc is p_curl and proc.poll() is None:
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                rcs_rev.append(proc.wait())
            return list(reversed(rcs_rev)), wbytes

    retry_base_s = float(os.environ.get("FOCALOOP_LOGAN_RETRY_BASE_S", "2.0"))
    rcs, wire_bytes = _run_once(aligner_name, aligner_bin, active_url)
    if local_unitigs_path is None and len(rcs) == 5 and rcs[0] != 0:
        http_code_r, _ = _parse_curl_status(curl_err)
        if http_code_r in (301, 302, 303, 307, 308):
            active_url = _resolve_logan_redirect_url(active_url)
            rcs, wire_bytes = _run_once(aligner_name, aligner_bin, active_url)
    # Full-pipeline retry on transient S3/curl network errors AND HTTP 429/500/502/503/504 (L15)
    for retry_i in range(3):
        if local_unitigs_path is not None or len(rcs) != 5 or rcs[0] == 0:
            break
        curl_rc = rcs[0]
        http_code, _ctail = _parse_curl_status(curl_err)
        transient_net = curl_rc in (6, 7, 18, 28, 35, 52, 56, 92)
        transient_http = (curl_rc == 22 and http_code in (429, 500, 502, 503, 504))
        if transient_net or transient_http:
            wait_s = retry_base_s * (2 ** retry_i)
            log(
                f"Transient Logan download error for {acc} "
                f"(curl rc={curl_rc}, http={http_code or 'n/a'}), retrying in {wait_s:.1f}s ({retry_i + 1}/3)..."
            )
            if wait_s > 0:
                time.sleep(wait_s)
            rcs, wire_bytes = _run_once(aligner_name, aligner_bin, active_url)
        else:
            break

    aln_rc_idx = len(rcs) - 2
    if any(rc != 0 for rc in rcs):
        aln_tail = " | ".join(aln_err.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-4:]) if aln_err.is_file() else ""
        http_code, curl_tail = _parse_curl_status(curl_err)
        if aln_rc_idx >= 0 and rcs[aln_rc_idx] < 0:
            raise _AlignerSignalError(
                acc,
                rcs[aln_rc_idx],
                f"Logan aligner {aligner_name} terminated with signal {rcs[aln_rc_idx]} on {acc}"
                + (f" aln_err={aln_tail}" if aln_tail else ""),
            )
        extra_parts = []
        if http_code:
            extra_parts.append(f"http={http_code}")
        if curl_tail:
            extra_parts.append(f"curl_err={curl_tail}")
        if aln_tail:
            extra_parts.append(f"aln_err={aln_tail}")
        raise RuntimeError(
            f"Logan unitig stream failed for {acc} (exit codes={rcs})"
            + (f" ({', '.join(extra_parts)})" if extra_parts else "")
        )
    curl_err.unlink(missing_ok=True)

    wall_s = time.time() - t0
    try:
        ptxt = prep_err.read_text(encoding="utf-8").strip().splitlines()
        prep_m = json.loads(ptxt[-1]) if ptxt else None
    except Exception as exc:
        raise LoganZeroMappingError(f"Invalid prep_expr_unitigs telemetry JSON for {acc}: {exc}") from exc
    try:
        etxt = ec_err.read_text(encoding="utf-8").strip().splitlines()
        ec_m = json.loads(etxt[-1]) if etxt else None
    except Exception as exc:
        raise LoganZeroMappingError(f"Invalid expr_sam_ec_v2 telemetry JSON for {acc}: {exc}") from exc

    if not isinstance(prep_m, dict) or not isinstance(ec_m, dict):
        raise LoganZeroMappingError(f"Missing stage telemetry JSON for Logan run {acc}")

    n_unitigs = int(prep_m.get("n_unitigs", 0))
    kept_unitigs = int(prep_m.get("kept_unitigs", 0))
    mapped_seg = int(ec_m.get("mapped_seg", 0))
    uniq_seg = int(ec_m.get("uniq_seg", 0))
    multi_seg = int(ec_m.get("multi_seg", 0))

    if n_unitigs <= 0 or kept_unitigs <= 0:
        raise LoganZeroMappingError(
            f"Logan unitig archive for {acc} yielded 0 usable unitigs (n_unitigs={n_unitigs}, kept_unitigs={kept_unitigs})"
        )
    if mapped_seg <= 0:
        raise LoganZeroMappingError(
            f"Logan unitigs for {acc} produced 0 mapped segments against the reference catalog"
        )
    if not out_bp.is_file():
        raise LoganZeroMappingError(f"Logan equivalence-class output file missing for {acc}: {out_bp}")
    if "expressed_genes" in ec_m:
        exp_rows = int(ec_m["expressed_genes"])
        with open(out_bp, "rb") as fh_bp:
            n_lines = sum(1 for _ in fh_bp)
        data_rows = max(0, n_lines - 1)
        if data_rows != exp_rows:
            raise LoganZeroMappingError(
                f"Truncated Logan bp.tsv for {acc}: expected {exp_rows} expressed gene rows, saw {data_rows}"
            )

    return {
        "run_id": acc,
        "bp_tsv": str(out_bp),
        "wall_s": round(wall_s, 2),
        "wire_bytes": int(wire_bytes),
        "n_unitigs": n_unitigs,
        "kept_unitigs": kept_unitigs,
        "total_kmer_mass": float(prep_m.get("total_kmer_mass", 0.0) or 0.0),
        "kept_kmer_mass": float(prep_m.get("kept_kmer_mass", 0.0) or 0.0),
        "mapped_seg": mapped_seg,
        "uniq_seg": uniq_seg,
        "multi_seg": multi_seg,
    }


def _write_logan_gene_abundances_tsv(
    out_path: Path,
    counts_by_sample_group: dict[str, dict[str, float]],
    sample_cond: dict[str, str],
    samples: list[str],
    group_ids: list[str],
    rep_target: dict[str, Any],
) -> None:
    """Write honest gene-group TPM table without fabricated isoform_fraction_psi (#10)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow([
            "sample", "condition", "group_id", "gene_id", "symbol",
            "biotype", "length_bp", "effective_count", "gene_tpm",
        ])
        eff_len_by_gid = {
            gid: effective_length(float(rep_target[gid].length))
            for gid in group_ids
        }
        for sname in samples:
            s_counts = counts_by_sample_group.get(sname, {})
            rsum = 0.0
            for gid in group_ids:
                c = s_counts.get(gid, 0.0)
                if c > 0.0:
                    rsum += c / eff_len_by_gid[gid]
            scale = (1e6 / rsum) if rsum > 0.0 else 0.0
            cond = sample_cond.get(sname, "")
            for gid in group_ids:
                tgt = rep_target[gid]
                c = float(s_counts.get(gid, 0.0))
                rate = (c / eff_len_by_gid[gid]) if c > 0.0 else 0.0
                tpm = rate * scale
                writer.writerow([
                    sname,
                    cond,
                    gid,
                    tgt.gene_id,
                    tgt.symbol,
                    tgt.biotype,
                    int(tgt.length),
                    f"{c:.6g}",
                    f"{tpm:.6g}",
                ])


def run_logan_expression_cohort(
    *,
    catalog: Catalog,
    manifest: StudyManifest,
    sample_meta_df: pd.DataFrame,
    contrast_list: list[str],
    design: str,
    gtf_path: Path,
    work_dir: Path,
    pan_state_dir: Path,
    threads: int = 4,
    min_ka: float = 0.0,
    local_unitig_map: dict[str, Path] | None = None,
    write_transcript_table: bool = False,
    out_gene_abundances_tsv: Path | None = None,
    ram_budget_bytes: int | None = None,
    log: Callable[[str], None] = lambda msg: None,
) -> dict[str, Any]:
    """Quantify an entire RNA-seq cohort from Logan unitigs and run PyDESeq2 + state export."""
    t0 = time.time()
    rna_runs = manifest.rna_runs
    if not rna_runs:
        raise ValueError("Logan ExpressionLoop requires at least one RNA run in the cohort manifest")
    if local_unitig_map:
        missing_local = [r.run_id for r in rna_runs if r.run_id not in local_unitig_map]
        if missing_local:
            raise ValueError(
                "Mixed Logan unitig and raw-read inputs in one cohort are refused "
                f"(runs missing from local_unitig_map: {', '.join(missing_local[:5])})"
            )
        non_unitig_local = [
            r.run_id for r in rna_runs if not is_logan_unitig_fasta(local_unitig_map[r.run_id])
        ]
        if non_unitig_local:
            raise ValueError(
                "Mixed or non-unitig local inputs in Logan ExpressionLoop are refused "
                f"(non-unitig file(s) for run(s): {', '.join(non_unitig_local[:5])})"
            )
    else:
        non_insdc = [r.run_id for r in rna_runs if not is_insdc_run(r.run_id)]
        if non_insdc:
            raise ValueError(
                "Mixed Logan unitig and non-INSDC inputs in one cohort are refused "
                f"(non-INSDC run(s): {', '.join(non_insdc[:5])})"
            )
    prep_bin, ec_bin = ensure_expr_logan_bins()
    targets_bp = sum(int(t.length) for t in catalog.targets.values())
    budget = int(ram_budget_bytes if ram_budget_bytes is not None else available_ram_bytes())
    aligner_name, aligner_bin = _select_unitig_aligner(targets_bp=targets_bp, ram_budget_bytes=budget, log=log)

    logan_work = work_dir / "logan_expr"
    logan_work.mkdir(parents=True, exist_ok=True)
    tx_fa = logan_work / "targets.fna"
    tx2gene_p = logan_work / "tx2gene.tsv"
    catalog.write_fasta(tx_fa)

    with open(tx2gene_p, "w", encoding="utf-8") as fh:
        fh.write("transcript_id\tgene_id\n")
        for tgt in catalog.targets.values():
            gid = _DECOY_SENTINEL if tgt.is_decoy else tgt.group_id
            fh.write(f"{tgt.target_id}\t{gid}\n")

    try:
        _build_aligner_index(aligner_name, aligner_bin, tx_fa, log)
    except RuntimeError as idx_exc:
        bwa_fallback = shutil.which("bwa")
        if (
            aligner_name == "bwa-mem2"
            and bwa_fallback
            and _predict_logan_index_ram("bwa", targets_bp) <= int(0.80 * budget)
        ):
            log(f"bwa-mem2 index failed ({idx_exc}), switching entire cohort to classic bwa...")
            aligner_name, aligner_bin = "bwa", bwa_fallback
            _build_aligner_index(aligner_name, aligner_bin, tx_fa, log)
        else:
            raise

    antisense_genes = detect_antisense_genes(gtf_path)

    rna_runs = manifest.rna_runs
    # Reuse ENA metadata already fetched by resolve_expression_manifest only when base_count was actually present (#14, Todo 7)
    ena_meta: dict[str, dict[str, Any]] = {}
    missing_insdc: list[str] = []
    for r in rna_runs:
        pre_em = (r.extra or {}).get("_ena_meta") if r.extra else None
        has_valid_pre = (
            isinstance(pre_em, dict)
            and bool(pre_em.get("kmers_per_frag"))
            and bool(pre_em.get("has_base_count", True))
        )
        if has_valid_pre:
            assert isinstance(pre_em, dict)
            ena_meta[r.run_id.upper()] = pre_em
            # Still enrich PE runs lacking spots_with_mates if INSDC
            if pre_em.get("layout") == "PE" and "spots_with_mates" not in pre_em and is_insdc_run(r.run_id):
                missing_insdc.append(r.run_id.upper())
        elif is_insdc_run(r.run_id):
            missing_insdc.append(r.run_id.upper())
    missing_insdc = list(dict.fromkeys(missing_insdc))
    if missing_insdc:
        fetched_em = fetch_ena_run_lengths(missing_insdc)
        for acc_k, f_val in fetched_em.items():
            prev_em = ena_meta.get(acc_k)
            if prev_em is not None and int(prev_em.get("fastq_bytes", 0)) > 0 and int(f_val.get("fastq_bytes", 0)) <= 0:
                f_val = {**f_val, "fastq_bytes": int(prev_em["fastq_bytes"])}
            ena_meta[acc_k] = f_val
        for acc_m in missing_insdc:
            if acc_m not in ena_meta:
                single_em = fetch_ena_run_lengths([acc_m])
                ena_meta.update(single_em)

    est_raw_bytes = 0
    for r in rna_runs:
        em = ena_meta.get(r.run_id.upper())
        est_raw_bytes += (int(em.get("fastq_bytes", 0)) if em else 0) or int(r.total_bytes)

    # Deduplicate by run_id so duplicate entries never race on {run_id}.bp.tsv (L2)
    unique_runs_map: dict[str, Any] = {}
    for r in rna_runs:
        unique_runs_map.setdefault(r.run_id, r)
    unique_runs = list(unique_runs_map.values())

    runs_out_dir = logan_work / "runs"
    runs_out_dir.mkdir(parents=True, exist_ok=True)
    stats_by_run: dict[str, dict[str, Any]] = {}
    kpf_fallback_runs: list[str] = []
    kpf_unitig_est_runs: list[str] = []

    try:
        live_budget = int(ram_budget_bytes if ram_budget_bytes is not None else available_ram_bytes())
        worker_ram = _predict_logan_worker_ram(aligner_name, targets_bp)
        ram_cap_workers = max(1, int(0.65 * live_budget) // max(1, worker_ram))
        cpu_cap_workers = max(1, min(10, threads // 2 if threads >= 4 else 1))
        n_workers = max(1, min(len(unique_runs), ram_cap_workers, cpu_cap_workers))

        while True:
            pending = [r for r in unique_runs if r.run_id not in stats_by_run]
            if not pending:
                break
            cur_workers = max(1, min(n_workers, len(pending)))
            aln_threads = max(1, threads // cur_workers)
            log(
                f"Streaming {len(pending)} Logan unitig archive(s) with {aligner_name} "
                f"({cur_workers} worker(s) x {aln_threads} threads)..."
            )

            def _one(r_item):
                lpath = (local_unitig_map or {}).get(r_item.run_id)
                return stream_logan_expression_run(
                    r_item.run_id,
                    tx_fa=tx_fa,
                    tx2gene=tx2gene_p,
                    out_dir=runs_out_dir,
                    prep_bin=prep_bin,
                    ec_bin=ec_bin,
                    aligner_name=aligner_name,
                    aligner_bin=aligner_bin,
                    threads=aln_threads,
                    min_ka=min_ka,
                    local_unitigs_path=lpath,
                    log=log,
                )

            wave_signal_err: _AlignerSignalError | None = None
            with ThreadPoolExecutor(max_workers=cur_workers) as ex:
                futs = {ex.submit(_one, r_item): r_item for r_item in pending}
                for fut in futs:
                    try:
                        st = fut.result()
                        stats_by_run[st["run_id"]] = st
                    except _AlignerSignalError as sig_exc:
                        if wave_signal_err is None:
                            wave_signal_err = sig_exc
                    except Exception:
                        for other_f in futs:
                            other_f.cancel()
                        raise

            if wave_signal_err is not None:
                if wave_signal_err.aligner_rc == -9 and cur_workers > 1:
                    n_workers = max(1, cur_workers // 2)
                    log(
                        f"{aligner_name} killed by SIGKILL (-9, likely OOM) on {wave_signal_err.acc}, "
                        f"halving concurrency to {n_workers} worker(s) and retrying remaining runs..."
                    )
                    continue
                bwa_bin = shutil.which("bwa")
                if (
                    aligner_name == "bwa-mem2"
                    and bwa_bin
                    and _predict_logan_index_ram("bwa", targets_bp) <= int(0.80 * budget)
                ):
                    log(
                        f"bwa-mem2 exited with signal {wave_signal_err.aligner_rc} on {wave_signal_err.acc}, "
                        "switching entire cohort to classic bwa for uniform quantification..."
                    )
                    aligner_name, aligner_bin = "bwa", bwa_bin
                    _build_aligner_index(aligner_name, aligner_bin, tx_fa, log)
                    stats_by_run.clear()
                    worker_ram = _predict_logan_worker_ram(aligner_name, targets_bp)
                    ram_cap_workers = max(1, int(0.75 * budget) // max(1, worker_ram))
                    n_workers = max(1, min(len(unique_runs), ram_cap_workers, cpu_cap_workers))
                    continue
                raise RuntimeError(str(wave_signal_err)) from wave_signal_err

        run_stats = [stats_by_run[r.run_id] for r in rna_runs]

        # Build representative target per group_id for TARGET_COUNTS_SCHEMA + Focaloop Query compatibility
        rep_target: dict[str, Any] = {}
        for tgt in catalog.targets.values():
            if tgt.is_decoy:
                continue
            cur = rep_target.get(tgt.group_id)
            if cur is None or (tgt.assembly_id == catalog.primary_assembly and cur.assembly_id != catalog.primary_assembly):
                rep_target[tgt.group_id] = tgt
        group_ids = sorted(rep_target.keys())

        from .solver import DE_EXCLUDED_BIOTYPES

        excluded_bt = set(DE_EXCLUDED_BIOTYPES)
        de_group_ids = [
            gid for gid in group_ids
            if not str(rep_target[gid].biotype or "").startswith("decoy")
            and str(rep_target[gid].biotype or "") not in excluded_bt
        ]
        if not de_group_ids:
            de_group_ids = list(group_ids)
        de_group_set = set(de_group_ids)

        meta_idx = sample_meta_df.set_index("sample") if "sample" in sample_meta_df.columns else sample_meta_df.copy()
        meta_idx = meta_idx[~meta_idx.index.duplicated(keep="first")]
        samples = list(meta_idx.index)
        sample_cond = {
            str(s): str(meta_idx.loc[s, "condition"]) if "condition" in meta_idx.columns else ""
            for s in samples
        }
        counts_mat = pd.DataFrame(0.0, index=de_group_ids, columns=samples)
        avar_mat = pd.DataFrame(0.0, index=de_group_ids, columns=samples)
        lam_sum_mat = pd.DataFrame(0.0, index=de_group_ids, columns=samples)
        runs_per_sample: dict[str, int] = {}
        for r in rna_runs:
            if r.sample in counts_mat.columns:
                runs_per_sample[r.sample] = runs_per_sample.get(r.sample, 0) + 1
        need_gene_tsv = out_gene_abundances_tsv is not None
        counts_by_sample_group: dict[str, dict[str, float]] = {s: {} for s in samples} if need_gene_tsv else {}

        # Effective k-mer span per gene group (accounting for ~50 bp mRNA fragment end-taper)
        span_by_gid: dict[str, float] = {
            gid: max(31.0, float(rep_target[gid].length) - 50.0)
            for gid in group_ids
        }

        # Pre-parse per-run bp.tsv, invert Poisson(mu) ka>=2 truncation, and determine per-run denominator & plateau
        parsed_corr_cache: dict[str, list[tuple[str, float, float, float]]] = {}
        run_denom: dict[str, float] = {}
        run_plateau: dict[str, float] = {}

        for r_u in unique_runs:
            rid = r_u.run_id
            st_u = stats_by_run[rid]
            bp_path = Path(st_u["bp_tsv"])
            raw_gids: list[str] = []
            raw_mid: list[float] = []
            raw_uniq: list[float] = []
            if bp_path.is_file():
                with open(bp_path, "r", encoding="utf-8") as fh_bp:
                    reader = csv.DictReader(fh_bp, delimiter="\t")
                    for row in reader:
                        gid = str(row.get("gene") or "")
                        if not gid or gid == _DECOY_SENTINEL or gid not in rep_target:
                            continue
                        mb = float(row["midpoint_bp"])
                        if mb <= 0.0:
                            continue
                        raw_gids.append(gid)
                        raw_mid.append(mb)
                        raw_uniq.append(float(row["uniq_bp"]))

            if raw_gids:
                order_g = np.argsort(np.asarray(raw_gids, dtype=object))
                gids_sorted = [raw_gids[int(i)] for i in order_g]
                mid_arr = np.asarray([raw_mid[int(i)] for i in order_g], dtype=np.float64)
                uniq_arr = np.asarray([raw_uniq[int(i)] for i in order_g], dtype=np.float64)
                span_arr = np.asarray([span_by_gid[g] for g in gids_sorted], dtype=np.float64)
                y_arr = mid_arr / span_arr
                mu_hat_arr = invert_logan_poisson_ge2(y_arr)
                mu_eff_arr = np.maximum(mu_hat_arr, LOGAN_POISSON_MU_FLOOR)
                tau_arr = 1.0 / (1.0 - np.exp(-mu_eff_arr))
                corr_mid_arr = mid_arr * tau_arr
                corr_uniq_arr = uniq_arr * tau_arr
                sum_mid = float(mid_arr.sum())
                c_trunc_r = min(2.5, max(1.0, float(corr_mid_arr.sum()) / max(1.0, sum_mid)))
                parsed_corr_cache[rid] = list(
                    zip(gids_sorted, corr_mid_arr.tolist(), corr_uniq_arr.tolist(), mu_hat_arr.tolist())
                )
            else:
                c_trunc_r = 1.0
                parsed_corr_cache[rid] = []

            acc_u = rid.upper()
            em = ena_meta.get(acc_u)
            pre_em = (r_u.extra or {}).get("_ena_meta") if r_u.extra else None
            if em is None and isinstance(pre_em, dict):
                em = pre_em
            kept_km = float(st_u.get("kept_kmer_mass", 0.0) or 0.0)
            lay_u = str((em or {}).get("layout") or r_u.layout or "SE").upper()
            mates_u = 2 if lay_u in ("PE", "PAIRED") else 1
            rc_em = int((em or {}).get("read_count", 0) or 0)
            bc_em = int((em or {}).get("base_count", 0) or 0)
            swm_em = int((em or {}).get("spots_with_mates", 0) or 0)
            has_bc = bool((em or {}).get("has_base_count", False)) or (rc_em > 0 and bc_em > 0)
            explicit_rc_flag = bool((r_u.extra or {}).get("_explicit_read_count", False))
            eff_rc = rc_em if rc_em > 0 else (int(r_u.read_count) if (explicit_rc_flag or local_unitig_map is None) else 0)

            if has_bc and rc_em > 0 and bc_em > 0:
                n_raw_mates = (rc_em + swm_em) if (mates_u == 2 and 0 < swm_em <= rc_em) else (rc_em * mates_u)
                mate_len = max(31.0, float(bc_em) / float(max(1, n_raw_mates)))
                kpf_mate = max(1.0, mate_len - 30.0)
                exp_tot_kmers = float(n_raw_mates) * kpf_mate
                if kept_km > 0.0 and exp_tot_kmers > 0.0:
                    raw_p = (kept_km * c_trunc_r) / exp_tot_kmers
                    plateau_r = min(0.99, max(0.45, raw_p)) if (0.35 <= raw_p <= 1.05) else 0.85
                else:
                    plateau_r = 0.85
                if mates_u == 2 and 0 < swm_em < rc_em:
                    denom_r = max(1.0, (exp_tot_kmers * plateau_r) / float(swm_em))
                else:
                    denom_r = max(1.0, (float(mates_u) * kpf_mate) * plateau_r)
            elif eff_rc > 0 and kept_km > 0.0:
                # Todo 7: derive exact fragment scaling from unitig k-mer mass and read_count when base_count is absent
                raw_denom = (kept_km * c_trunc_r) / float(eff_rc)
                denom_r = max(1.0, raw_denom)
                plateau_r = 0.85
                kpf_unitig_est_runs.append(rid)
            elif em and float(em.get("kmers_per_frag", 0.0) or 0.0) >= 2.0 and em.get("has_base_count", True):
                kpf_nom = float(em["kmers_per_frag"])
                plateau_r = 0.85
                denom_r = max(1.0, kpf_nom * plateau_r)
            else:
                plateau_r = 0.85
                denom_r = max(1.0, float(mates_u * 70.0) * plateau_r)
                kpf_fallback_runs.append(rid)

            run_denom[rid] = denom_r
            run_plateau[rid] = plateau_r
            st_u["effective_kpf_denom"] = round(denom_r, 4)
            st_u["estimated_plateau"] = round(plateau_r, 4)
            st_u["truncation_mass_factor"] = round(c_trunc_r, 4)

        if kpf_unitig_est_runs:
            log(
                f"Estimated k-mer-to-fragment scaling directly from unitig k-mer mass and read_count for "
                f"{len(kpf_unitig_est_runs)} run(s) lacking base_count ({', '.join(kpf_unitig_est_runs[:5])})"
            )
        if kpf_fallback_runs:
            log(
                f"WARNING: Read-length and read-count metadata unavailable for {len(kpf_fallback_runs)} run(s) "
                f"({', '.join(kpf_fallback_runs[:5])}) - falling back to 100-bp nominal k-mer scaling"
            )

        # Stream per-run Arrow batches directly into target_counts.parquet via ParquetWriter (#19)
        pan_state_dir.mkdir(parents=True, exist_ok=True)
        tc_final = pan_state_dir / "target_counts.parquet"
        tc_tmp = pan_state_dir / f".target_counts.parquet.{os.getpid()}.tmp"
        wrote_any_batch = False

        with pq.ParquetWriter(tc_tmp, TARGET_COUNTS_SCHEMA, compression="zstd") as writer:
            for r in rna_runs:
                denom_r = run_denom[r.run_id]
                plat_r = max(0.10, run_plateau[r.run_id])
                corr_rows = parsed_corr_cache.get(r.run_id, ())

                m_rows = 0
                c_tids: list[str] = []
                c_asms: list[str] = []
                c_gids: list[str] = []
                c_grps: list[str] = []
                c_syms: list[str] = []
                c_bts: list[str] = []
                c_lens: list[int] = []
                c_us: list[float] = []
                c_eff: list[float] = []
                c_var: list[float] = []

                s_grp_acc = counts_by_sample_group.get(r.sample) if need_gene_tsv else None
                in_samples = r.sample in counts_mat.columns

                for gid, corr_mid_bp, corr_uniq_bp, mu_hat_g in corr_rows:
                    tot_c = corr_mid_bp / denom_r
                    if tot_c <= 0.0:
                        continue
                    uniq_c = corr_uniq_bp / denom_r
                    ambig_v = 0.25 * max(0.0, tot_c - uniq_c)
                    if gid in de_group_set and in_samples:
                        counts_mat.at[gid, r.sample] += tot_c
                        avar_mat.at[gid, r.sample] += ambig_v
                        lam_sum_mat.at[gid, r.sample] += (mu_hat_g / plat_r)
                    if s_grp_acc is not None:
                        s_grp_acc[gid] = s_grp_acc.get(gid, 0.0) + tot_c
                    tgt = rep_target[gid]
                    g_asm_set = {t_m.assembly_id for t_m in catalog.groups.get(gid, ()) if not t_m.is_decoy}
                    if len(g_asm_set) > 1:
                        c_tids.append(f"group:{gid}")
                        c_asms.append("")
                    else:
                        c_tids.append(tgt.target_id)
                        c_asms.append(tgt.assembly_id)
                    c_gids.append(tgt.gene_id)
                    c_grps.append(gid)
                    c_syms.append(tgt.symbol)
                    c_bts.append(tgt.biotype)
                    c_lens.append(int(tgt.length))
                    c_us.append(float(uniq_c))
                    c_eff.append(float(tot_c))
                    c_var.append(float(ambig_v))
                    m_rows += 1

                if m_rows > 0:
                    wrote_any_batch = True
                    zeros_f = pa.array(np.zeros(m_rows, dtype=np.float64), pa.float64())
                    ones_f = pa.array(np.ones(m_rows, dtype=np.float64), pa.float64())
                    var_arr = pa.array(c_var, pa.float64())
                    batch_tbl = pa.table(
                        {
                            "run_id": pa.repeat(pa.scalar(r.run_id, pa.string()), m_rows),
                            "sample": pa.repeat(pa.scalar(r.sample, pa.string()), m_rows),
                            "condition": pa.repeat(pa.scalar(r.condition, pa.string()), m_rows),
                            "target_id": pa.array(c_tids, pa.string()),
                            "assembly_id": pa.array(c_asms, pa.string()),
                            "gene_id": pa.array(c_gids, pa.string()),
                            "group_id": pa.array(c_grps, pa.string()),
                            "symbol": pa.array(c_syms, pa.string()),
                            "biotype": pa.array(c_bts, pa.string()),
                            "length_bp": pa.array(c_lens, pa.int32()),
                            "unique_sense": pa.array(c_us, pa.float64()),
                            "unique_antisense": zeros_f,
                            "effective_count": pa.array(c_eff, pa.float64()),
                            "assignment_variance": var_arr,
                            "group_assignment_variance": var_arr,
                            "wgs_dna_reads": zeros_f,
                            "dna_present_prob": ones_f,
                        },
                        schema=TARGET_COUNTS_SCHEMA,
                    )
                    writer.write_table(batch_tbl)

            if not wrote_any_batch:
                writer.write_table(
                    pa.Table.from_pydict({f.name: [] for f in TARGET_COUNTS_SCHEMA}, schema=TARGET_COUNTS_SCHEMA)
                )
        os.replace(tc_tmp, tc_final)
        parsed_corr_cache.clear()

        # Persist per-(sample, group_id) mean accession k-mer coverage + antisense flag for warm queries & diagnostics
        n_runs_vec = pd.Series(
            [max(1, int(runs_per_sample.get(s, 1))) for s in samples],
            index=samples,
            dtype=np.float64,
        )
        lam_by_sample_mat = lam_sum_mat.div(n_runs_vec, axis=1)
        cov_final = pan_state_dir / "logan_gene_coverage.parquet"
        cov_tmp = pan_state_dir / f".logan_gene_coverage.parquet.{os.getpid()}.tmp"
        gids_arr = np.asarray(de_group_ids, dtype=object)
        gene_ids_arr = np.asarray([rep_target[g].gene_id for g in de_group_ids], dtype=object)
        as_arr = np.asarray([rep_target[g].gene_id in antisense_genes or g in antisense_genes for g in de_group_ids], dtype=bool)
        cov_batches: list[pa.Table] = []
        for s_col in samples:
            cov_vals = lam_by_sample_mat[s_col].to_numpy(dtype=np.float64)
            nz = cov_vals > 0.0
            if np.any(nz):
                n_nz = int(nz.sum())
                cov_batches.append(
                    pa.table(
                        {
                            "sample": pa.repeat(pa.scalar(str(s_col), pa.string()), n_nz),
                            "group_id": pa.array(gids_arr[nz].tolist(), pa.string()),
                            "gene_id": pa.array(gene_ids_arr[nz].tolist(), pa.string()),
                            "kmer_coverage": pa.array(cov_vals[nz], pa.float64()),
                            "antisense_overlap": pa.array(as_arr[nz], pa.bool_()),
                        },
                        schema=LOGAN_GENE_COVERAGE_SCHEMA,
                    )
                )
        if cov_batches:
            pq.write_table(pa.concat_tables(cov_batches), cov_tmp, compression="zstd")
        else:
            pq.write_table(
                pa.Table.from_pydict({f.name: [] for f in LOGAN_GENE_COVERAGE_SCHEMA}, schema=LOGAN_GENE_COVERAGE_SCHEMA),
                cov_tmp,
                compression="zstd",
            )
        os.replace(cov_tmp, cov_final)

        if write_transcript_table or out_gene_abundances_tsv is not None:
            log(
                "Logan k=31 unitig mode quantifies gene groups rather than individual splice isoforms - "
                "omitting isoform_fraction_psi (#10)."
            )
        if out_gene_abundances_tsv is not None:
            _write_logan_gene_abundances_tsv(
                Path(out_gene_abundances_tsv),
                counts_by_sample_group,
                sample_cond,
                samples,
                group_ids,
                rep_target,
            )
        counts_by_sample_group.clear()
    finally:
        for rid_clean in unique_runs_map:
            for ext in (".bp.tsv", ".curl.err", ".prep.err", ".aln.err", ".ec.err"):
                (runs_out_dir / f"{rid_clean}{ext}").unlink(missing_ok=True)

    grp_syms = catalog.group_symbols()
    symbols = {gid: grp_syms.get(gid, rep_target[gid].symbol) for gid in de_group_ids}
    gene_ids = {gid: rep_target[gid].gene_id for gid in de_group_ids}
    dna_prob = pd.Series(1.0, index=de_group_ids)
    grp_asms = {gid: {tgt.assembly_id for tgt in ts if not tgt.is_decoy} for gid, ts in catalog.groups.items()}
    logan_asm_counts: pd.DataFrame | None = None
    if len(catalog.assemblies) > 1 and samples:
        a_lab = sorted(catalog.assemblies)
        logan_asm_counts = pd.DataFrame(0.0, index=pd.Index(samples, name="sample"), columns=pd.Index(a_lab, name="assembly_id"))
        for gid in de_group_ids:
            gasms = grp_asms.get(gid, set())
            if len(gasms) == 1:
                only_asm = next(iter(gasms))
                if only_asm in logan_asm_counts.columns:
                    logan_asm_counts[only_asm] = logan_asm_counts[only_asm] + counts_mat.loc[gid, samples]

    from .solver import de_with_uncertainty

    fac_col, lvl_a, lvl_b = contrast_list
    if fac_col in meta_idx.columns:
        cond_series = meta_idx[fac_col].astype(str)
        a_samps = [s for s in samples if cond_series.loc[s] == str(lvl_a)]
        b_samps = [s for s in samples if cond_series.loc[s] == str(lvl_b)]
    else:
        a_samps, b_samps = samples, samples
    cov_a = lam_by_sample_mat[a_samps].mean(axis=1) if a_samps else pd.Series(0.0, index=de_group_ids)
    cov_b = lam_by_sample_mat[b_samps].mean(axis=1) if b_samps else pd.Series(0.0, index=de_group_ids)
    max_arm_cov = pd.Series(np.maximum(cov_a.to_numpy(dtype=np.float64), cov_b.to_numpy(dtype=np.float64)), index=de_group_ids)
    quant_mask = max_arm_cov > LOGAN_MIN_QUANTIFIABLE_KMER_COV

    counts_for_de = counts_mat.copy()
    counts_for_de.loc[~quant_mask, :] = 0.0
    avar_for_de = avar_mat.copy()
    avar_for_de.loc[~quant_mask, :] = 0.0

    de_raw = de_with_uncertainty(
        counts_for_de.T,
        avar_for_de.T,
        meta_idx,
        contrast_list,
        design=design,
        dna_prob=dna_prob,
        symbols=symbols,
        gene_ids=gene_ids,
        iteration=1,
        present_in_all_strains=catalog.present_in_all_strains,
        asm_counts=logan_asm_counts,
        group_asms=grp_asms,
    )

    n_below_cov_cutoff = 0
    if not de_raw.empty:
        grp_col = de_raw["group_id"].astype(str)
        gcol = de_raw["gene_id"].astype(str)
        cov_aligned = grp_col.map(max_arm_cov).fillna(0.0).to_numpy(dtype=np.float64)
        q_aligned = cov_aligned > LOGAN_MIN_QUANTIFIABLE_KMER_COV
        has_any_signal = grp_col.map(counts_mat.sum(axis=1)).fillna(0.0).to_numpy(dtype=np.float64) > 0.0
        # Restore true corrected streamed_reads and base_mean proxy on excluded low-coverage genes while blanking DE inference
        raw_streamed_ab = grp_col.map(counts_mat[a_samps + b_samps].sum(axis=1) if (a_samps or b_samps) else counts_mat.sum(axis=1)).fillna(0.0)
        raw_mean_all = grp_col.map(counts_mat.mean(axis=1)).fillna(0.0)
        below_mask = (~q_aligned) & (~de_raw["status"].isin(["genetically_absent", "structural_absence"]).to_numpy(dtype=bool))
        n_below_cov_cutoff = int((below_mask & has_any_signal).sum())
        de_raw = de_raw.copy()
        de_raw.loc[below_mask, "streamed_reads"] = raw_streamed_ab[below_mask]
        de_raw.loc[below_mask, "base_mean"] = raw_mean_all[below_mask]
        for nan_col in ("log2fc", "lfc_se_deseq2", "lfc_se_total", "ci95_low", "ci95_high", "pvalue", "padj"):
            if nan_col in de_raw.columns:
                de_raw.loc[below_mask, nan_col] = np.nan
        de_raw.loc[below_mask, "se_source"] = ""
        de_raw.loc[below_mask, "status"] = np.where(
            has_any_signal[below_mask],
            "not_quantifiable_low_kmer_coverage",
            "unexpressed",
        )
        is_as = gcol.isin(antisense_genes) | grp_col.isin(antisense_genes)
        de_raw["logan_kmer_coverage"] = np.round(cov_aligned, 4)
        de_raw["logan_quantifiable"] = q_aligned
        de_raw["antisense_overlap"] = is_as.to_numpy(dtype=bool)

    zoom_candidates: set[str] = set()
    if not de_raw.empty:
        bm = de_raw["base_mean"].fillna(0.0) if "base_mean" in de_raw.columns else pd.Series(0.0, index=de_raw.index)
        padj = de_raw["padj"] if "padj" in de_raw.columns else pd.Series(np.nan, index=de_raw.index)
        lfc = de_raw["log2fc"].fillna(0.0).abs() if "log2fc" in de_raw.columns else pd.Series(0.0, index=de_raw.index)
        gcol = de_raw["gene_id"].astype(str)
        is_as = de_raw["antisense_overlap"] if "antisense_overlap" in de_raw.columns else gcol.isin(antisense_genes)
        is_border = (padj >= 0.001) & (padj <= 0.30)
        is_low = (bm > 0) & (bm < 50) & (lfc >= 0.5)
        zoom_candidates = set(gcol[is_as | is_border | is_low])

    logan_wire_bytes = sum(int(s["wire_bytes"]) for s in run_stats)
    total_archive_bytes = max(est_raw_bytes, logan_wire_bytes, 1)
    raw_wire_fraction_pct = 100.0 * logan_wire_bytes / total_archive_bytes
    pct_archive = 100.0
    wire_red = round(total_archive_bytes / max(logan_wire_bytes, 1), 2)
    unitig_stream_label = f"100% of Logan unitigs streamed ({wire_red:.1f}x smaller than raw FASTQ)"

    per_sample_rows = []
    for r in rna_runs:
        st = stats_by_run[r.run_id]
        em = ena_meta.get(r.run_id.upper(), {})
        raw_b = int(em.get("fastq_bytes", 0)) or int(r.total_bytes) or int(st["wire_bytes"])
        mapped_frags = int(round(float(counts_mat[r.sample].sum()))) if r.sample in counts_mat.columns else 0
        per_sample_rows.append(
            {
                "sample_id": r.sample,
                "condition": r.condition,
                "run_id": r.run_id,
                "layout": em.get("layout", r.layout),
                "quantification_route": "logan_unitigs",
                "archive_mb": st["wire_bytes"] / 1e6,
                "raw_archive_equiv_mb": raw_b / 1e6,
                "streamed_mb": st["wire_bytes"] / 1e6,
                "pct_streamed": 100.0,
                "raw_wire_fraction_pct": 100.0 * st["wire_bytes"] / max(raw_b, 1),
                "mapped_reads": mapped_frags,
            }
        )

    wall_s = round(time.time() - t0, 2)
    log(
        f"Logan ExpressionLoop finished in {wall_s:.1f}s: "
        f"{unitig_stream_label} ({logan_wire_bytes / 1e6:.2f} MB unitigs vs {total_archive_bytes / 1e6:.2f} MB raw FASTQ)"
    )
    n_anti_flagged = (
        int(de_raw["antisense_overlap"].sum())
        if (not de_raw.empty and "antisense_overlap" in de_raw.columns)
        else len(antisense_genes)
    )
    return {
        "de_raw": de_raw,
        "per_sample_rows": per_sample_rows,
        "aligner": f"logan+{aligner_name}",
        "logan_wire_bytes": logan_wire_bytes,
        "total_archive_bytes": total_archive_bytes,
        "raw_archive_bytes_equiv": total_archive_bytes,
        "pct_archive": round(pct_archive, 4),
        "pct_unitigs_streamed": 100.0,
        "raw_wire_fraction_pct": round(raw_wire_fraction_pct, 4),
        "wire_reduction_x": wire_red,
        "unitig_stream_label": unitig_stream_label,
        "wall_seconds": wall_s,
        "run_stats": run_stats,
        "kpf_fallback_runs": kpf_fallback_runs,
        "kpf_unitig_est_runs": kpf_unitig_est_runs,
        "kmer_cov_cutoff": LOGAN_MIN_QUANTIFIABLE_KMER_COV,
        "n_below_kmer_cov_cutoff": n_below_cov_cutoff,
        "n_antisense_genes": n_anti_flagged,
        "n_zoom_candidates": len(zoom_candidates),
    }
