"""Shared public Logan archive (unitigs & contigs) probing and ENA run-length metadata helpers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
import socket
import time
from typing import Any, Sequence

_INSDC_RUN_RE = re.compile(r"^[SED]RR\d+$", re.IGNORECASE)

LOGAN_UNITIGS_URL_TEMPLATE = "https://s3.amazonaws.com/logan-pub/u/{acc}/{acc}.unitigs.fa.zst"
LOGAN_CONTIGS_URL_TEMPLATE = "https://s3.amazonaws.com/logan-pub/c/{acc}/{acc}.contigs.fa.zst"
# Empty zstd frames in logan-pub are ~55 bytes and decompress to 0 bytes; reject <=100 B stubs
MIN_LOGAN_ARCHIVE_BYTES = 100


def is_insdc_run(text: str) -> bool:
    return bool(_INSDC_RUN_RE.match(str(text or "").strip()))


def logan_unitigs_url(acc: str) -> str:
    clean = acc.strip().upper()
    return LOGAN_UNITIGS_URL_TEMPLATE.format(acc=clean)


def logan_contigs_url(acc: str) -> str:
    clean = acc.strip().upper()
    return LOGAN_CONTIGS_URL_TEMPLATE.format(acc=clean)


def _ipv4_session():
    import requests
    from urllib3.util import connection as _conn

    _conn.allowed_gai_family = lambda: socket.AF_INET  # type: ignore[assignment]
    sess = requests.Session()
    from focaloop import __version__
    sess.headers["User-Agent"] = f"focaloop/{__version__}"
    return sess


def probe_logan_url(
    acc: str,
    *,
    kind: str = "unitigs",
    timeout: float = 8.0,
    retries: int = 3,
) -> dict[str, Any]:
    """HTTP HEAD check against public Logan S3 bucket for unitigs (u/) or contigs (c/)."""
    clean = acc.strip().upper()
    if not is_insdc_run(clean):
        return {
            "accession": clean,
            "kind": kind,
            "available": False,
            "content_length": 0,
            "status": 0,
            "url": "",
        }
    from .runners_expression import _request_ssrf_safe

    url = logan_unitigs_url(clean) if kind == "unitigs" else logan_contigs_url(clean)
    sess = _ipv4_session()
    last_status = 0
    for attempt in range(max(1, retries)):
        try:
            r = _request_ssrf_safe(
                sess,
                "HEAD",
                url,
                disallow_loopback=False,
                strict_allowlist=False,
                timeout=timeout,
            )
            last_status = int(r.status_code)
            if r.status_code == 200:
                cl = int(r.headers.get("Content-Length") or 0)
                is_stub = 0 < cl <= MIN_LOGAN_ARCHIVE_BYTES
                return {
                    "accession": clean,
                    "kind": kind,
                    "available": cl > MIN_LOGAN_ARCHIVE_BYTES,
                    "is_stub": is_stub,
                    "content_length": cl,
                    "status": 200,
                    "url": url,
                }
            if r.status_code in (403, 404):
                return {
                    "accession": clean,
                    "kind": kind,
                    "available": False,
                    "content_length": 0,
                    "status": last_status,
                    "url": url,
                }
        except ValueError:
            raise
        except Exception:
            pass
        if attempt + 1 < retries:
            time.sleep(0.5 * (attempt + 1))
    return {
        "accession": clean,
        "kind": kind,
        "available": False,
        "content_length": 0,
        "status": last_status,
        "url": url,
    }


def probe_logan_runs(
    accessions: Sequence[str],
    *,
    kind: str = "unitigs",
    max_workers: int = 8,
    timeout: float = 8.0,
    retries: int = 3,
) -> dict[str, Any]:
    """Partition run accessions into available Logan runs and fallback runs."""
    ordered: list[str] = []
    seen: set[str] = set()
    for a in accessions:
        c = str(a or "").strip().upper()
        if c and c not in seen:
            seen.add(c)
            ordered.append(c)
    probes: dict[str, dict[str, Any]] = {}
    if ordered:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(ordered))) as ex:
            for res in ex.map(
                lambda x: probe_logan_url(x, kind=kind, timeout=timeout, retries=retries),
                ordered,
            ):
                probes[res["accession"]] = res
    logan_runs = [a for a in ordered if probes.get(a, {}).get("available")]
    fallback_runs = [a for a in ordered if not probes.get(a, {}).get("available")]
    stub_runs = [a for a in ordered if probes.get(a, {}).get("is_stub")]
    total_logan_bytes = sum(int(probes[a].get("content_length", 0)) for a in logan_runs)
    return {
        "kind": kind,
        "logan_runs": logan_runs,
        "fallback_runs": fallback_runs,
        "stub_runs": stub_runs,
        "probes": probes,
        "total_logan_bytes": total_logan_bytes,
    }


def fetch_ena_run_lengths(
    runs: Sequence[str],
    timeout: float = 30.0,
    *,
    retries: int = 3,
    max_workers: int = 8,
) -> dict[str, dict[str, Any]]:
    """Query ENA filereport one accession per request with retries/backoff and safe per-row parsing."""
    clean_runs: list[str] = []
    seen: set[str] = set()
    for r in runs:
        s = str(r or "").strip().upper()
        if is_insdc_run(s) and s not in seen:
            seen.add(s)
            clean_runs.append(s)
    if not clean_runs:
        return {}

    def _parse_rows(text: str) -> dict[str, dict[str, Any]]:
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            raise ValueError("ENA filereport returned header-only or empty response")
        hdr = [h.strip() for h in lines[0].split("\t")]
        idx = {h: j for j, h in enumerate(hdr)}
        if "run_accession" not in idx:
            raise ValueError("ENA filereport missing run_accession header")
        parsed_rows: dict[str, dict[str, Any]] = {}
        for ln in lines[1:]:
            p = ln.split("\t")
            if len(p) <= idx["run_accession"]:
                continue
            try:
                acc = p[idx["run_accession"]].strip().upper()
                if not is_insdc_run(acc):
                    continue
                rc_s = p[idx["read_count"]].strip() if "read_count" in idx and idx["read_count"] < len(p) else ""
                bc_s = p[idx["base_count"]].strip() if "base_count" in idx and idx["base_count"] < len(p) else ""
                rc = int(float(rc_s)) if rc_s else 0
                bc = int(float(bc_s)) if bc_s else 0
                lay = (
                    p[idx["library_layout"]].strip().upper()
                    if "library_layout" in idx and idx["library_layout"] < len(p)
                    else ""
                )
                fb_raw = (
                    p[idx["fastq_bytes"]].strip()
                    if "fastq_bytes" in idx and idx["fastq_bytes"] < len(p)
                    else ""
                )
                fb_parts = [int(x) for x in re.split(r"[;,]", fb_raw) if x.strip().isdigit()]
                fb = sum(fb_parts)
                mates = 2 if lay == "PAIRED" else 1
                has_bc = rc > 0 and bc > 0
                read_len = max(31.0, bc / (rc * mates)) if has_bc else 100.0
                kmers_per_frag = max(2.0, mates * max(1.0, read_len - 30.0))
                parsed_rows[acc] = {
                    "read_count": rc,
                    "base_count": bc,
                    "has_base_count": has_bc,
                    "spots_with_mates": rc if mates == 2 else 0,
                    "fastq_bytes": fb,
                    "fastq_file_count": len(fb_parts),
                    "layout": "PE" if mates == 2 else "SE",
                    "mates": mates,
                    "read_len": round(read_len, 2),
                    "kmers_per_frag": round(kmers_per_frag, 2),
                }
            except (ValueError, TypeError, IndexError):
                continue
        if not parsed_rows:
            raise ValueError("ENA filereport contained zero valid run rows")
        return parsed_rows

    def _fetch_single(acc: str) -> dict[str, dict[str, Any]]:
        from .runners_expression import _request_ssrf_safe

        url = (
            "https://www.ebi.ac.uk/ena/portal/api/filereport?"
            f"accession={acc}&result=read_run"
            "&fields=run_accession,read_count,base_count,library_layout,fastq_bytes&format=tsv"
        )
        sess = _ipv4_session()
        n_tries = max(1, int(retries))
        for attempt in range(n_tries):
            try:
                r = _request_ssrf_safe(
                    sess,
                    "GET",
                    url,
                    disallow_loopback=False,
                    strict_allowlist=False,
                    timeout=timeout,
                )
                r.raise_for_status()
                return _parse_rows(r.text)
            except ValueError as exc:
                if "disallowed" in str(exc) or "redirects" in str(exc):
                    raise
                if attempt + 1 < n_tries:
                    time.sleep(0.5 * (attempt + 1))
            except Exception:
                if attempt + 1 < n_tries:
                    time.sleep(0.5 * (attempt + 1))
        return {}

    out: dict[str, dict[str, Any]] = {}
    if len(clean_runs) == 1 or max_workers <= 1:
        for acc in clean_runs:
            out.update(_fetch_single(acc))
    else:
        with ThreadPoolExecutor(max_workers=min(int(max_workers), len(clean_runs))) as ex:
            for item in ex.map(_fetch_single, clean_runs):
                out.update(item)

    # Fallback and paired spots_with_mates enrichment via NCBI SRA RunInfo when ENA lacks base_count
    # or when a PAIRED run does not have a clean 2-file (_1/_2) ENA FASTQ pair (e.g. 1-file or 3-file split-3 runs).
    need_ncbi = [
        acc for acc in clean_runs
        if acc not in out
        or not out[acc].get("has_base_count")
        or (out[acc].get("layout") == "PE" and int(out[acc].get("fastq_file_count", 0)) != 2)
    ]
    if need_ncbi:
        ncbi_meta = fetch_ncbi_sra_run_lengths(need_ncbi, timeout=min(float(timeout), 20.0))
        for acc, nm in ncbi_meta.items():
            cur = out.get(acc)
            if cur is None or not cur.get("has_base_count"):
                if cur is not None and int(cur.get("fastq_bytes", 0)) > 0 and int(nm.get("fastq_bytes", 0)) <= 0:
                    nm = {**nm, "fastq_bytes": int(cur["fastq_bytes"])}
                out[acc] = nm
            elif cur.get("layout") == "PE" and int(nm.get("spots_with_mates", 0)) > 0:
                swm = int(nm["spots_with_mates"])
                rc = int(cur.get("read_count") or nm.get("read_count") or 0)
                bc = int(cur.get("base_count") or nm.get("base_count") or 0)
                if rc > 0 and bc > 0 and 0 < swm <= rc:
                    mate_len = max(31.0, float(bc) / float(rc + swm))
                    out[acc] = {
                        **cur,
                        "spots_with_mates": swm,
                        "read_len": round(mate_len, 2),
                        "kmers_per_frag": round(max(2.0, 2.0 * max(1.0, mate_len - 30.0)), 2),
                    }
    return out


def fetch_ncbi_sra_run_lengths(
    runs: Sequence[str],
    timeout: float = 20.0,
) -> dict[str, dict[str, Any]]:
    """Query NCBI SRA RunInfo CSV in batches of 40 accessions for read_count, base_count, and spots_with_mates."""
    import csv
    import io
    from .runners_expression import _request_ssrf_safe

    clean_runs: list[str] = []
    seen: set[str] = set()
    for r in runs:
        s = str(r or "").strip().upper()
        if is_insdc_run(s) and s not in seen:
            seen.add(s)
            clean_runs.append(s)
    if not clean_runs:
        return {}

    sess = _ipv4_session()
    out: dict[str, dict[str, Any]] = {}
    for off in range(0, len(clean_runs), 40):
        chunk = clean_runs[off : off + 40]
        url = f"https://trace.ncbi.nlm.nih.gov/Traces/sra-db-be/runinfo?acc={','.join(chunk)}"
        try:
            resp = _request_ssrf_safe(
                sess,
                "GET",
                url,
                disallow_loopback=False,
                strict_allowlist=False,
                timeout=timeout,
            )
            resp.raise_for_status()
            for row in csv.DictReader(io.StringIO(resp.text)):
                acc = str(row.get("Run") or "").strip().upper()
                if not is_insdc_run(acc):
                    continue
                rc_s = str(row.get("spots") or "0").strip()
                bc_s = str(row.get("bases") or "0").strip()
                swm_s = str(row.get("spots_with_mates") or "0").strip()
                sz_mb_s = str(row.get("size_MB") or "0").strip()
                rc = int(rc_s) if rc_s.isdigit() else 0
                bc = int(bc_s) if bc_s.isdigit() else 0
                swm = int(swm_s) if swm_s.isdigit() else 0
                sz_b = int(sz_mb_s) * 1_000_000 if sz_mb_s.isdigit() else 0
                lay = str(row.get("LibraryLayout") or "").strip().upper()
                mates = 2 if lay == "PAIRED" else 1
                has_bc = rc > 0 and bc > 0
                if has_bc:
                    denom_mates = (rc + swm) if (mates == 2 and 0 < swm <= rc) else (rc * mates)
                    rlen = max(31.0, float(bc) / float(max(1, denom_mates)))
                else:
                    rlen = 100.0
                kpf = max(2.0, float(mates) * max(1.0, rlen - 30.0))
                out[acc] = {
                    "read_count": rc,
                    "base_count": bc,
                    "has_base_count": has_bc,
                    "spots_with_mates": (swm if (mates == 2 and swm > 0) else (rc if mates == 2 else 0)),
                    "fastq_bytes": sz_b,
                    "layout": "PE" if mates == 2 else "SE",
                    "mates": mates,
                    "read_len": round(rlen, 2),
                    "kmers_per_frag": round(kpf, 2),
                }
        except Exception:
            continue
    return out
