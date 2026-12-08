"""Production Galaxy runners for Focaloop PanExpr, Focaloop MalariaVar, and Warm Query."""

from __future__ import annotations

import csv
from dataclasses import asdict
import gzip
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats as sp_stats

from . import __version__
from .archive import materialize_state, pack_state
from .engine import STATE_META, write_json
from .hooks import HypothesisLedger, is_holdout_block, partition_biological_holdout
from .ops import LINEAGE_NOTE
from .panexpr.reports import postprocess_panexpr_report_html
from .reports import render_malariavar_report, render_panexpr_report, render_query_report
from .state import FocaloopStateStore

_INSDC_RUN_RE = re.compile(r"^[SED]RR\d+$", re.IGNORECASE)


def _gunzip_if_needed(src: str | Path, dst_dir: Path, out_name: str) -> Path:
    src_p = Path(src)
    dst = dst_dir / out_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    with open(src_p, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(src_p, "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        return dst
    return src_p.resolve()


def _detect_organism_mode(gtf_path: Path, requested: str) -> str:
    from .runners_expression import _detect_organism_mode as _expr_detect_organism_mode

    return _expr_detect_organism_mode(gtf_path, requested)


def _read_manifest_table(manifest_path: str | Path) -> list[dict[str, str]]:
    text = Path(manifest_path).read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{manifest_path}: manifest is empty")
    delim = "\t" if "\t" in lines[0] else ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
    rows: list[dict[str, str]] = []
    for row_idx, row in enumerate(reader, start=2):
        extra = row.get(None)
        if extra and any(str(x).strip() for x in extra):
            raise ValueError(
                f"{manifest_path}: row {row_idx} has {len(extra)} unheadered extra column value(s)"
            )
        rows.append({str(k).strip(): str(v or "").strip() for k, v in row.items() if k is not None})
    if not rows:
        raise ValueError(f"{manifest_path}: manifest has header but zero sample rows")
    return rows


def _pick_col(row: dict[str, str], candidates: Sequence[str], default: str = "") -> str:
    lower_map = {k.lower(): v for k, v in row.items()}
    for c in candidates:
        if c in row and row[c]:
            return row[c]
        if c.lower() in lower_map and lower_map[c.lower()]:
            return lower_map[c.lower()]
    return default


def _parse_panexpr_contrast(contrast: str, default_factor: str = "condition") -> list[str]:
    text = contrast.strip()
    if "=" in text and ":" in text:
        fac, rest = text.split("=", 1)
        a, b = rest.split(":", 1)
        return [fac.strip(), a.strip(), b.strip()]
    parts = text.split(":")
    if len(parts) == 3:
        return [p.strip() for p in parts]
    if len(parts) == 2:
        return [default_factor, parts[0].strip(), parts[1].strip()]
    if "_vs_" in text:
        a, b = text.split("_vs_", 1)
        return [default_factor, a.strip(), b.strip()]
    raise ValueError(f"Invalid contrast {contrast!r}; expected 'condition:treated:control' or 'treated:control'")


def _ipv4_session():
    import requests
    from urllib3.util import connection as _conn

    _conn.allowed_gai_family = lambda: socket.AF_INET  # type: ignore[assignment]
    s = requests.Session()
    s.headers["User-Agent"] = f"focaloop/{__version__}"
    return s


def _head_content_length(
    url: str,
    timeout: float = 45.0,
    *,
    disallow_loopback: bool = False,
    allow_private: bool = False,
) -> int:
    from .runners_expression import _request_ssrf_safe

    s = _ipv4_session()
    head_err: Exception | None = None
    try:
        rh = _request_ssrf_safe(
            s,
            "HEAD",
            url,
            disallow_loopback=disallow_loopback,
            allow_private=allow_private,
            timeout=timeout,
        )
        if rh.status_code == 200:
            cl = rh.headers.get("Content-Length", "").strip()
            if cl.isdigit():
                return int(cl)
        elif rh.status_code in (404, 410):
            rh.raise_for_status()
    except ValueError:
        raise
    except Exception as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) in (404, 410):
            raise
        head_err = exc

    r = _request_ssrf_safe(
        s,
        "GET",
        url,
        disallow_loopback=disallow_loopback,
        allow_private=allow_private,
        headers={"Range": "bytes=0-0"},
        stream=True,
        timeout=timeout,
    )
    try:
        if r.status_code not in (200, 206):
            r.raise_for_status()
            raise RuntimeError(f"Unexpected HTTP status {r.status_code} probing byte length for {url}")
        if r.status_code == 206:
            cr = r.headers.get("Content-Range", "").strip()
            if "/" in cr:
                tot = cr.rsplit("/", 1)[-1].strip()
                if tot.isdigit():
                    return int(tot)
            raise RuntimeError(f"HTTP 206 response missing valid Content-Range total for {url}: {cr!r}")
        cl = r.headers.get("Content-Length", "").strip()
        if cl.isdigit():
            return int(cl)
    finally:
        r.close()
    raise RuntimeError(f"Could not determine remote byte length for {url}" + (f" ({head_err})" if head_err else ""))


_MATE_TOKEN_RE = re.compile(r"(?:^|[._/-])R?([12])$", re.IGNORECASE)


def _strip_fastq_ext(label: str) -> str:
    s = str(label or "").strip()
    for ext in (".fastq.gz", ".fq.gz", ".fastq", ".fq", ".gz"):
        if s.lower().endswith(ext):
            return s[: -len(ext)]
    return s


def _mate_order_key(read_id: str) -> tuple[int, str]:
    stem = _strip_fastq_ext(read_id)
    m = _MATE_TOKEN_RE.search(stem)
    if m:
        return (0 if m.group(1) == "1" else 1), read_id
    return 2, read_id


def _assert_manifest_uri_allowed(
    uri: str,
    sample_id: str,
    field_name: str,
    *,
    allow_local: bool,
    local_map: dict[str, Any] | None = None,
) -> None:
    from .runners_expression import _check_remote_url_ssrf, _is_sensitive_local_path

    if not uri:
        return
    u_strip = uri.strip()
    if local_map and (u_strip in local_map or sample_id in local_map):
        return
    if u_strip.lower().startswith("file:"):
        raise ValueError(f"Sample {sample_id!r}: file:// URI in manifest {field_name} is disallowed")
    if "://" in u_strip:
        for sub_u in (x.strip() for x in u_strip.split(";") if x.strip()):
            _check_remote_url_ssrf(
                sub_u,
                sample_id=sample_id,
                field_name=field_name,
                disallow_loopback=not allow_local,
                allow_private=allow_local,
            )
        return
    if allow_local:
        return
    accs = [a.strip() for a in re.split(r"[;,]", u_strip) if a.strip()]
    if accs and all(_INSDC_RUN_RE.match(a) for a in accs):
        return
    if _is_sensitive_local_path(u_strip):
        raise ValueError(f"Sample {sample_id!r}: sensitive system path {u_strip!r} in manifest {field_name} is disallowed")
    raise ValueError(
        f"Sample {sample_id!r}: local filesystem path in manifest {field_name} is disallowed "
        "(pass --allow-local-manifest-paths on CLI or supply Galaxy History datasets)"
    )


def _resolve_panexpr_manifest(
    manifest_path: str | Path,
    reads: Sequence[str] | None = None,
    read_ids: Sequence[str] | None = None,
    *,
    disallow_local_manifest_paths: bool = False,
    allow_local_manifest_paths: bool | None = None,
) -> tuple[Any, pd.DataFrame, bool]:
    """Resolve user manifest TSV + optional Galaxy History FASTQs into a PanExpr StudyManifest."""
    from .panexpr.manifest import FastqFile, Run, StudyManifest, fetch_ena_filereport

    if disallow_local_manifest_paths:
        eff_allow_local = False
    elif allow_local_manifest_paths is not None:
        eff_allow_local = bool(allow_local_manifest_paths)
    else:
        eff_allow_local = os.environ.get("FOCALOOP_ALLOW_LOCAL_MANIFEST_PATHS", "").strip() == "1"

    rows = _read_manifest_table(manifest_path)
    local_map: dict[str, list[tuple[str, Path]]] = {}
    if reads:
        ids = list(read_ids) if read_ids and len(read_ids) == len(reads) else [Path(r).name for r in reads]
        for rid, rpath in zip(ids, reads):
            rp = Path(rpath).resolve()
            clean_id = re.sub(r"([._/-]R?[12])(\.f(ast)?q(\.gz)?)*$", "", rid, flags=re.IGNORECASE)
            stem_no_ext = _strip_fastq_ext(rid)
            for key_cand in dict.fromkeys((rid, stem_no_ext, clean_id)):
                if key_cand:
                    local_map.setdefault(key_cand, []).append((rid, rp))

    # Batch-resolve any INSDC run accessions via ENA filereport (keeping per-accession row context)
    ena_cache: dict[str, dict[str, str]] = {}
    acc_row_map: dict[str, dict[str, str]] = {}
    accs_needed: list[str] = []
    for row in rows:
        src = _pick_col(row, ("run_or_url", "run_accession", "accession", "source", "fastq_1", "url"))
        if _INSDC_RUN_RE.match(src) and src not in local_map and not row.get("fastq_ftp"):
            acc_u = src.upper()
            acc_row_map.setdefault(acc_u, row)
            accs_needed.append(acc_u)
    for acc in dict.fromkeys(accs_needed):
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                tsv = fetch_ena_filereport(acc, timeout=60.0)
                parsed = list(csv.DictReader(io.StringIO(tsv), delimiter="\t")) if tsv and tsv.strip() else []
                if parsed and (parsed[0].get("fastq_ftp") or parsed[0].get("run_accession")):
                    ena_cache[acc] = parsed[0]
                    break
                last_err = ValueError(f"ENA filereport returned empty metadata for {acc!r}")
            except Exception as exc:
                last_err = exc
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
        if acc not in ena_cache:
            acc_row = acc_row_map[acc]
            raw_lay = _pick_col(acc_row, ("layout", "library_layout"), "PE").strip().upper()
            norm_lay = "SE" if raw_lay in ("SE", "SINGLE") else "PE"
            odp_url = f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{acc}/{acc}"
            try:
                odp_sz = _head_content_length(odp_url)
            except Exception as odp_exc:
                raise ValueError(
                    f"Could not resolve INSDC run accession {acc!r}: ENA lookup failed ({last_err}) "
                    f"and AWS ODP probe failed ({odp_exc})"
                ) from odp_exc
            ena_cache[acc] = {
                "run_accession": acc,
                "library_layout": norm_lay,
                "library_strategy": _pick_col(acc_row, ("strategy", "library_strategy"), "RNA-Seq"),
                "read_count": "0",
                "fastq_ftp": f"{odp_url};{odp_url}" if norm_lay == "PE" else odp_url,
                "fastq_bytes": f"{odp_sz // 2};{odp_sz - odp_sz // 2}" if norm_lay == "PE" else str(odp_sz),
                "fastq_md5": "",
            }

    runs: list[Run] = []
    meta_records: list[dict[str, str]] = []
    all_local = True
    used_local_paths: set[Path] = set()

    for idx_r, row in enumerate(rows):
        sample_id = _pick_col(row, ("sample_id", "sample", "sample_alias", "Sample"), f"sample_{idx_r + 1}")
        cond = _pick_col(row, ("condition", "group", "Condition"), "group1")
        src = _pick_col(row, ("run_or_url", "run_accession", "accession", "source", "fastq_1", "url"))
        mate2 = _pick_col(row, ("mate2_url", "fastq_2", "mate2"))
        strategy = _pick_col(row, ("strategy", "library_strategy"), "RNA-Seq")

        if not src and sample_id in local_map:
            src = sample_id

        if src:
            _assert_manifest_uri_allowed(
                src,
                sample_id,
                "run_or_url",
                allow_local=eff_allow_local,
                local_map=local_map,
            )
        if mate2:
            _assert_manifest_uri_allowed(
                mate2,
                sample_id,
                "mate2",
                allow_local=eff_allow_local,
                local_map=local_map,
            )
        if row.get("fastq_ftp"):
            from .runners_expression import _check_remote_url_ssrf

            for ftp_u in (x.strip() for x in str(row.get("fastq_ftp") or "").split(";") if x.strip()):
                ftp_check = ("https://" + ftp_u[len("ftp://"):]) if ftp_u.startswith("ftp://") else (
                    ftp_u if "://" in ftp_u else f"https://{ftp_u}"
                )
                _check_remote_url_ssrf(
                    ftp_check,
                    sample_id=sample_id,
                    field_name="fastq_ftp",
                    disallow_loopback=not eff_allow_local,
                    allow_private=eff_allow_local,
                )

        files: list[FastqFile] = []
        run_id = sample_id

        # Case 1: Galaxy History dataset(s) or local file(s)
        cand_local_raw = local_map.get(src) or local_map.get(sample_id)
        if cand_local_raw:
            seen_lp: set[tuple[str, Path]] = set()
            cand_local: list[tuple[str, Path]] = []
            for item in cand_local_raw:
                if item not in seen_lp:
                    seen_lp.add(item)
                    cand_local.append(item)
            if len(cand_local) > 2:
                raise ValueError(
                    f"Row {sample_id!r}: expected at most 2 FASTQ files (R1/R2), got {len(cand_local)}: "
                    f"{[r for r, _ in cand_local]}"
                )
            if len(cand_local) == 2:
                rk0 = _mate_order_key(cand_local[0][0])[0]
                rk1 = _mate_order_key(cand_local[1][0])[0]
                if rk0 in (0, 1) and rk0 == rk1:
                    raise ValueError(
                        f"Row {sample_id!r}: duplicate mate designation in read identifiers {[r for r, _ in cand_local]}"
                    )
                ordered = [p for _, p in sorted(cand_local, key=lambda it: _mate_order_key(it[0]))]
            else:
                ordered = [cand_local[0][1]]
            for lp in ordered:
                used_local_paths.add(lp)
                files.append(FastqFile(url=str(lp), bytes=lp.stat().st_size, local_path=str(lp)))
            run_id = src if _INSDC_RUN_RE.match(src) else sample_id
        elif src and Path(src).exists():
            p1 = Path(src).resolve()
            files.append(FastqFile(url=str(p1), bytes=p1.stat().st_size, local_path=str(p1)))
            if mate2 and Path(mate2).exists():
                p2 = Path(mate2).resolve()
                files.append(FastqFile(url=str(p2), bytes=p2.stat().st_size, local_path=str(p2)))
        # Case 2: ENA filereport columns inline OR resolved INSDC accession
        elif _INSDC_RUN_RE.match(src) or row.get("fastq_ftp"):
            all_local = False
            erow = row if row.get("fastq_ftp") else ena_cache.get(src.upper())
            if not erow:
                raise ValueError(f"Row {sample_id!r}: no ENA or ODP metadata available for accession {src!r}")
            run_id = erow.get("run_accession") or src.upper()
            raw_urls = [u for u in (erow.get("fastq_ftp") or "").split(";") if u]
            if not raw_urls:
                raise ValueError(f"Row {sample_id!r}: accession {run_id!r} has no downloadable FASTQ URLs in ENA")
            raw_sizes = [int(x) for x in (erow.get("fastq_bytes") or "").split(";") if x.strip().isdigit()]
            raw_md5 = [m for m in (erow.get("fastq_md5") or "").split(";") if m]
            while len(raw_md5) < len(raw_urls):
                raw_md5.append("")
            r1_idx = next((i for i, u in enumerate(raw_urls) if u.endswith("_1.fastq.gz")), None)
            r2_idx = next((i for i, u in enumerate(raw_urls) if u.endswith("_2.fastq.gz")), None)
            if r1_idx is not None and r2_idx is not None:
                use_idx = [r1_idx, r2_idx]
            elif len(raw_urls) == 2:
                use_idx = [0, 1]
            else:
                use_idx = [0]
            for i in use_idx:
                u = raw_urls[i]
                if u.startswith("ftp://"):
                    u = "https://" + u[len("ftp://"):]
                elif not u.startswith("http"):
                    u = "https://" + u
                sz = raw_sizes[i] if i < len(raw_sizes) else _head_content_length(u)
                files.append(FastqFile(url=u, bytes=sz, md5=raw_md5[i]))
            strategy = erow.get("library_strategy") or strategy
        # Case 3: Direct HTTP(S) FASTQ URL(s)
        elif src.startswith(("http://", "https://", "ftp://")):
            all_local = False
            url_list = [u.strip() for u in src.split(";") if u.strip()]
            if mate2:
                url_list.append(mate2.strip())
            if len(url_list) > 2:
                raise ValueError(f"Row {sample_id!r}: expected at most 2 FASTQ URLs, got {len(url_list)}")
            for u in url_list:
                if u.startswith("ftp://"):
                    u = "https://" + u[len("ftp://"):]
                sz = _head_content_length(u)
                files.append(FastqFile(url=u, bytes=sz))
        else:
            raise ValueError(f"Row {sample_id!r}: could not resolve run_or_url={src!r} as accession, URL, or local file")

        layout = "PE" if len(files) == 2 else "SE"
        runs.append(
            Run(
                run_id=run_id,
                sample=sample_id,
                condition=cond,
                layout=layout,
                strategy=strategy,
                read_count=0,
                files=tuple(files),
            )
        )
        cov_row = {"run_id": run_id, "sample": sample_id, "condition": cond}
        for k, v in row.items():
            if k not in ("run_or_url", "fastq_ftp", "fastq_bytes", "fastq_md5", "mate2_url") and v:
                cov_row.setdefault(k, v)
        meta_records.append(cov_row)

    if reads:
        provided_pairs = [
            (rid, Path(rp).resolve())
            for rid, rp in zip(
                (list(read_ids) if read_ids and len(read_ids) == len(reads) else [Path(r).name for r in reads]),
                reads,
            )
        ]
        unused = [rid for rid, rp in provided_pairs if rp not in used_local_paths]
        if unused:
            raise ValueError(
                f"Expected at most 2 matched FASTQ files per sample; {len(unused)} extra/unmatched --reads input(s): {unused[:5]}"
            )

    manifest = StudyManifest(study_id=Path(manifest_path).stem, accession="galaxy_cohort", runs=runs)
    meta_df = pd.DataFrame(meta_records)
    return manifest, meta_df, all_local


def _build_ortholog_bridge_map(catalog: Any) -> dict[str, str]:
    """Map primary gene_id -> secondary assembly gene IDs sharing the same sequence/RBH ortholog group."""
    prim = catalog.primary_assembly
    bridge: dict[str, list[str]] = {}
    for _, ts in catalog.groups.items():
        prim_genes = sorted({t.gene_id for t in ts if t.assembly_id == prim})
        sec_genes = sorted({f"{t.assembly_id}:{t.gene_id}" for t in ts if t.assembly_id != prim})
        if prim_genes and sec_genes:
            joined = ",".join(sec_genes)
            for pg in prim_genes:
                bridge.setdefault(pg, [])
                if joined not in bridge[pg]:
                    bridge[pg].append(joined)
    return {k: ";".join(v) for k, v in bridge.items()}


def _format_panexpr_de_table(
    raw_de: pd.DataFrame,
    bridge_map: dict[str, str],
    *,
    stop_reason: str = "",
    converged: bool = True,
) -> pd.DataFrame:
    from .runners_expression import _format_de_table

    return _format_de_table(raw_de, bridge_map, stop_reason=stop_reason, converged=converged)


def run_panexpr_galaxy(
    *,
    manifest_path: str | Path,
    ref_fasta: str | Path,
    ref_gtf: str | Path,
    contrast: str,
    out_de: str | Path,
    out_report: str | Path,
    state_dir: str | Path,
    state_archive: str | Path | None = None,
    secondary_fasta: str | Path | None = None,
    secondary_gtf: str | Path | None = None,
    primary_label: str = "primary",
    secondary_label: str = "secondary",
    reads: Sequence[str] | None = None,
    read_ids: Sequence[str] | None = None,
    organism_mode: str = "auto",
    source_mode: str = "auto",
    design: str = "~condition",
    max_byte_fraction: float | None = None,
    v_tech_target: float = 0.25,
    delta_lfc_stop: float = 0.05,
    enable_zoom: bool = True,
    threads: int = 8,
    kernel_names: Sequence[str] | None = None,
    n_tournament_reads: int = 25_000,
    disallow_local_manifest_paths: bool = False,
    allow_local_manifest_paths: bool | None = None,
    enable_bio_holdout: bool = False,
    adaptive_stop: bool = True,
) -> dict[str, Any]:
    """Execute full 5-stage PanExpr loop and emit Galaxy DE table, HTML report, and warm state bundle."""
    from .panexpr.catalog import AssemblySpec, build_catalog
    from .panexpr.kernels import Kernel, RunAccumulator, StarKernel, default_kernels, map_pooled
    from .panexpr.loop import Focaloop, LoopConfig
    from .panexpr.manifest import StudyManifest
    from .panexpr.regime import AssemblyInput, classify
    from .panexpr.solver import quantify_cohort, strand_mode
    from .panexpr.state import TARGET_COUNTS_SCHEMA, StateStore as PanStateStore
    from .panexpr.streamer import open_run_stream, sample_reads
    from .panexpr.tournament import run_tournament

    t_start = time.time()
    state_root = Path(state_dir).resolve()
    state_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="focaloop_panexpr_"))

    def _log(msg: str) -> None:
        print(f"[focaloop-panexpr] {msg}", flush=True)

    try:
        manifest, sample_meta_df, all_local = _resolve_panexpr_manifest(
            manifest_path,
            reads=reads,
            read_ids=read_ids,
            disallow_local_manifest_paths=disallow_local_manifest_paths,
            allow_local_manifest_paths=allow_local_manifest_paths,
        )
        contrast_list = _parse_panexpr_contrast(contrast)
        fac, lvl_a, lvl_b = contrast_list
        fac_col = sample_meta_df.get(fac, sample_meta_df["condition"]).astype(str)
        present_lvls = set(fac_col)
        for lvl in (lvl_a, lvl_b):
            if lvl not in present_lvls:
                raise ValueError(f"Contrast level {lvl!r} not present in manifest column {fac!r}: {sorted(present_lvls)}")

        # Biological holdout is opt-in (--enable-bio-holdout) and requires >=6 replicates per arm
        from .panexpr.solver import parse_design_terms

        samples_by_grp: dict[str, list[str]] = {}
        for s_id, g_val in zip(sample_meta_df["sample"].astype(str), fac_col):
            samples_by_grp.setdefault(str(g_val), []).append(str(s_id))
        strata_cols = [
            c
            for c, is_cat in parse_design_terms(design)
            if c != fac and c in sample_meta_df.columns and (is_cat or not pd.api.types.is_numeric_dtype(sample_meta_df[c]))
        ]
        if not strata_cols and "batch" in sample_meta_df.columns and fac != "batch":
            strata_cols = ["batch"]
        sample_strata_pe: dict[str, str] = {}
        if strata_cols:
            sm_idx_pe = sample_meta_df.drop_duplicates("sample").set_index("sample")
            for s_id in sm_idx_pe.index.astype(str):
                sample_strata_pe[s_id] = "|".join(str(sm_idx_pe.loc[s_id, c]) for c in strata_cols)
        if bool(enable_bio_holdout):
            disc_by_g, hold_by_g, holdout_kind = partition_biological_holdout(
                samples_by_grp,
                min_per_arm=6,
                holdout_fraction=0.34,
                sample_strata=sample_strata_pe or None,
            )
            if holdout_kind != "biological_sample":
                w_bio = (
                    "Biological holdout requested (--enable-bio-holdout) on a cohort with fewer than 6 biological "
                    "replicates per condition arm, falling back to technical_split so 100 percent of samples stay "
                    "in primary differential expression."
                )
                warnings.warn(w_bio, UserWarning, stacklevel=2)
                _log(w_bio)
        else:
            disc_by_g = {g: list(vs) for g, vs in samples_by_grp.items()}
            hold_by_g = {g: [] for g in samples_by_grp}
            holdout_kind = "technical_split"
        holdout_samples_set = {s for v in hold_by_g.values() for s in v}
        discovery_samples_set = {s for v in disc_by_g.values() for s in v}
        if holdout_kind == "biological_sample" and holdout_samples_set:
            disc_runs = [r for r in manifest.runs if r.sample not in holdout_samples_set]
            hold_bio_runs = [r for r in manifest.rna_runs if r.sample in holdout_samples_set]
            manifest_disc = StudyManifest(study_id=manifest.study_id, accession=manifest.accession, runs=disc_runs)
            sample_meta_disc = sample_meta_df[~sample_meta_df["sample"].astype(str).isin(holdout_samples_set)].reset_index(drop=True)
        else:
            holdout_kind = "technical_split"
            holdout_samples_set = set()
            discovery_samples_set = set(sample_meta_df["sample"].astype(str))
            hold_bio_runs = []
            manifest_disc = manifest
            sample_meta_disc = sample_meta_df

        if source_mode == "auto":
            eff_source_mode = "local_bytes" if all_local else "http_range"
        else:
            eff_source_mode = source_mode

        refs_dir = work_dir / "refs"
        p_fna = _gunzip_if_needed(ref_fasta, refs_dir, f"{primary_label}.fna")
        gtf_ext = ".gff3" if str(ref_gtf).endswith((".gff", ".gff3", ".gff.gz", ".gff3.gz")) else ".gtf"
        p_gtf = _gunzip_if_needed(ref_gtf, refs_dir, f"{primary_label}{gtf_ext}")
        org_mode = _detect_organism_mode(p_gtf, organism_mode)

        specs = [AssemblySpec(primary_label, p_fna, p_gtf)]
        if secondary_fasta and secondary_gtf:
            s_fna = _gunzip_if_needed(secondary_fasta, refs_dir, f"{secondary_label}.fna")
            s_ext = ".gff3" if str(secondary_gtf).endswith((".gff", ".gff3", ".gff.gz", ".gff3.gz")) else ".gtf"
            s_gtf = _gunzip_if_needed(secondary_gtf, refs_dir, f"{secondary_label}{s_ext}")
            specs.append(AssemblySpec(secondary_label, s_fna, s_gtf))

        _log(f"Building {org_mode} catalog across {[s.assembly_id for s in specs]}...")
        catalog = build_catalog(specs, org_mode, primary_label, work_dir / "tmp", decoys="auto")
        cat_dir = state_root / "catalog"
        catalog.save(cat_dir)
        write_json(cat_dir / "link_stats.json", catalog.link_stats)

        stream_cache = work_dir / "stream_cache"
        stream_cache.mkdir(parents=True, exist_ok=True)
        first_run = manifest_disc.rna_runs[0]
        r1, r2, sample_bytes = sample_reads(first_run, n_tournament_reads, eff_source_mode, cache_dir=stream_cache)
        _log(f"Stage 1 tournament sample: {len(r1):,} {first_run.layout} reads from {first_run.run_id} ({sample_bytes / 1e6:.2f} MB)")

        fna_targets = catalog.write_fasta(work_dir / "targets.fna")
        idx_dir = work_dir / "kernel_idx"
        idx_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "tmp").mkdir(parents=True, exist_ok=True)
        cands = default_kernels(threads, tmp_dir=work_dir / "tmp", include_star=False)
        if kernel_names:
            allow = set(kernel_names)
            cands = [k for k in cands if k.name in allow]

        ai = [AssemblyInput(a.assembly_id, a.fasta, a.annotation) for a in specs]
        regime_dec = classify(
            ai,
            [s for s, _ in r1],
            [s for s, _ in r2] if r2 else None,
            kernels=[k.name for k in cands],
            use_island_pc_router=True,
            ipc_index_dir=work_dir / "ipc_cache",
            transcript_fasta=(fna_targets if org_mode == "eukaryotic" else None),
        )
        for k in cands:
            if k.name == "mappy" and hasattr(k, "preset") and regime_dec.mappy_preset:
                k.preset = regime_dec.mappy_preset
        if not kernel_names and regime_dec.excluded:
            pruned = [k for k in cands if k.name not in regime_dec.excluded]
            if pruned:
                cands = pruned

        live: list[Kernel] = []
        for k in cands:
            if not k.available():
                continue
            try:
                if isinstance(k, StarKernel):
                    k.ensure_index(fna_targets, idx_dir, catalog=catalog, genome_fasta=p_fna)
                else:
                    k.ensure_index(fna_targets, idx_dir)
                live.append(k)
            except Exception as exc:
                if kernel_names:
                    raise RuntimeError(f"Requested mapping kernel {k.name!r} failed index build: {exc}") from exc
                _log(f"Kernel {k.name} index skipped: {type(exc).__name__}: {exc}")

        if not live:
            raise RuntimeError("No mapping kernels available in environment")

        n_synth = min(600, max(120, len(catalog.gene_targets) // 4))
        t_tour0 = time.time()
        winner, board = run_tournament(
            live, catalog, r1, r2, first_run.layout, n_synthetic_per_regime=n_synth, regime=regime_dec, log=_log
        )
        t_tour = time.time() - t_tour0
        win_kernel = next(k for k in live if k.name == winner)
        del live, cands
        catalog.release_decoy_sequences()
        import gc
        gc.collect()
        _log(f"Stage 1 winner: {winner} ({t_tour:.1f}s)")

        from .runners_expression import resolve_effective_max_byte_fraction

        eff_max_byte_fraction, explicit_byte_cap = resolve_effective_max_byte_fraction(
            max_byte_fraction, adaptive_stop=bool(adaptive_stop)
        )
        max_pct = (
            float(eff_max_byte_fraction) * 100.0
            if eff_max_byte_fraction <= 1.0
            else float(eff_max_byte_fraction)
        )
        init_frac = min(0.004, max_pct / 400.0) if max_pct < 100.0 else 0.15
        use_length_offsets = (org_mode == "eukaryotic") or (len(specs) > 1)
        eff_delta_lfc_stop = float(delta_lfc_stop) if adaptive_stop else -1.0
        loop_cfg = LoopConfig(
            contrast=contrast_list,
            design=design,
            source_mode=eff_source_mode,
            cache_dir=stream_cache,
            initial_fraction=max(0.0015, init_frac),
            growth=2.2 if max_pct < 100.0 else 1.65,
            max_iterations=12,
            min_iterations=2,
            max_bytes_pct=max_pct,
            delta_lfc_stop=eff_delta_lfc_stop,
            tech_var_stop=v_tech_target,
            zoom=enable_zoom,
            zoom_extra_fraction=min(0.01, max_pct / 100.0 * 0.15),
            length_offsets=use_length_offsets,
            fetch_workers=min(8, max(1, threads)),
            sample_metadata=sample_meta_disc,
        )

        pan_state_dir = state_root / "panexpr_state"
        loop = Focaloop(catalog, manifest_disc, win_kernel, loop_cfg, pan_state_dir, log=_log)
        rep = loop.run()
        if str(rep.stop_reason or "").strip().lower() in ("budget_cap_reached", "converged_at_budget_cap"):
            if explicit_byte_cap:
                _log(
                    f"Byte cap ended the run at {rep.pct_archive:.2f}% of archive "
                    f"(explicit --max-byte-fraction={eff_max_byte_fraction:g}, stop={rep.stop_reason})."
                )
            else:
                _log(
                    f"Byte cap ended the run at {rep.pct_archive:.2f}% of archive "
                    f"(default --max-byte-fraction={eff_max_byte_fraction:g}, stop={rep.stop_reason}, "
                    "pass --max-byte-fraction 1.0 or --no-adaptive-stop for full archive depth)."
                )

        zctx_saved = getattr(loop, "_last_zoom_ctx", None)
        if zctx_saved and zctx_saved.get("groups"):
            write_json(
                pan_state_dir / "zoom_context.json",
                {
                    "zoomed_groups": [str(g) for g in zctx_saved["groups"]],
                    "sample_depth_scale": {str(k): float(v) for k, v in zctx_saved["depth_scale"].items()},
                },
            )

        # Collect holdout: independent held-out biological runs when n>=4/arm, else technical byte split (S1)
        from .panexpr.sra_odp import XsraRunStream

        holdout_saved = False
        bytes_by_run: dict[str, int] = {rid: int(acc.bytes_consumed) for rid, acc in loop.accs.items()}
        try:
            hold_accs: dict[str, RunAccumulator] = {}
            hold_batches: list[tuple[str, list, list | None, Any]] = []
            decoy_set = catalog.decoy_ids
            if holdout_kind == "biological_sample" and hold_bio_runs:
                for r in hold_bio_runs:
                    rs = open_run_stream(r, eff_source_mode, stream_cache)
                    try:
                        hb_target = max(131_072, min(int(r.total_bytes * (max_pct / 100.0)), r.total_bytes, 32 * 1024 * 1024))
                        hr1, hr2 = rs.advance_bytes(hb_target)
                        bytes_by_run[r.run_id] = int(getattr(rs, "consumed_bytes", hb_target))
                        if hr1:
                            acc_h = RunAccumulator(run=r, decoy_ids=decoy_set)
                            hold_accs[r.run_id] = acc_h
                            hold_batches.append((r.run_id, hr1, hr2, acc_h.calibrator))
                    finally:
                        if hasattr(rs, "close"):
                            rs.close()
            else:
                for r in manifest_disc.rna_runs:
                    used_b = bytes_by_run.get(r.run_id, 0)
                    if used_b + 131_072 < r.total_bytes:
                        rs = open_run_stream(r, eff_source_mode, stream_cache)
                        try:
                            if isinstance(rs, XsraRunStream):
                                continue
                            # Skip discovery prefix in bounded 16 MiB chunks so RSS stays bounded
                            rem_skip = used_b
                            while rem_skip > 0:
                                step = min(16 * 1024 * 1024, rem_skip)
                                rs.advance_bytes(step)
                                rem_skip -= step
                            hb_target = max(131_072, min(int(r.total_bytes * 0.005), r.total_bytes - used_b, 16 * 1024 * 1024))
                            hr1, hr2 = rs.advance_bytes(hb_target)
                            if hr1:
                                acc_h = RunAccumulator(run=r, decoy_ids=decoy_set)
                                hold_accs[r.run_id] = acc_h
                                hold_batches.append((r.run_id, hr1, hr2, acc_h.calibrator))
                        finally:
                            if hasattr(rs, "close"):
                                rs.close()
            if len(hold_batches) >= 2:
                mapped_h = map_pooled(win_kernel, hold_batches)
                for rid, mres in mapped_h.items():
                    hold_accs[rid].add(mres)
                tc_hold, _ = quantify_cohort(
                    hold_accs,
                    catalog,
                    dna_prob={},
                    dna_counts={},
                    strand_priors=rep.strand_priors,
                    em_iters=loop_cfg.em_iters if holdout_kind == "biological_sample" else max(20, loop_cfg.em_iters // 2),
                )
                PanStateStore(pan_state_dir).write("target_counts_holdout", tc_hold, TARGET_COUNTS_SCHEMA)
                holdout_saved = True
        except (OSError, RuntimeError) as exc:
            _log(f"Holdout slice skipped ({type(exc).__name__}: {exc})")

        bridge_map = _build_ortholog_bridge_map(catalog)
        de_raw = rep.de_postzoom if (rep.de_postzoom is not None and not rep.de_postzoom.empty) else rep.de_prezoom
        stop_low_pe = str(rep.stop_reason or "").strip().lower()
        de_conv_pe = bool(rep.converged) and stop_low_pe not in (
            "budget_cap_reached",
            "converged_at_budget_cap",
            "max_bytes_pct_cap",
        )
        de_df = _format_panexpr_de_table(
            de_raw,
            bridge_map,
            stop_reason=rep.stop_reason,
            converged=de_conv_pe,
        )
        Path(out_de).parent.mkdir(parents=True, exist_ok=True)
        de_df.to_csv(out_de, sep="\t", index=False, float_format="%.6g")

        # Per-sample summary for HTML report via zero-pandas Arrow aggregation
        tc_run_tbl = pq.read_table(pan_state_dir / "target_counts.parquet", columns=["run_id", "effective_count"])
        if tc_run_tbl.num_rows > 0:
            agg_tbl = tc_run_tbl.group_by("run_id").aggregate([("effective_count", "sum")])
            mapped_by_run = dict(
                zip(
                    agg_tbl.column("run_id").to_pylist(),
                    agg_tbl.column("effective_count_sum").to_pylist(),
                )
            )
        else:
            mapped_by_run = {}
        per_sample_rows = []
        for r in manifest.runs:
            sb = bytes_by_run.get(r.run_id, 0)
            tb = max(r.total_bytes, 1)
            per_sample_rows.append(
                {
                    "sample_id": r.sample,
                    "condition": r.condition,
                    "run_id": r.run_id,
                    "layout": r.layout,
                    "archive_mb": r.total_bytes / 1e6,
                    "streamed_mb": sb / 1e6,
                    "pct_streamed": 100.0 * sb / tb,
                    "mapped_reads": int(round(mapped_by_run.get(r.run_id, 0.0))),
                }
            )

        strand_p = float(np.mean([v for k, v in rep.strand_priors.items() if not manifest.run(k).is_wgs])) if rep.strand_priors else 0.5
        strand_label = strand_mode(strand_p)
        cat_summary = {
            "primary_assembly": catalog.primary_assembly,
            "assemblies": [s.assembly_id for s in specs],
            "n_targets": len(catalog),
            "n_groups": len(catalog.groups),
            "link_stats": catalog.link_stats,
        }
        loop_summary = {
            "source_mode": eff_source_mode,
            "strand_mode": strand_label,
            "tournament_reads": len(r1),
            "tournament_seconds": round(t_tour, 2),
            "winner": winner,
            "iterations": rep.iterations,
            "stop_reason": rep.stop_reason,
            "binding_condition": rep.binding_condition,
            "effective_min_mapped_per_sample": rep.effective_min_mapped_per_sample,
            "converged": de_conv_pe,
            "floors_met": bool(rep.floors_met),
            "total_archive_bytes": manifest_disc.total_archive_bytes,
            "cohort_total_archive_bytes": manifest.total_archive_bytes,
            "bytes_streamed_global": rep.bytes_global,
            "bytes_streamed_zoom": rep.bytes_zoom,
            "bytes_streamed_total": rep.bytes_global + rep.bytes_zoom,
            "pct_archive_streamed": rep.pct_archive,
            "wall_seconds": round(time.time() - t_start, 2),
            "v_tech_target": v_tech_target,
            "delta_lfc_stop": delta_lfc_stop,
            "assembly_prior": {k: round(float(v), 4) for k, v in (rep.assembly_prior or {}).items()},
            "telemetry": rep.telemetry,
            "zoom": asdict(rep.zoom) if rep.zoom is not None else None,
            "holdout_saved": holdout_saved,
            "holdout_kind": holdout_kind,
            "discovery_samples": sorted(discovery_samples_set),
            "holdout_samples": sorted(holdout_samples_set),
            "regime_decision": regime_dec.as_dict(),
        }
        contrast_pretty = f"{fac}: {lvl_a} vs {lvl_b}"
        render_panexpr_report(
            out_report,
            contrast_str=contrast_pretty,
            winner=winner,
            scoreboard=board,
            per_sample_rows=per_sample_rows,
            catalog_summary=cat_summary,
            loop_summary=loop_summary,
            de_df=de_df,
            brand="Focaloop PanExpr",
        )
        postprocess_panexpr_report_html(out_report, loop_summary)

        # Persist warm metadata + HypothesisLedger inside state_root (no fake discovery=holdout seed)
        sample_meta_df.to_parquet(state_root / "sample_metadata.parquet", index=False)
        store = FocaloopStateStore(state_root)
        HypothesisLedger.from_store(store, alpha_budget=0.05)
        state_meta = {
            "engine": "panexpr",
            "version": __version__,
            "blueprint_id": "panexpr",
            "primary_contrast": contrast_list,
            "design": design,
            "organism_mode": org_mode,
            "length_offsets": use_length_offsets,
            "enable_bio_holdout": bool(enable_bio_holdout),
            "holdout_kind": holdout_kind,
            "discovery_samples": sorted(discovery_samples_set),
            "holdout_samples": sorted(holdout_samples_set),
            "tool_versions": {"focaloop": __version__, "winner_kernel": str(winner)},
            "regime_decision": regime_dec.as_dict(),
            "catalog_summary": cat_summary,
            "loop_summary": loop_summary,
            "samples": sample_meta_df.to_dict(orient="records"),
        }
        write_json(state_root / STATE_META, state_meta)
        if state_archive:
            pack_state(state_root, state_archive)
        return state_meta
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _fetch_crai_file(crai_uri: str, dst: Path, *, allow_local: bool = True) -> Path:
    from .runners_expression import _check_remote_url_ssrf, _is_sensitive_local_path, _request_ssrf_safe

    dst.parent.mkdir(parents=True, exist_ok=True)
    u_strip = str(crai_uri or "").strip()
    if u_strip.lower().startswith("file:"):
        raise ValueError(f"file:// URI in manifest crai_uri is disallowed: {u_strip!r}")
    if "://" not in u_strip:
        if _is_sensitive_local_path(u_strip):
            raise ValueError(f"Sensitive system path {u_strip!r} in manifest crai_uri is disallowed")
        if not allow_local:
            raise ValueError(f"Local filesystem path {u_strip!r} in manifest crai_uri is disallowed")
        if Path(u_strip).exists():
            shutil.copy2(u_strip, dst)
            return dst
    _check_remote_url_ssrf(u_strip, field_name="crai_uri", disallow_loopback=not allow_local, allow_private=allow_local)
    s = _ipv4_session()
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            r = _request_ssrf_safe(
                s,
                "GET",
                u_strip,
                disallow_loopback=not allow_local,
                allow_private=allow_local,
                timeout=60.0,
            )
            r.raise_for_status()
            dst.write_bytes(r.content)
            return dst
        except ValueError:
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch CRAI {crai_uri}: {last_err}")


def _resolve_ena_or_odp_for_malariavar(acc: str) -> dict[str, Any]:
    from .runners_expression import _request_ssrf_safe

    acc = acc.strip().upper()
    odp_url = f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{acc}/{acc}"
    all_odp = False
    odp_bytes = np.nan
    try:
        odp_bytes = float(_head_content_length(odp_url, timeout=20.0))
        all_odp = True
    except Exception:
        pass

    fastq_urls: list[str] = []
    fastq_bytes = np.nan
    order_hint = "flowcell"
    s = _ipv4_session()
    try:
        r = _request_ssrf_safe(
            s,
            "GET",
            "https://www.ebi.ac.uk/ena/portal/api/filereport",
            params={
                "accession": acc,
                "result": "read_run",
                "fields": "run_accession,fastq_ftp,fastq_bytes,submitted_format",
                "format": "tsv",
            },
            timeout=30.0,
        )
        if r.status_code == 200:
            parsed = list(csv.DictReader(io.StringIO(r.text), delimiter="\t"))
            if parsed:
                row0 = parsed[0]
                fq = row0.get("fastq_ftp") or ""
                if fq:
                    fastq_urls = [fq]
                fb = [int(x) for x in (row0.get("fastq_bytes") or "").split(";") if x.isdigit()]
                if fb:
                    fastq_bytes = float(sum(fb))
                sfmt = (row0.get("submitted_format") or "").upper()
                if sfmt and "SRF" not in sfmt and ("BAM" in sfmt or "CRAM" in sfmt):
                    order_hint = "sorted"
    except Exception:
        pass
    return {
        "ena_runs": [acc],
        "all_odp": all_odp,
        "odp_bytes": odp_bytes,
        "all_paired_fastq": bool(fastq_urls and "_1.fastq.gz" in fastq_urls[0] and "_2.fastq.gz" in fastq_urls[0]),
        "fastq_urls": fastq_urls,
        "fastq_bytes": fastq_bytes,
        "order_hint": order_hint,
    }


def _resolve_multi_ena_or_odp_for_malariavar(accs: Sequence[str]) -> dict[str, Any]:
    clean_accs = [a.strip().upper() for a in accs if a and a.strip()]
    if not clean_accs:
        raise ValueError("No INSDC run accessions provided")
    infos = [_resolve_ena_or_odp_for_malariavar(a) for a in clean_accs]
    resolved_any = any(bool(inf.get("all_odp")) or bool(inf.get("fastq_urls")) for inf in infos)
    if not resolved_any:
        raise RuntimeError(
            f"Failed to resolve ENA or AWS ODP metadata for run accession(s): {', '.join(clean_accs)}"
        )
    all_odp = all(bool(inf.get("all_odp")) for inf in infos)
    odp_vals = [float(inf["odp_bytes"]) for inf in infos if np.isfinite(float(inf.get("odp_bytes", np.nan)))]
    odp_bytes = float(sum(odp_vals)) if (all_odp and len(odp_vals) == len(infos)) else np.nan
    fastq_urls: list[str] = []
    for inf in infos:
        fastq_urls.extend(inf.get("fastq_urls") or [])
    all_paired = bool(fastq_urls) and len(fastq_urls) == len(infos) and all(
        bool(inf.get("all_paired_fastq")) for inf in infos
    )
    fb_vals = [float(inf["fastq_bytes"]) for inf in infos if np.isfinite(float(inf.get("fastq_bytes", np.nan)))]
    fastq_bytes = float(sum(fb_vals)) if (fb_vals and len(fb_vals) == len(infos)) else np.nan
    order_hint = "sorted" if any(inf.get("order_hint") == "sorted" for inf in infos) else "flowcell"
    return {
        "ena_runs": clean_accs,
        "all_odp": all_odp,
        "odp_bytes": odp_bytes,
        "all_paired_fastq": all_paired,
        "fastq_urls": fastq_urls,
        "fastq_bytes": fastq_bytes,
        "order_hint": order_hint,
    }


def _mapper_runs_cleanly(cand: str) -> bool:
    exe = shutil.which(cand)
    if not exe:
        return False
    try:
        if cand in ("strobealign", "minimap2"):
            with tempfile.TemporaryDirectory(prefix=f"focaloop_{cand}_chk_") as td:
                fa = Path(td) / "r.fa"
                fq = Path(td) / "q.fq"
                seq = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
                fa.write_text(f">chr1\n{seq * 4}\n")
                fq.write_text(f"@r1\n{seq}\n+\n{'I' * len(seq)}\n")
                cmd = [exe, "-t", "1", str(fa), str(fq)] if cand == "strobealign" else [exe, "-t", "1", "-ax", "sr", str(fa), str(fq)]
                rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10).returncode
                return rc == 0
        args = ["version"] if cand == "bwa-mem2" else ([] if cand == "bwa" else ["--version"])
        rc = subprocess.run([exe, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5).returncode
        return rc >= 0 and rc not in (126, 127, 132, 134, 139)
    except Exception:
        return False


def _select_malariavar_mapper(requested: str) -> str:
    if requested and requested != "auto":
        if _mapper_runs_cleanly(requested):
            return requested
        print(f"[focaloop-malariavar] Requested mapper {requested!r} failed runtime probe; falling back automatically", flush=True)
    for cand in ("strobealign", "minimap2", "bwa-mem2", "bwa"):
        if _mapper_runs_cleanly(cand):
            return cand
    raise RuntimeError("No supported short-read mapper (strobealign/minimap2/bwa-mem2/bwa) found in PATH")


def _format_malariavar_drm_table(
    tel_df: pd.DataFrame,
    cnv_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> pd.DataFrame:
    from .malariavar import who_resistance as WR

    cnv_piv = (
        cnv_df.pivot_table(index="sample", columns="locus", values="call", aggfunc="first")
        if not cnv_df.empty
        else pd.DataFrame()
    )
    meta_by_s = meta_df.set_index("Sample").to_dict(orient="index")
    out_rows = []

    def _cnv_str(val: Any, is_del: bool = False) -> str:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return "undetermined"
        iv = int(float(val))
        if iv < 0:
            return "undetermined"
        if is_del:
            return "deleted" if iv == 1 else "intact"
        return "amplified" if iv == 1 else "single_copy"

    for _, r in tel_df.iterrows():
        s = str(r["sample"])
        m = meta_by_s.get(s, {})
        c_row = cnv_piv.loc[s] if (not cnv_piv.empty and s in cnv_piv.index) else {}
        mdr1_call = c_row.get("mdr1", np.nan) if hasattr(c_row, "get") else np.nan
        pm23_call = c_row.get("pm2_pm3", np.nan) if hasattr(c_row, "get") else np.nan
        gch1_call = c_row.get("gch1", np.nan) if hasattr(c_row, "get") else np.nan
        crt_call = c_row.get("crt", np.nan) if hasattr(c_row, "get") else np.nan
        hrp2_call = c_row.get("hrp2", np.nan) if hasattr(c_row, "get") else np.nan
        hrp3_call = c_row.get("hrp3", np.nan) if hasattr(c_row, "get") else np.nan

        k13_raw = r.get("k13_ns")
        k13_str = "WT" if (k13_raw is None or str(k13_raw).strip() in ("", "none", "None", "nan")) else str(k13_raw)
        who = WR.classify_sample(
            {
                "crt_76": r.get("aa_crt_76"),
                "dhfr_51": r.get("aa_dhfr_51"),
                "dhfr_59": r.get("aa_dhfr_59"),
                "dhfr_108": r.get("aa_dhfr_108"),
                "dhfr_164": r.get("aa_dhfr_164"),
                "dhps_437": r.get("aa_dhps_437"),
                "dhps_540": r.get("aa_dhps_540"),
                "dhps_581": r.get("aa_dhps_581"),
                "dhps_613": r.get("aa_dhps_613"),
                "k13_ns": r.get("k13_ns"),
                "mdr1_amp": mdr1_call,
                "pm2_pm3_amp": pm23_call,
            }
        )
        wire_mb = float(r.get("wire_bytes") or 0.0) / 1e6
        arch_b = r.get("archive_bytes")
        arch_mb = (float(arch_b) / 1e6) if (arch_b is not None and pd.notna(arch_b) and float(arch_b) > 0) else np.nan
        pct_arch = (100.0 * wire_mb / arch_mb) if (pd.notna(arch_mb) and arch_mb > 0) else np.nan
        hfrac = r.get("host_frac")
        host_pct = (100.0 * float(hfrac)) if (hfrac is not None and pd.notna(hfrac)) else 0.0
        fws_val = float(r.get("fws")) if (r.get("fws") is not None and pd.notna(r.get("fws"))) else np.nan
        clonality = "monoclonal" if (np.isfinite(fws_val) and fws_val >= 0.95) else ("polyclonal" if np.isfinite(fws_val) else "unknown")

        dhfr_hap = "".join(str(r.get(f"aa_dhfr_{c}") or "-") for c in (51, 59, 108, 164))
        dhps_hap = "".join(str(r.get(f"aa_dhps_{c}") or "-") for c in (436, 437, 540, 581, 613))
        src_mode = "focused_cram" if str(r.get("source", "")).startswith("sanger_crai") else str(r.get("source", "wgs_stream"))

        out_rows.append(
            {
                "sample_id": s,
                "country_or_group": m.get("Country", ""),
                "population": m.get("Population", m.get("Country", "")),
                "mode": src_mode,
                "stop_reason": str(r.get("stop_reason", "")),
                "wire_mb": round(wire_mb, 3),
                "archive_mb": round(arch_mb, 2) if np.isfinite(arch_mb) else np.nan,
                "pct_archive": round(pct_arch, 3) if np.isfinite(pct_arch) else np.nan,
                "host_sieve_reject_pct": round(host_pct, 2),
                "median_depth": round(float(r.get("median_core_depth") or 0.0), 2),
                "fws": round(fws_val, 4) if np.isfinite(fws_val) else np.nan,
                "clonality": clonality,
                "kelch13_mutations": k13_str,
                "crt_76": str(r.get("aa_crt_76") or "-"),
                "mdr1_86": str(r.get("aa_mdr1_86") or "-"),
                "mdr1_184": str(r.get("aa_mdr1_184") or "-"),
                "dhfr_hap": dhfr_hap,
                "dhps_hap": dhps_hap,
                "hrp2_deletion": _cnv_str(hrp2_call, is_del=True),
                "hrp3_deletion": _cnv_str(hrp3_call, is_del=True),
                "mdr1_cnv": _cnv_str(mdr1_call),
                "pm2_pm3_cnv": _cnv_str(pm23_call),
                "gch1_cnv": _cnv_str(gch1_call),
                "crt_cnv": _cnv_str(crt_call),
                "who_artemisinin": who["Artemisinin"],
                "who_chloroquine": who["Chloroquine"],
                "who_piperaquine": who["Piperaquine"],
                "who_mefloquine": who["Mefloquine"],
                "who_pyrimethamine": who["Pyrimethamine"],
                "who_sulfadoxine": who["Sulfadoxine"],
                "who_sp_uncomplicated": who["SP (uncomplicated)"],
                "who_sp_iptp": who["SP (IPTp)"],
                "who_as_mq": who["AS-MQ"],
                "who_dha_ppq": who["DHA-PPQ"],
            }
        )
    return pd.DataFrame(out_rows)


def run_malariavar_galaxy(
    *,
    manifest_path: str | Path,
    out_drm: str | Path,
    out_variants: str | Path,
    out_report: str | Path,
    state_dir: str | Path,
    state_archive: str | Path | None = None,
    ref_fasta: str | Path | None = None,
    mode: str = "auto",
    target_depth: float = 24.0,
    mapper: str = "auto",
    threads: int = 8,
    streams: int = 24,
    sample_timeout_s: float = 420.0,
    disallow_local_manifest_paths: bool = False,
    allow_local_manifest_paths: bool | None = None,
) -> dict[str, Any]:
    """Run MalariaVar surveillance (Mode A: focused .crai CRAM or Mode B: raw SRA + host sieve)."""
    t_start = time.time()
    work_dir = Path(tempfile.mkdtemp(prefix="focaloop_mvar_run_"))
    os.environ["MALARIAVAR_SCRATCH"] = str(work_dir / "scratch")
    os.environ["MALARIAVAR_STAGE_DIR"] = str(work_dir / "stage")
    os.environ["MALARIAVAR_LOGDIR"] = str(work_dir / "logs")

    from .malariavar import engine as E
    from .malariavar import focused_cohort as FC
    from .malariavar import genome as G
    from .malariavar import prepare as P
    from .malariavar import state_store as SS
    from .malariavar import streamer as ST

    # Update module scratch dirs to job-local temp dir
    E.LOGDIR = work_dir / "logs"
    E.STAGE = work_dir / "stage_stream"
    FC.STAGE = work_dir / "stage_focused"
    for d in (E.LOGDIR, E.STAGE, FC.STAGE):
        d.mkdir(parents=True, exist_ok=True)

    state_root = Path(state_dir).resolve()
    state_root.mkdir(parents=True, exist_ok=True)
    cohort_dir = state_root / "cohort"
    cohort_dir.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        print(f"[focaloop-malariavar] {msg}", flush=True)

    try:
        if ref_fasta:
            user_fa = _gunzip_if_needed(ref_fasta, work_dir / "ref", "Pf3D7_user.fa")
            G.REF_FASTA = user_fa
            if not (user_fa.parent / (user_fa.name + ".fai")).exists() and shutil.which("samtools"):
                subprocess.run(["samtools", "faidx", str(user_fa)], check=False)

        if disallow_local_manifest_paths:
            mv_allow_local = False
        elif allow_local_manifest_paths is not None:
            mv_allow_local = bool(allow_local_manifest_paths)
        else:
            mv_allow_local = True

        rows_raw = _read_manifest_table(manifest_path)
        meta_rows: list[dict[str, Any]] = []
        focused_jobs: list[dict[str, Any]] = []
        stream_jobs: list[dict[str, Any]] = []

        for idx_r, row in enumerate(rows_raw):
            sid = _pick_col(row, ("sample_id", "Sample", "sample"), f"isolate_{idx_r + 1}")
            grp = _pick_col(row, ("country_or_group", "Country", "group", "Population"), "cohort")
            pop = _pick_col(row, ("population", "Population"), grp)
            src = _pick_col(row, ("source_uri_or_srr", "cram_url", "accession", "ena_runs", "source", "url"))
            crai_u = _pick_col(row, ("crai_uri", "crai_uri_optional", "crai_url", "crai"))
            stype = _pick_col(row, ("sample_type", "Sample_type"), "gDNA")
            year_s = _pick_col(row, ("year", "Year"), "2020")
            year = int(year_s) if year_s.isdigit() else 2020

            if not src:
                raise ValueError(f"Isolate {sid!r}: missing source_uri_or_srr")
            _assert_manifest_uri_allowed(src, sid, "source_uri_or_srr", allow_local=mv_allow_local)
            if crai_u:
                _assert_manifest_uri_allowed(crai_u, sid, "crai_uri", allow_local=mv_allow_local)

            row_mode = mode
            if row_mode == "auto":
                row_mode = "focused_cram" if src.split("?", 1)[0].endswith(".cram") else "wgs_stream"

            meta_rows.append(
                {
                    "Sample": sid,
                    "Country": grp,
                    "Population": pop,
                    "Year": year,
                    "Sample_type": stype,
                }
            )
            if row_mode == "focused_cram":
                cram_bytes_s = _pick_col(row, ("cram_bytes", "archive_bytes"))
                cram_bytes = int(float(cram_bytes_s)) if cram_bytes_s else None
                focused_jobs.append(
                    {
                        "Sample": sid,
                        "cram_url": src,
                        "crai_uri": crai_u or (src + ".crai"),
                        "cram_bytes": cram_bytes,
                        "Sample_type": stype,
                    }
                )
            else:
                # Raw SRA/ENA accession(s) or FASTQ URL(s)
                accs = [a.strip() for a in re.split(r"[;,]", src) if a.strip()]
                if all(_INSDC_RUN_RE.match(a) for a in accs):
                    info = _resolve_multi_ena_or_odp_for_malariavar(accs)
                    stream_jobs.append(
                        {
                            "Sample": sid,
                            "Sample_type": stype,
                            **info,
                        }
                    )
                else:
                    # Direct paired/single FASTQ URLs or local files
                    stream_jobs.append(
                        {
                            "Sample": sid,
                            "Sample_type": stype,
                            "ena_runs": [],
                            "all_odp": False,
                            "all_paired_fastq": ";" in src,
                            "fastq_urls": [src],
                            "fastq_bytes": np.nan,
                            "order_hint": "flowcell",
                        }
                    )

        g = G.load()
        meta_df = pd.DataFrame(meta_rows)
        meta_df.to_parquet(cohort_dir / "manifest.parquet", index=False)

        # --- Execute Mode A: Focused 55-window .crai CRAM HTTP Range Surveillance ---
        if focused_jobs:
            _log(f"Running Mode A (focused_cram) on {len(focused_jobs)} isolates across 55 curated Pf3D7 windows...")
            regs = FC.regions(g)
            FC._init_worker(use_omnitig_zoom=False)
            crai_cache = work_dir / "crai"
            dl_pool = ThreadPoolExecutor(max_workers=streams, thread_name_prefix="crai-range")
            try:
                for idx_j, fj in enumerate(focused_jobs, 1):
                    sid = fj["Sample"]
                    url = fj["cram_url"]
                    crai_local = _fetch_crai_file(
                        fj["crai_uri"],
                        crai_cache / f"{sid}.cram.crai",
                        allow_local=mv_allow_local,
                    )
                    cram_bytes = fj["cram_bytes"]
                    if not cram_bytes:
                        if Path(url).exists():
                            cram_bytes = Path(url).stat().st_size
                        else:
                            cram_bytes = _head_content_length(url)
                        fj["cram_bytes"] = cram_bytes
                    hdr_end, rr, nc, spans = FC.plan_ranges(crai_local, regs)
                    staged_cram = FC.STAGE / f"{sid}.cram"
                    if Path(url).exists():
                        # Local CRAM slice extraction for offline/unit tests
                        with open(url, "rb") as fi, open(staged_cram, "wb") as fo:
                            fo.write(fi.read(hdr_end))
                            for a, b in rr:
                                fi.seek(a)
                                fo.write(fi.read(b - a))
                            fo.write(ST.CRAM_EOF)
                        fetch_bytes = staged_cram.stat().st_size
                        fetch_s = 0.01
                    else:
                        done_ev = threading.Event()
                        fjob_holder: list[Any] = []

                        def _on_done(j, ev=done_ev, holder=fjob_holder):
                            holder.append(j)
                            ev.set()

                        fjob = FC.FetchJob(sid, url, hdr_end, rr, staged_cram, _on_done)
                        fjob.submit(dl_pool)
                        done_ev.wait(timeout=sample_timeout_s)
                        if not done_ev.is_set():
                            raise TimeoutError(f"Timed out fetching focused CRAM ranges for {sid}")
                        if fjob.failed is not None:
                            raise RuntimeError(f"Focused CRAM range fetch failed for {sid}: {fjob.failed}")
                        fetch_bytes = fjob.total + len(ST.CRAM_EOF)
                        fetch_s = (fjob.t1 or time.time()) - fjob.t0

                    info = {"bytes": fetch_bytes, "n_ranges": len(rr) + 1, "n_containers": nc, "fetch_s": fetch_s}
                    tel = FC.process_one((sid, str(staged_cram), fj, str(cohort_dir), spans.tolist(), info))
                    if tel.get("stop_reason") == "crash" or tel.get("error"):
                        raise RuntimeError(f"Focused CRAM processing failed for {sid}: {tel.get('error')}")
                    _log(
                        f"  [{idx_j}/{len(focused_jobs)}] {sid}: {fetch_bytes / 1e6:.2f} MB / {cram_bytes / 1e6:.0f} MB "
                        f"({100.0 * fetch_bytes / max(cram_bytes, 1):.2f}%), depth={tel.get('median_core_depth', 0):.1f}x, "
                        f"F_WS={tel.get('fws', np.nan):.3f}, k13={tel.get('k13_ns')}"
                    )
            finally:
                dl_pool.shutdown(wait=False, cancel_futures=True)

        # --- Execute Mode B: Raw SRA/FASTQ Streaming + C 31-mer / PLA Host Sieve ---
        if stream_jobs:
            chosen_mapper = _select_malariavar_mapper(mapper)
            use_pla = P.PLA_SIEVE.exists()
            if not use_pla and not P.KSET.exists():
                _log("Building Pf3D7 PLA host-depletion index...")
                P.build_pla_sieve(out_path=work_dir / "pf_pla_sieve.pla", num_threads=min(threads, 8))
                pla_path = str(work_dir / "pf_pla_sieve.pla")
                use_pla = True
            else:
                pla_path = str(P.PLA_SIEVE) if use_pla else None

            if chosen_mapper in ("bwa-mem2", "bwa"):
                ext_check = ".bwt.2bit.64" if chosen_mapper == "bwa-mem2" else ".bwt"
                if not Path(str(G.REF_FASTA) + ext_check).exists():
                    idx_fa = work_dir / "mapper_ref" / G.REF_FASTA.name
                    idx_fa.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(G.REF_FASTA, idx_fa)
                    subprocess.run([chosen_mapper, "index", str(idx_fa)], check=True)
                    G.REF_FASTA = idx_fa

            _log(
                f"Running Mode B (wgs_stream) on {len(stream_jobs)} isolates with mapper={chosen_mapper}, "
                f"pla_sieve={use_pla}, target_depth={target_depth}x..."
            )
            cfg = {
                "map_threads": max(2, min(threads, 6)),
                "xsra_threads": max(2, min(threads // 2, 4)),
                "prefer": "odp_stream",
                "store_candidates": False,
                "mapper": chosen_mapper,
                "min_depth": float(target_depth),
                "min_depth_poly": float(max(target_depth + 8.0, target_depth * 1.25)),
                "use_pla_sieve": use_pla,
                "pla_sieve_path": pla_path,
                "use_omnitig_zoom": True,
                "sample_timeout_s": float(sample_timeout_s),
            }
            for idx_s, srow in enumerate(stream_jobs, 1):
                sid = srow["Sample"]
                tel = E.run_sample(srow, str(cohort_dir), cfg)
                if tel.get("stop_reason") == "error":
                    raise RuntimeError(f"WGS streaming failed for {sid}: {tel.get('error')}")
                _log(
                    f"  [{idx_s}/{len(stream_jobs)}] {sid}: source={tel.get('source')} stop={tel.get('stop_reason')} "
                    f"wire={float(tel.get('wire_bytes', 0)) / 1e6:.1f} MB host_reject={100.0 * float(tel.get('host_frac', 0)):.1f}% "
                    f"depth={float(tel.get('median_core_depth', 0)):.1f}x k13={tel.get('k13_ns')}"
                )

        # Seal shard & materialize warm query matrices (WSAF sketch + DotHash + ESSColor)
        all_samples = [r["Sample"] for r in meta_rows]
        SS.seal_shard(cohort_dir, 0, all_samples)
        warm_info = SS.build_warm(
            cohort_dir,
            meta=meta_df,
            use_dothash_knn=True,
            use_esscolor_panel=True,
            n_threads=min(threads, 4),
        )

        tel_df = SS.read_table(cohort_dir, "sample_telemetry")
        cnv_df = SS.read_table(cohort_dir, "cnv_del_calls")
        drm_df = _format_malariavar_drm_table(tel_df, cnv_df, meta_df)
        Path(out_drm).parent.mkdir(parents=True, exist_ok=True)
        drm_df.to_csv(out_drm, sep="\t", index=False, float_format="%.6g")

        calls_df = SS.read_table(cohort_dir, "variant_calls")
        if not calls_df.empty:
            calls_df = calls_df[calls_df["gt"] > 0].copy()
            contig_names = list(g.names)
            calls_df["chrom"] = [contig_names[int(c)] if 0 <= int(c) < len(contig_names) else str(c) for c in calls_df["chrom"]]
            calls_df = calls_df.rename(columns={"sample": "sample_id"})
            cols_v = ["sample_id", "chrom", "pos", "ref", "alt", "kind", "gt", "ad_ref", "ad_alt", "dp", "wsaf", "qual", "core"]
            calls_df = calls_df[[c for c in cols_v if c in calls_df.columns]].sort_values(["sample_id", "chrom", "pos"])
        else:
            calls_df = pd.DataFrame(columns=["sample_id", "chrom", "pos", "ref", "alt", "kind", "gt", "ad_ref", "ad_alt", "dp", "wsaf", "qual", "core"])
        Path(out_variants).parent.mkdir(parents=True, exist_ok=True)
        calls_df.to_csv(out_variants, sep="\t", index=False, float_format="%.6g")

        eff_mode = "focused_cram+wgs_stream" if (focused_jobs and stream_jobs) else ("focused_cram" if focused_jobs else "wgs_stream")
        summary_stats = {
            "mode": eff_mode,
            "n_isolates": len(drm_df),
            "wall_s": round(time.time() - t_start, 2),
            "warm": warm_info,
        }
        render_malariavar_report(out_report, mode=eff_mode, drm_df=drm_df, summary_stats=summary_stats)

        # Initialize HypothesisLedger & STATE_META inside state_root
        store = FocaloopStateStore(state_root)
        HypothesisLedger.from_store(store, alpha_budget=0.05)
        drm_df.to_parquet(state_root / "drm_calls.parquet", index=False)
        state_meta = {
            "engine": "malariavar",
            "version": __version__,
            "blueprint_id": "malariavar",
            "mode": eff_mode,
            "summary": summary_stats,
            "samples": [
                {
                    "sample": r["Sample"],
                    "condition": r["Country"],
                    "country_or_group": r["Country"],
                    "Country": r["Country"],
                    "Population": r["Population"],
                }
                for r in meta_rows
            ],
        }
        write_json(state_root / STATE_META, state_meta)
        if state_archive:
            pack_state(state_root, state_archive)
        return state_meta
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _block_all_network_sockets():
    """Disable socket creation during warm queries (saves and restores original hooks on exit)."""
    orig_sock = socket.socket
    orig_conn = socket.create_connection

    class _BlockedSocket(orig_sock):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Network sockets are disabled during warm Focaloop Query (0 network bytes permitted)")

    def _blocked_conn(*args, **kwargs):
        raise RuntimeError("Network connections are disabled during warm Focaloop Query (0 network bytes permitted)")

    socket.socket = _BlockedSocket  # type: ignore[misc]
    socket.create_connection = _blocked_conn  # type: ignore[assignment]
    return orig_sock, orig_conn


def _restore_network_sockets(saved) -> None:
    orig_sock, orig_conn = saved
    socket.socket = orig_sock  # type: ignore[misc]
    socket.create_connection = orig_conn  # type: ignore[assignment]


def _bh_padj(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.clip(ranked, 0.0, 1.0)
    inv = np.empty_like(order)
    inv[order] = np.arange(n)
    out[ok] = adj[inv]
    return out


def _parse_subset_spec(subset: str | None) -> list[tuple[str, list[str]]]:
    """Parse space- or &-separated sample subset filters like 'plate_id=P1 timepoint=60m,120m'."""
    raw = str(subset or "").strip()
    if not raw:
        return []
    clauses: list[tuple[str, list[str]]] = []
    for tok in re.split(r"[\s&]+", raw):
        t = tok.strip()
        if not t:
            continue
        if "=" not in t:
            raise ValueError(f"Invalid --subset clause {t!r} - expected column=val1,val2 (space-separated for multiple filters)")
        col, vals_s = t.split("=", 1)
        col = col.strip()
        vals = list(dict.fromkeys(v.strip() for v in vals_s.split(",") if v.strip()))
        if not col or not vals:
            raise ValueError(f"Invalid --subset clause {t!r} - both column name and value(s) are required")
        clauses.append((col, vals))
    return clauses


def _apply_subset_df(df: pd.DataFrame, clauses: list[tuple[str, list[str]]]) -> pd.DataFrame:
    if not clauses:
        return df
    out = df
    cols_ci = {str(c).lower(): c for c in out.columns}
    for col, vals in clauses:
        real_col = col if col in out.columns else cols_ci.get(col.lower())
        if real_col is None:
            raise ValueError(f"Subset column {col!r} was not found in saved sample metadata columns {list(out.columns)}")
        mask = out[real_col].astype(str).isin(set(vals))
        out = out.loc[mask]
    if out.empty:
        spec = " ".join(f"{c}={','.join(vs)}" for c, vs in clauses)
        raise ValueError(f"Subset filter {spec!r} matched 0 samples in the saved state bundle.")
    return out


def _prune_constant_design_terms(design: str, meta_df: pd.DataFrame, focal_factor: str) -> str:
    """Drop additive covariates that collapsed to a single level after --subset so PyDESeq2 stays full-rank."""
    d = str(design or "~condition").strip()
    if not d.startswith("~") or "*" in d or ":" in d:
        return d
    terms = [t.strip() for t in d[1:].split("+") if t.strip()]
    kept: list[str] = []
    for term in terms:
        m_cat = re.match(r"^C\(\s*([A-Za-z0-9_.-]+)\s*(?:,[^()]*)?\)$", term)
        col_name = m_cat.group(1) if m_cat else term
        if "(" in term and not m_cat:
            kept.append(term)
        elif col_name == focal_factor or col_name not in meta_df.columns:
            kept.append(term)
        elif int(meta_df[col_name].astype(str).nunique(dropna=True)) >= 2:
            kept.append(term)
    if not kept:
        kept = [focal_factor]
    return "~" + " + ".join(kept)


_QUERY_NON_GROUP_COLS = frozenset(
    {
        "sample",
        "sample_id",
        "sample_alias",
        "element_identifier",
        "run_id",
        "reads_counted",
        "n_variants",
        "median_depth",
        "median_core_depth",
        "mean_depth",
        "callable",
        "dedup_fragments",
        "discovery_fragments",
        "holdout_fragments",
        "spike_dedup_fragments",
        "holdout_role",
        "_orig_row_idx",
        "run_or_url",
        "fastq_ftp",
        "fastq_bytes",
        "fastq_md5",
        "bytes_consumed",
    }
)
_QUERY_TECHNICAL_COVAR_COLS = frozenset(
    {
        "batch",
        "plate",
        "plate_id",
        "lane",
        "flowcell",
        "donor",
        "donor_id",
        "subject",
        "subject_id",
        "patient",
        "patient_id",
        "replicate",
        "rep",
        "age",
        "rin",
        "year",
    }
)
_QUERY_FACTOR_PRIORITY_DE = (
    "condition",
    "group",
    "treatment",
    "genotype",
    "phenotype",
    "status",
    "disease",
    "state",
    "arm",
    "strain",
    "site",
    "population",
    "timepoint",
    "diet",
    "dose",
    "tissue",
    "cell_type",
)
_QUERY_FACTOR_PRIORITY_FST = (
    "group",
    "condition",
    "site",
    "population",
    "country",
    "region",
    "strain",
    "treatment",
    "phenotype",
    "status",
)
_QUERY_NA_TOKENS = frozenset({"", "nan", "<na>"})
_QUERY_COV_TOKEN_RE = re.compile(r"^(?:C\([A-Za-z0-9_.-]+\)|[A-Za-z0-9_.-]+)$")


def _parse_auto_contrast_hint(contrast: str | None) -> str | None:
    """Return column hint ('auto' or '<col>') when contrast requests auto-detection, else None."""
    raw = str(contrast or "").strip()
    if not raw or raw.lower() == "auto":
        return "auto"
    if "=" in raw and ":" not in raw:
        lhs, rhs = raw.split("=", 1)
        if rhs.strip().lower() == "auto":
            return lhs.strip() or "auto"
    if raw.count(":") == 1:
        lhs, rhs = raw.split(":", 1)
        if rhs.strip().lower() == "auto":
            return lhs.strip() or "auto"
    return None


def _distinct_query_levels(series: pd.Series) -> list[str]:
    out: list[str] = []
    for val in series.dropna().tolist():
        s = str(val).strip()
        if s and s.lower() not in _QUERY_NA_TOKENS and s not in out:
            out.append(s)
    return out


def _order_two_query_levels(l0: str, l1: str) -> tuple[str, str]:
    from .runners_expression import _is_baseline_like_level

    b0 = _is_baseline_like_level(l0) or l0.strip().lower() == "none"
    b1 = _is_baseline_like_level(l1) or l1.strip().lower() == "none"
    if b0 and not b1:
        return l1, l0
    if b1 and not b0:
        return l0, l1
    return l0, l1


def _resolve_auto_query_contrast(
    meta_df: pd.DataFrame,
    col_hint: str = "auto",
    *,
    primary_col_hint: str | None = None,
    col_aliases: dict[str, str] | None = None,
    auto_cols: Sequence[str] | None = None,
    prefer_fst_cols: bool = False,
) -> tuple[str, str, str]:
    """Resolve 'auto' or '<col>:auto' into (factor_col, numerator_a, baseline_b) from saved sample_metadata."""
    if meta_df is None or meta_df.empty:
        raise ValueError("Saved state bundle contains no sample metadata rows for automatic group detection.")

    cand_cols = [
        str(c)
        for c in meta_df.columns
        if str(c) not in _QUERY_NON_GROUP_COLS and str(c).lower() not in _QUERY_NON_GROUP_COLS
    ]
    if not cand_cols:
        raise ValueError("Saved sample metadata contains no grouping columns for automatic group detection.")

    hint_clean = str(col_hint or "auto").strip()
    if hint_clean.lower() != "auto":
        mapped = (col_aliases or {}).get(hint_clean.lower(), hint_clean)
        chosen_col = next((c for c in cand_cols if c == mapped or c.lower() == mapped.lower()), None)
        if chosen_col is None:
            # Allow explicit technical columns like plate:auto or batch:auto if present in meta_df.columns
            chosen_col = next((str(c) for c in meta_df.columns if str(c) == mapped or str(c).lower() == mapped.lower()), None)
        if chosen_col is None:
            raise ValueError(f"Contrast column {hint_clean!r} was not found in saved sample metadata columns {cand_cols}")
        lvls = _distinct_query_levels(meta_df[chosen_col])
        if len(lvls) != 2:
            raise ValueError(
                f"Auto-detect comparison requires 2 groups in column {chosen_col!r}, "
                f"but found {len(lvls)} ({sorted(lvls)}). Choose specific comparison groups instead."
            )
        lvl_a, lvl_b = _order_two_query_levels(lvls[0], lvls[1])
        return chosen_col, lvl_a, lvl_b

    prio_names = list(_QUERY_FACTOR_PRIORITY_FST if prefer_fst_cols else _QUERY_FACTOR_PRIORITY_DE)
    if auto_cols:
        prio_names = [*list(auto_cols), *prio_names]
    if primary_col_hint and str(primary_col_hint).strip():
        prio_names = [str(primary_col_hint).strip(), *prio_names]

    ordered_cands: list[str] = []
    for p_name in prio_names:
        hit_c = next((c for c in cand_cols if c == p_name or c.lower() == p_name.lower()), None)
        if hit_c and hit_c not in ordered_cands:
            ordered_cands.append(hit_c)
    for c in cand_cols:
        if c not in ordered_cands and c.lower() not in _QUERY_TECHNICAL_COVAR_COLS:
            ordered_cands.append(c)
    if not ordered_cands:
        ordered_cands = list(cand_cols)

    # Check primary/priority factor columns: if a primary experimental column has >2 levels, surface a clear 3+-group error
    anchor_names = {
        *( [str(primary_col_hint).strip().lower()] if primary_col_hint and str(primary_col_hint).strip() else [] ),
        "condition",
        "group",
    }
    first_multi_col: tuple[str, list[str]] | None = None
    first_any_col: tuple[str, list[str]] | None = None
    for c in ordered_cands:
        lvls = _distinct_query_levels(meta_df[c])
        if first_any_col is None:
            first_any_col = (c, lvls)
        if len(lvls) == 2:
            lvl_a, lvl_b = _order_two_query_levels(lvls[0], lvls[1])
            return c, lvl_a, lvl_b
        if len(lvls) > 2 and first_multi_col is None and c.lower() in anchor_names:
            first_multi_col = (c, lvls)
            break
        if len(lvls) > 2 and first_multi_col is None:
            first_multi_col = (c, lvls)

    rep_col, rep_lvls = first_multi_col or first_any_col or (ordered_cands[0], [])
    raise ValueError(
        f"Auto-detect comparison requires 2 groups in column {rep_col!r}, "
        f"but found {len(rep_lvls)} ({sorted(rep_lvls)}). Choose specific comparison groups instead."
    )


def _parse_query_covariates(
    covariates: Sequence[str] | str | None,
    meta_df: pd.DataFrame,
    focal_factor: str,
) -> list[str]:
    """Parse comma/plus/space-separated covariates (including C(col)) and validate against sample_metadata."""
    if not covariates:
        return []
    lower_col_map = {str(c).lower(): str(c) for c in meta_df.columns}
    raw_items = [covariates] if isinstance(covariates, str) else list(covariates)
    cov_tokens: list[str] = []
    for item in raw_items:
        cleaned = str(item or "").strip()
        if cleaned.startswith("~"):
            cleaned = cleaned[1:].strip()
        cleaned = re.sub(r"C\(\s*([A-Za-z0-9_.-]+)\s*\)", r"C(\1)", cleaned)
        for part in re.split(r"[,+\s]+", cleaned):
            tok = part.strip()
            if not tok:
                continue
            if not _QUERY_COV_TOKEN_RE.match(tok):
                raise ValueError(
                    f"Invalid covariate {tok!r}: enter sample metadata column names such as 'batch' or 'C(batch)'."
                )
            is_cat = tok.startswith("C(") and tok.endswith(")")
            inner = tok[2:-1].strip() if is_cat else tok
            if inner not in meta_df.columns:
                if inner.lower() in lower_col_map:
                    inner = lower_col_map[inner.lower()]
                    tok = f"C({inner})" if is_cat else inner
                else:
                    avail = [str(c) for c in meta_df.columns if str(c) not in _QUERY_NON_GROUP_COLS]
                    raise ValueError(
                        f"Covariate column {inner!r} was not found in saved sample metadata columns {avail}."
                    )
            if inner == focal_factor:
                continue
            if tok not in cov_tokens:
                cov_tokens.append(tok)
    return cov_tokens


def _match_ortholog_bridge_token(bridge_val: Any, key: str) -> bool:
    """Exact token match against 'asm:gene_id' entries in ortholog_bridge without regex."""
    if bridge_val is None or pd.isna(bridge_val) or not key:
        return False
    for raw_tok in re.split(r"[;,]", str(bridge_val)):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok == key or (":" in tok and tok.split(":", 1)[1].strip() == key):
            return True
    return False


def _resolve_fst_contrast_groups(
    s_df: pd.DataFrame,
    contrast: str,
    *,
    sample_col: str = "sample",
    col_aliases: dict[str, str] | None = None,
    auto_cols: Sequence[str] | None = None,
) -> tuple[str, list[str], list[str], list[str], list[str]]:
    """Validate an Fst contrast strictly: reject unknown columns/labels and overlapping groups."""
    auto_hint = _parse_auto_contrast_hint(contrast)
    if auto_hint is not None:
        chosen_col_auto, a_auto, b_auto = _resolve_auto_query_contrast(
            s_df,
            auto_hint,
            col_aliases=col_aliases,
            auto_cols=auto_cols,
            prefer_fst_cols=True,
        )
        samps_a_auto = sorted(set(s_df.loc[s_df[chosen_col_auto].astype(str) == a_auto, sample_col].astype(str).tolist()))
        samps_b_auto = sorted(set(s_df.loc[s_df[chosen_col_auto].astype(str) == b_auto, sample_col].astype(str).tolist()))
        if not samps_a_auto or not samps_b_auto:
            raise ValueError(
                f"Both comparison groups must contain at least one sample in column {chosen_col_auto!r} "
                f"(got {len(samps_a_auto)} vs {len(samps_b_auto)})"
            )
        return chosen_col_auto, [a_auto], [b_auto], samps_a_auto, samps_b_auto

    raw_c = str(contrast or "").strip()
    if "=" in raw_c and ":" in raw_c:
        col_hint, rest = raw_c.split("=", 1)
        grp_a_s, grp_b_s = rest.split(":", 1)
    elif raw_c.count(":") >= 2:
        col_hint, grp_a_s, grp_b_s = raw_c.split(":", 2)
    elif ":" in raw_c:
        col_hint = "auto"
        grp_a_s, grp_b_s = raw_c.split(":", 1)
    elif "_vs_" in raw_c:
        col_hint = "auto"
        grp_a_s, grp_b_s = raw_c.split("_vs_", 1)
    else:
        raise ValueError(f"Invalid contrast {contrast!r}; expected 'field=GroupA:GroupB' or 'GroupA:GroupB'")

    col_hint = col_hint.strip()
    vals_a = [x.strip() for x in grp_a_s.split(",") if x.strip()]
    vals_b = [x.strip() for x in grp_b_s.split(",") if x.strip()]
    if not vals_a or not vals_b:
        raise ValueError(f"Invalid contrast {contrast!r}; both Group A and Group B must specify at least one label")

    overlap_labels = sorted(set(vals_a) & set(vals_b))
    if overlap_labels:
        raise ValueError(
            f"Invalid contrast {contrast!r}; Group A ({vals_a}) and Group B ({vals_b}) overlap on label(s) {overlap_labels}"
        )

    cand_cols = [c for c in s_df.columns if c not in (sample_col, "_orig_row_idx")]
    chosen_col: str | None = None
    if col_hint.lower() != "auto":
        mapped_hint = (col_aliases or {}).get(col_hint.lower(), col_hint)
        for c in cand_cols:
            if c == mapped_hint or c.lower() == mapped_hint.lower():
                chosen_col = c
                break
        if chosen_col is None:
            raise ValueError(
                f"Contrast column {col_hint!r} was not found in saved sample metadata columns {cand_cols}"
            )
    else:
        search_cols = [c for c in (auto_cols or cand_cols) if c in s_df.columns]
        for c in search_cols:
            present = set(s_df[c].dropna().astype(str))
            if all(x in present for x in vals_a) and all(x in present for x in vals_b):
                chosen_col = c
                break
        if chosen_col is None:
            raise ValueError(
                f"Contrast groups {vals_a} vs {vals_b} were not found together in any sample column {cand_cols}. "
                "Verify exact group label spelling or specify 'column=GroupA:GroupB'."
            )

    present_vals = set(s_df[chosen_col].dropna().astype(str))
    missing_a = [x for x in vals_a if x not in present_vals]
    missing_b = [x for x in vals_b if x not in present_vals]
    if missing_a or missing_b:
        raise ValueError(
            f"Unknown group label(s) in column {chosen_col!r}: "
            f"missing_in_a={missing_a}, missing_in_b={missing_b} (available: {sorted(present_vals)})"
        )

    samps_a = s_df.loc[s_df[chosen_col].astype(str).isin(vals_a), sample_col].astype(str).tolist()
    samps_b = s_df.loc[s_df[chosen_col].astype(str).isin(vals_b), sample_col].astype(str).tolist()
    set_a = set(samps_a)
    set_b = set(samps_b)
    if not set_a or not set_b:
        raise ValueError(
            f"Both comparison groups must contain at least one sample in column {chosen_col!r} "
            f"(got {len(set_a)} vs {len(set_b)})"
        )
    shared_samples = sorted(set_a & set_b)
    if shared_samples:
        raise ValueError(
            f"Comparison groups {vals_a} and {vals_b} overlap on sample(s) {shared_samples[:10]}; groups must be disjoint"
        )
    return chosen_col, vals_a, vals_b, sorted(set_a), sorted(set_b)


def _parse_region_hypothesis(hypothesis: str | None) -> tuple[str | None, int | None, int | None]:
    if not hypothesis or not str(hypothesis).strip():
        return None, None, None
    key = str(hypothesis).strip()
    if "=" in key:
        key = key.split("=", 1)[-1].strip()
    if not key:
        return None, None, None
    if ":" in key:
        ch_h, span_h = key.split(":", 1)
        ch_h = ch_h.strip()
        if "-" not in span_h or not ch_h:
            raise ValueError(f"Invalid --hypothesis region {hypothesis!r}; expected 'chrom' or 'chrom:start-end'")
        s_raw, e_raw = span_h.split("-", 1)
        try:
            s_h = int(s_raw.replace(",", "").strip())
            e_h = int(e_raw.replace(",", "").strip())
        except ValueError as exc:
            raise ValueError(f"Invalid genomic coordinates in --hypothesis {hypothesis!r}") from exc
        if s_h < 1 or e_h < s_h:
            raise ValueError(f"Invalid interval bounds in --hypothesis {hypothesis!r} (require 1 <= start <= end)")
        return ch_h, s_h, e_h
    return key, None, None


def _vectorized_variant_dosage_and_nocall(
    gt_list: list[Any],
    dp_arr: np.ndarray | None,
    wsaf_arr: np.ndarray | None,
    *,
    is_haploid: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 alt-allele dosage in [0, 1] and boolean no-call mask for a batch of variant rows."""
    n = len(gt_list)
    if n == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=bool)

    norm_gt = np.array([str(g or "").strip().replace("|", "/") for g in gt_list], dtype=object)
    nocall = np.isin(norm_gt, ["", ".", "./.", ". / .", "None", "nan", "./0", "0/.", "./1", "1/."])
    if dp_arr is not None and len(dp_arr) == n:
        dp_f = np.asarray(dp_arr, dtype=np.float64)
        nocall |= np.isfinite(dp_f) & (dp_f <= 0.0)

    dos = np.zeros(n, dtype=np.float32)
    is_hom_alt = (norm_gt == "1/1") | (norm_gt == "1")
    is_het = np.isin(norm_gt, ["0/1", "1/0", "1/2", "2/1"])
    dos[is_hom_alt] = 1.0
    dos[is_het] = 0.5

    if wsaf_arr is not None and len(wsaf_arr) == n:
        ws_f = np.asarray(wsaf_arr, dtype=np.float64)
        ws_ok = np.isfinite(ws_f)
        if is_haploid:
            dos = np.where(ws_ok, np.clip(ws_f, 0.0, 1.0).astype(np.float32), dos)
        else:
            haploid_gt = (norm_gt == "1") & ws_ok
            if np.any(haploid_gt):
                dos[haploid_gt] = np.clip(ws_f[haploid_gt], 0.0, 1.0).astype(np.float32)

    dos[nocall] = 0.0
    return dos, nocall


def _normalize_biallelic_allele(pos: int, ref: str, alt: str) -> tuple[int, str, str] | None:
    """Right-trim then left-trim shared context bases for a single biallelic VCF variant (Tan et al. 2015)."""
    r = str(ref or "").strip().upper()
    a = str(alt or "").strip().upper()
    if not r or not a or a in (".", "*") or r == a:
        return None
    p = int(pos)
    while len(r) > 1 and len(a) > 1 and r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        p += 1
    return p, r, a


def _evaluate_expression_holdout(
    *,
    tc_h_tbl: Any,
    full_meta_df: pd.DataFrame,
    disc_meta_df: pd.DataFrame,
    disc_counts: pd.DataFrame,
    fac: str,
    lvl_a: str,
    lvl_b: str,
    target_gene: str,
    target_group_id: str,
    f_disp: pd.Series,
    meta_holdout_kind: str,
    design: str = "~condition",
) -> tuple[float | None, float | None, bool, str]:
    """Evaluate a single queried gene strictly on holdout replicates via the unified core holdout test."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from .panexpr.solver import DE_EXCLUDED_BIOTYPES, parse_design_terms
    from .stats import holdout_target_test_detailed

    raw_kind = str(meta_holdout_kind or "technical_split").strip().lower()
    if raw_kind == "non_inferential":
        return None, None, False, "non_inferential"
    fallback_kind = "biological_sample" if raw_kind == "biological_sample" else "technical_split"

    if tc_h_tbl is None or tc_h_tbl.num_rows == 0 or fac not in full_meta_df.columns:
        return None, None, False, fallback_kind

    if "biotype" in tc_h_tbl.column_names and tc_h_tbl.num_rows > 0:
        bt_col = tc_h_tbl.column("biotype")
        keep_bt = pc.and_(
            pc.invert(pc.starts_with(bt_col, "decoy")),
            pc.invert(pc.is_in(bt_col, value_set=pa.array(list(DE_EXCLUDED_BIOTYPES), type=pa.string()))),
        )
        tc_h_tbl = tc_h_tbl.filter(keep_bt)
    if tc_h_tbl.num_rows == 0 or "sample" not in tc_h_tbl.column_names:
        return None, None, False, fallback_kind

    fac_vals_all = full_meta_df[fac].astype(str)
    cand_a = set(full_meta_df.index[fac_vals_all == str(lvl_a)].astype(str))
    cand_b = set(full_meta_df.index[fac_vals_all == str(lvl_b)].astype(str))
    cand_ab = sorted(cand_a | cand_b)
    if not cand_ab:
        return None, None, False, fallback_kind

    tc_h_tbl = tc_h_tbl.filter(
        pc.is_in(tc_h_tbl.column("sample").cast(pa.string()), value_set=pa.array(cand_ab, type=pa.string()))
    )
    if tc_h_tbl.num_rows == 0:
        return None, None, False, fallback_kind

    h_df = tc_h_tbl.to_pandas()
    h_df["sample"] = h_df["sample"].astype(str)
    h_df["effective_count"] = h_df["effective_count"].astype(float)
    present_h = set(h_df["sample"].unique())
    h_samps_a = sorted(cand_a & present_h)
    h_samps_b = sorted(cand_b & present_h)
    if not h_samps_a or not h_samps_b:
        return None, None, False, fallback_kind

    disc_fac = disc_meta_df[fac].astype(str)
    disc_ab = set(disc_meta_df.index[disc_fac.isin([str(lvl_a), str(lvl_b)])].astype(str))
    hold_ab = set(h_samps_a) | set(h_samps_b)
    eff_holdout_kind = "biological_sample" if hold_ab.isdisjoint(disc_ab) else "technical_split"

    ordered_h = h_samps_a + h_samps_b
    nh_a = len(h_samps_a)
    g_col = "group_id" if "group_id" in h_df.columns else ("gene_id" if "gene_id" in h_df.columns else None)
    if g_col is None:
        return None, None, False, eff_holdout_kind

    g_match = np.zeros(len(h_df), dtype=bool)
    if "gene_id" in h_df.columns:
        g_match |= h_df["gene_id"].astype(str).to_numpy() == target_gene
    if target_group_id and "group_id" in h_df.columns:
        g_match |= h_df["group_id"].astype(str).to_numpy() == target_group_id

    target_by_samp = (
        h_df.loc[g_match].groupby("sample")["effective_count"].sum().reindex(ordered_h, fill_value=0.0)
    )
    tot_n = int(round(float(target_by_samp.sum())))
    lib_by_samp = h_df.groupby("sample")["effective_count"].sum().reindex(ordered_h, fill_value=0.0)
    if tot_n < 4 or float(lib_by_samp.iloc[:nh_a].sum()) <= 0.0 or float(lib_by_samp.iloc[nh_a:].sum()) <= 0.0:
        return None, None, False, eff_holdout_kind

    feat_ids = h_df[g_col].astype(str).copy()
    target_key = target_group_id if (target_group_id and (feat_ids == target_group_id).any()) else target_gene
    if np.any(g_match):
        feat_ids.loc[g_match] = target_key
    elif target_key not in set(feat_ids):
        # Ensure explicit 0-count target row exists if g_match matched via alias
        return None, None, False, eff_holdout_kind

    var_col = (
        h_df["group_assignment_variance"].astype(float)
        if "group_assignment_variance" in h_df.columns
        else (h_df["assignment_variance"].astype(float) if "assignment_variance" in h_df.columns else 0.0)
    )
    acc_h = pd.DataFrame(
        {
            "partition": "holdout",
            "group_id": feat_ids,
            "sample": h_df["sample"],
            "effective_count": h_df["effective_count"],
            "assignment_variance": var_col,
        }
    )
    sample_level_h = {s: (str(lvl_a) if s in cand_a else str(lvl_b)) for s in ordered_h}

    cov_cols: list[str] = []
    try:
        for col_d, _ in parse_design_terms(design):
            if col_d != fac and col_d in full_meta_df.columns and col_d not in cov_cols:
                cov_cols.append(col_d)
    except ValueError:
        pass
    cov_df_h = full_meta_df.reindex(ordered_h)[cov_cols].copy() if cov_cols else None

    hold_est, hold_p, hold_ok, h_status = holdout_target_test_detailed(
        acc_h,
        sample_level_h,
        (str(lvl_a), str(lvl_b)),
        target_key,
        covariates=cov_df_h,
        min_target_reads=3.5,
    )
    if eff_holdout_kind == "biological_sample" and h_status in ("confounded_batch", "saturated_design"):
        return hold_est, None, False, "non_inferential"
    return hold_est, hold_p, hold_ok, eff_holdout_kind


def run_warm_engine_query(
    *,
    state_dir: Path,
    meta: dict[str, Any],
    contrast: str,
    actor: str,
    out_table: str | Path,
    out_verdict: str | Path,
    hypothesis: str | None = None,
    design_override: str | None = None,
    covariates: str = "",
    subset: str | None = None,
    mode: str = "auto",
    n_perm: int = 199,
    out_report: str | Path | None = None,
    out_state_archive: str | Path | None = None,
    alpha_budget: float = 0.05,
    parent_bundle_sha256: str = "",
    subject_col: str | None = None,
) -> dict[str, Any]:
    """Execute 0-network-byte warm query on an ExpressionLoop or VariationLoop state directory."""
    import pyarrow as pa
    import pyarrow.compute as pc

    t0 = time.time()
    engine = meta["engine"]
    store = FocaloopStateStore(state_dir)
    ledger = HypothesisLedger.from_store(store, alpha_budget=alpha_budget)
    subset_clauses = _parse_subset_spec(subset)

    sock_guard = _block_all_network_sockets()
    try:
        if engine in ("panexpr", "expressionloop"):
            if mode == "fst":
                raise ValueError("Mode 'fst' is only valid for VariationLoop states, not ExpressionLoop states.")
            from .panexpr.catalog import Catalog
            from .panexpr.solver import (
                DE_EXCLUDED_BIOTYPES,
                combine_zoom_gene_tables,
                de_with_uncertainty,
                gene_level_tables,
                parse_design_terms,
                refit_genes_with_depth_offsets,
            )

            auto_hint_pe = _parse_auto_contrast_hint(contrast)
            if auto_hint_pe is None:
                contrast_list = _parse_panexpr_contrast(contrast)
                fac, lvl_a, lvl_b = contrast_list
                if lvl_a == lvl_b:
                    raise ValueError(f"Invalid contrast {contrast!r}; numerator and denominator groups must differ")

            catalog = Catalog.load(state_dir / "catalog")
            pan_state = state_dir / "panexpr_state"
            tc_path = pan_state / "target_counts.parquet"
            tc_schema_names = set(pq.read_schema(tc_path).names)
            tc_needed = [
                c
                for c in (
                    "run_id",
                    "sample",
                    "condition",
                    "target_id",
                    "assembly_id",
                    "gene_id",
                    "group_id",
                    "biotype",
                    "length_bp",
                    "effective_count",
                    "group_assignment_variance",
                    "dna_present_prob",
                )
                if c in tc_schema_names
            ]
            tc = pq.read_table(tc_path, columns=tc_needed)
            sample_meta = (
                pd.read_parquet(state_dir / "sample_metadata.parquet")
                if (state_dir / "sample_metadata.parquet").exists()
                else None
            )
            length_offsets = bool(meta.get("length_offsets", True))

            gl = gene_level_tables(tc, catalog, length_offsets=length_offsets)
            meta_df = gl["meta"].copy()
            if sample_meta is not None and not sample_meta.empty:
                idx_col = (
                    "sample"
                    if "sample" in sample_meta.columns
                    else ("sample_id" if "sample_id" in sample_meta.columns else None)
                )
                sm = sample_meta.set_index(idx_col) if idx_col else sample_meta
                sm = sm[~sm.index.duplicated(keep="first")]
                for col in sm.columns:
                    if col not in meta_df.columns:
                        meta_df[col] = sm[col].reindex(meta_df.index)

            counts = gl.get("counts_length_scaled", gl["counts"]) if length_offsets else gl["counts"]
            avar = gl["avar"]
            if subset_clauses:
                meta_df = _apply_subset_df(meta_df, subset_clauses)
                counts = counts.loc[meta_df.index]
                avar = avar.loc[meta_df.index]

            if auto_hint_pe is not None:
                prim_c = meta.get("primary_contrast")
                prim_hint = str(prim_c[0]).strip() if isinstance(prim_c, (list, tuple)) and prim_c else ""
                fac, lvl_a, lvl_b = _resolve_auto_query_contrast(
                    meta_df,
                    auto_hint_pe,
                    primary_col_hint=prim_hint,
                )
                contrast_list = [fac, lvl_a, lvl_b]

            if fac not in meta_df.columns:
                raise ValueError(f"Contrast factor {fac!r} not found in sample metadata columns {list(meta_df.columns)}")
            avail_lvls = set(meta_df[fac].dropna().astype(str))
            missing_lvls = [lv for lv in (lvl_a, lvl_b) if lv not in avail_lvls]
            if missing_lvls:
                if subset_clauses:
                    raise ValueError(
                        f"After applying subset {subset!r} ({len(meta_df)} samples), contrast level(s) {missing_lvls} "
                        f"are absent from column {fac!r} (present: {sorted(avail_lvls)})."
                    )
                raise ValueError(
                    f"Contrast level(s) {missing_lvls} not present in sample metadata column {fac!r} "
                    f"(present: {sorted(avail_lvls)})."
                )

            has_explicit_design = bool(design_override and str(design_override).strip())
            cov_tokens_pe = (
                _parse_query_covariates(covariates, meta_df, fac)
                if (covariates and str(covariates).strip() and not has_explicit_design)
                else []
            )
            if has_explicit_design:
                design = str(design_override).strip()
            elif cov_tokens_pe:
                design = "~" + " + ".join([*cov_tokens_pe, fac])
            else:
                saved_d = str(meta.get("design") or "~condition").strip()
                try:
                    saved_cols = [c for c, _ in parse_design_terms(saved_d)]
                except ValueError:
                    saved_cols = []
                design = saved_d if fac in saved_cols else f"~{fac}"

            eff_design = _prune_constant_design_terms(design, meta_df, fac) if subset_clauses else design
            symbols = {g: ts[0].symbol for g, ts in catalog.groups.items()}
            gene_ids = catalog.primary_gene_of_group()

            asm_counts_q = gl.get("asm_counts")
            if subset_clauses and asm_counts_q is not None and not asm_counts_q.empty:
                asm_counts_q = asm_counts_q.reindex(meta_df.index).fillna(0.0)
            core_asm_counts_q = gl.get("core_asm_counts")
            if subset_clauses and core_asm_counts_q is not None and not core_asm_counts_q.empty:
                core_asm_counts_q = core_asm_counts_q.reindex(meta_df.index).fillna(0.0)

            logan_cov_pq = pan_state / "logan_gene_coverage.parquet"
            logan_cov_mat_q: pd.DataFrame | None = None
            logan_as_set_q: set[str] = set()
            counts_for_q = counts
            avar_for_q = avar
            logan_max_arm_cov_q: pd.Series | None = None
            if logan_cov_pq.is_file():
                from .panexpr.logan_expr import LOGAN_MIN_QUANTIFIABLE_KMER_COV

                cov_tbl = pq.read_table(logan_cov_pq).to_pandas()
                if not cov_tbl.empty:
                    logan_cov_mat_q = (
                        cov_tbl.pivot_table(index="sample", columns="group_id", values="kmer_coverage", aggfunc="max")
                        .reindex(index=counts.index, columns=counts.columns)
                        .fillna(0.0)
                    )
                    if "antisense_overlap" in cov_tbl.columns:
                        as_sub = cov_tbl[cov_tbl["antisense_overlap"].astype(bool)]
                        logan_as_set_q = set(as_sub["gene_id"].astype(str)) | set(as_sub["group_id"].astype(str))
                else:
                    logan_cov_mat_q = pd.DataFrame(0.0, index=counts.index, columns=counts.columns)
                cond_q_col = meta_df[fac].astype(str)
                qa_s = [s for s in counts.index if cond_q_col.loc[s] == str(lvl_a)]
                qb_s = [s for s in counts.index if cond_q_col.loc[s] == str(lvl_b)]
                cov_qa = logan_cov_mat_q.loc[qa_s].mean(axis=0) if qa_s else pd.Series(0.0, index=counts.columns)
                cov_qb = logan_cov_mat_q.loc[qb_s].mean(axis=0) if qb_s else pd.Series(0.0, index=counts.columns)
                logan_max_arm_cov_q = pd.Series(
                    np.maximum(cov_qa.to_numpy(dtype=np.float64), cov_qb.to_numpy(dtype=np.float64)),
                    index=counts.columns,
                )
                q_ok_mask = logan_max_arm_cov_q > LOGAN_MIN_QUANTIFIABLE_KMER_COV
                counts_for_q = counts.copy()
                counts_for_q.loc[:, ~q_ok_mask] = 0.0
                avar_for_q = avar.copy()
                avar_for_q.loc[:, ~q_ok_mask] = 0.0

            raw_de, f_disp, f_sf = de_with_uncertainty(
                counts_for_q,
                avar_for_q,
                meta_df,
                contrast_list,
                design=eff_design,
                dna_prob=gl["dna_prob"],
                symbols=symbols,
                gene_ids=gene_ids,
                return_fit=True,
                present_in_all_strains=gl.get("present_in_all_strains"),
                asm_counts=asm_counts_q,
                group_asms=gl.get("group_asms"),
                core_asm_counts=core_asm_counts_q,
            )
            if logan_max_arm_cov_q is not None and not raw_de.empty:
                from .panexpr.logan_expr import LOGAN_MIN_QUANTIFIABLE_KMER_COV

                grp_q = raw_de["group_id"].astype(str)
                gcol_q = raw_de["gene_id"].astype(str)
                cov_q_al = grp_q.map(logan_max_arm_cov_q).fillna(0.0).to_numpy(dtype=np.float64)
                q_al_ok = cov_q_al > LOGAN_MIN_QUANTIFIABLE_KMER_COV
                has_sig_q = grp_q.map(counts.sum(axis=0)).fillna(0.0).to_numpy(dtype=np.float64) > 0.0
                below_q = (~q_al_ok) & (~raw_de["status"].isin(["genetically_absent", "structural_absence"]).to_numpy(dtype=bool))
                raw_de = raw_de.copy()
                for nan_c in ("log2fc", "lfc_se_deseq2", "lfc_se_total", "ci95_low", "ci95_high", "pvalue", "padj"):
                    if nan_c in raw_de.columns:
                        raw_de.loc[below_q, nan_c] = np.nan
                raw_de.loc[below_q, "se_source"] = ""
                raw_de.loc[below_q, "status"] = np.where(has_sig_q[below_q], "not_quantifiable_low_kmer_coverage", "unexpressed")
                raw_de["logan_kmer_coverage"] = np.round(cov_q_al, 4)
                raw_de["logan_quantifiable"] = q_al_ok
                raw_de["antisense_overlap"] = (gcol_q.isin(logan_as_set_q) | grp_q.isin(logan_as_set_q)).to_numpy(dtype=bool)

            # Incorporate Stage-5 zoom evidence when target_counts_zoom.parquet + zoom_context.json exist (#66)
            zoom_evidence_used = False
            zoom_warning: str | None = None
            zoom_pq = pan_state / "target_counts_zoom.parquet"
            zctx_path = next(
                (p for p in (pan_state / "zoom_context.json", state_dir / "zoom_context.json") if p.is_file()),
                None,
            )
            if zoom_pq.is_file() and zctx_path is not None:
                zctx_doc = json.loads(zctx_path.read_text(encoding="utf-8"))
                zoomed_groups = [str(g) for g in (zctx_doc.get("zoomed_groups") or zctx_doc.get("groups") or [])]
                raw_ds = zctx_doc.get("sample_depth_scale") or zctx_doc.get("depth_scale") or {}
                ds_series = pd.Series({str(k): float(v) for k, v in raw_ds.items()}, dtype=float).reindex(meta_df.index).fillna(1.0)
                z_schema_names = set(pq.read_schema(zoom_pq).names)
                z_cols = [c for c in tc_needed if c in z_schema_names]
                ztable = pq.read_table(zoom_pq, columns=z_cols)
                active_sample_arr = pa.array([str(x) for x in meta_df.index], type=pa.string())
                tc_sub = (
                    tc.filter(pc.is_in(tc.column("sample"), value_set=active_sample_arr))
                    if subset_clauses
                    else tc
                )
                if subset_clauses and "sample" in ztable.column_names:
                    ztable = ztable.filter(pc.is_in(ztable.column("sample"), value_set=active_sample_arr))
                gl_sub = {
                    **gl,
                    "counts": gl["counts"].loc[meta_df.index],
                    "avar": gl["avar"].loc[meta_df.index],
                    "meta": meta_df,
                }
                if "counts_length_scaled" in gl:
                    gl_sub["counts_length_scaled"] = gl["counts_length_scaled"].loc[meta_df.index]
                if zoomed_groups and ztable.num_rows > 0:
                    counts_g, combined_z, avar_comb = combine_zoom_gene_tables(
                        gl_sub,
                        tc_sub,
                        ztable,
                        zoomed_groups,
                        ds_series,
                        catalog,
                        length_offsets=length_offsets,
                    )
                    gset = [g for g in zoomed_groups if g in counts_g.columns]
                    if gset:
                        raw_de = refit_genes_with_depth_offsets(
                            raw_de,
                            counts_g,
                            meta_df,
                            contrast_list,
                            gset,
                            combined_z,
                            ds_series,
                            avar_comb,
                            design=eff_design,
                            disp=f_disp,
                            sf=f_sf,
                        )
                        zoom_evidence_used = True
            elif zoom_pq.is_file() or int((meta.get("loop_summary") or {}).get("bytes_streamed_zoom") or 0) > 0:
                zoom_warning = (
                    "Saved state bundle contains zoom telemetry without zoom_context.json, "
                    "so global-pass counts were used without Stage-5 zoom refitting."
                )

            gid_to_group: dict[str, str] = {}
            if not raw_de.empty and "gene_id" in raw_de.columns and "group_id" in raw_de.columns:
                gid_to_group = dict(zip(raw_de["gene_id"].astype(str), raw_de["group_id"].astype(str)))

            ls_meta = meta.get("loop_summary") or {}
            q_stop_reason = str(ls_meta.get("stop_reason") or "warm_query")
            q_converged = bool(ls_meta.get("converged", True)) and q_stop_reason.lower() not in (
                "budget_cap_reached",
                "converged_at_budget_cap",
                "max_bytes_pct_cap",
            )
            bridge_map = _build_ortholog_bridge_map(catalog)
            de_df = _format_panexpr_de_table(
                raw_de,
                bridge_map,
                stop_reason=q_stop_reason,
                converged=q_converged,
            )

            # Evaluate holdout via sample-level NB GLM with discovery dispersion (S1, S2, S3)
            holdout_available = False
            hold_est: float | None = None
            hold_p: float | None = None
            eff_holdout_kind = str(meta.get("holdout_kind") or "technical_split").strip().lower()
            disc_est, disc_p = 0.0, 1.0
            target_gene = None
            n_cand_expr = 1

            # Build full sample metadata (including any held-out biological samples not in discovery tc)
            full_meta_df = meta_df.copy()
            if sample_meta is not None and not sample_meta.empty:
                idx_col_full = (
                    "sample"
                    if "sample" in sample_meta.columns
                    else ("sample_id" if "sample_id" in sample_meta.columns else None)
                )
                sm_full = sample_meta.set_index(idx_col_full, drop=False) if idx_col_full else sample_meta.copy()
                sm_full.index = sm_full.index.astype(str)
                sm_full = sm_full[~sm_full.index.duplicated(keep="first")]
                if subset_clauses:
                    sm_full = _apply_subset_df(sm_full, subset_clauses)
                full_meta_df = sm_full

            if not de_df.empty:
                n_cand_expr = max(1, int(de_df["pvalue"].notna().sum()))
                if hypothesis and str(hypothesis).strip():
                    key = str(hypothesis).split("=", 1)[-1].strip()
                    hit = de_df[de_df["gene_id"].astype(str) == key]
                    if hit.empty and "ortholog_bridge" in de_df.columns:
                        hit = de_df[de_df["ortholog_bridge"].map(lambda v: _match_ortholog_bridge_token(v, key))]
                    if hit.empty:
                        raise ValueError(
                            f"Requested hypothesis gene {key!r} was not found in the differential expression table."
                        )
                    row0 = hit.iloc[0]
                else:
                    row0 = de_df.iloc[0]
                target_gene = str(row0["gene_id"])
                target_group_id = gid_to_group.get(target_gene, "")
                disc_est = float(row0["log2FoldChange"]) if pd.notna(row0["log2FoldChange"]) else 0.0
                disc_p = float(row0["pvalue"]) if pd.notna(row0["pvalue"]) else 1.0

                hold_path = pan_state / "target_counts_holdout.parquet"
                init_holdout_kind = eff_holdout_kind
                expr_holdout_non_inferential = False
                if hold_path.is_file():
                    h_schema_names = set(pq.read_schema(hold_path).names)
                    h_cols = [
                        c
                        for c in (
                            "sample",
                            "gene_id",
                            "group_id",
                            "biotype",
                            "effective_count",
                            "group_assignment_variance",
                            "assignment_variance",
                        )
                        if c in h_schema_names
                    ]
                    tc_h_tbl = pq.read_table(hold_path, columns=h_cols)
                    hold_est, hold_p, holdout_available, eff_holdout_kind = _evaluate_expression_holdout(
                        tc_h_tbl=tc_h_tbl,
                        full_meta_df=full_meta_df,
                        disc_meta_df=meta_df,
                        disc_counts=counts,
                        fac=fac,
                        lvl_a=lvl_a,
                        lvl_b=lvl_b,
                        target_gene=target_gene,
                        target_group_id=target_group_id,
                        f_disp=f_disp,
                        meta_holdout_kind=eff_holdout_kind,
                        design=eff_design,
                    )
                    if init_holdout_kind != "non_inferential" and eff_holdout_kind == "non_inferential":
                        expr_holdout_non_inferential = True
                else:
                    eff_holdout_kind = "non_inferential" if eff_holdout_kind == "non_inferential" else "technical_split"

            qid = f"q{(ledger._query_index + 1):04d}"
            spec_parts = [f"{fac}:{lvl_a}_vs_{lvl_b}:gene={target_gene or 'none'}"]
            if subset_clauses:
                spec_parts.append("subset=" + "&".join(f"{c}={','.join(vs)}" for c, vs in subset_clauses))
            if design_override or (eff_design and eff_design.strip() != f"~{fac}"):
                spec_parts.append(f"design={eff_design}")
            spec = "|".join(spec_parts)
            qv = ledger.evaluate_query(
                qid,
                actor,
                spec,
                disc_est,
                disc_p,
                hold_est,
                hold_p,
                store=store,
                holdout_available=holdout_available,
                holdout_kind="biological_sample" if expr_holdout_non_inferential else eff_holdout_kind,
                holdout_non_inferential=expr_holdout_non_inferential,
                n_candidates_selected_from=n_cand_expr,
                parent_bundle_sha256=parent_bundle_sha256,
            )
            Path(out_table).parent.mkdir(parents=True, exist_ok=True)
            de_df.to_csv(out_table, sep="\t", index=False, float_format="%.6g")
            n_deg = int((de_df["padj"].fillna(1.0) < 0.05).sum())
            wall_s = round(time.time() - t0, 3)
            detail_msg = f"Top: {target_gene} (log2FC={disc_est:.2f}, p={disc_p:.2e})"
            if zoom_warning:
                detail_msg += " [global counts only: zoom_context.json absent]"
            out_doc = {
                "tool": "focaloop",
                "command": "query",
                "engine": "panexpr",
                "mode": "contrast",
                "contrast": {"field": fac, "a": lvl_a, "b": lvl_b},
                "subset": subset or None,
                "effective_design": eff_design,
                "n_samples_queried": int(len(meta_df)),
                "new_bytes": 0,
                "network_sockets_blocked": True,
                "wall_seconds": wall_s,
                "n_genes": len(de_df),
                "n_deg_fdr05": n_deg,
                "top_gene": target_gene,
                "holdout_available": holdout_available,
                "holdout_kind": qv.holdout_kind,
                "fork_detected": qv.fork_detected,
                "parent_bundle_sha256": parent_bundle_sha256,
                "lineage_note": LINEAGE_NOTE,
                "zoom_evidence_used": zoom_evidence_used,
                "verdict": qv.__dict__,
                "wealth_after": qv.alpha_wealth_after,
                "alpha_spent": qv.alpha_allocated,
                "headline_metric": f"{n_deg:,} DEGs (FDR < 0.05)",
                "headline_detail": detail_msg,
            }
            if zoom_warning:
                out_doc["zoom_warning"] = zoom_warning
            write_json(out_verdict, out_doc)
            if out_report:
                render_query_report(
                    out_report,
                    engine="ExpressionLoop",
                    contrast_str=f"{fac}: {lvl_a} vs {lvl_b}",
                    verdict=out_doc,
                    table_df=de_df,
                )
        elif engine == "malariavar":
            if mode == "contrast":
                raise ValueError("Mode 'contrast' is only valid for ExpressionLoop states, not VariationLoop states.")
            from .malariavar import query as MQ

            cohort_dir = state_dir / "cohort"
            wm = MQ.Warm(cohort_dir, load_dothash=True, load_esscolor=True)
            drm_saved = (
                pd.read_parquet(state_dir / "drm_calls.parquet")
                if (state_dir / "drm_calls.parquet").exists()
                else pd.DataFrame()
            )

            s_df_full = wm.samples.copy()
            s_df_full["_orig_row_idx"] = np.arange(len(s_df_full), dtype=np.int64)
            s_df = _apply_subset_df(s_df_full, subset_clauses) if subset_clauses else s_df_full

            col_map = {
                "country": "Country",
                "group": "Country",
                "country_or_group": "Country",
                "population": "Population",
            }
            chosen_col, vals_a, vals_b, samps_a_names, samps_b_names = _resolve_fst_contrast_groups(
                s_df,
                contrast,
                sample_col="sample",
                col_aliases=col_map,
                auto_cols=("Country", "Population"),
            )
            ia = s_df.loc[s_df["sample"].astype(str).isin(samps_a_names), "_orig_row_idx"].to_numpy(dtype=np.int64)
            ib = s_df.loc[s_df["sample"].astype(str).isin(samps_b_names), "_orig_row_idx"].to_numpy(dtype=np.int64)
            if len(set(ia.tolist()) & set(ib.tolist())) > 0:
                raise ValueError("Comparison groups in MalariaVar warm query must be disjoint")

            # Optional --hypothesis restriction (chromosome, chrom:start-end, or curated/known gene ID)
            panel_goff = np.asarray(wm.panel["goff"], dtype=np.int64)
            n_panel_total = len(panel_goff)
            hyp_mask = np.ones(n_panel_total, dtype=bool)
            if hypothesis and str(hypothesis).strip():
                h_key = str(hypothesis).split("=", 1)[-1].strip()
                if h_key in MQ.KNOWN or h_key in wm.g.genes.index:
                    gid_h = MQ.KNOWN.get(h_key, h_key)
                    gg_h = wm.g.genes.loc[gid_h]
                    x0_h = wm.g.goff(gg_h["contig"], int(gg_h["start"])) - 35_000
                    x1_h = wm.g.goff(gg_h["contig"], int(gg_h["end"])) + 35_000
                    hyp_mask = (panel_goff >= x0_h) & (panel_goff <= x1_h)
                else:
                    ch_h, s_h, e_h = _parse_region_hypothesis(hypothesis)
                    if ch_h is not None:
                        contig_names_mv = list(wm.g.names)
                        if ch_h not in contig_names_mv:
                            raise ValueError(
                                f"Requested --hypothesis {h_key!r} does not match any contig {contig_names_mv} "
                                f"or known locus {sorted(MQ.KNOWN)}"
                            )
                        c_idx_h = contig_names_mv.index(ch_h)
                        c_len_h = int(wm.g.lengths[c_idx_h])
                        lo_bp = 1 if s_h is None else s_h
                        hi_bp = c_len_h if e_h is None else min(e_h, c_len_h)
                        if lo_bp > c_len_h:
                            raise ValueError(
                                f"Requested --hypothesis {h_key!r} start {lo_bp} exceeds contig {ch_h} length {c_len_h}"
                            )
                        x0_h = wm.g.goff(ch_h, lo_bp)
                        x1_h = wm.g.goff(ch_h, hi_bp)
                        hyp_mask = (panel_goff >= x0_h) & (panel_goff <= x1_h)

            # 1. Site-chunked vectorized Hudson F_ST + permutations across discovery & holdout panel sites (L65, L68)
            min_dp_fst = 3
            min_n_site = max(1, min(len(ia), len(ib)) // 2)
            pooled_idx = np.concatenate([ia, ib])
            na_len = len(ia)
            n_pooled = len(pooled_idx)
            n_perm_eff = max(1, int(n_perm))

            rng = np.random.default_rng(20261113)
            perm_a_mat = np.zeros((n_pooled, n_perm_eff), dtype=np.float32)
            for pi in range(n_perm_eff):
                perm = rng.permutation(n_pooled)
                perm_a_mat[perm[:na_len], pi] = 1.0
            perm_b_mat = 1.0 - perm_a_mat

            ok_idx_chunks: list[np.ndarray] = []
            num_chunks: list[np.ndarray] = []
            den_chunks: list[np.ndarray] = []
            hold_chunks: list[np.ndarray] = []
            perm_disc_num = np.zeros(n_perm_eff, dtype=np.float64)
            perm_disc_den = np.zeros(n_perm_eff, dtype=np.float64)
            perm_hold_num = np.zeros(n_perm_eff, dtype=np.float64)
            perm_hold_den = np.zeros(n_perm_eff, dtype=np.float64)

            cand_panel_idx = np.nonzero(hyp_mask)[0]
            mv_chunk = 8192
            for start_ci in range(0, len(cand_panel_idx), mv_chunk):
                s_idx_blk = cand_panel_idx[start_ci : start_ci + mv_chunk]
                if len(s_idx_blk) == 0:
                    continue
                # Contiguous slice fast-path on mmap arrays when indices are contiguous
                if s_idx_blk[-1] - s_idx_blk[0] + 1 == len(s_idx_blk):
                    s0, s1 = int(s_idx_blk[0]), int(s_idx_blk[-1]) + 1
                    w_blk = np.asarray(wm.wsaf[:, s0:s1][pooled_idx], dtype=np.uint8)
                    d_blk = np.asarray(wm.dp[:, s0:s1][pooled_idx], dtype=np.uint8)
                else:
                    w_blk = np.asarray(wm.wsaf[pooled_idx][:, s_idx_blk], dtype=np.uint8)
                    d_blk = np.asarray(wm.dp[pooled_idx][:, s_idx_blk], dtype=np.uint8)

                valid_f = ((w_blk != 255) & (d_blk >= min_dp_fst)).astype(np.float32)
                wf_f = np.where(valid_f > 0.0, w_blk.astype(np.float32) * np.float32(1.0 / 200.0), np.float32(0.0))

                n1_b = valid_f[:na_len].sum(axis=0, dtype=np.float64)
                n2_b = valid_f[na_len:].sum(axis=0, dtype=np.float64)
                p1_b = wf_f[:na_len].sum(axis=0, dtype=np.float64) / np.maximum(n1_b, 1.0)
                p2_b = wf_f[na_len:].sum(axis=0, dtype=np.float64) / np.maximum(n2_b, 1.0)
                ok_b = (n1_b >= min_n_site) & (n2_b >= min_n_site) & ((p1_b + p2_b) > 0.0) & ((p1_b + p2_b) < 2.0)
                if not np.any(ok_b):
                    continue

                num_b, den_b = MQ.hudson_fst(p1_b[ok_b], n1_b[ok_b], p2_b[ok_b], n2_b[ok_b])
                pos_den = den_b > 1e-12
                if not np.any(pos_den):
                    continue

                ok_sub_idx = np.nonzero(ok_b)[0][pos_den]
                site_ids_ok = s_idx_blk[ok_sub_idx]
                num_ok = num_b[pos_den]
                den_ok = den_b[pos_den]
                hold_b = np.array(
                    [is_holdout_block("pf8_panel", int(si), holdout_fraction=0.20) for si in site_ids_ok],
                    dtype=bool,
                )
                disc_b = ~hold_b

                ok_idx_chunks.append(site_ids_ok)
                num_chunks.append(num_ok)
                den_chunks.append(den_ok)
                hold_chunks.append(hold_b)

                valid_ok = valid_f[:, ok_sub_idx]  # (n_pooled, b_ok)
                wf_ok = wf_f[:, ok_sub_idx]
                na_cnt = (valid_ok.T @ perm_a_mat).astype(np.float64)  # (b_ok, n_perm_eff)
                nb_cnt = (valid_ok.T @ perm_b_mat).astype(np.float64)
                pa_f = (wf_ok.T @ perm_a_mat).astype(np.float64) / np.maximum(na_cnt, 1.0)
                pb_f = (wf_ok.T @ perm_b_mat).astype(np.float64) / np.maximum(nb_cnt, 1.0)
                pnum, pden = MQ.hudson_fst(pa_f, na_cnt, pb_f, nb_cnt)
                valid_pair = (na_cnt >= 1.0) & (nb_cnt >= 1.0) & (pden > 1e-12)
                pnum = np.where(valid_pair, pnum, 0.0)
                pden = np.where(valid_pair, pden, 0.0)
                if np.any(disc_b):
                    perm_disc_num += pnum[disc_b].sum(axis=0)
                    perm_disc_den += pden[disc_b].sum(axis=0)
                if np.any(hold_b):
                    perm_hold_num += pnum[hold_b].sum(axis=0)
                    perm_hold_den += pden[hold_b].sum(axis=0)

            ok_idx = np.concatenate(ok_idx_chunks) if ok_idx_chunks else np.empty(0, dtype=np.int64)
            num_all = np.concatenate(num_chunks) if num_chunks else np.empty(0, dtype=np.float64)
            den_all = np.concatenate(den_chunks) if den_chunks else np.empty(0, dtype=np.float64)
            hold_mask = np.concatenate(hold_chunks) if hold_chunks else np.empty(0, dtype=bool)
            disc_mask = ~hold_mask

            if ok_idx.size == 0 or float(den_all.sum()) <= 1e-12:
                raise ValueError(
                    f"Zero informative panel sites remain for contrast {contrast!r}"
                    + (f" under --hypothesis {hypothesis!r}" if hypothesis else "")
                    + f" (available contigs: {list(wm.g.names)})"
                )

            genome_fst = float(num_all.sum() / den_all.sum())
            disc_den_tot = float(den_all[disc_mask].sum()) if disc_mask.any() else 0.0
            hold_den_tot = float(den_all[hold_mask].sum()) if hold_mask.any() else 0.0
            holdout_available = bool(disc_den_tot > 1e-12 and hold_den_tot > 1e-12)

            disc_fst = float(num_all[disc_mask].sum() / disc_den_tot) if disc_den_tot > 1e-12 else genome_fst
            hold_fst_val: float | None = (
                float(num_all[hold_mask].sum() / hold_den_tot) if holdout_available else None
            )

            if disc_den_tot > 1e-12:
                pf_d = np.divide(
                    perm_disc_num,
                    perm_disc_den,
                    out=np.zeros_like(perm_disc_num),
                    where=perm_disc_den > 1e-12,
                )
            else:
                tot_pnum = perm_disc_num + perm_hold_num
                tot_pden = perm_disc_den + perm_hold_den
                pf_d = np.divide(tot_pnum, tot_pden, out=np.zeros_like(tot_pnum), where=tot_pden > 1e-12)
            perm_disc_ge = int(np.sum(pf_d >= disc_fst - 1e-12))
            disc_p = float((perm_disc_ge + 1.0) / (n_perm_eff + 1.0))

            hold_p_val: float | None = None
            if holdout_available and hold_fst_val is not None:
                pf_h = np.divide(
                    perm_hold_num,
                    perm_hold_den,
                    out=np.zeros_like(perm_hold_num),
                    where=perm_hold_den > 1e-12,
                )
                perm_hold_ge = int(np.sum(pf_h >= hold_fst_val - 1e-12))
                hold_p_val = float((perm_hold_ge + 1.0) / (n_perm_eff + 1.0))

            # Locus-specific F_ST around curated drug-resistance genes
            goff_ok = panel_goff[ok_idx]
            locus_rows = []
            for lname, gid in MQ.KNOWN.items():
                gg = wm.g.genes.loc[gid] if hasattr(wm.g.genes, "loc") and gid in wm.g.genes.index else wm.g.genes[gid]
                x0 = wm.g.goff(gg["contig"], gg["start"]) - 35_000
                x1 = wm.g.goff(gg["contig"], gg["end"]) + 35_000
                near = (goff_ok >= x0) & (goff_ok <= x1)
                if near.any() and den_all[near].sum() > 0:
                    lfst = float(num_all[near].sum() / den_all[near].sum())
                    locus_rows.append(
                        {
                            "category": "locus_fst",
                            "feature": f"F_ST({lname})",
                            "group_a": ",".join(vals_a),
                            "group_b": ",".join(vals_b),
                            "n_a": int(len(ia)),
                            "n_b": int(len(ib)),
                            "value_a": np.nan,
                            "value_b": np.nan,
                            "effect_size": round(lfst, 4),
                            "pvalue": np.nan,
                            "notes": f"{int(near.sum())} panel sites +-35kb of {gid}",
                        }
                    )

            # 2. Marker & WHO drug-resistance prevalence differences (Fisher exact test)
            flags = MQ.mutant_flags(wm.samples)
            cnv_mat = MQ.cnv_matrix(wm)
            for col_c in ("mdr1", "pm2_pm3", "gch1", "hrp2", "hrp3"):
                if col_c in cnv_mat.columns:
                    flags[f"{col_c}_{'del' if col_c.startswith('hrp') else 'cnv'}"] = cnv_mat[col_c].to_numpy(dtype=float)
            if not drm_saved.empty and "sample_id" in drm_saved.columns:
                drm_idx = drm_saved.set_index("sample_id").reindex(wm.samples["sample"])
                for who_col in ("who_artemisinin", "who_chloroquine", "who_piperaquine", "who_sp_uncomplicated", "who_dha_ppq"):
                    if who_col in drm_idx.columns:
                        vals = drm_idx[who_col].to_numpy()
                        flags[who_col] = np.where(vals == "Resistant", 1.0, np.where(vals == "Sensitive", 0.0, np.nan))

            prev_rows = []
            pvals_raw = []
            for mcol in flags.columns:
                va = flags[mcol].to_numpy(dtype=float)[ia]
                vb = flags[mcol].to_numpy(dtype=float)[ib]
                va_ok = va[np.isfinite(va)]
                vb_ok = vb[np.isfinite(vb)]
                if len(va_ok) == 0 or len(vb_ok) == 0:
                    continue
                ka, na_m = int(round(va_ok.sum())), len(va_ok)
                kb, nb_m = int(round(vb_ok.sum())), len(vb_ok)
                pa_prev = ka / na_m
                pb_prev = kb / nb_m
                _, fp = sp_stats.fisher_exact([[ka, na_m - ka], [kb, nb_m - kb]])
                pvals_raw.append(float(fp))
                prev_rows.append(
                    {
                        "category": "marker_prevalence",
                        "feature": mcol,
                        "group_a": ",".join(vals_a),
                        "group_b": ",".join(vals_b),
                        "n_a": na_m,
                        "n_b": nb_m,
                        "value_a": round(pa_prev, 4),
                        "value_b": round(pb_prev, 4),
                        "effect_size": round(pa_prev - pb_prev, 4),
                        "pvalue": float(fp),
                        "notes": f"{ka}/{na_m} vs {kb}/{nb_m}",
                    }
                )
            padjs = _bh_padj(np.array(pvals_raw)) if pvals_raw else np.array([])
            for r_p, q_p in zip(prev_rows, padjs):
                r_p["padj"] = float(q_p) if np.isfinite(q_p) else np.nan
            prev_rows.sort(key=lambda x: (x["pvalue"], -abs(x["effect_size"])))

            hold_note = f"{hold_fst_val:.4f}" if hold_fst_val is not None else "unavailable"
            fst_header_row = {
                "category": "genome_fst",
                "feature": "hudson_fst_genome",
                "group_a": ",".join(vals_a),
                "group_b": ",".join(vals_b),
                "n_a": int(len(ia)),
                "n_b": int(len(ib)),
                "value_a": np.nan,
                "value_b": np.nan,
                "effect_size": round(genome_fst, 4),
                "pvalue": round(disc_p, 5),
                "padj": round(disc_p, 5),
                "notes": f"discovery_fst={disc_fst:.4f}, holdout_fst={hold_note} ({int(ok_idx.size)} informative sites)",
            }
            for lr in locus_rows:
                lr["padj"] = np.nan
            table_df = pd.DataFrame([fst_header_row] + prev_rows + locus_rows)

            qid = f"q{(ledger._query_index + 1):04d}"
            spec_parts_mv = [f"{chosen_col}:{','.join(vals_a)}_vs_{','.join(vals_b)}:hudson_fst"]
            if subset_clauses:
                spec_parts_mv.append("subset=" + "&".join(f"{c}={','.join(vs)}" for c, vs in subset_clauses))
            if hypothesis and str(hypothesis).strip():
                spec_parts_mv.append(f"hypothesis={str(hypothesis).strip()}")
            spec = "|".join(spec_parts_mv)
            qv = ledger.evaluate_query(
                qid,
                actor,
                spec,
                disc_fst,
                disc_p,
                hold_fst_val,
                hold_p_val,
                store=store,
                holdout_available=holdout_available,
                holdout_kind="site_panel" if holdout_available else "technical_split",
                n_candidates_selected_from=1,
                parent_bundle_sha256=parent_bundle_sha256,
            )

            Path(out_table).parent.mkdir(parents=True, exist_ok=True)
            table_df.to_csv(out_table, sep="\t", index=False, float_format="%.6g")
            wall_s = round(time.time() - t0, 3)
            top_marker = prev_rows[0]["feature"] if prev_rows else "hudson_fst"
            top_diff = prev_rows[0]["effect_size"] if prev_rows else genome_fst
            out_doc = {
                "tool": "focaloop",
                "command": "query",
                "engine": "malariavar",
                "mode": "fst_and_prevalence",
                "contrast": {"field": chosen_col, "a": vals_a, "b": vals_b},
                "subset": subset or None,
                "hypothesis": hypothesis or None,
                "n_perm": n_perm_eff,
                "new_bytes": 0,
                "network_sockets_blocked": True,
                "wall_seconds": wall_s,
                "genome_fst": round(genome_fst, 4),
                "discovery_fst": round(disc_fst, 4),
                "holdout_fst": round(hold_fst_val, 4) if hold_fst_val is not None else None,
                "holdout_available": holdout_available,
                "holdout_kind": qv.holdout_kind,
                "fork_detected": qv.fork_detected,
                "parent_bundle_sha256": parent_bundle_sha256,
                "lineage_note": LINEAGE_NOTE,
                "informative_sites": int(ok_idx.size),
                "verdict": qv.__dict__,
                "wealth_after": qv.alpha_wealth_after,
                "alpha_spent": qv.alpha_allocated,
                "headline_metric": f"F_ST = {genome_fst:.3f}",
                "headline_detail": f"Top delta prev: {top_marker} ({top_diff:+.2f})",
            }
            write_json(out_verdict, out_doc)
            if out_report:
                render_query_report(
                    out_report,
                    engine="VariationLoop",
                    contrast_str=f"{chosen_col}: {','.join(vals_a)} vs {','.join(vals_b)}",
                    verdict=out_doc,
                    table_df=table_df,
                )
        elif engine == "variationloop":
            if mode == "contrast":
                raise ValueError("Mode 'contrast' is only valid for ExpressionLoop states, not VariationLoop states.")
            vpath = state_dir / "variants.parquet"
            if not vpath.exists():
                raise FileNotFoundError(f"Saved VariationLoop state is missing variants.parquet: {state_dir}")

            # 1. Validate sample metadata, --subset, contrast groups, --hypothesis, and zero-read samples FIRST (#69, #65, L67, #62)
            s_rows = meta.get("samples") or []
            sm_vl_pq = state_dir / "sample_metadata.parquet"
            if not s_rows and sm_vl_pq.is_file():
                s_df = pd.read_parquet(sm_vl_pq)
                if "sample" not in s_df.columns and "sample_id" in s_df.columns:
                    s_df["sample"] = s_df["sample_id"].astype(str)
            elif not s_rows:
                raise ValueError("Saved VariationLoop state contains no sample metadata for group comparisons.")
            else:
                s_df = pd.DataFrame(s_rows)
                if "sample" not in s_df.columns and "sample_id" in s_df.columns:
                    s_df["sample"] = s_df["sample_id"].astype(str)
                if sm_vl_pq.is_file():
                    sm_vl = pd.read_parquet(sm_vl_pq)
                    sm_key = "sample" if "sample" in sm_vl.columns else ("sample_id" if "sample_id" in sm_vl.columns else None)
                    if sm_key:
                        sm_idx = sm_vl.drop_duplicates(sm_key).set_index(sm_key)
                        for col_vl in sm_idx.columns:
                            if col_vl not in s_df.columns:
                                s_df[col_vl] = s_df["sample"].astype(str).map(sm_idx[col_vl])
            if subset_clauses:
                s_df = _apply_subset_df(s_df, subset_clauses)

            chosen_col, vals_a, vals_b, samps_a, samps_b = _resolve_fst_contrast_groups(
                s_df,
                contrast,
                sample_col="sample",
            )
            ch_h, s_h, e_h = _parse_region_hypothesis(hypothesis)

            min_callable_dp = max(1.0, float(meta.get("min_callable_dp", 5.0)))
            active_set = set(samps_a) | set(samps_b)
            zero_read_samples: set[str] = set()
            low_depth_samples: set[str] = set()
            for rec in s_rows:
                sid_r = str(rec.get("sample") or rec.get("sample_id") or "")
                if sid_r not in active_set:
                    continue
                if rec.get("callable") is False:
                    zero_read_samples.add(sid_r)
                elif "reads_counted" in rec and rec["reads_counted"] is not None:
                    try:
                        rc_val = float(rec["reads_counted"])
                        if math.isfinite(rc_val) and rc_val <= 0.0:
                            zero_read_samples.add(sid_r)
                    except (TypeError, ValueError):
                        pass
                for dkey in ("median_depth", "median_core_depth", "mean_depth"):
                    if dkey in rec and rec[dkey] is not None:
                        try:
                            md_v = float(rec[dkey])
                            if math.isfinite(md_v) and md_v < min_callable_dp:
                                low_depth_samples.add(sid_r)
                        except (TypeError, ValueError):
                            pass

            tel_pq = state_dir / "sample_telemetry.parquet"
            if tel_pq.is_file():
                tel_schema = set(pq.read_schema(tel_pq).names)
                t_cols = [
                    c
                    for c in ("sample", "reads_counted", "n_variants", "median_depth", "median_core_depth", "mean_depth")
                    if c in tel_schema
                ]
                if "sample" in t_cols:
                    t_df = pq.read_table(tel_pq, columns=t_cols).to_pandas()
                    for _, tr in t_df.iterrows():
                        sid_t = str(tr.get("sample") or "")
                        if sid_t not in active_set:
                            continue
                        rc_t = tr.get("reads_counted")
                        nv_t = tr.get("n_variants", 0)
                        if "reads_counted" in t_cols and pd.notna(rc_t) and float(rc_t) <= 0.0 and (pd.isna(nv_t) or float(nv_t) <= 0.0):
                            zero_read_samples.add(sid_t)
                        for dkey in ("median_depth", "median_core_depth", "mean_depth"):
                            if dkey in t_cols and pd.notna(tr.get(dkey)):
                                md_t = float(tr.get(dkey))
                                if math.isfinite(md_t) and md_t < min_callable_dp:
                                    low_depth_samples.add(sid_t)

            if zero_read_samples:
                raise ValueError(
                    f"Cannot compute Fst: comparison group contains zero-read sample(s) {sorted(zero_read_samples)}. "
                    "Exclude failed samples with --subset or re-run VariationLoop with valid sequencing inputs."
                )

            state_ploidy = str(meta.get("ploidy") or (meta.get("summary") or {}).get("ploidy") or "diploid").strip().lower()
            is_haploid = state_ploidy == "haploid"
            k_ploidy = 1 if is_haploid else 2

            n_a, n_b = len(samps_a), len(samps_b)
            all_samps = samps_a + samps_b  # [0..n_a-1] = Group A, [n_a..n_a+n_b-1] = Group B (strictly disjoint)
            n_total_samps = n_a + n_b
            samp_to_col = {s: idx for idx, s in enumerate(all_samps)}
            low_depth_cols = np.array([s in low_depth_samples for s in all_samps], dtype=bool)
            samps_pa = pa.array(all_samps, type=pa.string())

            # 2. Stream variants.parquet by row-group, splitting multiallelic ALT strings & left-normalizing keys
            pf = pq.ParquetFile(vpath)
            v_schema_names = set(pf.schema_arrow.names)
            proj_cols = [
                c
                for c in ("sample_id", "chrom", "pos", "ref", "alt", "gt", "dp", "wsaf", "ad_alt")
                if c in v_schema_names
            ]
            observed_contigs: set[str] = set()
            site_key_to_id: dict[tuple[str, int, str, str], int] = {}
            site_meta_list: list[tuple[str, int, str, str]] = []
            pos_to_site_ids: dict[tuple[str, int], list[int]] = {}

            call_site_chunks: list[np.ndarray] = []
            call_samp_chunks: list[np.ndarray] = []
            call_dos_chunks: list[np.ndarray] = []
            nc_site_chunks: list[np.ndarray] = []
            nc_samp_chunks: list[np.ndarray] = []
            cov_site_chunks: list[np.ndarray] = []
            cov_samp_chunks: list[np.ndarray] = []
            raw_nocall_pos_pairs: list[tuple[str, int, int]] = []
            covered_pos_pairs: list[tuple[str, int, int]] = []

            for rgi in range(pf.num_row_groups):
                rg_tbl = pf.read_row_group(rgi, columns=proj_cols)
                if rg_tbl.num_rows == 0:
                    continue
                if "chrom" in rg_tbl.column_names:
                    for c_val in pc.unique(rg_tbl.column("chrom").cast(pa.string())).to_pylist():
                        if c_val:
                            observed_contigs.add(str(c_val))

                mask = pc.is_in(rg_tbl.column("sample_id").cast(pa.string()), value_set=samps_pa)
                if ch_h is not None:
                    mask = pc.and_(mask, pc.equal(rg_tbl.column("chrom").cast(pa.string()), ch_h))
                    if s_h is not None and e_h is not None:
                        mask = pc.and_(
                            mask,
                            pc.and_(
                                pc.greater_equal(rg_tbl.column("pos"), max(1, s_h - 250)),
                                pc.less_equal(rg_tbl.column("pos"), e_h + 250),
                            ),
                        )
                sub = rg_tbl.filter(mask)
                if sub.num_rows == 0:
                    continue

                sid_list = sub.column("sample_id").cast(pa.string()).to_pylist()
                ch_list = sub.column("chrom").cast(pa.string()).to_pylist()
                pos_np = sub.column("pos").to_numpy(zero_copy_only=False).astype(np.int64)
                ref_list = sub.column("ref").cast(pa.string()).to_pylist()
                alt_list = sub.column("alt").cast(pa.string()).to_pylist()
                gt_list = (
                    sub.column("gt").cast(pa.string()).to_pylist()
                    if "gt" in sub.column_names
                    else ["1/1"] * sub.num_rows
                )
                dp_np = (
                    sub.column("dp").to_numpy(zero_copy_only=False).astype(np.float64)
                    if "dp" in sub.column_names
                    else None
                )
                ws_np = (
                    sub.column("wsaf").to_numpy(zero_copy_only=False).astype(np.float64)
                    if "wsaf" in sub.column_names
                    else None
                )
                ad_alt_list = (
                    sub.column("ad_alt").cast(pa.string()).to_pylist()
                    if "ad_alt" in sub.column_names
                    else None
                )

                rg_c_sites: list[int] = []
                rg_c_samps: list[int] = []
                rg_c_dos: list[float] = []
                n_sub = len(sid_list)
                for i in range(n_sub):
                    s_col = samp_to_col[str(sid_list[i])]
                    ch_s = str(ch_list[i])
                    raw_pos = int(pos_np[i])
                    raw_ref = str(ref_list[i] or "").strip().upper()
                    raw_alt = str(alt_list[i] or "").strip()
                    gt_s = str(gt_list[i] or "").strip().replace("|", "/")
                    dp_v = float(dp_np[i]) if dp_np is not None else float("nan")
                    ws_v = float(ws_np[i]) if ws_np is not None else float("nan")

                    dp_low = math.isfinite(dp_v) and (dp_v < min_callable_dp)
                    gt_toks = gt_s.split("/") if gt_s else ["."]
                    gt_miss = gt_s in ("", ".", "./.", ". / .", "None", "nan") or any(
                        (not tok or tok == "." or not tok.isdigit()) for tok in gt_toks
                    )
                    span_len = max(1, min(len(raw_ref), 256))
                    if dp_low or gt_miss:
                        for p_cov in range(raw_pos, raw_pos + span_len):
                            raw_nocall_pos_pairs.append((ch_s, p_cov, s_col))
                        continue

                    for p_cov in range(raw_pos, raw_pos + span_len):
                        covered_pos_pairs.append((ch_s, p_cov, s_col))

                    gt_ints = [int(tok) for tok in gt_toks]
                    ploidy_row = max(1, len(gt_ints))
                    alts_raw = [a_tok.strip() for a_tok in raw_alt.split(",") if a_tok.strip()]
                    ad_alts_f: list[float] = []
                    if ad_alt_list is not None and ad_alt_list[i]:
                        for atok in str(ad_alt_list[i]).split(","):
                            atok = atok.strip()
                            try:
                                ad_alts_f.append(float(atok))
                            except ValueError:
                                ad_alts_f.append(float("nan"))

                    for k_idx, alt_tok in enumerate(alts_raw, start=1):
                        norm = _normalize_biallelic_allele(raw_pos, raw_ref, alt_tok)
                        if norm is None:
                            continue
                        n_pos, n_ref, n_alt = norm
                        if s_h is not None and e_h is not None and not (s_h <= n_pos <= e_h):
                            continue
                        skey = (ch_s, n_pos, n_ref, n_alt)
                        s_id = site_key_to_id.get(skey)
                        if s_id is None:
                            s_id = len(site_meta_list)
                            site_key_to_id[skey] = s_id
                            site_meta_list.append(skey)
                            cov_positions = {raw_pos, n_pos} | set(range(n_pos, n_pos + min(len(n_ref), 256)))
                            for p_idx in cov_positions:
                                lst_p = pos_to_site_ids.setdefault((ch_s, p_idx), [])
                                if s_id not in lst_p:
                                    lst_p.append(s_id)

                        c_gt = sum(1 for g_i in gt_ints if g_i == k_idx)
                        dos_k = float(c_gt) / float(ploidy_row)
                        if is_haploid:
                            if len(alts_raw) == 1 and math.isfinite(ws_v):
                                dos_k = float(np.clip(ws_v, 0.0, 1.0))
                            elif len(alts_raw) > 1 and (k_idx - 1) < len(ad_alts_f) and math.isfinite(ad_alts_f[k_idx - 1]) and math.isfinite(dp_v) and dp_v > 0.0:
                                dos_k = float(np.clip(ad_alts_f[k_idx - 1] / dp_v, 0.0, 1.0))
                        elif ploidy_row == 1 and c_gt == 1 and len(alts_raw) == 1 and math.isfinite(ws_v):
                            dos_k = float(np.clip(ws_v, 0.0, 1.0))

                        if dos_k > 0.0:
                            rg_c_sites.append(s_id)
                            rg_c_samps.append(s_col)
                            rg_c_dos.append(dos_k)

                if rg_c_sites:
                    call_site_chunks.append(np.asarray(rg_c_sites, dtype=np.int32))
                    call_samp_chunks.append(np.asarray(rg_c_samps, dtype=np.int32))
                    call_dos_chunks.append(np.asarray(rg_c_dos, dtype=np.float32))

            n_cand_sites = len(site_meta_list)
            if n_cand_sites == 0:
                contig_hint = sorted(observed_contigs) if observed_contigs else ["none"]
                raise ValueError(
                    f"Zero variant sites matched contrast {contrast!r}"
                    + (f" under --hypothesis {hypothesis!r}" if hypothesis else "")
                    + f" (available contigs in state: {contig_hint})."
                )

            if raw_nocall_pos_pairs:
                nc_s_list: list[int] = []
                nc_c_list: list[int] = []
                for ch_p, p_cov, s_col in raw_nocall_pos_pairs:
                    for m_sid in pos_to_site_ids.get((ch_p, p_cov), ()):
                        nc_s_list.append(m_sid)
                        nc_c_list.append(s_col)
                if nc_s_list:
                    nc_site_chunks.append(np.asarray(nc_s_list, dtype=np.int32))
                    nc_samp_chunks.append(np.asarray(nc_c_list, dtype=np.int32))

            if np.any(low_depth_cols) and covered_pos_pairs:
                cv_s_list: list[int] = []
                cv_c_list: list[int] = []
                for ch_p, p_cov, s_col in covered_pos_pairs:
                    if low_depth_cols[s_col]:
                        for m_sid in pos_to_site_ids.get((ch_p, p_cov), ()):
                            cv_s_list.append(m_sid)
                            cv_c_list.append(s_col)
                if cv_s_list:
                    cov_site_chunks.append(np.asarray(cv_s_list, dtype=np.int32))
                    cov_samp_chunks.append(np.asarray(cv_c_list, dtype=np.int32))

            # 3. Stream optional site_nocalls.parquet for per-site uncalled (chrom, pos, sample_id) pairs (#62)
            nocalls_pq = state_dir / "site_nocalls.parquet"
            if nocalls_pq.is_file() and pos_to_site_ids:
                pf_nc = pq.ParquetFile(nocalls_pq)
                nc_names = set(pf_nc.schema_arrow.names)
                s_col_nc = "sample_id" if "sample_id" in nc_names else ("sample" if "sample" in nc_names else None)
                c_col_nc = "chrom" if "chrom" in nc_names else ("contig" if "contig" in nc_names else None)
                if s_col_nc and c_col_nc and "pos" in nc_names:
                    cand_chroms_pa = pa.array(sorted({k[0] for k in pos_to_site_ids}), type=pa.string())
                    for rgi in range(pf_nc.num_row_groups):
                        nc_tbl = pf_nc.read_row_group(rgi, columns=[s_col_nc, c_col_nc, "pos"])
                        if nc_tbl.num_rows == 0:
                            continue
                        nc_mask = pc.and_(
                            pc.is_in(nc_tbl.column(s_col_nc).cast(pa.string()), value_set=samps_pa),
                            pc.is_in(nc_tbl.column(c_col_nc).cast(pa.string()), value_set=cand_chroms_pa),
                        )
                        if s_h is not None and e_h is not None:
                            nc_mask = pc.and_(
                                nc_mask,
                                pc.and_(
                                    pc.greater_equal(nc_tbl.column("pos"), s_h),
                                    pc.less_equal(nc_tbl.column("pos"), e_h),
                                ),
                            )
                        nc_sub = nc_tbl.filter(nc_mask)
                        if nc_sub.num_rows == 0:
                            continue
                        nc_sids = nc_sub.column(s_col_nc).cast(pa.string()).to_pylist()
                        nc_chs = nc_sub.column(c_col_nc).cast(pa.string()).to_pylist()
                        nc_pos = nc_sub.column("pos").to_numpy(zero_copy_only=False).astype(np.int64)
                        hit_sites: list[int] = []
                        hit_samps: list[int] = []
                        for sid_s, ch_s, p_i in zip(nc_sids, nc_chs, nc_pos):
                            matched_sids = pos_to_site_ids.get((str(ch_s), int(p_i)))
                            if matched_sids:
                                scol = samp_to_col[str(sid_s)]
                                for m_sid in matched_sids:
                                    hit_sites.append(m_sid)
                                    hit_samps.append(scol)
                        if hit_sites:
                            nc_site_chunks.append(np.asarray(hit_sites, dtype=np.int32))
                            nc_samp_chunks.append(np.asarray(hit_samps, dtype=np.int32))
                elif s_col_nc and c_col_nc and "start" in nc_names and "end" in nc_names:
                    # Optional interval-encoded site_nocalls.parquet support (0-based half-open or 1-based inclusive)
                    by_chrom_pos: dict[str, tuple[np.ndarray, list[list[int]]]] = {}
                    tmp_cp: dict[str, list[tuple[int, list[int]]]] = {}
                    for (ch_k, p_k), sids_k in pos_to_site_ids.items():
                        tmp_cp.setdefault(ch_k, []).append((p_k, sids_k))
                    for ch_k, items_k in tmp_cp.items():
                        items_k.sort(key=lambda x: x[0])
                        by_chrom_pos[ch_k] = (
                            np.asarray([x[0] for x in items_k], dtype=np.int64),
                            [x[1] for x in items_k],
                        )
                    for rgi in range(pf_nc.num_row_groups):
                        nc_tbl = pf_nc.read_row_group(rgi, columns=[s_col_nc, c_col_nc, "start", "end"])
                        if nc_tbl.num_rows == 0:
                            continue
                        nc_sub = nc_tbl.filter(pc.is_in(nc_tbl.column(s_col_nc).cast(pa.string()), value_set=samps_pa))
                        if nc_sub.num_rows == 0:
                            continue
                        hit_sites = []
                        hit_samps = []
                        for sid_s, ch_s, st_i, en_i in zip(
                            nc_sub.column(s_col_nc).cast(pa.string()).to_pylist(),
                            nc_sub.column(c_col_nc).cast(pa.string()).to_pylist(),
                            nc_sub.column("start").to_numpy(zero_copy_only=False).astype(np.int64),
                            nc_sub.column("end").to_numpy(zero_copy_only=False).astype(np.int64),
                        ):
                            entry = by_chrom_pos.get(str(ch_s))
                            if entry is None:
                                continue
                            pos_arr_c, sids_list_c = entry
                            lo_i = int(np.searchsorted(pos_arr_c, int(st_i), side="left"))
                            hi_i = int(np.searchsorted(pos_arr_c, int(en_i), side="right"))
                            if hi_i > lo_i:
                                scol = samp_to_col[str(sid_s)]
                                for idx_p in range(lo_i, hi_i):
                                    for m_sid in sids_list_c[idx_p]:
                                        hit_sites.append(m_sid)
                                        hit_samps.append(scol)
                        if hit_sites:
                            nc_site_chunks.append(np.asarray(hit_sites, dtype=np.int32))
                            nc_samp_chunks.append(np.asarray(hit_samps, dtype=np.int32))

            # Order candidate sites deterministically by (chrom, pos, ref, alt)
            sort_order = sorted(range(n_cand_sites), key=lambda i: site_meta_list[i])
            old_to_sorted = np.empty(n_cand_sites, dtype=np.int32)
            for new_i, old_i in enumerate(sort_order):
                old_to_sorted[old_i] = new_i
            sorted_site_meta = [site_meta_list[i] for i in sort_order]

            if call_site_chunks:
                c_sites = old_to_sorted[np.concatenate(call_site_chunks)]
                c_samps = np.concatenate(call_samp_chunks)
                c_dos = np.concatenate(call_dos_chunks)
                c_ord = np.argsort(c_sites, kind="mergesort")
                c_sites, c_samps, c_dos = c_sites[c_ord], c_samps[c_ord], c_dos[c_ord]
                c_bounds = np.searchsorted(c_sites, np.arange(n_cand_sites + 1))
            else:
                c_sites = np.empty(0, dtype=np.int32)
                c_samps = np.empty(0, dtype=np.int32)
                c_dos = np.empty(0, dtype=np.float32)
                c_bounds = np.zeros(n_cand_sites + 1, dtype=np.int64)

            if nc_site_chunks:
                n_sites_nc = old_to_sorted[np.concatenate(nc_site_chunks)]
                n_samps_nc = np.concatenate(nc_samp_chunks)
                n_ord = np.argsort(n_sites_nc, kind="mergesort")
                n_sites_nc, n_samps_nc = n_sites_nc[n_ord], n_samps_nc[n_ord]
                nc_bounds = np.searchsorted(n_sites_nc, np.arange(n_cand_sites + 1))
            else:
                n_sites_nc = np.empty(0, dtype=np.int32)
                n_samps_nc = np.empty(0, dtype=np.int32)
                nc_bounds = np.zeros(n_cand_sites + 1, dtype=np.int64)

            if cov_site_chunks:
                cv_sites = old_to_sorted[np.concatenate(cov_site_chunks)]
                cv_samps = np.concatenate(cov_samp_chunks)
                cv_ord = np.argsort(cv_sites, kind="mergesort")
                cv_sites, cv_samps = cv_sites[cv_ord], cv_samps[cv_ord]
                cv_bounds = np.searchsorted(cv_sites, np.arange(n_cand_sites + 1))
            else:
                cv_sites = np.empty(0, dtype=np.int32)
                cv_samps = np.empty(0, dtype=np.int32)
                cv_bounds = np.zeros(n_cand_sites + 1, dtype=np.int64)

            # 4. Site-chunked vectorized Hudson Fst + permutation test (#63, #62, #65, #69)
            n_perm_eff = max(1, int(n_perm))
            rng = np.random.default_rng(42)
            perm_a_mat = np.zeros((n_total_samps, n_perm_eff), dtype=np.float32)
            for pi in range(n_perm_eff):
                perm = rng.permutation(n_total_samps)
                perm_a_mat[perm[:n_a], pi] = 1.0
            perm_b_mat = 1.0 - perm_a_mat

            rows_out: list[dict[str, Any]] = []
            num_sum = 0.0
            den_sum = 0.0
            perm_num_sum = np.zeros(n_perm_eff, dtype=np.float64)
            perm_den_sum = np.zeros(n_perm_eff, dtype=np.float64)

            site_chunk = 16_384
            for s0 in range(0, n_cand_sites, site_chunk):
                s1 = min(n_cand_sites, s0 + site_chunk)
                b_len = s1 - s0
                dos_blk = np.zeros((b_len, n_total_samps), dtype=np.float32)
                called_blk = np.ones((b_len, n_total_samps), dtype=np.float32)
                if np.any(low_depth_cols):
                    called_blk[:, low_depth_cols] = 0.0
                    vb0, vb1 = int(cv_bounds[s0]), int(cv_bounds[s1])
                    if vb1 > vb0:
                        called_blk[cv_sites[vb0:vb1] - s0, cv_samps[vb0:vb1]] = 1.0

                cb0, cb1 = int(c_bounds[s0]), int(c_bounds[s1])
                if cb1 > cb0:
                    rel_c = c_sites[cb0:cb1] - s0
                    col_c = c_samps[cb0:cb1]
                    np.add.at(dos_blk, (rel_c, col_c), c_dos[cb0:cb1])
                    np.clip(dos_blk, 0.0, 1.0, out=dos_blk)
                    called_blk[rel_c, col_c] = 1.0

                nb0, nb1 = int(nc_bounds[s0]), int(nc_bounds[s1])
                if nb1 > nb0:
                    rel_nc = n_sites_nc[nb0:nb1] - s0
                    col_nc = n_samps_nc[nb0:nb1]
                    called_blk[rel_nc, col_nc] = 0.0
                    dos_blk[rel_nc, col_nc] = 0.0

                na_obs = called_blk[:, :n_a].sum(axis=1, dtype=np.float64)
                nb_obs = called_blk[:, n_a:].sum(axis=1, dtype=np.float64)
                da_obs = dos_blk[:, :n_a].sum(axis=1, dtype=np.float64)
                db_obs = dos_blk[:, n_a:].sum(axis=1, dtype=np.float64)

                valid_obs = (na_obs >= 1.0) & (nb_obs >= 1.0)
                pa_obs = np.divide(da_obs, na_obs, out=np.zeros_like(da_obs), where=na_obs >= 1.0)
                pb_obs = np.divide(db_obs, nb_obs, out=np.zeros_like(db_obs), where=nb_obs >= 1.0)
                n_chr_a = k_ploidy * na_obs
                n_chr_b = k_ploidy * nb_obs
                ca_obs = np.divide(
                    pa_obs * (1.0 - pa_obs),
                    n_chr_a - 1.0,
                    out=np.zeros_like(pa_obs),
                    where=n_chr_a > 1.0,
                )
                cb_obs = np.divide(
                    pb_obs * (1.0 - pb_obs),
                    n_chr_b - 1.0,
                    out=np.zeros_like(pb_obs),
                    where=n_chr_b > 1.0,
                )
                den_obs = np.where(valid_obs, pa_obs * (1.0 - pb_obs) + pb_obs * (1.0 - pa_obs), 0.0)
                inf_mask = valid_obs & (den_obs > 1e-12)
                if not np.any(inf_mask):
                    continue

                num_obs = (pa_obs - pb_obs) ** 2 - ca_obs - cb_obs
                inf_indices = np.nonzero(inf_mask)[0]
                num_sum += float(num_obs[inf_mask].sum())
                den_sum += float(den_obs[inf_mask].sum())

                for loc_i in inf_indices:
                    ch_s, pos_i, ref_s, alt_s = sorted_site_meta[s0 + int(loc_i)]
                    pa_v = float(pa_obs[loc_i])
                    pb_v = float(pb_obs[loc_i])
                    fst_v = float(num_obs[loc_i] / den_obs[loc_i])
                    rows_out.append(
                        {
                            "chrom": ch_s,
                            "pos": pos_i,
                            "ref": ref_s,
                            "alt": alt_s,
                            "af_group_a": round(pa_v, 4),
                            "af_group_b": round(pb_v, 4),
                            "delta_af": round(pa_v - pb_v, 4),
                            "hudson_fst": round(fst_v, 4),
                            "n_group_a": int(round(na_obs[loc_i])),
                            "n_group_b": int(round(nb_obs[loc_i])),
                        }
                    )

                dos_inf = dos_blk[inf_mask]
                cal_inf = called_blk[inf_mask]
                na_p = (cal_inf @ perm_a_mat).astype(np.float64)
                nb_p = (cal_inf @ perm_b_mat).astype(np.float64)
                da_p = (dos_inf @ perm_a_mat).astype(np.float64)
                db_p = (dos_inf @ perm_b_mat).astype(np.float64)

                valid_p = (na_p >= 1.0) & (nb_p >= 1.0)
                pa_p = np.divide(da_p, na_p, out=np.zeros_like(da_p), where=na_p >= 1.0)
                pb_p = np.divide(db_p, nb_p, out=np.zeros_like(db_p), where=nb_p >= 1.0)
                n_chr_ap = k_ploidy * na_p
                n_chr_bp = k_ploidy * nb_p
                ca_p = np.divide(
                    pa_p * (1.0 - pa_p),
                    n_chr_ap - 1.0,
                    out=np.zeros_like(pa_p),
                    where=n_chr_ap > 1.0,
                )
                cb_p = np.divide(
                    pb_p * (1.0 - pb_p),
                    n_chr_bp - 1.0,
                    out=np.zeros_like(pb_p),
                    where=n_chr_bp > 1.0,
                )
                p_den_site = np.where(valid_p, pa_p * (1.0 - pb_p) + pb_p * (1.0 - pa_p), 0.0)
                inf_p = valid_p & (p_den_site > 1e-12)
                p_num_site = np.where(inf_p, (pa_p - pb_p) ** 2 - ca_p - cb_p, 0.0)
                p_den_site = np.where(inf_p, p_den_site, 0.0)
                perm_num_sum += p_num_site.sum(axis=0)
                perm_den_sum += p_den_site.sum(axis=0)

            # #64: Refuse zero informative sites before touching HypothesisLedger
            if not rows_out or not math.isfinite(den_sum) or den_sum <= 1e-12:
                contig_hint = sorted(observed_contigs) if observed_contigs else ["none"]
                raise ValueError(
                    f"Zero informative (polymorphic) variant sites remain for contrast {contrast!r}"
                    + (f" under --hypothesis {hypothesis!r}" if hypothesis else "")
                    + f" (available contigs in state: {contig_hint})."
                )
            if not np.all(np.isfinite(perm_den_sum)):
                raise ValueError(f"Non-finite permutation Fst denominator encountered for contrast {contrast!r}")

            table_df = pd.DataFrame(rows_out)
            table_df = table_df.sort_values(by=["hudson_fst", "delta_af"], ascending=[False, False]).reset_index(drop=True)
            genome_fst = float(num_sum / den_sum)

            p_fst_vec = np.divide(
                perm_num_sum,
                perm_den_sum,
                out=np.full_like(perm_num_sum, np.nan),
                where=perm_den_sum > 1e-12,
            )
            # Treat permutations with zero informative denominator conservatively rather than as 0.0 < genome_fst
            n_ge = int(np.sum(np.isnan(p_fst_vec) | (p_fst_vec >= genome_fst - 1e-12)))
            perm_p = float((n_ge + 1) / (n_perm_eff + 1))

            # #61: VariationLoop has no independent holdout slice -> holdout_available=False, confirmed=False, 0.0 reward
            holdout_available = False
            qid = f"q{(ledger._query_index + 1):04d}"
            spec_parts_vl = [f"F_ST({chosen_col}: {','.join(vals_a)} vs {','.join(vals_b)})"]
            if subset_clauses:
                spec_parts_vl.append("subset=" + "&".join(f"{c}={','.join(vs)}" for c, vs in subset_clauses))
            if hypothesis and str(hypothesis).strip():
                spec_parts_vl.append(f"hypothesis={str(hypothesis).strip()}")
            spec = "|".join(spec_parts_vl)
            qv = ledger.evaluate_query(
                qid,
                actor,
                spec,
                genome_fst,
                perm_p,
                None,
                None,
                store=store,
                holdout_available=holdout_available,
                holdout_kind="technical_split",
                n_candidates_selected_from=1,
                parent_bundle_sha256=parent_bundle_sha256,
            )
            Path(out_table).parent.mkdir(parents=True, exist_ok=True)
            table_df.to_csv(out_table, sep="\t", index=False, float_format="%.6g")
            wall_s = round(time.time() - t0, 3)
            out_doc = {
                "tool": "focaloop",
                "command": "query",
                "engine": "variationloop",
                "mode": "fst",
                "ploidy": state_ploidy,
                "contrast": {"field": chosen_col, "a": vals_a, "b": vals_b},
                "subset": subset or None,
                "hypothesis": hypothesis or None,
                "n_perm": n_perm_eff,
                "new_bytes": 0,
                "network_sockets_blocked": True,
                "wall_seconds": wall_s,
                "genome_fst": round(genome_fst, 4),
                "informative_sites": len(rows_out),
                "pvalue": round(perm_p, 6),
                "min_callable_dp": int(min_callable_dp),
                "holdout_available": holdout_available,
                "holdout_kind": qv.holdout_kind,
                "fork_detected": qv.fork_detected,
                "parent_bundle_sha256": parent_bundle_sha256,
                "lineage_note": LINEAGE_NOTE,
                "missing_genotype_policy": (
                    f"Excludes ./. and dp<{int(min_callable_dp)} calls plus site_nocalls.parquet entries and "
                    f"low-depth samples (median_depth<{int(min_callable_dp)}) from N_called, "
                    "and treats remaining unrecorded sites in covered samples as homozygous reference."
                ),
                "verdict": qv.__dict__,
                "wealth_after": qv.alpha_wealth_after,
                "alpha_spent": qv.alpha_allocated,
                "headline_metric": f"F_ST = {genome_fst:.3f}",
                "headline_detail": f"{len(rows_out):,} informative sites compared (p = {perm_p:.3g})",
            }
            write_json(out_verdict, out_doc)
            if out_report:
                render_query_report(
                    out_report,
                    engine="VariationLoop",
                    contrast_str=f"{chosen_col}: {','.join(vals_a)} vs {','.join(vals_b)}",
                    verdict=out_doc,
                    table_df=table_df,
                )
        elif engine == "chromatinloop":
            if mode == "fst":
                raise ValueError("Mode 'fst' is for VariationLoop states, use 'contrast' or 'auto' for ChromatinLoop states.")
            from .chromatinloop.diff_peaks import parse_chrom_contrast, run_chromatinloop_warm_query

            eff_chrom_contrast = contrast
            eff_chrom_design = design_override
            c_assay = str(meta.get("assay") or "atac")
            c_meta_pq = state_dir / "sample_metadata.parquet"
            if c_assay != "hic" and c_meta_pq.is_file():
                c_meta_df = pd.read_parquet(c_meta_pq)
                if subset_clauses:
                    c_meta_df = _apply_subset_df(c_meta_df, subset_clauses)
                auto_hint_cl = _parse_auto_contrast_hint(contrast)
                if auto_hint_cl is not None:
                    raw_saved_c = str(meta.get("contrast") or "").strip()
                    prim_hint_cl = raw_saved_c.split(":", 1)[0].strip() if ":" in raw_saved_c else "condition"
                    c_fac, c_a, c_b = _resolve_auto_query_contrast(
                        c_meta_df,
                        auto_hint_cl,
                        primary_col_hint=prim_hint_cl,
                    )
                    eff_chrom_contrast = f"{c_fac}:{c_a}:{c_b}"
                else:
                    c_fac, _, _ = parse_chrom_contrast(contrast)

                if covariates and str(covariates).strip() and not (design_override and str(design_override).strip()):
                    cov_tokens_cl = _parse_query_covariates(covariates, c_meta_df, c_fac)
                    built_cl_design = ("~" + " + ".join([*cov_tokens_cl, c_fac])) if cov_tokens_cl else f"~{c_fac}"
                    eff_chrom_design = (
                        _prune_constant_design_terms(built_cl_design, c_meta_df, c_fac)
                        if subset_clauses
                        else built_cl_design
                    )

            out_doc = run_chromatinloop_warm_query(
                state_dir=state_dir,
                meta=meta,
                contrast=eff_chrom_contrast,
                actor=actor,
                out_table=out_table,
                out_verdict=out_verdict,
                hypothesis=hypothesis,
                design_override=eff_chrom_design,
                subset=subset,
                alpha_budget=alpha_budget,
                out_report=out_report,
                t0=t0,
            )
            if isinstance(out_doc, dict):
                out_doc.setdefault("parent_bundle_sha256", parent_bundle_sha256)
                out_doc.setdefault("lineage_note", LINEAGE_NOTE)
                write_json(out_verdict, out_doc)
        elif engine == "metaloop":
            from scipy import stats as _sp_stats
            from .metaloop.amplicon import compute_diversity_suite, permanova_test, run_maaslin3_models

            fc_disc_p = state_dir / "feature_counts_discovery.parquet"
            fc_hold_p = state_dir / "feature_counts_holdout.parquet"
            fc_full_p = state_dir / "feature_counts.parquet"
            sm_p = state_dir / "sample_metadata.parquet"
            if not sm_p.is_file():
                raise ValueError("Saved MetaLoop state contains no sample_metadata.parquet for group comparisons.")
            s_df = pd.read_parquet(sm_p)
            if "sample_id" in s_df.columns:
                s_df["sample"] = s_df["sample_id"].astype(str)
            elif "sample" not in s_df.columns and len(s_df.columns) > 0:
                s_df["sample"] = s_df.iloc[:, 0].astype(str)
            if subset_clauses:
                s_df = _apply_subset_df(s_df, subset_clauses)
            s_df = s_df.set_index("sample", drop=False)

            auto_hint_ml = _parse_auto_contrast_hint(contrast)
            if auto_hint_ml is not None:
                prim_hint_ml = str(meta.get("group_col") or "condition").strip()
                chosen_col, m_a, m_b = _resolve_auto_query_contrast(
                    s_df,
                    auto_hint_ml,
                    primary_col_hint=prim_hint_ml,
                )
                vals_a = [m_a]
                vals_b = [m_b]
            else:
                raw_c = contrast.strip()
                if "=" in raw_c and ":" in raw_c:
                    col_hint, rest = raw_c.split("=", 1)
                    grp_a_s, grp_b_s = rest.split(":", 1)
                elif raw_c.count(":") >= 2:
                    col_hint, grp_a_s, grp_b_s = raw_c.split(":", 2)
                elif ":" in raw_c:
                    col_hint = "auto"
                    grp_a_s, grp_b_s = raw_c.split(":", 1)
                elif "_vs_" in raw_c:
                    col_hint = "auto"
                    grp_a_s, grp_b_s = raw_c.split("_vs_", 1)
                else:
                    raise ValueError(f"Invalid MetaLoop contrast {contrast!r}: expected factor:GroupA:GroupB or GroupA:GroupB")

                vals_a = [x.strip() for x in grp_a_s.split(",") if x.strip()]
                vals_b = [x.strip() for x in grp_b_s.split(",") if x.strip()]
                cand_cols = [c for c in s_df.columns if c not in ("sample", "sample_id")]
                chosen_col = None
                if col_hint != "auto":
                    chosen_col = next((c for c in cand_cols if c.lower() == col_hint.strip().lower()), None)
                if chosen_col is None:
                    chosen_col = next(
                        (c for c in cand_cols if any(x in set(s_df[c].astype(str)) for x in vals_a) and any(x in set(s_df[c].astype(str)) for x in vals_b)),
                        None,
                    )
                if chosen_col is None:
                    raise ValueError(f"Groups {vals_a} vs {vals_b} not found in MetaLoop sample metadata columns {cand_cols}")

            a_samps = [s for s in s_df.index if str(s_df.loc[s, chosen_col]) in set(vals_a)]
            b_samps = [s for s in s_df.index if str(s_df.loc[s, chosen_col]) in set(vals_b)]
            if not a_samps or not b_samps:
                seen_lvls = sorted(set(s_df[chosen_col].astype(str)))
                raise ValueError(
                    f"MetaLoop contrast {vals_a} vs {vals_b} matched {len(a_samps)} vs {len(b_samps)} samples in column {chosen_col!r} (available levels: {seen_lvls})"
                )
            keep_samps = [s for s in s_df.index if str(s_df.loc[s, chosen_col]) in set(vals_a + vals_b)]
            if len(keep_samps) < 2:
                raise ValueError("MetaLoop query requires at least two samples across the selected groups")
            meta_sub = s_df.loc[keep_samps].copy()
            meta_sub["_binary_grp"] = np.where(meta_sub[chosen_col].astype(str).isin(vals_a), vals_a[0], vals_b[0])

            eff_meta_design_ovr = design_override
            if covariates and str(covariates).strip() and not (design_override and str(design_override).strip()):
                cov_tokens_ml = _parse_query_covariates(covariates, meta_sub, chosen_col)
                if cov_tokens_ml:
                    built_ml_design = "~" + " + ".join([*cov_tokens_ml, chosen_col])
                    eff_meta_design_ovr = (
                        _prune_constant_design_terms(built_ml_design, meta_sub, chosen_col)
                        if subset_clauses
                        else built_ml_design
                    )

            eff_qmode = "meta_assoc" if mode in ("auto", "contrast", "meta_assoc") else mode

            if eff_qmode == "strain_sharing":
                st_disc_p = state_dir / "strain_events_discovery.parquet"
                st_legacy_p = state_dir / "strain_events.parquet"
                st_hold_p = state_dir / "strain_events_holdout.parquet"
                st_p = st_disc_p if st_disc_p.is_file() else st_legacy_p
                if not st_p.is_file():
                    raise ValueError("Saved MetaLoop state contains no strain_events.parquet for strain_sharing queries")

                def _eval_strain_sub(df_in: pd.DataFrame, sa_set: set[str], sb_set: set[str]) -> tuple[pd.DataFrame, float, float, int, int, int, int, float]:
                    sub = df_in[df_in["sample_a"].isin(sa_set | sb_set) & df_in["sample_b"].isin(sa_set | sb_set)].copy()
                    cmask = (sub["sample_a"].isin(sa_set) & sub["sample_b"].isin(sb_set)) | (sub["sample_a"].isin(sb_set) & sub["sample_b"].isin(sa_set))
                    c_sh = int(sub.loc[cmask, "shared"].sum())
                    c_tot = int(cmask.sum())
                    w_sh = int(sub.loc[~cmask, "shared"].sum())
                    w_tot = int((~cmask).sum())
                    if c_tot == 0 and w_tot == 0:
                        return sub, 0.0, 1.0, 0, 0, 0, 0, 0.0
                    r_cross = c_sh / float(max(1, c_tot))
                    r_within = w_sh / float(max(1, w_tot))
                    _, pv = _sp_stats.fisher_exact([[c_sh, max(0, c_tot - c_sh)], [w_sh, max(0, w_tot - w_sh)]])
                    return sub, float(r_cross - r_within), float(pv), c_sh, c_tot, w_sh, w_tot, r_cross

                set_a = set(meta_sub.index[meta_sub["_binary_grp"] == vals_a[0]])
                set_b = set(meta_sub.index[meta_sub["_binary_grp"] == vals_b[0]])
                st_df = pd.read_parquet(st_p)
                st_sub, d_est, pval_s, cross_sh, cross_tot, within_sh, within_tot, rate_cross = _eval_strain_sub(st_df, set_a, set_b)

                if st_hold_p.is_file():
                    _, h_est, h_pval, hc_tot, _, hw_tot, _, _ = _eval_strain_sub(pd.read_parquet(st_hold_p), set_a, set_b)
                    if hc_tot == 0 and hw_tot == 0:
                        h_est, h_pval = 0.0, 1.0
                else:
                    h_est, h_pval = 0.0, 1.0

                qid = f"q{(ledger._query_index + 1):04d}"
                spec = f"strain_sharing({chosen_col}:{vals_a[0]}_vs_{vals_b[0]})"
                ml_kind = str(meta.get("holdout_kind") or "technical_split")
                qv = ledger.evaluate_query(
                    qid,
                    actor,
                    spec,
                    d_est,
                    float(pval_s),
                    h_est,
                    float(h_pval),
                    store=store,
                    holdout_kind=ml_kind,
                    n_candidates_selected_from=1,
                    parent_bundle_sha256=parent_bundle_sha256,
                )
                table_df = st_sub.reset_index(drop=True)
                headline_m = f"Shared rate = {rate_cross:.2%}"
                headline_d = f"{cross_sh}/{cross_tot} cross-group vs {within_sh}/{within_tot} within-group pairs (p = {pval_s:.3g})"
            elif eff_qmode == "diversity":
                from .metaloop.runner import _resolve_subject_series

                if not (fc_disc_p.is_file() or fc_full_p.is_file()):
                    raise ValueError("Saved MetaLoop state is missing feature_counts.parquet")
                disc_df = pd.read_parquet(fc_disc_p if fc_disc_p.is_file() else fc_full_p).set_index("feature_id")
                hold_df = pd.read_parquet(fc_hold_p).set_index("feature_id") if fc_hold_p.is_file() else None
                nwk_p = state_dir / "phylo_tree.nwk"
                nwk_str = nwk_p.read_text(encoding="utf-8").strip() if nwk_p.is_file() else None
                cols_use = [c for c in keep_samps if c in disc_df.columns]
                req_subj_col = str(subject_col or "").strip() or str(
                    meta.get("subject_col")
                    or (meta.get("summary") or {}).get("subject_col")
                    or (meta.get("extra_meta") or {}).get("subject_col")
                    or ""
                ).strip()
                subj_strata_ser, used_subj_col = _resolve_subject_series(meta_sub.loc[cols_use], req_subj_col)
                div_d = compute_diversity_suite(disc_df[cols_use], nwk_str)
                div_h = (
                    compute_diversity_suite(hold_df.reindex(columns=cols_use, fill_value=0), nwk_str)
                    if (hold_df is not None and hold_df.reindex(columns=cols_use, fill_value=0).to_numpy(dtype=float).sum() > 0)
                    else None
                )
                rows_div = []
                h_r2_top = 0.0
                h_pv_top = 1.0
                for idx_m, (metric_name, b_df) in enumerate(div_d["beta"].items()):
                    pm_d = permanova_test(
                        b_df,
                        meta_sub.loc[cols_use, "_binary_grp"],
                        n_perm=int(n_perm),
                        strata=subj_strata_ser,
                    )
                    if idx_m == 0:
                        if div_h is not None and metric_name in div_h["beta"]:
                            pm_h = permanova_test(
                                div_h["beta"][metric_name],
                                meta_sub.loc[cols_use, "_binary_grp"],
                                n_perm=max(49, int(n_perm) // 2),
                                strata=subj_strata_ser,
                            )
                        else:
                            pm_h = {"r2": 0.0, "pvalue": 1.0}
                        h_r2_top = float(pm_h["r2"])
                        h_pv_top = float(pm_h["pvalue"])
                    rows_div.append(
                        {
                            "metric": metric_name,
                            "pseudo_f": pm_d["pseudo_f"],
                            "r2": pm_d["r2"],
                            "pvalue": pm_d["pvalue"],
                            "holdout_r2": h_r2_top if idx_m == 0 else np.nan,
                            "holdout_pvalue": h_pv_top if idx_m == 0 else np.nan,
                            "n_samples": pm_d["n_samples"],
                            "permutation_scheme": pm_d.get("permutation_scheme", "unrestricted"),
                            "subject_col": used_subj_col,
                        }
                    )
                table_df = pd.DataFrame(rows_div)
                r0 = table_df.iloc[0]
                qid = f"q{(ledger._query_index + 1):04d}"
                spec = f"PERMANOVA({chosen_col}:{vals_a[0]}_vs_{vals_b[0]})"
                if used_subj_col:
                    spec += f"|subject={used_subj_col}"
                ml_kind = str(meta.get("holdout_kind") or "technical_split")
                qv = ledger.evaluate_query(
                    qid,
                    actor,
                    spec,
                    float(r0["r2"]),
                    float(r0["pvalue"]),
                    h_r2_top,
                    h_pv_top,
                    store=store,
                    holdout_kind=ml_kind,
                    n_candidates_selected_from=1,
                    parent_bundle_sha256=parent_bundle_sha256,
                )
                headline_m = f"R2 = {float(r0['r2']):.3f}"
                headline_d = f"Bray-Curtis PERMANOVA F = {float(r0['pseudo_f']):.2f} (p = {float(r0['pvalue']):.3g})"
            else:
                if not (fc_disc_p.is_file() or fc_full_p.is_file()):
                    raise ValueError("Saved MetaLoop state is missing feature_counts.parquet")
                disc_df = pd.read_parquet(fc_disc_p if fc_disc_p.is_file() else fc_full_p).set_index("feature_id")
                hold_df = pd.read_parquet(fc_hold_p).set_index("feature_id") if fc_hold_p.is_file() else pd.DataFrame()
                cols_use = [c for c in keep_samps if c in disc_df.columns]
                form_use = eff_meta_design_ovr if (eff_meta_design_ovr and eff_meta_design_ovr.strip()) else "_binary_grp"
                ref_lvl = f"_binary_grp,{vals_b[0]}" if form_use == "_binary_grp" else f"{chosen_col},{vals_b[0]}"
                d_all, _ = run_maaslin3_models(disc_df[cols_use], meta_sub.loc[cols_use], formula=form_use, reference_levels=ref_lvl, max_qval=1.0)
                hold_cols_mat = hold_df.reindex(index=disc_df.index, columns=cols_use, fill_value=0) if not hold_df.empty else pd.DataFrame()
                has_hold_signal = (not hold_cols_mat.empty) and (hold_cols_mat.to_numpy(dtype=float).sum() > 0)
                h_all, _ = (
                    run_maaslin3_models(hold_cols_mat, meta_sub.loc[cols_use], formula=form_use, reference_levels=ref_lvl, max_qval=1.0)
                    if has_hold_signal
                    else (pd.DataFrame(), pd.DataFrame())
                )
                if d_all.empty:
                    a_cols = [c for c in cols_use if meta_sub.loc[c, "_binary_grp"] == vals_a[0]]
                    b_cols = [c for c in cols_use if meta_sub.loc[c, "_binary_grp"] == vals_b[0]]

                    def _mannwhitney_table(mat_in: pd.DataFrame) -> pd.DataFrame:
                        rows_mw = []
                        for fid in mat_in.index:
                            va = mat_in.loc[fid, a_cols].to_numpy(dtype=float)
                            vb = mat_in.loc[fid, b_cols].to_numpy(dtype=float)
                            if float(va.sum() + vb.sum()) <= 0.0:
                                continue
                            ma = float(va.mean()) if len(va) >= 1 else 0.0
                            mb = float(vb.mean()) if len(vb) >= 1 else 0.0
                            lfc = float(np.log2((ma + 0.5) / (mb + 0.5)))
                            _, pv = _sp_stats.mannwhitneyu(va, vb, alternative="two-sided") if (len(va) >= 1 and len(vb) >= 1) else (0.0, 1.0)
                            rows_mw.append(
                                {
                                    "feature": str(fid),
                                    "metadata": chosen_col,
                                    "value": vals_a[0],
                                    "model": "abundance",
                                    "coef": round(lfc, 5),
                                    "pval_individual": float(pv),
                                    "qval_individual": float(pv),
                                }
                            )
                        if not rows_mw:
                            return pd.DataFrame()
                        return pd.DataFrame(rows_mw).sort_values("pval_individual").reset_index(drop=True)

                    d_all = _mannwhitney_table(disc_df[cols_use])
                    h_all = _mannwhitney_table(hold_cols_mat) if has_hold_signal else pd.DataFrame()

                if d_all.empty:
                    table_df = pd.DataFrame(columns=["feature", "metadata", "value", "model", "coef", "pval_individual", "qval_individual"])
                    f_name, m_kind, d_est, d_p, h_est, h_p = "none", "abundance", 0.0, 1.0, 0.0, 1.0
                else:
                    table_df = d_all
                    if hypothesis:
                        hit_r = table_df[table_df["feature"].astype(str) == hypothesis.strip()]
                        top_r = hit_r.iloc[0] if not hit_r.empty else table_df.iloc[0]
                    else:
                        top_r = table_df.iloc[0]
                    f_name = str(top_r["feature"])
                    m_kind = str(top_r.get("model", "abundance"))
                    h_match = (
                        h_all[(h_all["feature"].astype(str) == f_name) & (h_all.get("model", "abundance") == m_kind)]
                        if not h_all.empty
                        else pd.DataFrame()
                    )
                    d_est = float(top_r["coef"])
                    d_p = float(top_r["pval_individual"])
                    if not h_match.empty and np.isfinite(float(h_match.iloc[0]["pval_individual"])):
                        h_est = float(h_match.iloc[0]["coef"])
                        h_p = float(h_match.iloc[0]["pval_individual"])
                    else:
                        h_est = 0.0
                        h_p = 1.0

                qid = f"q{(ledger._query_index + 1):04d}"
                spec = f"meta_assoc({chosen_col}:{vals_a[0]}_vs_{vals_b[0]}:{f_name})"
                ml_kind = str(meta.get("holdout_kind") or "technical_split")
                n_cand_ml = 1 if (hypothesis and str(hypothesis).strip()) else max(1, len(table_df))
                qv = ledger.evaluate_query(
                    qid,
                    actor,
                    spec,
                    d_est,
                    d_p,
                    h_est,
                    h_p,
                    store=store,
                    holdout_kind=ml_kind,
                    n_candidates_selected_from=n_cand_ml,
                    parent_bundle_sha256=parent_bundle_sha256,
                )
                headline_m = f"coef = {d_est:+.3f}"
                headline_d = f"Top feature {f_name[:28]} ({m_kind}, p = {d_p:.3g})"

            Path(out_table).parent.mkdir(parents=True, exist_ok=True)
            table_df.to_csv(out_table, sep="\t", index=False, float_format="%.6g")
            wall_s = round(time.time() - t0, 3)
            out_doc = {
                "tool": "focaloop",
                "command": "query",
                "engine": "metaloop",
                "mode": eff_qmode,
                "contrast": {"field": chosen_col, "a": vals_a, "b": vals_b},
                "effective_design": (
                    eff_meta_design_ovr.strip()
                    if (eff_meta_design_ovr and eff_meta_design_ovr.strip())
                    else f"~{chosen_col}"
                ),
                "new_bytes": 0,
                "network_sockets_blocked": True,
                "wall_seconds": wall_s,
                "holdout_kind": qv.holdout_kind,
                "parent_bundle_sha256": parent_bundle_sha256,
                "lineage_note": LINEAGE_NOTE,
                "verdict": qv.__dict__,
                "wealth_after": qv.alpha_wealth_after,
                "alpha_spent": qv.alpha_allocated,
                "headline_metric": headline_m,
                "headline_detail": headline_d,
            }
            write_json(out_verdict, out_doc)
            if out_report:
                render_query_report(
                    out_report,
                    engine="MetaLoop",
                    contrast_str=f"{chosen_col}: {','.join(vals_a)} vs {','.join(vals_b)}",
                    verdict=out_doc,
                    table_df=table_df,
                )
        else:
            raise ValueError(f"Unsupported engine {engine!r} in warm query")
    finally:
        _restore_network_sockets(sock_guard)

    if out_state_archive:
        pack_state(state_dir, out_state_archive)
    return out_doc


def prebuild_all_native_libs() -> dict[str, str]:
    """Compile and verify all 22 C99/OpenMP binaries and shared libraries across all 6 Focaloop engines."""
    from ._native_cache import verify_safe_artifact
    from .assemblyloop.native import ensure_asm_native_bins
    from .chromatinloop.native import ensure_chromatinloop_bins
    from .malariavar.logan_var import ensure_var_logan_bins
    from .malariavar.native._loader import ensure_shared_lib
    from .metaloop.native import compile_meta_core_lib, compile_meta_depth_stream_bin
    from .runners_expression import prebuild_expressionloop_native_libs
    from .runners_geneloop import prebuild_geneloop_native_libs

    built: dict[str, str] = {}
    built.update(prebuild_expressionloop_native_libs())
    for stem, srcs, hdrs, omp in (
        ("libpla_sieve", ["pla_sieve.c"], ["pla_sieve.h"], True),
        ("libdothash", ["dothash_sketch.c"], None, True),
        ("libisland_pc", ["island_pc_core.c"], None, False),
        ("libust", ["ust_kernel.c"], None, False),
        ("varloop_core", ["varloop_core.c"], None, False),
    ):
        p = ensure_shared_lib(stem, srcs, headers=hdrs, use_openmp=omp)
        verify_safe_artifact(p)
        built[f"malariavar_{stem}"] = str(p)

    v_prep, v_pile = ensure_var_logan_bins()
    verify_safe_artifact(v_prep, require_exec=True)
    verify_safe_artifact(v_pile, require_exec=True)
    built["malariavar_prep_unitigs_filt_adapt"] = str(v_prep)
    built["malariavar_logan_var_pileup"] = str(v_pile)
    built.update(prebuild_geneloop_native_libs())

    for k, p in ensure_asm_native_bins().items():
        verify_safe_artifact(p, require_exec=True)
        built[f"assemblyloop_{k}"] = str(p)

    chrom_bin, hic_bin = ensure_chromatinloop_bins()
    verify_safe_artifact(chrom_bin, require_exec=True)
    verify_safe_artifact(hic_bin, require_exec=True)
    built["chromatinloop_chrom_core"] = str(chrom_bin)

    meta_lib = compile_meta_core_lib()
    meta_bin = compile_meta_depth_stream_bin()
    verify_safe_artifact(meta_lib)
    verify_safe_artifact(meta_bin, require_exec=True)
    built["metaloop_libmeta_core"] = str(meta_lib)
    built["metaloop_meta_depth_stream"] = str(meta_bin)
    return built
