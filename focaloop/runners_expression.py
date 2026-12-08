"""Production Galaxy runner for ExpressionLoop (PanExpr v2.4 adaptive RNA-seq engine)."""

from __future__ import annotations

import csv
from dataclasses import asdict
import gzip
import hashlib
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence
from urllib.parse import urljoin, urlsplit
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__
from .archive import pack_state
from .engine import STATE_META, write_json
from .hooks import HypothesisLedger, partition_biological_holdout
from .panexpr.reports import postprocess_panexpr_report_html
from .reports import render_panexpr_report
from .state import FocaloopStateStore, HYPOTHESIS_LEDGER_SCHEMA

_INSDC_RUN_RE = re.compile(r"^[SED]RR\d+$", re.IGNORECASE)
_READ_EXT_RE = re.compile(r"(\.f(ast)?qsanger(\.gz|\.bz2)?|\.f(ast)?q(\.gz|\.bz2)?|\.gz|\.bz2)+$", re.IGNORECASE)
_EXPLICIT_R_MATE_RE = re.compile(r"^(.+?)(?:[._])R([12])$", re.IGNORECASE)
_AGGRESSIVE_ERR_RE = re.compile(r"(error|exception)\s*:", re.IGNORECASE)


def _log(msg: str) -> None:
    # Avoid tripping Galaxy detect_errors="aggressive" on non-fatal tournament probe messages.
    safe_msg = _AGGRESSIVE_ERR_RE.sub(r"\1 -", str(msg))
    print(f"[focaloop-expressionloop] {safe_msg}", file=sys.stderr, flush=True)


def _sanitize_leading_dash(val: str) -> str:
    """Normalize leading '-' on sample/read IDs so CLI parsers and aligners never see option flags (L94)."""
    s = str(val or "").strip()
    if s.startswith("-"):
        return "_" + s[1:]
    return s


def _sniff_annotation_ext(path: Path) -> str:
    """Detect GFF3 vs GTF by content (works even when Galaxy stages files as dataset_*.dat)."""
    try:
        with open(path, "rb") as fh:
            magic = fh.read(2)
        opener = gzip.open if magic == b"\x1f\x8b" else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as tf:
            for _ in range(200):
                ln = tf.readline()
                if not ln:
                    break
                s = ln.strip()
                if not s:
                    continue
                if s.startswith("##gff-version 3"):
                    return ".gff3"
                if s.startswith("#"):
                    continue
                parts = s.split("\t")
                if len(parts) >= 9:
                    attr = parts[8]
                    if ("ID=" in attr or "Parent=" in attr) and 'gene_id "' not in attr:
                        return ".gff3"
                    return ".gtf"
    except OSError:
        pass
    return ".gff3" if str(path).endswith((".gff", ".gff3", ".gff.gz", ".gff3.gz")) else ".gtf"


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
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src_p.resolve(), dst)
    return dst


_STRUCTURAL_NCRNA_BIOTYPES = frozenset({
    "trna", "rrna", "snrna", "snorna", "tmrna", "srp_rna", "rnase_p_rna",
    "mt_trna", "mt_rrna", "5s_rrna", "5_8s_rrna", "5.8s_rrna",
    "12s_rrna", "16s_rrna", "18s_rrna", "23s_rrna", "28s_rrna",
    "ssu_rrna", "lsu_rrna", "ribosomal_rna", "transfer_rna",
    "rrna_pseudogene", "trna_pseudogene",
})


def _detect_organism_mode(gtf_path: Path, requested: str) -> str:
    if requested in ("eukaryotic", "prokaryotic"):
        return requested
    from .panexpr.catalog import _extract_biotype, _strip_feature_prefix, iter_features

    id_to_parents: dict[str, list[str]] = {}
    id_to_biotype: dict[str, str] = {}
    gene_level_ids: set[str] = set()
    feats = []
    for i, feat in enumerate(iter_features(gtf_path)):
        if i > 250_000:
            break
        feats.append(feat)
        fid = feat.attrs.get("ID")
        if fid:
            parents = [p.strip() for p in (feat.attrs.get("Parent") or "").split(",") if p.strip()]
            if parents:
                id_to_parents[fid] = parents
            bt = _extract_biotype(feat.attrs, feat.ftype, parent_biotype="")
            if bt:
                id_to_biotype[fid] = bt
            if feat.ftype in ("gene", "pseudogene", "ncRNA_gene", "protein_coding_gene"):
                gene_level_ids.add(fid)

    def _resolve_gene_and_bt(feat) -> tuple[str, str]:
        bt = _extract_biotype(feat.attrs, feat.ftype, parent_biotype="")
        if feat.attrs.get("gene_id"):
            gid = _strip_feature_prefix(feat.attrs["gene_id"].strip())
            if (not bt or bt == "protein_coding") and feat.attrs["gene_id"].strip() in id_to_biotype:
                bt = id_to_biotype[feat.attrs["gene_id"].strip()]
            return gid, bt
        parents = [p.strip() for p in (feat.attrs.get("Parent") or "").split(",") if p.strip()]
        if not parents:
            raw_id = feat.attrs.get("ID") or feat.attrs.get("locus_tag") or ""
            return _strip_feature_prefix(raw_id), bt
        cur = parents[0]
        seen: set[str] = set()
        while cur in id_to_parents and cur not in gene_level_ids and cur not in seen:
            if (not bt or bt == "protein_coding") and cur in id_to_biotype and id_to_biotype[cur] != "protein_coding":
                bt = id_to_biotype[cur]
            seen.add(cur)
            nxt = id_to_parents[cur]
            if not nxt:
                break
            cur = nxt[0]
        if (not bt or bt == "protein_coding") and cur in id_to_biotype:
            g_bt = id_to_biotype[cur]
            if "pseudo" in g_bt.lower() or g_bt != "protein_coding":
                bt = g_bt
        return _strip_feature_prefix(cur), bt

    cds_ivs_by_gene: dict[str, set[tuple[int, int]]] = {}
    exon_ivs_by_nonstruct_gene: dict[str, set[tuple[int, int]]] = {}
    for feat in feats:
        if feat.ftype == "CDS":
            gid, bt = _resolve_gene_and_bt(feat)
            if "pseudo" in bt.lower():
                continue
            key = gid or f"__cds_{feat.contig}_{feat.start}_{feat.end}"
            cds_ivs_by_gene.setdefault(key, set()).add((feat.start, feat.end))
        elif feat.ftype == "exon":
            gid, bt = _resolve_gene_and_bt(feat)
            bt_low = bt.lower()
            if bt_low in _STRUCTURAL_NCRNA_BIOTYPES or "pseudo" in bt_low:
                continue
            key = gid or feat.attrs.get("transcript_id") or f"__ex_{feat.contig}_{feat.start}_{feat.end}"
            exon_ivs_by_nonstruct_gene.setdefault(key, set()).add((feat.start, feat.end))

    def _has_real_intron(ivs: set[tuple[int, int]]) -> bool:
        if len(ivs) < 2:
            return False
        s_ivs = sorted(ivs)
        for idx_iv in range(len(s_ivs) - 1):
            if s_ivs[idx_iv + 1][0] - s_ivs[idx_iv][1] - 1 >= 10:
                return True
        return False

    if cds_ivs_by_gene:
        n_spliced_cds = sum(1 for ivs in cds_ivs_by_gene.values() if _has_real_intron(ivs))
        multi_exon_cds_frac = float(n_spliced_cds) / float(len(cds_ivs_by_gene))
        return "eukaryotic" if multi_exon_cds_frac >= 0.01 else "prokaryotic"

    if exon_ivs_by_nonstruct_gene:
        n_spliced_ex = sum(1 for ivs in exon_ivs_by_nonstruct_gene.values() if _has_real_intron(ivs))
        multi_exon_ex_frac = float(n_spliced_ex) / float(len(exon_ivs_by_nonstruct_gene))
        return "eukaryotic" if multi_exon_ex_frac >= 0.01 else "prokaryotic"

    return "prokaryotic"


_SAMPLE_COL_CANDS = ("sample_id", "sample", "sample_alias", "element_identifier", "Sample")
_COND_COL_CANDS = ("condition", "group", "Condition", "Group")
_RESERVED_MANIFEST_COLS = frozenset(
    {
        "sample_id",
        "sample",
        "sample_alias",
        "element_identifier",
        "run_or_url",
        "run_accession",
        "accession",
        "source",
        "fastq_1",
        "fastq_2",
        "url",
        "mate2_url",
        "mate2",
        "layout",
        "library_layout",
        "strategy",
        "library_strategy",
        "read_count",
        "spots",
        "n_reads",
        "run_id",
        "fastq_ftp",
        "fastq_bytes",
        "fastq_md5",
    }
)
_COMMON_FACTOR_COLS = (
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
    "timepoint",
    "diet",
    "dose",
    "tissue",
    "cell_type",
)
_BASELINE_LEVEL_EXACT = frozenset(
    {
        "control",
        "ctrl",
        "ctl",
        "wt",
        "wildtype",
        "wild_type",
        "wild-type",
        "normal",
        "untreated",
        "uninfected",
        "unstimulated",
        "uninduced",
        "mock",
        "vehicle",
        "dmso",
        "pbs",
        "saline",
        "water",
        "sham",
        "placebo",
        "baseline",
        "pre",
        "healthy",
        "naive",
        "parental",
        "ref",
        "reference",
        "neg",
        "negative",
        "0h",
        "t0",
        "day0",
        "d0",
    }
)
_BASELINE_LEVEL_PREFIXES = (
    "ctrl",
    "control",
    "wt_",
    "wt-",
    "wildtype",
    "untreat",
    "uninfect",
    "unstim",
    "mock",
    "veh",
    "norm",
    "base",
    "healthy",
    "sham",
    "placebo",
)
_COV_TOKEN_RE = re.compile(r"^(?:C\(\s*[A-Za-z0-9_.-]+\s*\)|[A-Za-z0-9_.-]+)$")


def _is_baseline_like_level(lvl: str) -> bool:
    norm = str(lvl or "").strip().lower().strip("_- ")
    if not norm:
        return False
    if norm in _BASELINE_LEVEL_EXACT:
        return True
    return any(norm.startswith(pref) for pref in _BASELINE_LEVEL_PREFIXES)


def _read_manifest_table_with_factor(
    manifest_path: str | Path,
    *,
    factor_hint: str = "",
) -> tuple[list[dict[str, str]], str]:
    text = Path(manifest_path).read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{manifest_path}: manifest is empty")
    delim = "\t" if "\t" in lines[0] else ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
    fieldnames = [(fn or "").strip() for fn in (reader.fieldnames or []) if (fn or "").strip()]
    lower_to_actual = {fn.lower(): fn for fn in fieldnames}
    if not any(c.lower() in lower_to_actual for c in _SAMPLE_COL_CANDS):
        raise ValueError(
            f"{manifest_path}: manifest header is missing a sample identifier column "
            f"(expected one of {list(_SAMPLE_COL_CANDS)}, got {fieldnames})"
        )

    chosen_factor_col = ""
    hint_clean = str(factor_hint or "").strip()
    if hint_clean and hint_clean.lower() != "auto" and hint_clean.lower() in lower_to_actual:
        chosen_factor_col = lower_to_actual[hint_clean.lower()]
    else:
        for cand in _COND_COL_CANDS:
            if cand.lower() in lower_to_actual:
                chosen_factor_col = lower_to_actual[cand.lower()]
                break
        if not chosen_factor_col:
            non_reserved = [fn for fn in fieldnames if fn.lower() not in _RESERVED_MANIFEST_COLS]
            for common_c in _COMMON_FACTOR_COLS:
                match_fn = next((fn for fn in non_reserved if fn.lower() == common_c), "")
                if match_fn:
                    chosen_factor_col = match_fn
                    break
            if not chosen_factor_col and len(non_reserved) == 1:
                chosen_factor_col = non_reserved[0]

    if not chosen_factor_col:
        raise ValueError(
            f"{manifest_path}: manifest header is missing a condition/group column "
            f"(expected one of {list(_COND_COL_CANDS)}, got {fieldnames})"
        )

    cond_cands = tuple(dict.fromkeys([chosen_factor_col, *_COND_COL_CANDS]))
    rows: list[dict[str, str]] = []
    for row_num, raw_row in enumerate(reader, start=1):
        clean_row = {(k or "").strip(): (v or "").strip() for k, v in raw_row.items() if (k or "").strip()}
        if not any(clean_row.values()):
            continue
        sid = _pick_col(clean_row, _SAMPLE_COL_CANDS, "")
        cnd = _pick_col(clean_row, cond_cands, "")
        if not sid:
            raise ValueError(f"{manifest_path}: row {row_num} has an empty sample_id cell")
        if not cnd:
            raise ValueError(f"{manifest_path}: row {row_num} ({sid!r}) has an empty {chosen_factor_col}/condition cell")
        if "condition" not in clean_row and "Condition" not in clean_row:
            clean_row["condition"] = cnd
        rows.append(clean_row)
    if not rows:
        raise ValueError(f"{manifest_path}: manifest has header but zero sample rows")
    return rows, chosen_factor_col


def _read_manifest_table(manifest_path: str | Path, *, factor_hint: str = "") -> list[dict[str, str]]:
    rows, _ = _read_manifest_table_with_factor(manifest_path, factor_hint=factor_hint)
    return rows


def _pick_col(row: dict[str, str], candidates: Sequence[str], default: str = "") -> str:
    lower_map = {k.lower(): v for k, v in row.items()}
    for c in candidates:
        if c in row and row[c]:
            return row[c]
        if c.lower() in lower_map and lower_map[c.lower()]:
            return lower_map[c.lower()]
    return default


def parse_expression_contrast(contrast: str, default_factor: str = "condition") -> list[str]:
    text = contrast.strip()
    if text.lower() == "auto":
        return [default_factor, "auto", "auto"]
    if "=" in text and ":" in text:
        fac, rest = text.split("=", 1)
        a, b = rest.split(":", 1)
        return [fac.strip(), a.strip(), b.strip()]
    parts = text.split(":")
    if len(parts) == 3:
        return [p.strip() for p in parts]
    if len(parts) == 2:
        if parts[1].strip().lower() == "auto":
            return [parts[0].strip() or default_factor, "auto", "auto"]
        return [default_factor, parts[0].strip(), parts[1].strip()]
    if "_vs_" in text:
        a, b = text.split("_vs_", 1)
        return [default_factor, a.strip(), b.strip()]
    raise ValueError(
        f"Invalid contrast {contrast!r} - expected 'auto', '<column>:auto', 'condition:treated:control', or 'treated:control'"
    )


def resolve_consumer_contrast_and_design(
    sample_meta_df: pd.DataFrame,
    manifest: Any,
    contrast: str,
    design: str = "~condition",
    covariates: Sequence[str] | str | None = None,
) -> tuple[list[str], str]:
    """Resolve 'auto' / '<col>:auto' contrasts and optional human covariate lists into [fac, lvl_a, lvl_b] and '~...'."""
    inferred_col = str(sample_meta_df.attrs.get("inferred_factor_col") or "").strip()
    raw_c = str(contrast or "").strip() or "auto"
    default_fac = inferred_col if (inferred_col and inferred_col in sample_meta_df.columns) else "condition"
    contrast_list = parse_expression_contrast(raw_c, default_factor=default_fac)
    fac, lvl_a, lvl_b = contrast_list

    lower_col_map = {str(c).lower(): str(c) for c in sample_meta_df.columns}
    if fac not in sample_meta_df.columns and fac.lower() in lower_col_map:
        fac = lower_col_map[fac.lower()]

    if lvl_a.lower() in ("auto", "") or lvl_b.lower() in ("auto", ""):
        if fac not in sample_meta_df.columns:
            raise ValueError(
                f"Grouping column {fac!r} was not found in sample sheet columns: {list(sample_meta_df.columns)}"
            )
        rna_sids = {r.sample for r in manifest.rna_runs}
        rna_sub = sample_meta_df[sample_meta_df["sample"].isin(rna_sids)] if rna_sids else sample_meta_df
        unique_lvls = list(
            dict.fromkeys(str(v).strip() for v in rna_sub[fac].astype(str).tolist() if str(v).strip())
        )
        if len(unique_lvls) != 2:
            raise ValueError(
                f"Auto-detect comparison requires 2 experimental groups in column {fac!r}, "
                f"but found {len(unique_lvls)} ({sorted(unique_lvls)}). "
                "Specify the exact Test and Control groups to compare."
            )
        if lvl_a.lower() not in ("auto", "") and lvl_b.lower() in ("auto", ""):
            if lvl_a not in unique_lvls:
                raise ValueError(f"Test group {lvl_a!r} not found in column {fac!r}: {sorted(unique_lvls)}")
            lvl_b = next(x for x in unique_lvls if x != lvl_a)
        elif lvl_b.lower() not in ("auto", "") and lvl_a.lower() in ("auto", ""):
            if lvl_b not in unique_lvls:
                raise ValueError(f"Control group {lvl_b!r} not found in column {fac!r}: {sorted(unique_lvls)}")
            lvl_a = next(x for x in unique_lvls if x != lvl_b)
        else:
            l0, l1 = unique_lvls[0], unique_lvls[1]
            b0, b1 = _is_baseline_like_level(l0), _is_baseline_like_level(l1)
            if b0 and not b1:
                lvl_a, lvl_b = l1, l0
            elif b1 and not b0:
                lvl_a, lvl_b = l0, l1
            else:
                lvl_a, lvl_b = l0, l1
        _log(
            f"Auto-selected comparison: {fac}:{lvl_a}:{lvl_b} "
            f"(positive log2FoldChange means higher expression in {lvl_a!r} relative to {lvl_b!r})"
        )

    resolved_contrast = [fac, lvl_a, lvl_b]

    cov_tokens: list[str] = []
    if covariates:
        raw_items = [covariates] if isinstance(covariates, str) else list(covariates)
        for item in raw_items:
            cleaned = str(item or "").strip()
            if cleaned.startswith("~"):
                cleaned = cleaned[1:].strip()
            for part in re.split(r"[,+]+|\s+", cleaned):
                tok = part.strip()
                if not tok:
                    continue
                if not _COV_TOKEN_RE.match(tok):
                    raise ValueError(
                        f"Invalid covariate column {tok!r} - enter sample sheet column names such as 'batch' or 'C(batch)'."
                    )
                inner = tok[2:-1].strip() if (tok.startswith("C(") and tok.endswith(")")) else tok
                if inner not in sample_meta_df.columns and inner.lower() in lower_col_map:
                    mapped_inner = lower_col_map[inner.lower()]
                    tok = f"C({mapped_inner})" if (tok.startswith("C(") and tok.endswith(")")) else mapped_inner
                    inner = mapped_inner
                if inner == fac:
                    continue
                if tok not in cov_tokens:
                    cov_tokens.append(tok)

    raw_design = str(design or "~condition").strip()
    if cov_tokens:
        resolved_design = "~" + " + ".join([*cov_tokens, fac])
    elif raw_design in ("", "~condition") and fac != "condition":
        resolved_design = f"~{fac}"
    elif not raw_design.startswith("~"):
        resolved_design = "~" + raw_design
    else:
        resolved_design = raw_design

    return resolved_contrast, resolved_design


def _parse_followup_contrasts(raw: Sequence[str] | str | None) -> list[list[str]]:
    if not raw:
        return []
    tokens: list[str] = []
    if isinstance(raw, str):
        for part in re.split(r"[,;\s]+", raw.strip()):
            if part:
                tokens.append(part)
    else:
        for item in raw:
            for part in re.split(r"[,;\s]+", str(item).strip()):
                if part:
                    tokens.append(part)
    return [parse_expression_contrast(tok) for tok in tokens]


def _ipv4_session():
    import requests
    from urllib3.util import connection as _conn

    _conn.allowed_gai_family = lambda: socket.AF_INET  # type: ignore[assignment]
    s = requests.Session()
    s.headers["User-Agent"] = f"focaloop/{__version__}"
    return s


_SENSITIVE_LOCAL_PREFIXES = (
    "/etc", "/proc", "/sys", "/dev", "/root", "/boot", "/var/run", "/run/secrets",
)

_PUBLIC_ARCHIVE_DOMAIN_SUFFIXES = (
    "ebi.ac.uk",
    "ncbi.nlm.nih.gov",
    "nih.gov",
    "googleapis.com",
    "storage.googleapis.com",
    "ucsc.edu",
    "ensembl.org",
    "galaxyproject.org",
    "github.com",
    "githubusercontent.com",
    "zenodo.org",
    "osf.io",
    "figshare.com",
    "malariagen.net",
    "sanger.ac.uk",
)

_S3_AWS_HOST_RE = re.compile(
    r"^(?:[a-z0-9][a-z0-9.-]*\.)?s3(?:-(?:accelerate(?:\.dualstack)?|[a-z0-9-]+)|(?:\.dualstack)?(?:\.[a-z0-9-]+)?)?\.amazonaws\.com$"
)


def _is_allowed_s3_amazonaws_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    if not h.endswith(".amazonaws.com"):
        return False
    if "s3-website" in h or "compute" in h or h.startswith("ec2"):
        return False
    return bool(_S3_AWS_HOST_RE.match(h))


def _host_matches_archive_allowlist(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    if _is_allowed_s3_amazonaws_host(h):
        return True
    extra = os.environ.get("FOCALOOP_ALLOWED_REMOTE_DOMAINS", "").strip()
    suffixes = list(_PUBLIC_ARCHIVE_DOMAIN_SUFFIXES)
    if extra:
        suffixes.extend(s.strip().lower().lstrip(".") for s in extra.split(",") if s.strip())
    for suf in suffixes:
        if h == suf or h.endswith("." + suf):
            return True
    return False


def _validate_ip_address(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    host: str,
    sample_id: str,
    field_name: str,
    disallow_loopback: bool,
    allow_private: bool,
) -> None:
    if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified or ip_obj.is_reserved:
        raise ValueError(
            f"Sample {sample_id!r} - link-local or non-routable IP {ip_obj} ({host!r}) in manifest {field_name} is disallowed"
        )
    if ip_obj.is_loopback:
        if disallow_loopback:
            raise ValueError(
                f"Sample {sample_id!r} - loopback IP {ip_obj} ({host!r}) in manifest {field_name} is disallowed"
            )
        return
    if ip_obj.is_private and not allow_private:
        raise ValueError(
            f"Sample {sample_id!r} - private network IP {ip_obj} ({host!r}) in manifest {field_name} is disallowed"
        )


def _check_remote_url_ssrf(
    url: str,
    *,
    sample_id: str = "",
    field_name: str = "url",
    disallow_loopback: bool = False,
    allow_private: bool = False,
    strict_allowlist: bool | None = None,
) -> str:
    clean_url = url.strip()
    strict_mode = disallow_loopback if strict_allowlist is None else bool(strict_allowlist)
    parts = urlsplit(clean_url)
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https", "ftp"):
        raise ValueError(
            f"Sample {sample_id!r} - unsupported URI scheme {scheme!r} in manifest {field_name} (expected https, http, or ftp)"
        )
    host = (parts.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError(f"Sample {sample_id!r} - URL {url!r} in manifest {field_name} has no hostname")
    if host in ("metadata.google.internal", "metadata", "instance-data") or host.endswith(".internal"):
        raise ValueError(f"Sample {sample_id!r} - cloud/internal metadata host {host!r} in manifest {field_name} is disallowed")
    if host == "localhost" or host.endswith(".localhost"):
        if disallow_loopback:
            raise ValueError(f"Sample {sample_id!r} - loopback host {host!r} in manifest {field_name} is disallowed")
        return clean_url
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        _validate_ip_address(
            ip_obj,
            host=host,
            sample_id=sample_id,
            field_name=field_name,
            disallow_loopback=disallow_loopback,
            allow_private=allow_private,
        )
        if strict_mode and not allow_private:
            raise ValueError(
                f"Sample {sample_id!r} - raw IP literal {host!r} in manifest {field_name} is disallowed in strict mode (use an archive domain)"
            )
        return clean_url

    # Enforce public genomic archive domain allowlist when running in strict/Galaxy mode
    allow_any_https = os.environ.get("FOCALOOP_ALLOW_ANY_PUBLIC_HTTPS", "0").strip() == "1"
    if strict_mode and not allow_private and not allow_any_https:
        if not _host_matches_archive_allowlist(host):
            raise ValueError(
                f"Sample {sample_id!r} - remote host {host!r} in manifest {field_name} is not in the public genomic archive allowlist"
            )

    # Resolve DNS when online to reject internal hostnames / DNS rebinding into private or loopback space
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        # Offline / unresolvable external host: fail if non-allowlisted, otherwise defer network error to HTTP client
        if not _host_matches_archive_allowlist(host) and not allow_private:
            raise ValueError(
                f"Sample {sample_id!r} - unresolvable non-archive host {host!r} in manifest {field_name} is disallowed"
            ) from None
        return clean_url

    for _fam, _socktype, _proto, _canon, sockaddr in infos:
        addr_str = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(addr_str)
        except ValueError:
            continue
        _validate_ip_address(
            resolved_ip,
            host=host,
            sample_id=sample_id,
            field_name=field_name,
            disallow_loopback=disallow_loopback,
            allow_private=allow_private,
        )
    return clean_url


_HTTP_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _request_ssrf_safe(
    session: Any,
    method: str,
    url: str,
    *,
    max_redirects: int = 5,
    disallow_loopback: bool = False,
    allow_private: bool = False,
    strict_allowlist: bool | None = None,
    sample_id: str = "",
    field_name: str = "url",
    **kwargs: Any,
) -> Any:
    """Execute an HTTP request without automatic redirects, validating every hop via ``_check_remote_url_ssrf``."""
    cur_url = str(url).strip()
    cur_method = method.upper()
    init_netloc = (urlsplit(cur_url).netloc or "").strip().lower()
    force_no_loopback = bool(disallow_loopback or os.environ.get("FOCALOOP_DISALLOW_LOOPBACK", "").strip() == "1")
    eff_strict = force_no_loopback if strict_allowlist is None else bool(strict_allowlist)
    kwargs_no_redir = dict(kwargs)
    kwargs_no_redir["allow_redirects"] = False

    for hop in range(max_redirects + 1):
        if hop > 0:
            kwargs_no_redir.pop("params", None)
        cur_netloc = (urlsplit(cur_url).netloc or "").strip().lower()
        hop_no_loopback = force_no_loopback or (hop > 0 and cur_netloc != init_netloc)
        _check_remote_url_ssrf(
            cur_url,
            sample_id=sample_id,
            field_name=field_name,
            disallow_loopback=hop_no_loopback,
            allow_private=(allow_private and hop == 0),
            strict_allowlist=eff_strict,
        )
        fn = getattr(session, cur_method.lower())
        try:
            resp = fn(cur_url, **kwargs_no_redir)
        except TypeError:
            resp = fn(cur_url, **kwargs)
        code = int(getattr(resp, "status_code", 200))
        if code in _HTTP_REDIRECT_STATUSES:
            headers = getattr(resp, "headers", None) or {}
            loc = str(headers.get("Location") or headers.get("location") or "").strip()
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                close_fn()
            if not loc:
                raise RuntimeError(f"HTTP {code} redirect without Location header for {cur_url}")
            if hop >= max_redirects:
                raise ValueError(f"Exceeded maximum HTTP redirects ({max_redirects}) for {url}")
            cur_url = urljoin(cur_url, loc)
            if code == 303 and cur_method not in ("GET", "HEAD"):
                cur_method = "GET"
            continue
        return resp
    raise ValueError(f"Exceeded maximum HTTP redirects ({max_redirects}) for {url}")


def _is_sensitive_local_path(raw_path: str) -> bool:
    cand_strs = [str(Path(raw_path))]
    try:
        cand_strs.append(str(Path(raw_path).resolve()))
    except OSError:
        pass
    for cs in cand_strs:
        for pref in _SENSITIVE_LOCAL_PREFIXES:
            if cs == pref or cs.startswith(pref + "/"):
                return True
    return False


def _assert_manifest_uri_allowed(
    uri: str,
    sample_id: str,
    field_name: str,
    *,
    disallow_local: bool,
    allow_local: bool,
    has_history_match: bool = False,
) -> None:
    if not uri or has_history_match:
        return
    u_strip = uri.strip()
    if u_strip.lower().startswith("file:"):
        raise ValueError(
            f"Sample {sample_id!r} - file:// URI in manifest {field_name} is disallowed"
        )
    if "://" in u_strip:
        for sub_u in (x.strip() for x in u_strip.split(";") if x.strip()):
            _check_remote_url_ssrf(
                sub_u,
                sample_id=sample_id,
                field_name=field_name,
                disallow_loopback=disallow_local,
                allow_private=(allow_local and not disallow_local),
            )
        return
    accs = [a.strip() for a in re.split(r"[;,]", u_strip) if a.strip()]
    if accs and all(_INSDC_RUN_RE.match(a) for a in accs):
        return
    if disallow_local and not allow_local:
        raise ValueError(
            f"Sample {sample_id!r} - local filesystem path in manifest {field_name} is disallowed "
            "(pass --allow-local-manifest-paths on CLI or supply Galaxy History datasets)"
        )
    if not allow_local and _is_sensitive_local_path(u_strip):
        raise ValueError(
            f"Sample {sample_id!r} - sensitive system path {u_strip!r} in manifest {field_name} is disallowed"
        )


def _probe_xsra_first_spot(acc: str, timeout: float = 30.0) -> str:
    """Probe the first SRA spot via xsra to determine genuine SE vs PE layout when ENA metadata fails."""
    xsra_bin = shutil.which("xsra")
    if not xsra_bin:
        raise RuntimeError(
            f"ENA metadata lookup failed for {acc} and xsra is not installed to probe SE vs PE layout - "
            "specify a layout column in the manifest or retry when ENA is reachable"
        )
    cmd = [xsra_bin, "dump", acc, "-Q", "-P", "https", "-t", "-T", "1", "-f", "q", "-l", "1"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except Exception as exc:
        raise RuntimeError(
            f"ENA metadata lookup failed for {acc} and xsra spot probe timed out or failed ({exc})"
        ) from exc
    if res.returncode != 0:
        err_snip = (res.stderr or "").strip()[:200]
        raise RuntimeError(
            f"ENA metadata lookup failed for {acc} and xsra spot probe exited with code {res.returncode} ({err_snip})"
        )
    non_empty = [ln for ln in (res.stdout or "").splitlines() if ln.strip()]
    n_recs = len(non_empty) // 4
    if n_recs == 2:
        return "PE"
    if n_recs == 1:
        return "SE"
    raise RuntimeError(
        f"ENA metadata lookup failed for {acc} and xsra spot probe returned {n_recs} biological reads for spot 1 "
        "(cannot determine SE vs PE layout)"
    )


def _head_content_length(
    url: str,
    timeout: float = 45.0,
    retries: int = 3,
    *,
    disallow_loopback: bool = False,
    allow_private: bool = False,
) -> int:
    """Resolve remote archive byte length strictly from HTTP 200 Content-Length or HTTP 206 Content-Range (L11)."""
    _check_remote_url_ssrf(
        url,
        disallow_loopback=disallow_loopback,
        allow_private=allow_private,
    )
    s = _ipv4_session()
    retry_base = float(os.environ.get("FOCALOOP_HEAD_RETRY_BASE_S", "1.0"))
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            r_head = _request_ssrf_safe(
                s,
                "HEAD",
                url,
                disallow_loopback=disallow_loopback,
                allow_private=allow_private,
                timeout=timeout,
            )
            if r_head.status_code in (401, 403, 404, 410):
                r_head.raise_for_status()
            if r_head.status_code == 200:
                cl = (r_head.headers.get("Content-Length") or "").strip()
                if cl.isdigit() and int(cl) > 0:
                    return int(cl)
            elif r_head.status_code in (429, 500, 502, 503, 504):
                r_head.raise_for_status()

            r_get = _request_ssrf_safe(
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
                if r_get.status_code >= 400:
                    r_get.raise_for_status()
                if r_get.status_code == 206:
                    cr = (r_get.headers.get("Content-Range") or "").strip()
                    if "/" in cr:
                        tot = cr.rsplit("/", 1)[-1].strip()
                        if tot.isdigit() and int(tot) > 0:
                            return int(tot)
                    raise RuntimeError(
                        f"HTTP 206 response for {url} lacked a valid total size in Content-Range ({cr!r})"
                    )
                if r_get.status_code == 200:
                    cl_get = (r_get.headers.get("Content-Length") or "").strip()
                    if cl_get.isdigit() and int(cl_get) > 0:
                        return int(cl_get)
                raise RuntimeError(
                    f"Unexpected HTTP {r_get.status_code} without usable byte length for {url}"
                )
            finally:
                r_get.close()
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            last_err = exc
            resp = getattr(exc, "response", None)
            code = getattr(resp, "status_code", None)
            if code in (401, 403, 404, 410):
                raise
            if attempt + 1 < max(1, retries):
                if retry_base > 0:
                    time.sleep(retry_base * (attempt + 1))
                continue
    if last_err is not None:
        raise RuntimeError(f"Could not determine remote byte length for {url}: {last_err}") from last_err
    raise RuntimeError(f"Could not determine remote byte length for {url}")


def _strip_ext_only(raw_id: str) -> str:
    return _READ_EXT_RE.sub("", _sanitize_leading_dash(raw_id))


def _ena_row_to_meta(erow: dict[str, str], files_len: int, files_bytes: int, read_count: int) -> dict[str, Any]:
    layout_raw = str(erow.get("library_layout") or "").strip().upper()
    is_pe = ("PAIRED" in layout_raw) or (layout_raw == "PE") or (files_len == 2)
    mates = 2 if is_pe else 1
    bc_raw = str(erow.get("base_count") or "0").strip()
    base_count = int(bc_raw) if bc_raw.isdigit() else 0
    swm_raw = str(erow.get("spots_with_mates") or "").strip()
    swm = int(swm_raw) if swm_raw.isdigit() else (int(read_count) if is_pe else 0)
    has_bc = read_count > 0 and base_count > 0
    if has_bc:
        denom_mates = (read_count + swm) if (is_pe and 0 < swm <= read_count) else (read_count * mates)
        rlen = max(31.0, float(base_count) / float(max(1, denom_mates)))
        kpf = max(2.0, float(mates) * max(1.0, rlen - 30.0))
    else:
        rlen = 100.0
        kpf = float(mates * 70.0)
    meta_out: dict[str, Any] = {
        "read_count": int(read_count),
        "base_count": int(base_count),
        "has_base_count": bool(has_bc),
        "fastq_bytes": int(files_bytes),
        "layout": "PE" if is_pe else "SE",
        "mates": mates,
        "read_len": round(rlen, 2),
        "kmers_per_frag": round(kpf, 2),
    }
    if swm_raw.isdigit():
        meta_out["spots_with_mates"] = int(swm)
    return meta_out


def _parse_explicit_layout(raw_layout: str) -> str | None:
    lu = str(raw_layout or "").strip().upper()
    if lu in ("PE", "PAIRED", "PAIRED-END", "PAIRED_END"):
        return "PE"
    if lu in ("SE", "SINGLE", "SINGLE-END", "SINGLE_END"):
        return "SE"
    return None


def resolve_expression_manifest(
    manifest_path: str | Path,
    reads: Sequence[str] | None = None,
    reads_r1: Sequence[str] | None = None,
    reads_r2: Sequence[str] | None = None,
    read_ids: Sequence[str] | None = None,
    *,
    factor_hint: str = "",
    disallow_local_manifest_paths: bool = False,
    allow_local_manifest_paths: bool = False,
) -> tuple[Any, pd.DataFrame, bool]:
    """Resolve sample sheet + optional Galaxy History FASTQs (SE or paired collection) into StudyManifest."""
    from .panexpr.manifest import FastqFile, Run, StudyManifest, fetch_ena_filereport

    eff_disallow = bool(disallow_local_manifest_paths)
    eff_allow = bool(allow_local_manifest_paths) or (
        not eff_disallow and os.environ.get("FOCALOOP_ALLOW_LOCAL_MANIFEST_PATHS", "").strip() == "1"
    )

    rows, inferred_factor_col = _read_manifest_table_with_factor(manifest_path, factor_hint=factor_hint)

    paired_map: dict[str, list[tuple[Path, Path]]] = {}
    if reads_r1 or reads_r2:
        if not (reads_r1 and reads_r2) or len(reads_r1) != len(reads_r2):
            raise ValueError("Paired History inputs require equal-length --reads-r1 and --reads-r2 lists")
        if read_ids is not None and len(read_ids) != len(reads_r1):
            raise ValueError(
                f"Length mismatch between --read-ids ({len(read_ids)}) and --reads-r1 ({len(reads_r1)})"
            )
        ids = (
            [_sanitize_leading_dash(x) for x in read_ids]
            if read_ids is not None
            else [_strip_ext_only(Path(p).name) for p in reads_r1]
        )
        for rid, p1_raw, p2_raw in zip(ids, reads_r1, reads_r2):
            p1 = Path(p1_raw).resolve()
            p2 = Path(p2_raw).resolve()
            pair_t = (p1, p2)
            for key_cand in dict.fromkeys(
                [rid, _strip_ext_only(rid)]
                + ([rid.split("__", 1)[1], _strip_ext_only(rid.split("__", 1)[1])] if "__" in rid else [])
            ):
                if key_cand:
                    lst = paired_map.setdefault(key_cand, [])
                    if pair_t not in lst:
                        lst.append(pair_t)

    # Single-end / flat History dataset map: exact, extension-stripped, or group__sample keys (never strip _1/_2! #3)
    local_map: dict[str, list[Path]] = {}
    explicit_r_mates: dict[str, dict[str, Path]] = {}
    if reads:
        if read_ids is not None and len(read_ids) != len(reads):
            raise ValueError(
                f"Length mismatch between --read-ids ({len(read_ids)}) and --reads ({len(reads)})"
            )
        ids = (
            [_sanitize_leading_dash(x) for x in read_ids]
            if read_ids is not None
            else [_sanitize_leading_dash(Path(r).name) for r in reads]
        )
        for rid, rpath in zip(ids, reads):
            resolved = Path(rpath).resolve()
            no_ext = _strip_ext_only(rid)
            for key_cand in dict.fromkeys(
                [rid, no_ext]
                + ([rid.split("__", 1)[1], _strip_ext_only(rid.split("__", 1)[1])] if "__" in rid else [])
            ):
                if key_cand:
                    lst = local_map.setdefault(key_cand, [])
                    if resolved not in lst:
                        lst.append(resolved)
            m_rmate = _EXPLICIT_R_MATE_RE.match(no_ext)
            if m_rmate:
                stem, mate_num = m_rmate.group(1), m_rmate.group(2)
                explicit_r_mates.setdefault(stem, {})[mate_num] = resolved
                if "__" in stem:
                    bare_stem = stem.split("__", 1)[1]
                    if bare_stem:
                        explicit_r_mates.setdefault(bare_stem, {}).setdefault(mate_num, resolved)
        # Only register <stem> when BOTH explicit _R1 and _R2 files were supplied
        for stem, mdict in explicit_r_mates.items():
            if "1" in mdict and "2" in mdict and stem not in local_map:
                local_map[stem] = [mdict["1"], mdict["2"]]

    claimed_local_files: dict[Path, str] = {}

    def _lookup_paired(key: str, cond_hint: str = "") -> tuple[Path, Path] | None:
        if not key:
            return None
        k_norm = _sanitize_leading_dash(key)
        k_noext = _strip_ext_only(k_norm)
        cands_keys: list[str] = []
        if cond_hint and "__" not in k_norm:
            cands_keys.extend([f"{cond_hint}__{k_norm}", f"{cond_hint}__{k_noext}"])
        cands_keys.extend([k_norm, k_noext])
        for ck in cands_keys:
            for pair_t in paired_map.get(ck, ()):
                if pair_t[0] not in claimed_local_files and pair_t[1] not in claimed_local_files:
                    return pair_t
            if ck in paired_map and paired_map[ck]:
                return paired_map[ck][0]
        return None

    def _lookup_local(key: str, cond_hint: str = "") -> list[Path] | None:
        if not key:
            return None
        k_norm = _sanitize_leading_dash(key)
        k_noext = _strip_ext_only(k_norm)
        cands_keys: list[str] = []
        if cond_hint and "__" not in k_norm:
            cands_keys.extend([f"{cond_hint}__{k_norm}", f"{cond_hint}__{k_noext}"])
        cands_keys.extend([k_norm, k_noext])
        for ck in cands_keys:
            if ck not in local_map:
                continue
            entries = local_map[ck]
            unclaimed = [p for p in entries if p not in claimed_local_files]
            if unclaimed:
                # If ck represents a single-end queue with multiple unclaimed replicates of the same bare name,
                # return 1 file unlessck is an explicit _R1/_R2 stem pair
                if ck in explicit_r_mates and "1" in explicit_r_mates[ck] and "2" in explicit_r_mates[ck]:
                    return entries[:2]
                return [unclaimed[0]] if len(entries) > 1 and not any(_EXPLICIT_R_MATE_RE.match(_strip_ext_only(p.name)) for p in entries) else unclaimed[:2]
            if entries:
                return entries[:2]
        return None

    # Disambiguate sample_ids that collide across DIFFERENT conditions while preserving multi-lane samples within one condition
    conds_by_sid: dict[str, set[str]] = {}
    for row in rows:
        sid_chk = _sanitize_leading_dash(_pick_col(row, _SAMPLE_COL_CANDS))
        cnd_chk = _pick_col(row, _COND_COL_CANDS)
        conds_by_sid.setdefault(sid_chk, set()).add(cnd_chk)
    cross_cond_dup_sids = {s for s, cs in conds_by_sid.items() if len(cs) > 1}
    if cross_cond_dup_sids:
        _log(
            f"Disambiguating replicate name(s) shared across conditions as <condition>__<sample_id>: "
            f"{sorted(cross_cond_dup_sids)}"
        )

    # Batch-resolve any INSDC run accessions via ENA filereport when not backed by History FASTQs
    ena_cache: dict[str, dict[str, str]] = {}
    accs_needed = []
    for row in rows:
        raw_sid = _sanitize_leading_dash(_pick_col(row, _SAMPLE_COL_CANDS))
        cond = _pick_col(row, _COND_COL_CANDS)
        sample_id = f"{cond}__{raw_sid}" if raw_sid in cross_cond_dup_sids else raw_sid
        src = _pick_col(row, ("run_or_url", "run_accession", "accession", "source", "fastq_1", "url"))
        if (
            _INSDC_RUN_RE.match(src)
            and _lookup_paired(src, cond) is None
            and _lookup_local(src, cond) is None
            and _lookup_paired(raw_sid, cond) is None
            and _lookup_local(raw_sid, cond) is None
            and not row.get("fastq_ftp")
        ):
            accs_needed.append(src.upper())
    unique_accs = list(dict.fromkeys(accs_needed))
    for i_chunk in range(0, len(unique_accs), 40):
        chunk = unique_accs[i_chunk : i_chunk + 40]
        batch_ok = False
        for attempt in range(3):
            try:
                tsv = fetch_ena_filereport(",".join(chunk), timeout=60.0)
                parsed = list(csv.DictReader(io.StringIO(tsv), delimiter="\t"))
                if parsed:
                    for prow in parsed:
                        ra = str(prow.get("run_accession") or "").strip().upper()
                        if ra:
                            ena_cache[ra] = prow
                    batch_ok = True
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        if not batch_ok:
            for acc in chunk:
                if acc in ena_cache:
                    continue
                for attempt in range(3):
                    try:
                        tsv = fetch_ena_filereport(acc, timeout=60.0)
                        parsed = list(csv.DictReader(io.StringIO(tsv), delimiter="\t"))
                        if parsed:
                            ena_cache[acc] = parsed[0]
                            break
                    except Exception:
                        time.sleep(1.5 * (attempt + 1))
    for acc in unique_accs:
        if acc not in ena_cache:
            odp_url = f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{acc}/{acc}"
            odp_sz = _head_content_length(odp_url)
            explicit_layout: str | None = None
            for r_chk in rows:
                if _pick_col(r_chk, ("run_or_url", "run_accession", "accession", "source")).upper() == acc:
                    explicit_layout = _parse_explicit_layout(_pick_col(r_chk, ("layout", "library_layout"), ""))
                    break
            detected_layout = explicit_layout or _probe_xsra_first_spot(acc)
            ena_cache[acc] = {
                "run_accession": acc,
                "library_layout": "PAIRED" if detected_layout == "PE" else "SINGLE",
                "library_strategy": "RNA-Seq",
                "read_count": "0",
                "base_count": "0",
                "fastq_ftp": "",
                "fastq_bytes": str(odp_sz),
                "fastq_md5": "",
            }

    # Pre-count rows per biological sample_id so multi-lane sheets auto-disambiguate run_id (#1)
    sample_row_totals: dict[str, int] = {}
    seen_explicit_rids: set[str] = set()
    for row in rows:
        raw_sid_pre = _sanitize_leading_dash(_pick_col(row, _SAMPLE_COL_CANDS))
        cnd_pre = _pick_col(row, _COND_COL_CANDS)
        sid_pre = f"{cnd_pre}__{raw_sid_pre}" if raw_sid_pre in cross_cond_dup_sids else raw_sid_pre
        sample_row_totals[sid_pre] = sample_row_totals.get(sid_pre, 0) + 1
        exp_rid = _sanitize_leading_dash(_pick_col(row, ("run_id",), ""))
        if exp_rid:
            if exp_rid in seen_explicit_rids:
                raise ValueError(f"{manifest_path}: duplicate explicit run_id {exp_rid!r} in manifest")
            seen_explicit_rids.add(exp_rid)

    sample_lane_seq: dict[str, int] = {}
    used_run_ids: set[str] = set()

    runs: list[Run] = []
    meta_records: list[dict[str, Any]] = []
    all_local = True

    def _claim_files(paths: Sequence[Path], row_label: str) -> None:
        for lp in paths:
            prev_owner = claimed_local_files.get(lp)
            if prev_owner is not None:
                raise ValueError(
                    f"History FASTQ file {lp.name!r} was matched by multiple manifest rows "
                    f"({prev_owner!r} and {row_label!r}). Check sample_id / run_or_url names."
                )
            claimed_local_files[lp] = row_label

    for idx_r, row in enumerate(rows):
        raw_sid = _sanitize_leading_dash(_pick_col(row, _SAMPLE_COL_CANDS, f"sample_{idx_r + 1}"))
        cond = _pick_col(row, _COND_COL_CANDS)
        sample_id = f"{cond}__{raw_sid}" if raw_sid in cross_cond_dup_sids else raw_sid
        src = _pick_col(row, ("run_or_url", "run_accession", "accession", "source", "fastq_1", "url"))
        mate2 = _pick_col(row, ("mate2_url", "fastq_2", "mate2"))
        strategy = _pick_col(row, ("strategy", "library_strategy"), "RNA-Seq")
        read_count_raw = _pick_col(row, ("read_count", "spots", "n_reads"), "0")
        manifest_read_count = int(read_count_raw) if read_count_raw.isdigit() else 0
        read_count = manifest_read_count
        explicit_run_id = _sanitize_leading_dash(_pick_col(row, ("run_id",), ""))

        sample_lane_seq[sample_id] = sample_lane_seq.get(sample_id, 0) + 1
        lane_num = sample_lane_seq[sample_id]
        is_multi_lane = sample_row_totals.get(sample_id, 1) > 1

        if not src and (
            _lookup_paired(raw_sid, cond) is not None
            or _lookup_local(raw_sid, cond) is not None
            or _lookup_paired(sample_id, cond) is not None
            or _lookup_local(sample_id, cond) is not None
        ):
            src = raw_sid

        files: list[FastqFile] = []
        source_kind = "unknown"
        ena_meta_entry: dict[str, Any] | None = None

        cand_pair = _lookup_paired(src, cond) if src else None
        if cand_pair is None and not src:
            cand_pair = _lookup_paired(raw_sid, cond) or _lookup_paired(sample_id, cond)
        elif cand_pair is None and src in (raw_sid, sample_id):
            cand_pair = _lookup_paired(raw_sid, cond) or _lookup_paired(sample_id, cond)

        cand_local = _lookup_local(src, cond) if src else None
        if cand_local is None and src in (raw_sid, sample_id):
            cand_local = _lookup_local(raw_sid, cond) or _lookup_local(sample_id, cond)

        # Allow sample_id lookup in History mode when manifest has no run_or_url column (src == "")
        if not src:
            cand_pair = cand_pair or _lookup_paired(raw_sid, cond) or _lookup_paired(sample_id, cond)
            cand_local = cand_local or _lookup_local(raw_sid, cond) or _lookup_local(sample_id, cond)

        has_hist = (cand_pair is not None) or (cand_local is not None)
        _assert_manifest_uri_allowed(
            src,
            sample_id,
            "run_or_url",
            disallow_local=eff_disallow,
            allow_local=eff_allow,
            has_history_match=has_hist,
        )
        if mate2:
            _assert_manifest_uri_allowed(
                mate2,
                sample_id,
                "mate2_url",
                disallow_local=eff_disallow,
                allow_local=eff_allow,
                has_history_match=has_hist,
            )
        if row.get("fastq_ftp"):
            for ftp_u in (x.strip() for x in str(row.get("fastq_ftp") or "").split(";") if x.strip()):
                ftp_check = ("https://" + ftp_u[len("ftp://"):]) if ftp_u.startswith("ftp://") else (
                    ftp_u if "://" in ftp_u else f"https://{ftp_u}"
                )
                _check_remote_url_ssrf(
                    ftp_check,
                    sample_id=sample_id,
                    field_name="fastq_ftp",
                    disallow_loopback=eff_disallow,
                    allow_private=(eff_allow and not eff_disallow),
                )

        default_local_rid = (
            explicit_run_id
            or (_sanitize_leading_dash(src) if (src and _INSDC_RUN_RE.match(src) and not is_multi_lane) else "")
            or (f"{sample_id}_L{lane_num}" if is_multi_lane else sample_id)
        )
        row_tag = f"{sample_id} (lane {lane_num})" if is_multi_lane else sample_id

        if cand_pair is not None:
            _claim_files(cand_pair, row_tag)
            for lp in cand_pair:
                files.append(FastqFile(url=str(lp), bytes=lp.stat().st_size, local_path=str(lp)))
            run_id = explicit_run_id or default_local_rid
            source_kind = "history_paired"
        elif cand_local is not None:
            ordered = list(dict.fromkeys(cand_local))[:2]
            _claim_files(ordered, row_tag)
            for lp in ordered:
                files.append(FastqFile(url=str(lp), bytes=lp.stat().st_size, local_path=str(lp)))
            run_id = explicit_run_id or default_local_rid
            source_kind = "history_single"
        elif src and Path(src).exists():
            p1 = Path(src).resolve()
            local_ps = [p1]
            if mate2:
                p2_cand = Path(mate2)
                if not p2_cand.exists():
                    raise ValueError(f"Row {row_tag!r}: mate2_url file {mate2!r} does not exist")
                local_ps.append(p2_cand.resolve())
            for lp in local_ps:
                files.append(FastqFile(url=str(lp), bytes=lp.stat().st_size, local_path=str(lp)))
            run_id = explicit_run_id or default_local_rid
            source_kind = "local_path"
        elif (_INSDC_RUN_RE.match(src) or row.get("fastq_ftp")) and not src.startswith(("http://", "https://", "ftp://")):
            all_local = False
            erow = row if row.get("fastq_ftp") else ena_cache[src.upper()]
            acc_id = (erow.get("run_accession") or src).strip().upper()
            run_id = explicit_run_id or acc_id
            rc_ena = erow.get("read_count") or "0"
            if str(rc_ena).isdigit() and int(rc_ena) > 0:
                read_count = int(rc_ena)
            raw_urls = [u for u in (erow.get("fastq_ftp") or "").split(";") if u]
            raw_sizes = [int(x) for x in (erow.get("fastq_bytes") or "").split(";") if x and str(x).isdigit()]
            raw_md5 = [m for m in (erow.get("fastq_md5") or "").split(";") if m]
            while len(raw_md5) < len(raw_urls):
                raw_md5.append("")
            if raw_urls:
                paired_idx = [i for i, u in enumerate(raw_urls) if u.endswith("_1.fastq.gz") or u.endswith("_2.fastq.gz")]
                use_idx = paired_idx if len(paired_idx) == 2 else ([0, 1] if len(raw_urls) == 2 else [0])
                for i in use_idx:
                    u = raw_urls[i]
                    if u.startswith("ftp://"):
                        u = "https://" + u[len("ftp://"):]
                    elif not u.startswith("http"):
                        u = "https://" + u
                    sz = raw_sizes[i] if i < len(raw_sizes) else _head_content_length(u)
                    files.append(FastqFile(url=u, bytes=sz, md5=raw_md5[i]))
            else:
                odp_url = f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{acc_id}/{acc_id}"
                odp_sz = raw_sizes[0] if raw_sizes else _head_content_length(odp_url)
                files.append(FastqFile(url=odp_url, bytes=odp_sz))
            strategy = erow.get("library_strategy") or strategy
            source_kind = "insdc" if _INSDC_RUN_RE.match(acc_id) else "url"
            ena_meta_entry = _ena_row_to_meta(
                erow,
                files_len=len(files),
                files_bytes=sum(f.bytes for f in files),
                read_count=read_count,
            )
        elif src.startswith(("http://", "https://", "ftp://")):
            all_local = False
            url_list = [u.strip() for u in src.split(";") if u.strip()]
            if mate2:
                url_list.append(mate2.strip())
            for u in url_list[:2]:
                if u.startswith("ftp://"):
                    u = "https://" + u[len("ftp://"):]
                sz = _head_content_length(u)
                files.append(FastqFile(url=u, bytes=sz))
            run_id = explicit_run_id or (f"{sample_id}_L{lane_num}" if is_multi_lane else sample_id)
            source_kind = "url"
        else:
            raise ValueError(
                f"Row {sample_id!r}: could not resolve run_or_url={src!r} as INSDC accession, URL, or History FASTQ"
            )

        if run_id in used_run_ids:
            if not explicit_run_id and not _INSDC_RUN_RE.match(run_id):
                dedup_idx = 2
                while f"{run_id}_{dedup_idx}" in used_run_ids:
                    dedup_idx += 1
                run_id = f"{run_id}_{dedup_idx}"
            else:
                raise ValueError(
                    f"Duplicate run_id {run_id!r} resolved from manifest (each sequencing run row must have a distinct run_id or accession)"
                )
        used_run_ids.add(run_id)

        if read_count <= 0 and files and source_kind != "insdc":
            read_count = max(1, sum(f.bytes for f in files) // 100)

        if len(files) == 2:
            layout = "PE"
        elif ena_meta_entry is not None:
            layout = str(ena_meta_entry.get("layout") or "SE")
        else:
            layout = _parse_explicit_layout(_pick_col(row, ("layout", "library_layout"), "")) or "SE"
        # Retain 'group' and custom grouping columns even when 'condition' is absent so '--design ~group' and '--contrast group:A:B' work (L10)
        skip_cols = {
            "sample_id",
            "sample",
            "element_identifier",
            "condition",
            "run_or_url",
            "fastq_ftp",
            "fastq_bytes",
            "fastq_md5",
            "mate2_url",
            "run_id",
        }
        cov_extra: dict[str, Any] = {k: v for k, v in row.items() if k not in skip_cols and v != ""}
        run_extra: dict[str, Any] = dict(cov_extra)
        run_extra["_source_kind"] = source_kind
        run_extra["_disallow_loopback"] = bool(eff_disallow)
        run_extra["_explicit_read_count"] = bool(
            manifest_read_count > 0 or (ena_meta_entry is not None and int(ena_meta_entry.get("read_count", 0)) > 0)
        )
        if ena_meta_entry is not None:
            run_extra["_ena_meta"] = ena_meta_entry
        elif manifest_read_count > 0 and row.get("base_count"):
            run_extra["_ena_meta"] = _ena_row_to_meta(
                row,
                files_len=len(files),
                files_bytes=sum(f.bytes for f in files),
                read_count=manifest_read_count,
            )

        runs.append(
            Run(
                run_id=run_id,
                sample=sample_id,
                condition=cond,
                layout=layout,
                strategy=strategy,
                read_count=read_count,
                files=tuple(files),
                extra=run_extra,
            )
        )
        cov_row: dict[str, Any] = {"run_id": run_id, "sample": sample_id, "condition": cond}
        cov_row.update(cov_extra)
        meta_records.append(cov_row)

    manifest = StudyManifest(study_id=Path(manifest_path).stem, accession="galaxy_cohort", runs=runs)
    meta_df = pd.DataFrame(meta_records).fillna("")
    meta_df.attrs["inferred_factor_col"] = inferred_factor_col
    return manifest, meta_df, all_local


def _prepare_and_validate_design_metadata(
    sample_meta_df: pd.DataFrame,
    manifest: Any,
    design: str,
    contrast_list: list[str],
    followups: list[list[str]],
) -> pd.DataFrame:
    """Validate additive design, blank covariate cells, numeric casting, and full rank up front (L1, L3, L12, L13)."""
    from .panexpr.solver import parse_design_terms

    parsed_terms = parse_design_terms(design)
    design_cols = [c for c, _ in parsed_terms]
    explicit_cats = {c for c, is_cat in parsed_terms if is_cat}

    fac, lvl_a, lvl_b = contrast_list
    if fac not in sample_meta_df.columns:
        raise ValueError(
            f"Primary contrast factor {fac!r} is missing from manifest columns: {list(sample_meta_df.columns)}"
        )
    if fac not in design_cols:
        raise ValueError(
            f"Primary contrast factor {fac!r} must appear in design formula {design!r} (design columns: {design_cols})"
        )

    followup_factors = {fc[0] for fc in followups}
    for fc in followups:
        f_fac, f_a, f_b = fc
        if f_fac not in sample_meta_df.columns:
            raise ValueError(
                f"Follow-up contrast factor {f_fac!r} is missing from manifest columns: {list(sample_meta_df.columns)}"
            )
        if f_fac not in design_cols:
            raise ValueError(
                f"Follow-up contrast factor {f_fac!r} must appear in design formula {design!r} (design columns: {design_cols})"
            )
        f_lvls = set(sample_meta_df[f_fac].astype(str))
        for lvl in (f_a, f_b):
            if lvl not in f_lvls:
                raise ValueError(f"Follow-up contrast level {lvl!r} not present in column {f_fac!r}: {sorted(f_lvls)}")

    for col in design_cols:
        if col not in sample_meta_df.columns:
            raise ValueError(
                f"Design covariate {col!r} in {design!r} is missing from manifest columns: {list(sample_meta_df.columns)}"
            )
        vals = sample_meta_df[col]
        blank_mask = vals.isna() | (vals.astype(str).str.strip() == "")
        if bool(blank_mask.any()):
            bad_samples = list(sample_meta_df.loc[blank_mask, "sample"].astype(str).unique()[:5])
            raise ValueError(
                f"Design column {col!r} contains empty/missing values for sample(s): {', '.join(bad_samples)}"
            )

    present_lvls = set(sample_meta_df[fac].astype(str))
    for lvl in (lvl_a, lvl_b):
        if lvl not in present_lvls:
            raise ValueError(f"Contrast level {lvl!r} not present in manifest column {fac!r}: {sorted(present_lvls)}")
    if lvl_a == lvl_b:
        raise ValueError(f"Contrast test and reference levels must differ (both were {lvl_a!r})")

    rna_sample_ids = {r.sample for r in manifest.rna_runs}
    out_df = sample_meta_df.copy()

    # Cast non-contrast covariates whose values all parse as finite numbers to float64 unless wrapped in C(...) (L13)
    factor_cols = {fac} | followup_factors | explicit_cats
    for col in design_cols:
        if col in factor_cols:
            out_df[col] = out_df[col].astype(str)
            continue
        raw_strs = [str(v).strip() for v in out_df[col].tolist()]
        all_num = True
        parsed_floats: list[float] = []
        for sv in raw_strs:
            try:
                fv = float(sv)
                if not math.isfinite(fv):
                    all_num = False
                    break
                parsed_floats.append(fv)
            except ValueError:
                all_num = False
                break
        if all_num and parsed_floats:
            out_df[col] = np.asarray(parsed_floats, dtype=np.float64)
            # Propagate numeric covariate into Run.extra so Focaloop._enrich_meta sees float64 too
            val_by_s = dict(zip(out_df["sample"].astype(str), parsed_floats))
            for r in manifest.rna_runs:
                if r.sample in val_by_s and r.extra is not None:
                    r.extra[col] = float(val_by_s[r.sample])

    # Check biological sample design matrix rank, collinearity, and residual degrees of freedom up front
    bio_df = out_df[out_df["sample"].isin(rna_sample_ids)].drop_duplicates("sample").set_index("sample")
    if len(bio_df) < 2:
        raise ValueError(f"Differential expression requires at least 2 biological RNA samples (got {len(bio_df)})")

    if len(design_cols) == 1 and design_cols[0] == fac:
        sub_ab = bio_df[bio_df[fac].astype(str).isin([str(lvl_a), str(lvl_b)])]
        if len(sub_ab) <= 2:
            raise ValueError(
                f"Insufficient biological replicates ({len(sub_ab)} samples across {lvl_a!r} vs {lvl_b!r}) "
                "to estimate dispersion with positive residual degrees of freedom."
            )
    else:
        n_b = len(bio_df)
        cols_x = [np.ones(n_b, dtype=float)]
        for col in design_cols:
            s_col = bio_df[col]
            if col not in factor_cols and pd.api.types.is_numeric_dtype(s_col):
                v_num = s_col.to_numpy(dtype=float)
                if float(np.std(v_num)) <= 0.0:
                    raise ValueError(f"Numeric design covariate {col!r} is constant across all samples")
                cols_x.append(v_num)
            else:
                lvls = sorted(set(s_col.astype(str).tolist()))
                if len(lvls) < 2:
                    raise ValueError(f"Categorical design factor {col!r} has fewer than 2 levels ({lvls})")
                for lv in lvls[1:]:
                    cols_x.append((s_col.astype(str) == lv).to_numpy(dtype=float))
        X_full = np.column_stack(cols_x)
        rk = int(np.linalg.matrix_rank(X_full))
        if rk < X_full.shape[1]:
            raise ValueError(
                f"Design matrix for {design!r} is rank-deficient (rank {rk} < {X_full.shape[1]} columns) - "
                "one or more covariates are collinear or confounded with the experimental group."
            )
        if n_b <= X_full.shape[1]:
            raise ValueError(
                f"Design {design!r} uses {X_full.shape[1]} parameters across {n_b} biological samples "
                "(0 residual degrees of freedom). Remove over-parameterized covariates or wrap categorical codes carefully."
            )
    return out_df


def _build_ortholog_bridge_map(catalog: Any) -> dict[str, str]:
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
        elif not prim_genes and sec_genes:
            joined = ",".join(sec_genes)
            for t in ts:
                bridge.setdefault(t.gene_id, [])
                if joined not in bridge[t.gene_id]:
                    bridge[t.gene_id].append(joined)
    return {k: ";".join(v) for k, v in bridge.items()}


def _format_de_table(
    raw_de: pd.DataFrame,
    bridge_map: dict[str, str],
    *,
    stop_reason: str = "",
    converged: bool = True,
) -> pd.DataFrame:
    if raw_de.empty:
        return pd.DataFrame(
            columns=[
                "gene_id", "gene_name", "ortholog_bridge", "baseMean", "log2FoldChange",
                "lfcSE_deseq2", "lfcSE_total", "ci95_low", "ci95_high", "pvalue", "padj",
                "placement_var_frac", "tech_var_frac", "streamed_reads", "dna_present_prob",
                "zoomed", "status", "se_source", "present_in_all_strains", "stop_reason", "converged",
            ]
        )
    df = raw_de.copy()
    se_tot2 = np.square(df["lfc_se_total"].to_numpy(dtype=float))
    var_amb = df["var_placement_ambiguity"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pfrac = np.where(se_tot2 > 0, np.clip(var_amb / se_tot2, 0.0, 1.0), 0.0)
    se_src_col = (
        df["se_source"].fillna("").astype(str)
        if "se_source" in df.columns
        else pd.Series("pydeseq2", index=df.index, dtype=str)
    )
    pres_col = (
        df["present_in_all_strains"].fillna(True).astype(bool)
        if "present_in_all_strains" in df.columns
        else pd.Series(True, index=df.index, dtype=bool)
    )
    out = pd.DataFrame(
        {
            "gene_id": df["gene_id"].astype(str),
            "gene_name": df["symbol"].fillna("").astype(str),
            "ortholog_bridge": [bridge_map.get(str(g), "") for g in df["gene_id"]],
            "baseMean": df["base_mean"].astype(float),
            "log2FoldChange": df["log2fc"].astype(float),
            "lfcSE_deseq2": df["lfc_se_deseq2"].astype(float),
            "lfcSE_total": df["lfc_se_total"].astype(float),
            "ci95_low": df["ci95_low"].astype(float),
            "ci95_high": df["ci95_high"].astype(float),
            "pvalue": df["pvalue"].astype(float),
            "padj": df["padj"].astype(float),
            "placement_var_frac": pfrac,
            "tech_var_frac": df["tech_var_fraction"].astype(float),
            "streamed_reads": df["streamed_reads"].astype(float),
            "dna_present_prob": df["dna_present_prob"].astype(float),
            "zoomed": df["status"].astype(str).str.contains("zoom", case=False, na=False),
            "status": df["status"].astype(str),
            "se_source": se_src_col,
            "present_in_all_strains": pres_col,
            "stop_reason": str(stop_reason or ""),
            "converged": bool(converged),
        }
    )
    if "logan_kmer_coverage" in df.columns:
        out["logan_kmer_coverage"] = df["logan_kmer_coverage"].astype(float)
    if "logan_quantifiable" in df.columns:
        out["logan_quantifiable"] = df["logan_quantifiable"].fillna(False).astype(bool)
    if "antisense_overlap" in df.columns:
        out["antisense_overlap"] = df["antisense_overlap"].fillna(False).astype(bool)
    return out.sort_values(["padj", "pvalue", "gene_id"], ascending=[True, True, True], na_position="last").reset_index(drop=True)


def _postprocess_panexpr_report_html(report_path: str | Path, loop_summary: dict[str, Any]) -> None:
    """Refine report stop-reason labels, budget-cap notice, holdout notice, and Logan unitig wording."""
    postprocess_panexpr_report_html(report_path, loop_summary)


def _init_empty_ledger(store: FocaloopStateStore, alpha_budget: float = 0.05) -> HypothesisLedger:
    """Initialize unspent alpha-investing ledger without pre-seeding holdout==discovery wealth (#61)."""
    if not store.exists("hypothesis_ledger"):
        store.write(
            "hypothesis_ledger",
            pa.Table.from_pylist([], schema=HYPOTHESIS_LEDGER_SCHEMA),
            schema=HYPOTHESIS_LEDGER_SCHEMA,
        )
    return HypothesisLedger.from_store(store, alpha_budget=alpha_budget)


# P0.1 prepared constant: keep shipped default byte cap at 0.12 pending explicit owner approval.
DEFAULT_EXPRESSION_MAX_BYTE_FRACTION: float = 0.12


def resolve_effective_max_byte_fraction(
    max_byte_fraction: float | None,
    *,
    adaptive_stop: bool = True,
) -> tuple[float, bool]:
    """Resolve effective archive byte-fraction ceiling and whether user explicitly set a cap.

    When ``--no-adaptive-stop`` (``adaptive_stop=False``) is requested without an explicit
    ``--max-byte-fraction``, lift the byte cap to ``1.0`` (100 percent of archive) so
    ``--no-adaptive-stop`` streams full depth. When ``adaptive_stop=True`` and no explicit
    cap is supplied, use ``DEFAULT_EXPRESSION_MAX_BYTE_FRACTION`` (currently ``0.12``).
    """
    if max_byte_fraction is None:
        return (DEFAULT_EXPRESSION_MAX_BYTE_FRACTION if bool(adaptive_stop) else 1.0), False
    return float(max_byte_fraction), True


def run_expressionloop_galaxy(
    *,
    manifest_path: str | Path,
    ref_fasta: str | Path | None = None,
    ref_gtf: str | Path | None = None,
    ref_dbkey: str = "",
    ref_name: str = "",
    ref_value: str = "",
    auto_ref_gtf: bool = False,
    ncbi_accession: str | None = None,
    contrast: str,
    out_de: str | Path,
    out_report: str | Path,
    state_dir: str | Path,
    state_archive: str | Path | None = None,
    out_transcripts: str | Path | None = None,
    secondary_fasta: str | Path | None = None,
    secondary_gtf: str | Path | None = None,
    primary_label: str = "primary",
    secondary_label: str = "secondary",
    extra_references: Sequence[dict[str, Any]] | None = None,
    auto_expand_strains: int = 0,
    auto_expand_taxon: str | None = None,
    reads: Sequence[str] | None = None,
    reads_r1: Sequence[str] | None = None,
    reads_r2: Sequence[str] | None = None,
    read_ids: Sequence[str] | None = None,
    organism_mode: str = "auto",
    source_mode: str = "auto",
    logan_mode: str = "auto",
    logan_min_ka: float = 0.0,
    design: str = "~condition",
    covariates: Sequence[str] | str | None = None,
    followup_contrasts: Sequence[str] | str | None = None,
    max_byte_fraction: float | None = None,
    v_tech_target: float = 0.25,
    delta_lfc_stop: float = 0.05,
    min_mapped_per_sample: int | None = None,
    max_mapped_per_sample: int | None = None,
    enable_zoom: bool = True,
    enable_abundant_filter: bool = True,
    filter_mode: str = "auto",
    threads: int = 8,
    kernel_names: Sequence[str] | None = None,
    n_tournament_reads: int = 25_000,
    disallow_local_manifest_paths: bool = False,
    allow_local_manifest_paths: bool = False,
    enable_bio_holdout: bool = False,
    adaptive_stop: bool = True,
) -> dict[str, Any]:
    """Execute full PanExpr v2.4 adaptive RNA-seq DE loop and emit Galaxy outputs & warm state bundle."""
    from .panexpr.catalog import AssemblySpec, build_catalog
    from .panexpr.kernels import Kernel, RunAccumulator, StarKernel, default_kernels, map_pooled
    from .panexpr.loop import Focaloop, LoopConfig
    from .panexpr.manifest import StudyManifest
    from .panexpr.regime import AssemblyInput, available_ram_bytes, classify
    from .panexpr.solver import parse_design_terms, quantify_cohort, strand_mode
    from .panexpr.sra_odp import XsraRunStream, xsra_runnable
    from .panexpr.state import TARGET_COUNTS_SCHEMA, StateStore as PanStateStore
    from .panexpr.streamer import open_run_stream, sample_reads
    from .panexpr.tournament import run_tournament

    t_start = time.time()
    state_root = Path(state_dir).resolve()
    state_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="focaloop_expression_"))

    try:
        eff_logan_mode = str(logan_mode or "auto").strip().lower()
        if eff_logan_mode not in ("auto", "logan_only", "off"):
            raise ValueError(f"Unsupported logan_mode {logan_mode!r} - expected 'auto', 'logan_only', or 'off'")

        contrast_hint_col = ""
        raw_c_str = str(contrast or "").strip()
        if raw_c_str and raw_c_str.lower() != "auto":
            if "=" in raw_c_str and ":" in raw_c_str:
                contrast_hint_col = raw_c_str.split("=", 1)[0].strip()
            else:
                c_parts = raw_c_str.split(":")
                if len(c_parts) == 3 or (len(c_parts) == 2 and c_parts[1].strip().lower() == "auto"):
                    contrast_hint_col = c_parts[0].strip()

        if eff_logan_mode == "logan_only":
            from .panexpr.logan_expr import is_logan_unitig_fasta as _pre_is_unitig_fa

            eff_allow_pre = bool(allow_local_manifest_paths) or (
                not bool(disallow_local_manifest_paths)
                and os.environ.get("FOCALOOP_ALLOW_LOCAL_MANIFEST_PATHS", "").strip() == "1"
            )
            if reads or reads_r1 or reads_r2:
                raise ValueError(
                    "Logan-only mode applies to public SRA/ENA run accessions, not local Galaxy History FASTQ files."
                )
            raw_pre_rows = _read_manifest_table(manifest_path, factor_hint=contrast_hint_col)
            for pre_row in raw_pre_rows:
                pre_strat = _pick_col(pre_row, ("strategy", "library_strategy"), "RNA-Seq").strip().upper()
                if pre_strat in ("WGS", "DNA", "DNA-SEQ", "WGA"):
                    continue
                pre_src = _pick_col(pre_row, ("run_or_url", "run_accession", "accession", "source", "fastq_1", "url")).strip()
                if not pre_src or pre_src.startswith(("http://", "https://", "ftp://", "file:")) or not _INSDC_RUN_RE.match(pre_src):
                    if pre_src and Path(pre_src).exists():
                        if eff_allow_pre and _pre_is_unitig_fa(pre_src):
                            continue
                        raise ValueError(
                            "Logan-only mode applies to public SRA/ENA run accessions, not local Galaxy History FASTQ files."
                        )
                    raise ValueError(
                        "Logan-only mode requires public SRA/ENA run accessions (SRR, ERR, or DRR) for every sample in the manifest."
                    )

        manifest, sample_meta_df, all_local = resolve_expression_manifest(
            manifest_path,
            reads=reads,
            reads_r1=reads_r1,
            reads_r2=reads_r2,
            read_ids=read_ids,
            factor_hint=contrast_hint_col,
            disallow_local_manifest_paths=disallow_local_manifest_paths,
            allow_local_manifest_paths=allow_local_manifest_paths,
        )
        contrast_list, design = resolve_consumer_contrast_and_design(
            sample_meta_df,
            manifest,
            contrast=contrast,
            design=design,
            covariates=covariates,
        )
        fac, lvl_a, lvl_b = contrast_list
        followups = _parse_followup_contrasts(followup_contrasts)
        sample_meta_df = _prepare_and_validate_design_metadata(
            sample_meta_df, manifest, design, contrast_list, followups,
        )

        if source_mode == "sra_odp" and not xsra_runnable():
            raise RuntimeError(
                "Requested AWS SRA Open Data streaming (sra_odp), but 'xsra' binary is missing or incompatible "
                "with this CPU. Select 'Auto' or 'ENA HTTPS 206 byte-range' instead."
            )

        if source_mode == "auto":
            eff_source_mode = "local_bytes" if all_local else "auto"
        else:
            eff_source_mode = source_mode

        refs_dir = work_dir / "refs"
        primary_cvmfs_meta: dict[str, Any] = {}
        primary_label = _sanitize_leading_dash(primary_label) or "primary"
        secondary_label = _sanitize_leading_dash(secondary_label) or "secondary"

        if ncbi_accession and str(ncbi_accession).strip():
            from .ncbi_ref import fetch_ncbi_assembly

            acc_clean = str(ncbi_accession).strip()
            need_gff = ref_gtf is None or not str(ref_gtf).strip()
            _log(f"Fetching NCBI assembly {acc_clean} (annotation={'auto' if need_gff else 'custom override'})...")
            fetched = fetch_ncbi_assembly(acc_clean, refs_dir / "ncbi", need_annotation=need_gff)
            ref_fasta = fetched["fasta"]
            if need_gff:
                ref_gtf = fetched["gff"]
            if primary_label == "primary":
                primary_label = acc_clean
        elif auto_ref_gtf and ref_fasta and (ref_gtf is None or not str(ref_gtf).strip()):
            from .cvmfs_annot import resolve_cvmfs_annotation

            primary_cvmfs_meta = resolve_cvmfs_annotation(
                ref_fasta,
                refs_dir / "cvmfs_annot" / "primary",
                dbkey=ref_dbkey,
                display_name=ref_name,
                value=ref_value,
                log=_log,
            )
            ref_gtf = primary_cvmfs_meta["gtf_path"]
            if primary_label == "primary" and (ref_value or ref_dbkey):
                primary_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(ref_value or ref_dbkey).strip()).strip("._-") or "primary"

        if not ref_fasta or not ref_gtf:
            raise ValueError(
                "Provide either a reference genome FASTA and GTF/GFF3 annotation (or --auto-ref-gtf for a built-in genome), or an NCBI assembly accession (--ncbi-accession)."
            )

        p_fna = _gunzip_if_needed(ref_fasta, refs_dir, f"{primary_label}.fna")
        gtf_ext = _sniff_annotation_ext(Path(ref_gtf))
        p_gtf = _gunzip_if_needed(ref_gtf, refs_dir, f"{primary_label}{gtf_ext}")
        org_mode = _detect_organism_mode(p_gtf, organism_mode)
        gtf_hasher = hashlib.sha256()
        with open(p_gtf, "rb") as fh_gtf_h:
            while True:
                blk_h = fh_gtf_h.read(1 << 20)
                if not blk_h:
                    break
                gtf_hasher.update(blk_h)
        gtf_sha256 = gtf_hasher.hexdigest()
        annotation_source_info: dict[str, Any] = {
            "primary_gtf_name": Path(ref_gtf).name,
            "primary_gtf_sha256": gtf_sha256,
            "ncbi_accession": str(ncbi_accession or "").strip() or primary_cvmfs_meta.get("ncbi_accession") or None,
            "auto_ref_gtf": bool(auto_ref_gtf),
            "cvmfs_annotation": primary_cvmfs_meta or None,
        }
        try:
            import pydeseq2 as _pydeseq2_mod
            pydeseq2_ver = getattr(_pydeseq2_mod, "__version__", "unknown")
        except Exception:
            pydeseq2_ver = "unavailable"
        tool_versions_info: dict[str, str] = {
            "focaloop": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
            "pydeseq2": str(pydeseq2_ver),
        }

        specs = [AssemblySpec(primary_label, p_fna, p_gtf)]
        used_labels: set[str] = {primary_label}
        used_ncbi_accs: list[str] = []
        if ncbi_accession and str(ncbi_accession).strip():
            used_ncbi_accs.append(str(ncbi_accession).strip().upper())
        if primary_cvmfs_meta.get("ncbi_accession"):
            used_ncbi_accs.append(str(primary_cvmfs_meta["ncbi_accession"]).strip().upper())

        def _unique_label(raw: str, fallback: str) -> str:
            base = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "").strip()).strip("._-") or fallback
            cand = base
            idx_u = 2
            while cand in used_labels:
                cand = f"{base}_{idx_u}"
                idx_u += 1
            used_labels.add(cand)
            return cand

        if bool(secondary_fasta) ^ bool(secondary_gtf):
            raise ValueError("Both --secondary-fasta and --secondary-gtf must be provided together.")
        if secondary_fasta and secondary_gtf:
            sec_lbl = _unique_label(secondary_label, "secondary")
            s_fna = _gunzip_if_needed(secondary_fasta, refs_dir, f"{sec_lbl}.fna")
            s_ext = _sniff_annotation_ext(Path(secondary_gtf))
            s_gtf = _gunzip_if_needed(secondary_gtf, refs_dir, f"{sec_lbl}{s_ext}")
            specs.append(AssemblySpec(sec_lbl, s_fna, s_gtf))

        for idx_e, eref in enumerate(extra_references or [], 1):
            e_acc = str(eref.get("ncbi_accession") or "").strip()
            e_fa = str(eref.get("fasta") or "").strip()
            e_gtf = str(eref.get("gtf") or "").strip()
            e_auto_gtf = bool(eref.get("auto_gtf"))
            e_dbkey = str(eref.get("dbkey") or "").strip()
            e_name = str(eref.get("ref_name") or "").strip()
            e_val = str(eref.get("value") or "").strip()
            e_lbl_raw = str(eref.get("label") or "").strip()
            if e_acc:
                from .ncbi_ref import fetch_ncbi_assembly

                need_e_gff = not e_gtf
                _log(f"Fetching extra NCBI reference {e_acc} (annotation={'auto' if need_e_gff else 'custom override'})...")
                efetch = fetch_ncbi_assembly(e_acc, refs_dir / "ncbi", need_annotation=need_e_gff)
                e_fa = str(efetch["fasta"])
                if need_e_gff:
                    e_gtf = str(efetch["gff"])
                used_ncbi_accs.append(e_acc.upper())
                if not e_lbl_raw:
                    e_lbl_raw = e_acc.upper()
            elif e_auto_gtf and e_fa and not e_gtf:
                from .cvmfs_annot import resolve_cvmfs_annotation

                ecvmfs = resolve_cvmfs_annotation(
                    e_fa,
                    refs_dir / "cvmfs_annot" / f"extra_{idx_e}",
                    dbkey=e_dbkey,
                    display_name=e_name,
                    value=e_val,
                    log=_log,
                )
                e_gtf = str(ecvmfs["gtf_path"])
                if ecvmfs.get("ncbi_accession"):
                    used_ncbi_accs.append(str(ecvmfs["ncbi_accession"]).strip().upper())
                if not e_lbl_raw and (e_val or e_dbkey):
                    e_lbl_raw = e_val or e_dbkey
            if not e_fa or not e_gtf:
                raise ValueError(
                    f"Additional reference #{idx_e} requires either an NCBI assembly accession, a built-in genome with auto-annotation, or both a genome FASTA and GTF/GFF3 annotation."
                )
            e_lbl = _unique_label(e_lbl_raw, f"extra_{idx_e}")
            efna_p = _gunzip_if_needed(e_fa, refs_dir, f"{e_lbl}.fna")
            eext = _sniff_annotation_ext(Path(e_gtf))
            egtf_p = _gunzip_if_needed(e_gtf, refs_dir, f"{e_lbl}{eext}")
            specs.append(AssemblySpec(e_lbl, efna_p, egtf_p))

        auto_expanded_info: list[dict[str, Any]] = []
        n_expand = int(auto_expand_strains or 0)
        if n_expand > 0:
            from .ncbi_ref import discover_related_ncbi_assemblies, fetch_ncbi_assembly, lookup_ncbi_assembly_taxon

            taxon_q = str(auto_expand_taxon or "").strip()
            excl_strains: list[str] = []
            if not taxon_q:
                if ncbi_accession and str(ncbi_accession).strip():
                    tax_meta = lookup_ncbi_assembly_taxon(str(ncbi_accession).strip())
                    taxon_q = tax_meta["species_name"] or str(tax_meta.get("tax_id") or "")
                    if tax_meta.get("strain"):
                        excl_strains.append(tax_meta["strain"])
                    _log(
                        f"Auto-expand inferred species {taxon_q!r} from primary accession {ncbi_accession!r}"
                        + (f" (excluding primary strain {tax_meta['strain']!r})" if tax_meta.get("strain") else "")
                    )
                elif ref_dbkey or ref_name or ref_value:
                    from .cvmfs_annot import infer_species_from_cached_meta

                    cmeta = (
                        primary_cvmfs_meta
                        if primary_cvmfs_meta.get("species_name")
                        else infer_species_from_cached_meta(dbkey=ref_dbkey, display_name=ref_name, value=ref_value)
                    )
                    taxon_q = str(cmeta.get("species_name") or "").strip()
                    c_strain = str(cmeta.get("strain") or "").strip()
                    if c_strain:
                        excl_strains.append(c_strain)
                    if cmeta.get("ncbi_accession_hint"):
                        used_ncbi_accs.append(str(cmeta["ncbi_accession_hint"]).strip().upper())
                    if not taxon_q:
                        raise ValueError(
                            f"Could not infer species automatically from built-in genome {ref_name or ref_dbkey or ref_value!r}. "
                            "Enter a species name or NCBI taxonomy ID in the Auto-expand taxon field."
                        )
                    _log(
                        f"Auto-expand inferred species {taxon_q!r} from built-in genome {ref_name or ref_dbkey or ref_value!r}"
                        + (f" (excluding primary strain {c_strain!r})" if c_strain else "")
                    )
                else:
                    raise ValueError(
                        "Auto-expanding related RefSeq strains requires a species name or NCBI taxonomy ID "
                        "when the primary genome comes from your Galaxy History."
                    )
            cands = discover_related_ncbi_assemblies(
                taxon_q,
                max_strains=n_expand,
                exclude_accessions=used_ncbi_accs,
                exclude_strains=excl_strains,
            )
            if not cands:
                _log(f"Auto-expand found no additional annotated RefSeq assemblies for {taxon_q!r} - continuing with {len(specs)} reference(s).")
            else:
                added = 0
                for cand in cands:
                    if added >= n_expand:
                        break
                    c_acc = cand["accession"]
                    try:
                        cfetch = fetch_ncbi_assembly(c_acc, refs_dir / "ncbi", need_annotation=True)
                    except Exception as exc:
                        _log(f"Skipping candidate {c_acc} ({type(exc).__name__}: {exc})")
                        continue
                    c_lbl = _unique_label(c_acc, f"strain_{added + 1}")
                    cfna_p = _gunzip_if_needed(cfetch["fasta"], refs_dir, f"{c_lbl}.fna")
                    cext = _sniff_annotation_ext(Path(cfetch["gff"]))
                    cgtf_p = _gunzip_if_needed(cfetch["gff"], refs_dir, f"{c_lbl}{cext}")
                    specs.append(AssemblySpec(c_lbl, cfna_p, cgtf_p))
                    used_ncbi_accs.append(c_acc)
                    auto_expanded_info.append({**cand, "label": c_lbl})
                    added += 1
                _log(
                    f"Auto-expanded catalog with {added} distinct RefSeq strain(s) for {taxon_q!r}: "
                    f"{[x['accession'] for x in auto_expanded_info]}"
                )

        _log(f"Building {org_mode} catalog across {[s.assembly_id for s in specs]}...")
        catalog = build_catalog(specs, org_mode, primary_label, work_dir / "tmp", decoys="auto")
        cat_dir = state_root / "catalog"
        catalog.save(cat_dir)
        write_json(cat_dir / "link_stats.json", catalog.link_stats)

        # 0.4.1 / P0.4 uniform Logan unitig vs raw-read route selection (never mix routes in one cohort)
        from .logan import is_insdc_run, probe_logan_runs
        from .panexpr.logan_expr import (
            LoganZeroMappingError,
            is_logan_unitig_fasta,
            run_logan_expression_cohort,
        )

        rna_runs = manifest.rna_runs
        local_unitigs_by_run: dict[str, Path] = {}
        for r in rna_runs:
            if len(r.files) == 1 and r.files[0].local_path and is_logan_unitig_fasta(r.files[0].local_path):
                local_unitigs_by_run[r.run_id] = Path(r.files[0].local_path)

        if local_unitigs_by_run and len(local_unitigs_by_run) < len(rna_runs):
            non_u = [r.run_id for r in rna_runs if r.run_id not in local_unitigs_by_run]
            raise ValueError(
                "Mixed Logan unitig and raw-read samples in one cohort are refused "
                f"(unitig runs: {sorted(local_unitigs_by_run)[:5]}, non-unitig runs: {non_u[:5]}). "
                "Supply either a uniform unitig cohort or a uniform raw-read cohort."
            )
        if local_unitigs_by_run and eff_logan_mode == "off":
            raise ValueError(
                "Local Logan unitig FASTA inputs cannot run with --logan-mode off "
                "(raw-read aligner kernels expect FASTQ reads)."
            )

        use_logan_cohort = False
        logan_local_map_arg: dict[str, Path] | None = None
        if local_unitigs_by_run and len(local_unitigs_by_run) == len(rna_runs):
            use_logan_cohort = True
            logan_local_map_arg = local_unitigs_by_run
            _log(
                f"Detected uniform local Logan unitig FASTA cohort ({len(local_unitigs_by_run)} run(s)) - "
                "using Logan unitig quantification across all samples."
            )
        elif eff_logan_mode in ("auto", "logan_only") and not all_local:
            rna_run_ids = [r.run_id for r in rna_runs]
            insdc_runs = [
                r for r in rna_runs
                if (r.extra or {}).get("_source_kind") == "insdc" and is_insdc_run(r.run_id)
            ]
            all_insdc = bool(rna_runs) and len(insdc_runs) == len(rna_runs)
            if not all_insdc:
                if eff_logan_mode == "logan_only":
                    raise ValueError(
                        "Logan-only mode requires public SRA/ENA run accessions (SRR, ERR, or DRR) for every sample in the manifest."
                    )
                if insdc_runs:
                    _log(
                        f"Cohort mixes {len(insdc_runs)} INSDC accession(s) with {len(rna_runs) - len(insdc_runs)} "
                        "local/URL FASTQ input(s) - falling back to uniform raw-read streaming across all samples."
                    )
            else:
                probe = probe_logan_runs(rna_run_ids, kind="unitigs", max_workers=min(32, max(8, int(threads) * 2)))
                n_avail = len(probe["logan_runs"])
                n_total = len(probe["probes"])
                stub_runs = probe.get("stub_runs") or []
                if n_avail == n_total and n_total > 0:
                    _log(
                        f"Logan probe: {n_avail}/{n_total} runs available on logan-pub/u/ "
                        f"({probe['total_logan_bytes'] / 1e6:.1f} MB total compressed unitigs)"
                    )
                    use_logan_cohort = True
                elif eff_logan_mode == "logan_only":
                    missing = ", ".join(probe["fallback_runs"])
                    stub_note = f" (empty <=100 B stubs: {', '.join(stub_runs)})" if stub_runs else ""
                    raise ValueError(
                        f"Logan unitigs are not available for all requested accessions (missing: {missing}){stub_note}. "
                        "Remove stub/missing accessions or switch Logan mode to Automatic to fall back to raw SRA/ENA streaming."
                    )
                else:
                    stub_note = f" ({len(stub_runs)} empty <=100 B stub(s): {', '.join(stub_runs[:5])})" if stub_runs else ""
                    _log(
                        f"Logan probe: {n_avail}/{n_total} runs usable{stub_note} - falling back to uniform raw-read streaming "
                        "to keep quantification consistent across all samples."
                    )
        elif eff_logan_mode == "logan_only" and all_local:
            raise ValueError(
                "Logan-only mode applies to public SRA/ENA run accessions or local Logan unitig FASTAs, "
                "not local Galaxy History FASTQ files."
            )

        if use_logan_cohort:
            pan_state_dir = state_root / "panexpr_state"
            logan_res: dict[str, Any] | None = None
            try:
                logan_res = run_logan_expression_cohort(
                    catalog=catalog,
                    manifest=manifest,
                    sample_meta_df=sample_meta_df,
                    contrast_list=contrast_list,
                    design=design,
                    gtf_path=p_gtf,
                    work_dir=work_dir,
                    pan_state_dir=pan_state_dir,
                    threads=threads,
                    min_ka=float(logan_min_ka),
                    local_unitig_map=logan_local_map_arg,
                    write_transcript_table=False,
                    out_gene_abundances_tsv=(Path(out_transcripts) if out_transcripts else None),
                    log=_log,
                )
            except LoganZeroMappingError as z_exc:
                if eff_logan_mode == "logan_only" or logan_local_map_arg is not None:
                    raise
                _log(
                    f"Logan unitig fallback triggered ({z_exc}) - "
                    "switching cohort uniformly to raw-read streaming"
                )
                shutil.rmtree(pan_state_dir, ignore_errors=True)
                logan_res = None

            if logan_res is not None:
                logan_stop = f"LOGAN_UNITIGS_COMPLETE ({logan_res['wire_reduction_x']:.1f}x wire reduction)"
                bridge_map = _build_ortholog_bridge_map(catalog)
                de_df = _format_de_table(
                    logan_res["de_raw"],
                    bridge_map,
                    stop_reason=logan_stop,
                    converged=True,
                )
                Path(out_de).parent.mkdir(parents=True, exist_ok=True)
                de_df.to_csv(out_de, sep="\t", index=False, float_format="%.6g")

                cat_summary = {
                    "primary_assembly": catalog.primary_assembly,
                    "assemblies": [s.assembly_id for s in specs],
                    "n_targets": len(catalog),
                    "n_groups": len(catalog.groups),
                    "link_stats": catalog.link_stats,
                }
                loop_summary = {
                    "source_mode": "logan_unitigs",
                    "quantification_route": "logan_unitigs",
                    "logan_mode": eff_logan_mode,
                    "strand_mode": "unstranded (Logan k=31 unitigs)",
                    "tournament_reads": 0,
                    "tournament_seconds": 0.0,
                    "winner": logan_res["aligner"],
                    "iterations": 1,
                    "stop_reason": logan_stop,
                    "binding_condition": "triggered:logan_full_unitigs",
                    "effective_min_mapped_per_sample": 0,
                    "converged": True,
                    "floors_met": True,
                    "total_archive_bytes": logan_res["total_archive_bytes"],
                    "raw_archive_bytes_equiv": logan_res.get("raw_archive_bytes_equiv", logan_res["total_archive_bytes"]),
                    "bytes_streamed_global": logan_res["logan_wire_bytes"],
                    "bytes_streamed_zoom": 0,
                    "bytes_streamed_total": logan_res["logan_wire_bytes"],
                    "pct_archive_streamed": logan_res["pct_archive"],
                    "pct_unitigs_streamed": logan_res.get("pct_unitigs_streamed", 100.0),
                    "raw_wire_fraction_pct": logan_res.get("raw_wire_fraction_pct", 100.0),
                    "wire_reduction_x": logan_res["wire_reduction_x"],
                    "unitig_stream_label": logan_res.get("unitig_stream_label", "100% of Logan unitigs streamed"),
                    "wall_seconds": round(time.time() - t_start, 2),
                    "v_tech_target": v_tech_target,
                    "delta_lfc_stop": delta_lfc_stop,
                    "assembly_prior": {catalog.primary_assembly: 1.0},
                    "telemetry": [],
                    "zoom": {
                        "n_antisense_genes": logan_res["n_antisense_genes"],
                        "n_zoom_candidates": logan_res["n_zoom_candidates"],
                        "n_below_kmer_cov_cutoff": logan_res.get("n_below_kmer_cov_cutoff", 0),
                        "kmer_cov_cutoff": logan_res.get("kmer_cov_cutoff", 0.5),
                    },
                    "zoom_ran": False,
                    "holdout_saved": False,
                    "holdout_kind": "non_inferential",
                    "kpf_fallback_runs": logan_res.get("kpf_fallback_runs", []),
                    "kpf_unitig_est_runs": logan_res.get("kpf_unitig_est_runs", []),
                    "kmer_cov_cutoff": logan_res.get("kmer_cov_cutoff", 0.5),
                    "n_below_kmer_cov_cutoff": logan_res.get("n_below_kmer_cov_cutoff", 0),
                    "logan_runs": logan_res["run_stats"],
                }
                contrast_pretty = f"{fac}: {lvl_a} vs {lvl_b}"
                render_panexpr_report(
                    out_report,
                    contrast_str=contrast_pretty,
                    winner=logan_res["aligner"],
                    scoreboard=[],
                    per_sample_rows=logan_res["per_sample_rows"],
                    catalog_summary=cat_summary,
                    loop_summary=loop_summary,
                    de_df=de_df,
                )
                _postprocess_panexpr_report_html(out_report, loop_summary)
                sample_meta_df = sample_meta_df.copy()
                sample_meta_df["quantification_route"] = "logan_unitigs"
                if sample_meta_df["quantification_route"].nunique() > 1:
                    raise RuntimeError("Internal route invariant violated: mixed quantification_route in Logan cohort")
                sample_meta_df.to_parquet(state_root / "sample_metadata.parquet", index=False)
                store = FocaloopStateStore(state_root)
                _init_empty_ledger(store, alpha_budget=0.05)
                state_meta = {
                    "engine": "panexpr",
                    "version": __version__,
                    "blueprint_id": "panexpr",
                    "quantification_route": "logan_unitigs",
                    "primary_contrast": contrast_list,
                    "design": design,
                    "organism_mode": org_mode,
                    "length_offsets": False,
                    "holdout_saved": False,
                    "holdout_kind": "non_inferential",
                    "enable_bio_holdout": False,
                    "tool_versions": {**tool_versions_info, "winner_kernel": str(logan_res["aligner"])},
                    "annotation_source": annotation_source_info,
                    "regime_decision": None,
                    "catalog_summary": cat_summary,
                    "loop_summary": loop_summary,
                    "samples": sample_meta_df.to_dict(orient="records"),
                }
                write_json(state_root / STATE_META, state_meta)
                if state_archive:
                    pack_state(state_root, state_archive)
                return state_meta

        stream_cache = work_dir / "stream_cache"
        stream_cache.mkdir(parents=True, exist_ok=True)
        first_run = manifest.rna_runs[0]
        r1, r2, sample_bytes = sample_reads(first_run, n_tournament_reads, eff_source_mode, cache_dir=stream_cache)
        _log(
            f"Stage 1 tournament sample: {len(r1):,} {first_run.layout} reads "
            f"from {first_run.run_id} ({sample_bytes / 1e6:.2f} MB)"
        )

        fna_targets = catalog.write_fasta(work_dir / "targets.fna")
        idx_dir = work_dir / "kernel_idx"
        idx_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "tmp").mkdir(parents=True, exist_ok=True)
        cands = default_kernels(threads, tmp_dir=work_dir / "tmp", include_star=False)
        explicit_kernels = bool(kernel_names)
        if explicit_kernels:
            allow = set(kernel_names or [])
            cands = [k for k in cands if k.name in allow]
            if not cands:
                raise ValueError(f"Unknown --kernels selection: {list(kernel_names or [])}")

        avail_cands: list[Kernel] = []
        for k in cands:
            if k.available():
                avail_cands.append(k)
            elif explicit_kernels and len(cands) == 1:
                raise RuntimeError(f"Requested aligner kernel {k.name!r} is not installed on PATH")
        if not avail_cands:
            raise RuntimeError(f"No mapping kernels available from candidates {[k.name for k in cands]}")
        cands = avail_cands

        ai = [AssemblyInput(a.assembly_id, a.fasta, a.annotation) for a in specs]
        regime_dec = classify(
            ai,
            [s for s, _ in r1],
            [s for s, _ in r2] if r2 else None,
            kernels=[k.name for k in cands],
            use_island_pc_router=True,
            ipc_index_dir=None,
            transcript_fasta=(fna_targets if org_mode == "eukaryotic" else None),
            persist_ipc_cache=False,
        )
        for k in cands:
            if k.name == "mappy" and hasattr(k, "preset") and regime_dec.mappy_preset:
                k.preset = regime_dec.mappy_preset
        if not kernel_names and regime_dec.excluded:
            pruned = [k for k in cands if k.name not in regime_dec.excluded]
            if not pruned:
                reasons_str = ", ".join(f"{kn}: {why}" for kn, why in regime_dec.excluded.items())
                raise ValueError(
                    f"All candidate aligners {[k.name for k in cands]} were excluded by pre-tournament regime checks ({reasons_str})"
                )
            cands = pruned
            _log(
                f"Regime classifier selected {[k.name for k in cands]} "
                f"(RAM budget {regime_dec.ram_budget_bytes / (1 << 30):.1f} GiB)"
            )
        elif kernel_names and regime_dec.excluded:
            pruned = [k for k in cands if k.name not in regime_dec.excluded]
            if not pruned:
                reasons_str = ", ".join(f"{kn}: {why}" for kn, why in regime_dec.excluded.items())
                raise ValueError(
                    f"Explicitly requested aligners {[k.name for k in cands]} were excluded by regime checks ({reasons_str})"
                )
            cands = pruned

        live: list[Kernel] = []
        for k in cands:
            try:
                if isinstance(k, StarKernel):
                    k.ensure_index(fna_targets, idx_dir, catalog=catalog, genome_fasta=p_fna)
                else:
                    k.ensure_index(fna_targets, idx_dir)
                live.append(k)
            except Exception as exc:
                if explicit_kernels:
                    raise RuntimeError(f"Explicitly requested aligner {k.name!r} failed index build: {exc}") from exc
                _log(f"Kernel {k.name} index skipped ({type(exc).__name__} - {exc})")

        if not live:
            raise RuntimeError(f"No mapping kernels available from candidates {[k.name for k in cands]}")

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

        # Partition independent biological holdout replicates per contrast arm, stratified by covariates
        rna_sample_ids_ordered = list(dict.fromkeys(r.sample for r in manifest.rna_runs))
        bio_meta_sub = sample_meta_df[sample_meta_df["sample"].isin(rna_sample_ids_ordered)].drop_duplicates("sample").set_index("sample")
        parsed_d_terms = parse_design_terms(design)
        cat_d_cols = [
            c for c, is_cat in parsed_d_terms
            if c in bio_meta_sub.columns and (is_cat or c == fac or not pd.api.types.is_numeric_dtype(bio_meta_sub[c]))
        ]
        cov_strata_cols = [c for c in cat_d_cols if c != fac]
        samples_by_arm: dict[str, list[str]] = {}
        sample_cov_strata: dict[str, str] = {}
        for sid_u in rna_sample_ids_ordered:
            if sid_u not in bio_meta_sub.index:
                continue
            arm_key = str(bio_meta_sub.loc[sid_u, fac]) if fac in bio_meta_sub.columns else "cohort"
            samples_by_arm.setdefault(arm_key, []).append(sid_u)
            if cov_strata_cols:
                sample_cov_strata[sid_u] = "|".join(str(bio_meta_sub.loc[sid_u, c]) for c in cov_strata_cols)

        if bool(enable_bio_holdout):
            _disc_by_grp, hold_by_grp, holdout_kind = partition_biological_holdout(
                samples_by_arm,
                min_per_arm=6,
                holdout_fraction=0.34,
                sample_strata=sample_cov_strata or None,
            )
            if holdout_kind != "biological_sample":
                w_bio_msg = (
                    "Biological holdout requested (--enable-bio-holdout) on a cohort with fewer than 6 biological "
                    "replicates per contrast arm, falling back to technical_split so 100 percent of samples stay "
                    "in primary differential expression."
                )
                warnings.warn(w_bio_msg, UserWarning, stacklevel=2)
                _log(w_bio_msg)
        else:
            hold_by_grp = {g: [] for g in samples_by_arm}
            holdout_kind = "technical_split"
        hold_sample_set = {s for vs in hold_by_grp.values() for s in vs}
        if holdout_kind == "biological_sample" and hold_sample_set:
            disc_sample_set = {s for s in rna_sample_ids_ordered if s not in hold_sample_set}
            disc_runs = [r for r in manifest.runs if r.is_wgs or r.sample in disc_sample_set]
            hold_runs = [r for r in manifest.rna_runs if r.sample in hold_sample_set]
            disc_manifest = StudyManifest(
                study_id=manifest.study_id,
                accession=manifest.accession,
                runs=disc_runs,
            )
            disc_meta_df = sample_meta_df[sample_meta_df["sample"].isin(disc_sample_set)].copy()
            sample_meta_df = sample_meta_df.copy()
            sample_meta_df["holdout_partition"] = np.where(
                sample_meta_df["sample"].isin(hold_sample_set),
                "holdout",
                "discovery",
            )
            _log(
                f"Biological holdout partition enabled: {len(disc_sample_set)} discovery sample(s), "
                f"{len(hold_sample_set)} independent holdout sample(s) ({sorted(hold_sample_set)})"
            )
        else:
            holdout_kind = "technical_split"
            disc_sample_set = set(rna_sample_ids_ordered)
            hold_sample_set = set()
            hold_runs = []
            disc_manifest = manifest
            disc_meta_df = sample_meta_df
            sample_meta_df = sample_meta_df.copy()
            sample_meta_df["holdout_partition"] = "discovery"

        eff_max_byte_fraction, explicit_byte_cap = resolve_effective_max_byte_fraction(
            max_byte_fraction, adaptive_stop=bool(adaptive_stop)
        )
        max_pct = (
            float(eff_max_byte_fraction) * 100.0
            if eff_max_byte_fraction <= 1.0
            else float(eff_max_byte_fraction)
        )
        init_frac = min(0.004, max_pct / 400.0) if max_pct < 100.0 else 0.15
        growth_val = 2.2 if max_pct < 100.0 else 1.65
        use_length_offsets = (org_mode == "eukaryotic") or (len(specs) > 1)
        floor_val = int(min_mapped_per_sample) if (min_mapped_per_sample is not None and min_mapped_per_sample > 0) else None
        ceil_val = int(max_mapped_per_sample) if (max_mapped_per_sample is not None and max_mapped_per_sample > 0) else None
        eff_delta_lfc_stop = float(delta_lfc_stop) if adaptive_stop else -1.0
        if not adaptive_stop:
            for r_ds in disc_manifest.runs:
                if r_ds.extra is not None:
                    r_ds.extra["_no_xsra_holdout"] = True
        loop_cfg = LoopConfig(
            contrast=contrast_list,
            design=design,
            source_mode=eff_source_mode,
            cache_dir=stream_cache,
            initial_fraction=max(0.0015, init_frac),
            growth=growth_val,
            max_iterations=12,
            min_iterations=2,
            max_bytes_pct=max_pct,
            delta_lfc_stop=eff_delta_lfc_stop,
            tech_var_stop=v_tech_target,
            zoom=enable_zoom,
            zoom_extra_fraction=min(0.01, max_pct / 100.0 * 0.15),
            length_offsets=use_length_offsets,
            followup_contrasts=followups,
            fetch_workers=min(8, max(1, threads)),
            sample_metadata=disc_meta_df,
            min_mapped_per_sample=floor_val,
            max_mapped_per_sample=ceil_val,
            abundant_sieve=bool(enable_abundant_filter),
            sieve_mode=filter_mode if filter_mode in ("auto", "include", "deplete") else "auto",
        )

        pan_state_dir = state_root / "panexpr_state"
        loop = Focaloop(catalog, disc_manifest, win_kernel, loop_cfg, pan_state_dir, log=_log)
        holdout_saved = False
        hold_accs: dict[str, RunAccumulator] = {}
        holdout_sample_totals: dict[str, float] = {}
        mapped_by_hold_run: dict[str, float] = {}
        bytes_by_run: dict[str, int] = {}
        try:
            rep = loop.run(close_streams=False)
            for rid, acc in loop.accs.items():
                st_obj = loop.streams.get(rid)
                bytes_by_run[rid] = int(st_obj.consumed_bytes) if st_obj is not None else int(acc.bytes_consumed)

            max_hold_wave_bytes = min(16 << 20, max(262_144, available_ram_bytes() // 64))
            decoy_set = catalog.decoy_ids
            pending_wave: list[tuple[str, list, list | None, Any]] = []
            pending_wave_bytes = 0

            def _flush_holdout_wave() -> None:
                nonlocal pending_wave_bytes
                if not pending_wave:
                    return
                for paired_flag in (True, False):
                    sub_w = [b for b in pending_wave if (b[2] is not None) == paired_flag]
                    if sub_w:
                        mapped_w = map_pooled(win_kernel, sub_w)
                        for rid_w, mres_w in mapped_w.items():
                            hold_accs[rid_w].add(mres_w)
                pending_wave.clear()
                pending_wave_bytes = 0

            if holdout_kind == "biological_sample" and hold_runs:
                hold_frac = min(max_pct / 100.0, max(0.15, rep.pct_archive / 100.0))
                fallback_hb = max(262_144, int(rep.bytes_global // max(1, len(disc_manifest.rna_runs))))
                mean_strand_p = (
                    float(np.mean([v for k, v in rep.strand_priors.items() if not disc_manifest.run(k).is_wgs]))
                    if rep.strand_priors
                    else 0.5
                )
                hold_strand_priors: dict[str, float] = {}
                for r in hold_runs:
                    rs_h = None
                    try:
                        rs_h = open_run_stream(r, eff_source_mode, stream_cache)
                        hb_target = (
                            max(262_144, min(r.total_bytes, int(round(r.total_bytes * hold_frac))))
                            if r.total_bytes > 0
                            else fallback_hb
                        )
                        acc_h = RunAccumulator(run=r, decoy_ids=decoy_set)
                        hold_accs[r.run_id] = acc_h
                        hold_strand_priors[r.run_id] = mean_strand_p
                        rem_h = hb_target
                        while rem_h > 0 and not rs_h.exhausted:
                            step_h = min(rem_h, max_hold_wave_bytes)
                            prev_h = rs_h.consumed_bytes
                            c1_h, c2_h = rs_h.advance_bytes(step_h)
                            delta_h = rs_h.consumed_bytes - prev_h
                            if not c1_h and delta_h <= 0:
                                break
                            rem_h -= max(step_h, delta_h)
                            if c1_h:
                                est_b = sum(len(s) * 2 for s, _ in c1_h) * (2 if c2_h is not None else 1)
                                if pending_wave and (pending_wave_bytes + est_b > max_hold_wave_bytes):
                                    _flush_holdout_wave()
                                pending_wave.append((r.run_id, c1_h, c2_h, acc_h.calibrator))
                                pending_wave_bytes += est_b
                        bytes_by_run[r.run_id] = int(rs_h.consumed_bytes)
                    except (OSError, RuntimeError) as io_exc:
                        _log(f"Biological holdout stream skipped for {r.run_id} ({type(io_exc).__name__} - {io_exc})")
                    finally:
                        if rs_h is not None and hasattr(rs_h, "close"):
                            rs_h.close()
                _flush_holdout_wave()
                hold_accs = {k: v for k, v in hold_accs.items() if v.n_reads > 0}
                if hold_accs:
                    tc_hold, _ = quantify_cohort(
                        hold_accs,
                        catalog,
                        dna_prob={},
                        dna_counts={},
                        strand_priors=hold_strand_priors,
                        em_iters=loop_cfg.em_iters,
                        include_posteriors=False,
                        include_decoys=False,
                    )
                    PanStateStore(pan_state_dir).write("target_counts_holdout", tc_hold, TARGET_COUNTS_SCHEMA)
                    holdout_saved = True
                    if tc_hold.num_rows > 0:
                        h_run_agg = tc_hold.select(["run_id", "effective_count"]).group_by("run_id").aggregate([("effective_count", "sum")])
                        mapped_by_hold_run = {
                            str(rid_h): float(val_h or 0.0)
                            for rid_h, val_h in zip(
                                h_run_agg.column("run_id").to_pylist(),
                                h_run_agg.column("effective_count_sum").to_pylist(),
                            )
                        }
                        h_smp_agg = tc_hold.select(["sample", "effective_count"]).group_by("sample").aggregate([("effective_count", "sum")])
                        holdout_sample_totals = {
                            str(smp_h): round(float(val_h or 0.0), 4)
                            for smp_h, val_h in zip(
                                h_smp_agg.column("sample").to_pylist(),
                                h_smp_agg.column("effective_count_sum").to_pylist(),
                            )
                        }
            else:
                # Technical split holdout: bounded slice from the open streams past discovery+zoom
                for r in disc_manifest.rna_runs:
                    rs = loop.streams.get(r.run_id)
                    owned_rs = False
                    try:
                        if rs is None:
                            used_b = bytes_by_run.get(r.run_id, 0)
                            if used_b + 131_072 >= r.total_bytes:
                                continue
                            rs = open_run_stream(r, eff_source_mode, stream_cache)
                            owned_rs = True
                            if isinstance(rs, XsraRunStream):
                                continue
                            rs.skip_bytes(used_b)
                        elif isinstance(rs, XsraRunStream):
                            continue

                        rem_after = rs.total_bytes - rs.consumed_bytes
                        if rs.exhausted or rem_after <= 131_072:
                            continue
                        hb_target = max(131_072, min(int(r.total_bytes * 0.005), 8 << 20, rem_after))
                        hr1: list = []
                        hr2: list | None = None
                        rem_h = hb_target
                        while rem_h > 0 and not rs.exhausted:
                            step_h = min(rem_h, max_hold_wave_bytes)
                            prev_h = rs.consumed_bytes
                            c1_h, c2_h = rs.advance_bytes(step_h)
                            delta_h = rs.consumed_bytes - prev_h
                            if not c1_h and delta_h <= 0:
                                break
                            rem_h -= max(step_h, delta_h)
                            if c1_h:
                                hr1.extend(c1_h)
                                if c2_h is not None:
                                    if hr2 is None:
                                        hr2 = []
                                    hr2.extend(c2_h)
                    except (OSError, RuntimeError) as io_exc:
                        _log(f"Holdout stream read skipped for {r.run_id} ({type(io_exc).__name__} - {io_exc})")
                        continue
                    finally:
                        if owned_rs and rs is not None and hasattr(rs, "close"):
                            rs.close()

                    if hr1:
                        acc_h = RunAccumulator(run=r, decoy_ids=decoy_set)
                        hold_accs[r.run_id] = acc_h
                        est_batch_b = sum(len(s) * 2 for s, _ in hr1) * (2 if hr2 is not None else 1)
                        if pending_wave and (pending_wave_bytes + est_batch_b > max_hold_wave_bytes):
                            _flush_holdout_wave()
                        pending_wave.append((r.run_id, hr1, hr2, acc_h.calibrator))
                        pending_wave_bytes += est_batch_b

                _flush_holdout_wave()
                if len(hold_accs) >= 2:
                    tc_hold, _ = quantify_cohort(
                        hold_accs,
                        catalog,
                        dna_prob={},
                        dna_counts={},
                        strand_priors=rep.strand_priors,
                        em_iters=max(20, loop_cfg.em_iters // 2),
                        include_posteriors=False,
                        include_decoys=False,
                    )
                    PanStateStore(pan_state_dir).write("target_counts_holdout", tc_hold, TARGET_COUNTS_SCHEMA)
                    holdout_saved = True
        finally:
            loop.close_streams()

        # Ensure zoom_context.json contract is persisted whenever target_counts_zoom.parquet was written (#66)
        zoom_pq = pan_state_dir / "target_counts_zoom.parquet"
        zoom_ctx_file = pan_state_dir / "zoom_context.json"
        if zoom_pq.is_file() and not zoom_ctx_file.is_file():
            zctx = getattr(loop, "_last_zoom_ctx", None) or {}
            ds_obj = zctx.get("depth_scale")
            ds_dict = {str(k): float(v) for k, v in ds_obj.items()} if ds_obj is not None else {}
            write_json(
                zoom_ctx_file,
                {
                    "zoomed_groups": [str(g) for g in zctx.get("groups", [])],
                    "sample_depth_scale": ds_dict,
                },
            )

        bridge_map = _build_ortholog_bridge_map(catalog)
        de_raw = rep.de_postzoom if (rep.de_postzoom is not None and not rep.de_postzoom.empty) else rep.de_prezoom
        stop_reason_low = str(rep.stop_reason or "").strip().lower()
        if stop_reason_low in ("budget_cap_reached", "converged_at_budget_cap", "max_bytes_pct_cap"):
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
        de_converged = bool(rep.converged) and stop_reason_low not in (
            "budget_cap_reached",
            "converged_at_budget_cap",
            "max_bytes_pct_cap",
        )
        de_df = _format_de_table(
            de_raw,
            bridge_map,
            stop_reason=rep.stop_reason,
            converged=de_converged,
        )
        Path(out_de).parent.mkdir(parents=True, exist_ok=True)
        de_df.to_csv(out_de, sep="\t", index=False, float_format="%.6g")

        if out_transcripts:
            tx_pq = pan_state_dir / "transcript_abundances.parquet"
            tx_df = pq.read_table(tx_pq).to_pandas() if tx_pq.exists() else pd.DataFrame()
            Path(out_transcripts).parent.mkdir(parents=True, exist_ok=True)
            tx_df.to_csv(out_transcripts, sep="\t", index=False, float_format="%.6g")

        # Column-projected Arrow aggregation without loading 50M-row DataFrame into pandas (#18)
        tc_proj = pq.read_table(pan_state_dir / "target_counts.parquet", columns=["run_id", "effective_count"])
        if tc_proj.num_rows > 0:
            tc_agg = tc_proj.group_by("run_id").aggregate([("effective_count", "sum")])
            mapped_by_run = {
                str(rid): float(val or 0.0)
                for rid, val in zip(tc_agg.column("run_id").to_pylist(), tc_agg.column("effective_count_sum").to_pylist())
            }
        else:
            mapped_by_run = {}
        del tc_proj
        mapped_by_run.update(mapped_by_hold_run)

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
                    "quantification_route": "raw_reads",
                    "archive_mb": r.total_bytes / 1e6,
                    "streamed_mb": sb / 1e6,
                    "pct_streamed": 100.0 * sb / tb,
                    "mapped_reads": int(round(mapped_by_run.get(r.run_id, 0.0))),
                }
            )

        # Require >0 mapped reads across EVERY RNA sample in the cohort, not only primary contrast levels (L9)
        mapped_by_sample: dict[str, float] = {}
        for r in manifest.rna_runs:
            if r.run_id in loop.accs:
                z_acc = getattr(loop.accs[r.run_id], "zoom", None)
                z_mapped = float(z_acc.n_mapped) if z_acc is not None else 0.0
                r_mapped = float(loop.accs[r.run_id].n_mapped) + z_mapped
            elif r.run_id in hold_accs:
                r_mapped = float(hold_accs[r.run_id].n_mapped)
            else:
                r_mapped = 0.0
            mapped_by_sample[r.sample] = mapped_by_sample.get(r.sample, 0.0) + r_mapped
        empty_samples = [s for s, m in mapped_by_sample.items() if m <= 0]
        if empty_samples:
            raise RuntimeError(
                f"Zero mapped reads in RNA sample(s): {', '.join(sorted(empty_samples))}. "
                "Verify FASTQ inputs, reference assembly match, or remote archive availability."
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
        zoom_dict = asdict(rep.zoom) if rep.zoom is not None else None
        if zoom_dict and "sieve_mode" in zoom_dict:
            zoom_dict["filter_mode"] = zoom_dict.pop("sieve_mode")
        regime_dict = regime_dec.as_dict()
        disc_streamed_bytes = int(rep.bytes_global + rep.bytes_zoom)
        hold_streamed_bytes = int(sum(bytes_by_run.get(r.run_id, 0) for r in hold_runs))
        cohort_streamed_bytes = disc_streamed_bytes + hold_streamed_bytes
        cohort_archive_bytes = int(manifest.total_archive_bytes)
        loop_summary = {
            "source_mode": eff_source_mode,
            "quantification_route": "raw_reads",
            "strand_mode": strand_label,
            "tournament_reads": len(r1),
            "tournament_seconds": round(t_tour, 2),
            "winner": winner,
            "iterations": rep.iterations,
            "stop_reason": rep.stop_reason,
            "binding_condition": rep.binding_condition,
            "effective_min_mapped_per_sample": rep.effective_min_mapped_per_sample,
            "converged": de_converged,
            "adaptive_stop": bool(adaptive_stop),
            "max_byte_fraction_effective": eff_max_byte_fraction,
            "user_set_max_byte_fraction": explicit_byte_cap,
            "floors_met": bool(rep.floors_met),
            "total_archive_bytes": disc_manifest.total_archive_bytes,
            "bytes_streamed_global": rep.bytes_global,
            "bytes_streamed_zoom": rep.bytes_zoom,
            "bytes_streamed_discovery": disc_streamed_bytes,
            "bytes_streamed_total": disc_streamed_bytes,
            "pct_archive_streamed": rep.pct_archive,
            "bytes_streamed_holdout": hold_streamed_bytes,
            "cohort_total_archive_bytes": cohort_archive_bytes,
            "cohort_bytes_streamed_total": cohort_streamed_bytes,
            "cohort_pct_archive_streamed": round(100.0 * cohort_streamed_bytes / max(1, cohort_archive_bytes), 4),
            "wall_seconds": round(time.time() - t_start, 2),
            "v_tech_target": v_tech_target,
            "delta_lfc_stop": delta_lfc_stop,
            "assembly_prior": {k: round(float(v), 4) for k, v in (rep.assembly_prior or {}).items()},
            "telemetry": rep.telemetry,
            "zoom": zoom_dict,
            "zoom_ran": bool(rep.zoom_ran),
            "followups": rep.followups,
            "malformed_skipped": rep.malformed_skipped,
            "skipped_unpaired_mates": rep.skipped_unpaired_mates,
            "holdout_saved": bool(holdout_saved),
            "holdout_kind": holdout_kind,
            "discovery_samples": sorted(disc_sample_set),
            "holdout_samples": sorted(hold_sample_set),
            "regime_decision": regime_dict,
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
        )
        _postprocess_panexpr_report_html(out_report, loop_summary)

        sample_meta_df = sample_meta_df.copy()
        sample_meta_df["quantification_route"] = "raw_reads"
        if sample_meta_df["quantification_route"].nunique() > 1:
            raise RuntimeError("Internal route invariant violated: mixed quantification_route in raw-read cohort")
        sample_meta_df.to_parquet(state_root / "sample_metadata.parquet", index=False)
        store = FocaloopStateStore(state_root)
        _init_empty_ledger(store, alpha_budget=0.05)
        holdout_meta = {
            "holdout_kind": holdout_kind,
            "holdout_saved": bool(holdout_saved),
            "discovery_samples": sorted(disc_sample_set),
            "holdout_samples": sorted(hold_sample_set),
            "sample_effective_counts": holdout_sample_totals,
            "parquet": (
                str(pan_state_dir / "target_counts_holdout.parquet")
                if holdout_saved
                else None
            ),
        }
        state_meta = {
            "engine": "panexpr",
            "version": __version__,
            "blueprint_id": "panexpr",
            "quantification_route": "raw_reads",
            "primary_contrast": contrast_list,
            "design": design,
            "organism_mode": org_mode,
            "length_offsets": use_length_offsets,
            "enable_bio_holdout": bool(enable_bio_holdout),
            "holdout_saved": bool(holdout_saved),
            "holdout_kind": holdout_kind,
            "discovery_samples": sorted(disc_sample_set),
            "holdout_samples": sorted(hold_sample_set),
            "holdout": holdout_meta,
            "tool_versions": {**tool_versions_info, "winner_kernel": str(winner)},
            "annotation_source": annotation_source_info,
            "regime_decision": regime_dict,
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


def prebuild_expressionloop_native_libs() -> dict[str, str]:
    """Compile and load all C99 shared libraries used by ExpressionLoop (PanExpr v2.4)."""
    from .panexpr import _fast_c
    from .panexpr._medvedev_compile import compile_c_lib

    pan_dir = Path(_fast_c.__file__).resolve().parent
    built: dict[str, str] = {}
    em_lib = _fast_c.get_fast_lib()
    if em_lib is None:
        raise RuntimeError("Failed to compile panexpr v2.4 _fast_c shared library")
    built["panexpr_fast_c"] = str(getattr(em_lib, "_name", "loaded"))
    for name, src in (
        ("island_pc", "island_pc_core.c"),
        ("ust", "ust_kernel.c"),
        ("sam_unordered", "sam_unordered_core.c"),
        ("dothash", "dothash_sketch.c"),
    ):
        lib = compile_c_lib(name, pan_dir / src)
        built[f"panexpr_{name}"] = str(getattr(lib, "_name", "loaded"))
    from .panexpr.logan_expr import ensure_expr_logan_bins

    prep_bin, ec_bin = ensure_expr_logan_bins()
    built["panexpr_prep_expr_unitigs"] = str(prep_bin)
    built["panexpr_expr_sam_ec_v2"] = str(ec_bin)
    return built
