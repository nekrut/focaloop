"""Abundance-weighted Logan k=31 unitig streaming and profiling route for Focaloop MetaLoop."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from ..logan import (
    fetch_ena_run_lengths,
    is_insdc_run,
    logan_unitigs_url,
    probe_logan_runs,
)
from ..panexpr.logan_expr import invert_logan_poisson_ge2, is_logan_unitig_fasta
from . import secure_user_cache_dir
from .io_ingest import (
    SampleReadInput,
    clean_sample_id,
    deduplicate_identifiers,
    open_text_any,
    sanitize_identifier,
    sniff_file_kind,
)

_COMPILE_LOCK = threading.Lock()
_INDEX_LOCK = threading.Lock()
_CIGAR_OP_RE = re.compile(r"([0-9]+)([MIDNSHP=X])")
_LU_QNAME_RE = re.compile(r"^focaloop_lu\d+_(\d+)_(\d+)$")
_INSDC_TOKEN_RE = re.compile(r"\b([SED]RR[0-9]{5,12})\b", re.IGNORECASE)

_PREP_META_UNITIGS_C = r"""
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Mode 1: prep_meta_unitigs --filter-mapped-sam
 * Streams SAM on stdin and writes only mapped (non-header, !(flag & 4), !(flag & 0xE00)) lines to stdout. */
static int filter_mapped_sam(void) {
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    while ((n = getline(&line, &cap, stdin)) > 0) {
        if (line[0] == '@') continue;
        char *tab1 = memchr(line, '\t', (size_t)n);
        if (!tab1) continue;
        int flag = atoi(tab1 + 1);
        if (flag & 0xE04) continue; /* unmapped (0x4), QC-fail (0x200), dup (0x400), supp (0x800) */
        if (fwrite(line, 1, (size_t)n, stdout) != (size_t)n) {
            free(line);
            return 2;
        }
    }
    free(line);
    return fflush(stdout) == 0 ? 0 : 2;
}

static double parse_header_ka(const char *hdr, size_t seq_len) {
    const char *p = strstr(hdr, "ka:f:");
    if (!p) p = strstr(hdr, "km:f:");
    if (p) {
        double v = atof(p + 5);
        return v > 0.0 ? v : 2.0;
    }
    const char *kc = strstr(hdr, "KC:i:");
    if (!kc) kc = strstr(hdr, "kc:i:");
    if (kc) {
        double c = atof(kc + 5);
        double n_km = seq_len > 30 ? (double)(seq_len - 30) : 1.0;
        double v = c / n_km;
        return v > 0.0 ? v : 2.0;
    }
    return 2.0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--filter-mapped-sam") == 0) {
        return filter_mapped_sam();
    }
    double min_ka = (argc >= 2) ? atof(argv[1]) : 0.0;
    double read_len = (argc >= 3) ? atof(argv[2]) : 125.0;
    if (read_len < 31.0) read_len = 31.0;
    long rlen10 = (long)llround(read_len * 10.0);
    if (rlen10 < 310) rlen10 = 310;

    char *line = NULL;
    size_t lcap = 0;
    ssize_t n;

    char *hdr = NULL;
    size_t hcap = 0;
    char *seq = NULL;
    size_t scap = 0, slen = 0;

    uint64_t n_total = 0;
    uint64_t n_kept = 0;
    uint64_t bp_total = 0;
    uint64_t bp_kept = 0;
    double kmer_mass_total = 0.0;
    double kmer_mass_kept = 0.0;

    while ((n = getline(&line, &lcap, stdin)) > 0) {
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) {
            line[--n] = '\0';
        }
        if (n == 0) continue;
        if (line[0] == '>') {
            if (hdr && slen >= 31) {
                n_total++;
                bp_total += (uint64_t)slen;
                double ka = parse_header_ka(hdr, slen);
                double km = (double)(slen - 30) * ka;
                kmer_mass_total += km;
                if (ka >= min_ka) {
                    long ka1000 = (long)llround(ka * 1000.0);
                    if (ka1000 < 1) ka1000 = 1;
                    if (fprintf(stdout, ">focaloop_lu%llu_%ld_%ld\n",
                                (unsigned long long)n_kept, ka1000, rlen10) < 0) {
                        free(line); free(hdr); free(seq);
                        return 2;
                    }
                    if (fwrite(seq, 1, slen, stdout) != slen || fputc('\n', stdout) == EOF) {
                        free(line); free(hdr); free(seq);
                        return 2;
                    }
                    n_kept++;
                    bp_kept += (uint64_t)slen;
                    kmer_mass_kept += km;
                }
            }
            if ((size_t)n + 1 > hcap) {
                hcap = (size_t)n + 256;
                char *nh = (char *)realloc(hdr, hcap);
                if (!nh) { free(line); free(hdr); free(seq); return 2; }
                hdr = nh;
            }
            memcpy(hdr, line, (size_t)n + 1);
            slen = 0;
        } else {
            if (slen + (size_t)n + 1 > scap) {
                size_t ncap = (scap == 0) ? 4096 : scap * 2;
                while (ncap < slen + (size_t)n + 1) ncap *= 2;
                char *ns = (char *)realloc(seq, ncap);
                if (!ns) { free(line); free(hdr); free(seq); return 2; }
                seq = ns;
                scap = ncap;
            }
            for (ssize_t i = 0; i < n; ++i) {
                unsigned char c = (unsigned char)line[i];
                if (!isspace(c)) {
                    seq[slen++] = (char)toupper(c);
                }
            }
            seq[slen] = '\0';
        }
    }

    if (hdr && slen >= 31) {
        n_total++;
        bp_total += (uint64_t)slen;
        double ka = parse_header_ka(hdr, slen);
        double km = (double)(slen - 30) * ka;
        kmer_mass_total += km;
        if (ka >= min_ka) {
            long ka1000 = (long)llround(ka * 1000.0);
            if (ka1000 < 1) ka1000 = 1;
            if (fprintf(stdout, ">focaloop_lu%llu_%ld_%ld\n",
                        (unsigned long long)n_kept, ka1000, rlen10) < 0 ||
                fwrite(seq, 1, slen, stdout) != slen ||
                fputc('\n', stdout) == EOF) {
                free(line); free(hdr); free(seq);
                return 2;
            }
            n_kept++;
            bp_kept += (uint64_t)slen;
            kmer_mass_kept += km;
        }
    }

    free(line);
    free(hdr);
    free(seq);
    if (fflush(stdout) != 0) return 2;
    fprintf(stderr,
            "{\"n_unitigs_total\":%llu,\"n_unitigs_kept\":%llu,"
            "\"unitig_bp_total\":%llu,\"unitig_bp_kept\":%llu,"
            "\"kmer_mass_total\":%.3f,\"kmer_mass_kept\":%.3f}\n",
            (unsigned long long)n_total,
            (unsigned long long)n_kept,
            (unsigned long long)bp_total,
            (unsigned long long)bp_kept,
            kmer_mass_total,
            kmer_mass_kept);
    return 0;
}
"""


@dataclass
class LoganMetaSampleSpec:
    sample_id: str
    accession: str = ""
    local_path: Path | None = None
    url: str = ""
    compressed_bytes: int = 0
    read_len: float = 125.0
    read_count: int = 0
    base_count: int = 0
    fastq_bytes: int = 0
    group: str = "cohort"


def compile_prep_meta_unitigs_bin() -> Path:
    """Compile and cache the C99 MetaLoop Logan unitig streaming preprocessor."""
    cache_dir = secure_user_cache_dir("focaloop_meta_logan")
    src_hash = hashlib.sha256(_PREP_META_UNITIGS_C.encode("utf-8")).hexdigest()[:16]
    bin_p = cache_dir / f"prep_meta_unitigs_{src_hash}"
    if bin_p.is_file() and os.access(bin_p, os.X_OK):
        return bin_p
    with _COMPILE_LOCK:
        if bin_p.is_file() and os.access(bin_p, os.X_OK):
            return bin_p
        cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No C compiler (gcc/cc/clang) found on PATH for MetaLoop Logan preprocessor")
        src_p = cache_dir / f"prep_meta_unitigs_{src_hash}_{os.getpid()}.c"
        tmp_b = cache_dir / f"prep_meta_unitigs_{src_hash}_{os.getpid()}.tmp"
        src_p.write_text(_PREP_META_UNITIGS_C, encoding="utf-8")
        try:
            res = subprocess.run(
                [cc, "-O3", "-Wall", "-Wextra", str(src_p), "-lm", "-o", str(tmp_b)],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Failed compiling MetaLoop Logan C preprocessor: {res.stderr.strip()}")
            os.chmod(tmp_b, 0o700)
            os.replace(tmp_b, bin_p)
        finally:
            src_p.unlink(missing_ok=True)
            tmp_b.unlink(missing_ok=True)
    return bin_p


def is_logan_unitigs_stream(path: str | Path | None) -> bool:
    """Return True if *path* contains MetaLoop abundance-annotated Logan unitigs (`focaloop_lu...`)."""
    if not path:
        return False
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        with open_text_any(p) as fh:
            for _ in range(16):
                ln = fh.readline()
                if not ln:
                    break
                s = ln.strip()
                if not s:
                    continue
                if s[0] in ("@", ">"):
                    tok = s[1:].split(None, 1)[0]
                    return _LU_QNAME_RE.match(tok) is not None
                return False
    except Exception:
        return False
    return False


def parse_lu_qname(qname: str) -> tuple[float, float] | None:
    """Extract `(ka, read_len)` from `focaloop_lu<idx>_<ka1000>_<rlen10>`."""
    m = _LU_QNAME_RE.match(str(qname or "").strip())
    if not m:
        return None
    ka = max(0.001, float(int(m.group(1))) / 1000.0)
    rlen = max(31.0, float(int(m.group(2))) / 10.0)
    return ka, rlen


def effective_kmer_per_base(read_len: float, per_base_err: float = 0.003) -> float:
    """Expected error-free 31-mers generated per covered genomic base at 1x read coverage."""
    r = max(31.0, float(read_len))
    span_frac = max(1.0, r - 30.0) / r
    err_survival = (1.0 - max(0.0, min(0.05, float(per_base_err)))) ** 31
    return max(0.08, span_frac * err_survival)


def _find_cached_logan_unitig_file(acc: str) -> Path | None:
    acc_u = acc.strip().upper()
    for env_key in ("FOCALOOP_SRA_CACHE_DIR", "FOCALOOP_DB_CACHE_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if not raw:
            continue
        for part in raw.split(os.pathsep):
            cp = Path(part)
            if not cp.is_dir():
                continue
            for sfx in (".unitigs.fa.zst", ".unitigs.fa.gz", ".unitigs.fa", ".unitigs.fasta.zst", ".unitigs.fasta.gz", ".unitigs.fasta"):
                cand = cp / f"{acc_u}{sfx}"
                if cand.is_file() and cand.stat().st_size > 100:
                    return cand
    return None


def _extract_sra_accessions_from_file(acc_list_path: Path) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    with open_text_any(acc_list_path) as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            for m in _INSDC_TOKEN_RE.finditer(s):
                acc = m.group(1).upper()
                if acc not in seen:
                    seen.add(acc)
                    out.append(acc)
    return out


def resolve_metaloop_logan_cohort(
    *,
    logan_mode: str,
    mode: str,
    reads: Sequence[str | Path] | None,
    reads_r1: Sequence[str | Path] | None,
    reads_r2: Sequence[str | Path] | None,
    read_ids: Sequence[str] | None,
    single_read_ids: Sequence[str] | None,
    sra_accession_list: str | Path | None,
    manifest_path: str | Path | None,
    meta_df: pd.DataFrame | None,
    feature_table_path: str | Path | None,
    otu_tables: Sequence[str | Path] | None,
    demux_qza: str | Path | None,
    mux_r1: str | Path | None,
    assemblies: Sequence[str | Path] | None,
    disallow_local_manifest_paths: bool = False,
    pick_group_fn: Callable[[pd.DataFrame | None, str], str] | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[str, list[LoganMetaSampleSpec]]:
    """Resolve uniform MetaLoop quantification route (`logan_unitigs` vs `raw_reads`) and enforce P0.4 safeguards."""
    eff_lm = str(logan_mode or "auto").strip().lower()
    if eff_lm not in ("auto", "logan_only", "off"):
        raise ValueError(f"Unsupported --logan-mode {logan_mode!r} (expected auto, logan_only, or off)")
    req_mode = str(mode or "auto").strip().lower()
    _log = log or (lambda m: print(f"[focaloop-metaloop] {m}", flush=True))
    _pick_grp = pick_group_fn or (lambda _m, _s: "cohort")

    if feature_table_path or otu_tables:
        if eff_lm == "logan_only":
            raise ValueError("Precomputed feature/OTU tables cannot be used with --logan-mode logan_only")
        return "precomputed_table", []

    if demux_qza or mux_r1 or (reads and len(reads) == 1 and Path(reads[0]).is_file() and sniff_file_kind(reads[0]) == "qza"):
        if eff_lm == "logan_only":
            raise ValueError("Amplicon demux archives (.qza / EMP multiplexed FASTQ) cannot be used with --logan-mode logan_only")
        return "raw_reads", []

    # 1. Inspect local files from --reads, --reads-r1/--reads-r2, and local manifest rows
    local_logan_specs: list[LoganMetaSampleSpec] = []
    local_raw_ids: list[str] = []

    if reads_r1 and reads_r2:
        if len(reads_r1) != len(reads_r2):
            raise ValueError(f"Mismatched --reads-r1 ({len(reads_r1)}) and --reads-r2 ({len(reads_r2)}) lengths")
        for idx, (p1, p2) in enumerate(zip(reads_r1, reads_r2)):
            sid = clean_sample_id(read_ids[idx]) if (read_ids and idx < len(read_ids)) else clean_sample_id(str(p1))
            if is_logan_unitig_fasta(p1) or is_logan_unitig_fasta(p2):
                raise ValueError(
                    f"Sample {sid!r} passed Logan unitig FASTA via paired --reads-r1/--reads-r2; "
                    "pass single-file unitig FASTAs via --reads or manifest."
                )
            local_raw_ids.append(sid)

    if reads:
        for idx, p_raw in enumerate(reads):
            p = Path(p_raw)
            if single_read_ids and idx < len(single_read_ids):
                raw_sid = single_read_ids[idx]
            elif read_ids and idx < len(read_ids):
                raw_sid = read_ids[idx]
            else:
                raw_sid = p.name
            sid = clean_sample_id(raw_sid, strip_mate_suffix=not is_logan_unitig_fasta(p))
            for sfx in (".unitigs.fa.zst", ".unitigs.fa.gz", ".unitigs.fa", ".unitigs.fasta.zst", ".unitigs.fasta.gz", ".unitigs.fasta"):
                if str(raw_sid).lower().endswith(sfx):
                    sid = sanitize_identifier(str(raw_sid)[: -len(sfx)], default=sid)
                    break
            if is_logan_unitig_fasta(p):
                local_logan_specs.append(
                    LoganMetaSampleSpec(
                        sample_id=sid,
                        local_path=p,
                        compressed_bytes=p.stat().st_size if p.is_file() else 0,
                        group=_pick_grp(meta_df, sid),
                    )
                )
            else:
                local_raw_ids.append(sid)

    # Check manifest for either local unitig/raw files OR INSDC run accessions when no CLI reads/sra_accession_list supplied
    manifest_sra_rows: list[tuple[str, str, str, float, int, int]] = []
    if not reads and not reads_r1 and not sra_accession_list and meta_df is not None and not meta_df.empty:
        cols_low = {str(c).lower(): str(c) for c in meta_df.columns}
        acc_c = next((cols_low[k] for k in ("run_accession", "accession", "sra_accession", "run") if k in cols_low), None)
        r1_c = next((cols_low[k] for k in ("r1", "forward", "run_or_url", "filepath") if k in cols_low), None)
        r2_c = next((cols_low[k] for k in ("r2", "reverse") if k in cols_low), None)
        rl_c = next((cols_low[k] for k in ("read_len", "read_length", "avgspotlen") if k in cols_low), None)
        rc_c = next((cols_low[k] for k in ("read_count", "spots") if k in cols_low), None)
        bc_c = next((cols_low[k] for k in ("base_count", "bases") if k in cols_low), None)
        mdir = Path(manifest_path).parent if manifest_path else Path(".")

        if r1_c:
            for sid_idx, row in meta_df.iterrows():
                v1 = str(row[r1_c]).strip()
                if not v1:
                    continue
                v2 = str(row[r2_c]).strip() if (r2_c and str(row[r2_c]).strip()) else ""
                if is_insdc_run(v1) and not v2:
                    rl_v = float(row[rl_c]) if (rl_c and str(row[rl_c]).replace(".", "", 1).isdigit()) else 0.0
                    rc_v = int(float(row[rc_c])) if (rc_c and str(row[rc_c]).replace(".", "", 1).isdigit()) else 0
                    bc_v = int(float(row[bc_c])) if (bc_c and str(row[bc_c]).replace(".", "", 1).isdigit()) else 0
                    sid_clean = sanitize_identifier(str(sid_idx))
                    manifest_sra_rows.append((sid_clean, v1.upper(), _pick_grp(meta_df, sid_clean), rl_v, rc_v, bc_v))
                    continue
                if disallow_local_manifest_paths:
                    continue
                p1 = Path(v1) if Path(v1).is_file() else (mdir / v1)
                if not p1.is_file():
                    continue
                p2 = (Path(v2) if Path(v2).is_file() else (mdir / v2)) if v2 else None
                sid_clean = sanitize_identifier(str(sid_idx))
                if (p2 is None or not p2.is_file()) and is_logan_unitig_fasta(p1):
                    rl_v = float(row[rl_c]) if (rl_c and str(row[rl_c]).replace(".", "", 1).isdigit()) else 125.0
                    rc_v = int(float(row[rc_c])) if (rc_c and str(row[rc_c]).replace(".", "", 1).isdigit()) else 0
                    bc_v = int(float(row[bc_c])) if (bc_c and str(row[bc_c]).replace(".", "", 1).isdigit()) else 0
                    if rl_v <= 0.0 and rc_v > 0 and bc_v > 0:
                        rl_v = max(31.0, float(bc_v) / float(rc_v))
                    local_logan_specs.append(
                        LoganMetaSampleSpec(
                            sample_id=sid_clean,
                            local_path=p1,
                            compressed_bytes=p1.stat().st_size,
                            read_len=max(31.0, rl_v if rl_v > 0.0 else 125.0),
                            read_count=rc_v,
                            base_count=bc_v,
                            group=_pick_grp(meta_df, sid_clean),
                        )
                    )
                else:
                    local_raw_ids.append(sid_clean)
        elif acc_c:
            for sid_idx, row in meta_df.iterrows():
                vacc = str(row[acc_c]).strip().upper()
                if not is_insdc_run(vacc):
                    continue
                rl_v = float(row[rl_c]) if (rl_c and str(row[rl_c]).replace(".", "", 1).isdigit()) else 0.0
                rc_v = int(float(row[rc_c])) if (rc_c and str(row[rc_c]).replace(".", "", 1).isdigit()) else 0
                bc_v = int(float(row[bc_c])) if (bc_c and str(row[bc_c]).replace(".", "", 1).isdigit()) else 0
                sid_clean = sanitize_identifier(str(sid_idx))
                manifest_sra_rows.append((sid_clean, vacc, _pick_grp(meta_df, sid_clean), rl_v, rc_v, bc_v))

    sra_accs: list[str] = []
    if sra_accession_list and Path(sra_accession_list).is_file():
        sra_accs = _extract_sra_accessions_from_file(Path(sra_accession_list))
        if not sra_accs:
            raise ValueError(f"No valid SRR/ERR/DRR run accessions found in {sra_accession_list}")

    # P0.4 mixed-cohort checks across local unitig FASTAs, local raw FASTQs, and SRA accessions
    if local_logan_specs and local_raw_ids:
        raise ValueError(
            f"Mixing Logan unitigs ({len(local_logan_specs)} sample(s), e.g. {local_logan_specs[0].sample_id}) "
            f"and raw reads ({len(local_raw_ids)} sample(s), e.g. {local_raw_ids[0]}) in a single MetaLoop cohort "
            "is not allowed because it introduces a route-confounded batch effect. Run uniform Logan unitigs or uniform raw reads."
        )

    if local_logan_specs and (sra_accs or manifest_sra_rows) and eff_lm == "off":
        raise ValueError(
            "Local Logan unitig FASTA inputs cannot be run with --logan-mode off. "
            "Pass uniform raw FASTQ reads or use --logan-mode auto / logan_only."
        )

    if local_logan_specs and not sra_accs and not manifest_sra_rows:
        if eff_lm == "off":
            raise ValueError(
                f"Detected {len(local_logan_specs)} local Logan unitig FASTA input(s), which cannot be quantified with --logan-mode off. "
                "Use --logan-mode auto or --logan-mode logan_only."
            )
        if req_mode in ("amplicon", "mag"):
            raise ValueError(
                f"MetaLoop mode={req_mode!r} requires raw sequencing reads or assemblies rather than k=31 Logan unitigs."
            )
        dedup = deduplicate_identifiers([sp.sample_id for sp in local_logan_specs])
        for sp, did in zip(local_logan_specs, dedup):
            sp.sample_id = did
        _log(
            f"Detected uniform local Logan unitig FASTA cohort ({len(local_logan_specs)} sample(s)) "
            "- using abundance-weighted Logan unitig profiling across all samples."
        )
        return "logan_unitigs", local_logan_specs

    if eff_lm == "off":
        return "raw_reads", []

    if req_mode in ("amplicon", "mag") or (assemblies and not sra_accs and not manifest_sra_rows):
        if eff_lm == "logan_only":
            raise ValueError(
                f"MetaLoop --logan-mode logan_only supports shotgun metagenomic profiling (mode='shotgun' or 'auto'), not mode={req_mode!r}."
            )
        return "raw_reads", []

    if local_raw_ids:
        if eff_lm == "logan_only":
            raise ValueError(
                f"--logan-mode logan_only was requested, but {len(local_raw_ids)} local raw-read sample(s) "
                f"({', '.join(local_raw_ids[:5])}) were supplied."
            )
        if sra_accs or manifest_sra_rows:
            _log(
                f"Cohort combines {len(local_raw_ids)} local raw FASTQ sample(s) with INSDC run accession(s) "
                "- using uniform raw-read streaming across all samples to avoid mixing routes."
            )
        return "raw_reads", []

    # Build unified INSDC accession list (combined with any local_logan_specs if user passed cached + remote unitigs)
    acc_entries: list[tuple[str, str, str, float, int, int]] = []
    if sra_accs:
        for acc in sra_accs:
            acc_entries.append((acc, acc, _pick_grp(meta_df, acc), 0.0, 0, 0))
    if manifest_sra_rows:
        acc_entries.extend(manifest_sra_rows)

    if not acc_entries:
        if eff_lm == "logan_only":
            raise ValueError("--logan-mode logan_only requires INSDC run accessions (SRR/ERR/DRR) or local Logan unitig FASTA files")
        return "raw_reads", []

    cached_by_acc: dict[str, Path] = {}
    to_probe: list[str] = []
    for _sid, acc, _grp, _rl, _rc, _bc in acc_entries:
        cp = _find_cached_logan_unitig_file(acc)
        if cp is not None:
            cached_by_acc[acc] = cp
        elif acc not in to_probe:
            to_probe.append(acc)

    probe_res = probe_logan_runs(to_probe, kind="unitigs") if to_probe else {"probes": {}, "logan_runs": [], "fallback_runs": []}
    probes_map: dict[str, dict[str, Any]] = probe_res.get("probes", {})

    avail_specs: list[LoganMetaSampleSpec] = list(local_logan_specs)
    missing_accs: list[str] = []
    for sid, acc, grp, rl_m, rc_m, bc_m in acc_entries:
        if acc in cached_by_acc:
            cp = cached_by_acc[acc]
            avail_specs.append(
                LoganMetaSampleSpec(
                    sample_id=sid,
                    accession=acc,
                    local_path=cp,
                    compressed_bytes=cp.stat().st_size,
                    read_len=rl_m,
                    read_count=rc_m,
                    base_count=bc_m,
                    group=grp,
                )
            )
        elif probes_map.get(acc, {}).get("available"):
            pr = probes_map[acc]
            avail_specs.append(
                LoganMetaSampleSpec(
                    sample_id=sid,
                    accession=acc,
                    url=str(pr.get("url") or logan_unitigs_url(acc)),
                    compressed_bytes=int(pr.get("content_length") or 0),
                    read_len=rl_m,
                    read_count=rc_m,
                    base_count=bc_m,
                    group=grp,
                )
            )
        else:
            missing_accs.append(acc)

    n_tot = len(local_logan_specs) + len(acc_entries)
    n_ok = len(avail_specs)
    if missing_accs:
        if local_logan_specs:
            raise ValueError(
                f"Cohort combines local Logan unitig FASTAs with {len(missing_accs)} INSDC run(s) unavailable on Logan "
                f"({', '.join(missing_accs[:5])}), which would mix quantification routes."
            )
        if eff_lm == "logan_only":
            raise ValueError(
                f"--logan-mode logan_only requires all runs on s3://logan-pub/u/, "
                f"but {len(missing_accs)}/{n_tot} accession(s) were unavailable: {', '.join(missing_accs[:8])}"
            )
        _log(
            f"Logan probe: {n_ok}/{n_tot} runs usable - falling back to uniform raw-read streaming "
            "to keep quantification consistent across all samples."
        )
        return "raw_reads", []

    need_len_accs = sorted({sp.accession for sp in avail_specs if sp.accession and sp.read_len <= 0.0})
    ena_meta = fetch_ena_run_lengths(need_len_accs) if need_len_accs else {}
    for sp in avail_specs:
        em = ena_meta.get(sp.accession, {})
        if sp.read_len <= 0.0:
            sp.read_len = float(em.get("read_len") or 125.0)
        if sp.read_count <= 0:
            sp.read_count = int(em.get("read_count") or 0)
        if sp.base_count <= 0:
            sp.base_count = int(em.get("base_count") or 0)
        sp.fastq_bytes = int(em.get("fastq_bytes") or 0)

    dedup = deduplicate_identifiers([sp.sample_id for sp in avail_specs])
    for sp, did in zip(avail_specs, dedup):
        sp.sample_id = did

    tot_mb = sum(sp.compressed_bytes for sp in avail_specs) / 1e6
    _log(
        f"Logan probe: {len(avail_specs)}/{len(avail_specs)} runs available on logan-pub/u/ "
        f"({tot_mb:.1f} MB total compressed unitigs)"
    )
    return "logan_unitigs", avail_specs


def stage_logan_meta_cohort(
    specs: Sequence[LoganMetaSampleSpec],
    work_dir: Path,
    *,
    logan_min_ka: float = 0.0,
) -> tuple[list[SampleReadInput], dict[str, dict[str, Any]]]:
    """Stream and preprocess Logan unitig archives into compact abundance-tagged FASTA(.gz) files (0 B raw FASTQ)."""
    prep_bin = compile_prep_meta_unitigs_bin()
    stage_dir = work_dir / "logan_unitigs_staged"
    stage_dir.mkdir(parents=True, exist_ok=True)
    zstd_bin = shutil.which("zstd")
    curl_bin = shutil.which("curl")
    gzip_bin = shutil.which("gzip")

    samples_out: list[SampleReadInput] = []
    telemetry_by_sid: dict[str, dict[str, Any]] = {}

    for idx, sp in enumerate(specs):
        safe_id = f"{idx}_{sanitize_identifier(sp.sample_id)}"
        out_fa_gz = stage_dir / f"{safe_id}_logan.fa.gz"
        eff_rlen = max(31.0, float(sp.read_len if sp.read_len > 0 else 125.0))

        # Build streaming decompression source command
        p_curl: subprocess.Popen[bytes] | None = None
        p_dec: subprocess.Popen[bytes] | None = None
        raw_fh = None
        try:
            if sp.local_path is not None and sp.local_path.is_file():
                lp = sp.local_path
                with open(lp, "rb") as mfh:
                    mg = mfh.read(4)
                if mg == b"\x28\xb5\x2f\xfd":
                    if not zstd_bin:
                        raise RuntimeError("zstd binary required to stream .zst Logan unitigs")
                    p_dec = subprocess.Popen([zstd_bin, "-dc", str(lp)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    prep_stdin = p_dec.stdout
                elif mg[:2] == b"\x1f\x8b":
                    if not gzip_bin:
                        raise RuntimeError("gzip binary required to stream .gz Logan unitigs")
                    p_dec = subprocess.Popen([gzip_bin, "-dc", str(lp)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    prep_stdin = p_dec.stdout
                else:
                    raw_fh = open(lp, "rb")
                    prep_stdin = raw_fh
            else:
                if not curl_bin or not zstd_bin:
                    raise RuntimeError("curl and zstd binaries are required on PATH to stream public Logan unitigs")
                p_curl = subprocess.Popen(
                    [curl_bin, "-4", "-fsSL", "--retry", "3", "--retry-delay", "1", sp.url],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                p_dec = subprocess.Popen(
                    [zstd_bin, "-dc"],
                    stdin=p_curl.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                assert p_curl.stdout is not None
                p_curl.stdout.close()
                prep_stdin = p_dec.stdout

            p_prep = subprocess.Popen(
                [str(prep_bin), f"{max(0.0, float(logan_min_ka)):.4f}", f"{eff_rlen:.2f}"],
                stdin=prep_stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if p_dec is not None and p_dec.stdout is not None:
                p_dec.stdout.close()
            if raw_fh is not None:
                raw_fh.close()
                raw_fh = None

            assert p_prep.stdout is not None
            with gzip.open(out_fa_gz, "wb", compresslevel=1) as gzf:
                shutil.copyfileobj(p_prep.stdout, gzf, length=262144)
            p_prep.stdout.close()
            prep_err_b = p_prep.stderr.read() if p_prep.stderr is not None else b""
            if p_prep.stderr is not None:
                p_prep.stderr.close()
            rc_prep = p_prep.wait()
            rc_dec = p_dec.wait() if p_dec is not None else 0
            rc_curl = p_curl.wait() if p_curl is not None else 0
        finally:
            if raw_fh is not None:
                raw_fh.close()

        if rc_curl != 0 or rc_dec != 0 or rc_prep != 0:
            raise RuntimeError(
                f"Failed streaming Logan unitigs for {sp.sample_id!r} "
                f"(curl={rc_curl}, decomp={rc_dec}, prep={rc_prep}): {prep_err_b.decode('utf-8', errors='replace').strip()}"
            )

        stats_txt = prep_err_b.decode("utf-8", errors="replace").strip().splitlines()
        st_json = json.loads(stats_txt[-1]) if stats_txt else {}
        kpb = effective_kmer_per_base(eff_rlen)
        kmer_mass_kept = float(st_json.get("kmer_mass_kept", 0.0))
        est_equiv_bases = int(round(kmer_mass_kept / kpb))
        est_equiv_reads = int(round(est_equiv_bases / eff_rlen))

        telemetry_by_sid[sp.sample_id] = {
            "sample_id": sp.sample_id,
            "accession": sp.accession,
            "quantification_route": "logan_unitigs",
            "read_len": round(eff_rlen, 2),
            "sra_read_count": int(sp.read_count),
            "sra_base_count": int(sp.base_count),
            "fastq_bytes": int(sp.fastq_bytes),
            "logan_compressed_bytes": int(sp.compressed_bytes),
            "est_equiv_reads": max(int(sp.read_count), est_equiv_reads),
            "est_equiv_bases": max(int(sp.base_count), est_equiv_bases),
            **st_json,
        }
        samples_out.append(SampleReadInput(sample_id=sp.sample_id, r1=out_fa_gz, r2=None, group=sp.group))

    return samples_out, telemetry_by_sid


def _ensure_Plain_Ref_And_Index(ref_fasta: Path, cache_root: Path) -> tuple[Path, dict[str, int], str, Path]:
    """Decompress/stage reference FASTA if needed and build a reusable bwa-mem2 / bwa index."""
    cache_root.mkdir(parents=True, exist_ok=True)
    st = ref_fasta.stat()
    key = hashlib.sha256(f"{ref_fasta.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:14]
    idx_dir = cache_root / f"ref_{key}"
    plain_fa = idx_dir / "targets.fa"
    lens_json = idx_dir / "ref_lens.json"
    bwa_mem2 = shutil.which("bwa-mem2")
    bwa_classic = shutil.which("bwa")
    aligner = "bwa-mem2" if bwa_mem2 else ("bwa" if bwa_classic else "minimap2")

    with _INDEX_LOCK:
        idx_dir.mkdir(parents=True, exist_ok=True)
        if not plain_fa.is_file() or not lens_json.is_file():
            ref_lens: dict[str, int] = {}
            cur_id: str | None = None
            cur_l = 0
            with open_text_any(ref_fasta) as fi, open(plain_fa, "w", encoding="utf-8") as fo:
                for ln in fi:
                    if ln.startswith(">"):
                        if cur_id is not None:
                            ref_lens[cur_id] = max(1, cur_l)
                        cur_id = ln[1:].strip().split()[0]
                        cur_l = 0
                        fo.write(f">{cur_id}\n")
                    elif cur_id is not None:
                        s = ln.strip()
                        cur_l += len(s)
                        fo.write(s + "\n")
                if cur_id is not None:
                    ref_lens[cur_id] = max(1, cur_l)
            lens_json.write_text(json.dumps(ref_lens), encoding="utf-8")
        else:
            ref_lens = {str(k): int(v) for k, v in json.loads(lens_json.read_text(encoding="utf-8")).items()}

        if aligner == "bwa-mem2" and bwa_mem2:
            if not Path(f"{plain_fa}.bwt.2bit.64").is_file():
                res = subprocess.run([bwa_mem2, "index", str(plain_fa)], capture_output=True, text=True)
                if res.returncode != 0:
                    aligner = "bwa" if bwa_classic else "minimap2"
        if aligner == "bwa" and bwa_classic:
            if not Path(f"{plain_fa}.bwt").is_file():
                res = subprocess.run([bwa_classic, "index", str(plain_fa)], capture_output=True, text=True)
                if res.returncode != 0:
                    aligner = "minimap2"

    return plain_fa, ref_lens, aligner, idx_dir


def _build_unitig_align_cmd(aligner: str, plain_fa: Path, unitig_fastx: Path, threads: int) -> list[str]:
    nt = str(max(1, int(threads)))
    if aligner == "bwa-mem2":
        exe = shutil.which("bwa-mem2")
        assert exe is not None
        return [exe, "mem", "-k", "15", "-T", "22", "-a", "-t", nt, str(plain_fa), str(unitig_fastx)]
    if aligner == "bwa":
        exe = shutil.which("bwa")
        assert exe is not None
        return [exe, "mem", "-k", "15", "-T", "22", "-a", "-t", nt, str(plain_fa), str(unitig_fastx)]
    mm2 = shutil.which("minimap2")
    if not mm2:
        raise RuntimeError("No short-unitig aligner (bwa-mem2, bwa, or minimap2) found on PATH")
    return [
        mm2, "-a", "-x", "sr", "-k", "13", "-w", "4", "-m", "21",
        "--secondary=yes", "-N", "16", "-p", "0.90", "-t", nt,
        str(plain_fa), str(unitig_fastx),
    ]


def _parse_cigar_spans(cigar: str, flag: int) -> tuple[int, int, int, int, int] | None:
    """Return `(qs, qe, qlen, ref_span, blen)` on forward-unitig coordinates from SAM CIGAR."""
    ops = _CIGAR_OP_RE.findall(cigar)
    if not ops:
        return None
    lead_clip = 0
    trail_clip = 0
    q_aligned = 0
    ref_span = 0
    blen = 0
    seen_aligned = False
    for n_s, op in ops:
        n = int(n_s)
        if op in ("S", "H"):
            if not seen_aligned:
                lead_clip += n
            else:
                trail_clip += n
        elif op in ("M", "=", "X"):
            seen_aligned = True
            q_aligned += n
            ref_span += n
            blen += n
        elif op == "I":
            seen_aligned = True
            q_aligned += n
            blen += n
        elif op in ("D", "N"):
            seen_aligned = True
            ref_span += n
            if op == "D":
                blen += n
    if q_aligned <= 0 or ref_span <= 0 or blen <= 0:
        return None
    qlen = lead_clip + q_aligned + trail_clip
    if flag & 16:
        qs = trail_clip
        qe = trail_clip + q_aligned
    else:
        qs = lead_clip
        qe = lead_clip + q_aligned
    return qs, qe, qlen, ref_span, blen


def scan_baits_logan_unitigs(
    ref_fasta: Path,
    unitig_fastx: Path,
    work_dir: Path,
    *,
    threads: int = 4,
    is_marker_mode: bool = False,
) -> pd.DataFrame:
    """Align abundance-tagged Logan unitigs against marker/functional/AMR targets with ka>=2 Poisson inversion."""
    tsv_cols = [
        "gene_id", "gene_len", "hit_reads", "covered_bases", "coverage_frac",
        "mean_depth", "est_identity", "best_contig", "contig_start1",
        "contig_end1", "strand", "kmer_hit_frac", "cov_mask64", "ambig_reads",
    ]
    if not ref_fasta.is_file() or not unitig_fastx.is_file() or unitig_fastx.stat().st_size == 0:
        return pd.DataFrame(columns=tsv_cols)

    prep_bin = compile_prep_meta_unitigs_bin()
    idx_cache = work_dir / "_logan_ref_idx"
    plain_fa, ref_lens, aligner, _ = _ensure_Plain_Ref_And_Index(ref_fasta, idx_cache)
    if not ref_lens:
        return pd.DataFrame(columns=tsv_cols)

    aln_cmd = _build_unitig_align_cmd(aligner, plain_fa, unitig_fastx, threads)
    min_ident = 0.84 if is_marker_mode else 0.70
    min_blen = 31

    ka_cov: dict[str, np.ndarray] = {}
    stats_map: dict[str, dict[str, Any]] = {}
    sample_rlen = 125.0

    def _credit(
        qname: str,
        ka: float,
        qs: int,
        qe: int,
        strand: str,
        tname: str,
        tlen: int,
        ts: int,
        te: int,
        nmatch: int,
        blen: int,
        is_ambig: bool,
    ) -> None:
        arr = ka_cov.get(tname)
        if arr is None:
            arr = np.zeros(tlen, dtype=np.float64)
            ka_cov[tname] = arr
            stats_map[tname] = {
                "gene_len": tlen,
                "unitig_hits": 0,
                "ka_weight_sum": 0.0,
                "ambig_ka_weight": 0.0,
                "matched_w": 0.0,
                "aligned_w": 0.0,
                "best_span": 0,
                "best_contig": qname,
                "contig_start1": qs + 1,
                "contig_end1": max(qs + 1, qe),
                "strand": strand,
            }
        ts_c = max(0, min(tlen, ts))
        te_c = max(ts_c, min(tlen, te))
        if te_c <= ts_c:
            return
        span_bp = float(te_c - ts_c)
        arr[ts_c:te_c] += ka
        w = ka * span_bp
        st = stats_map[tname]
        st["unitig_hits"] += 1
        st["ka_weight_sum"] += w
        if is_ambig:
            st["ambig_ka_weight"] += w
        st["matched_w"] += ka * float(nmatch)
        st["aligned_w"] += ka * float(blen)
        qspan = max(1, qe - qs)
        if qspan > st["best_span"]:
            st["best_span"] = qspan
            st["best_contig"] = qname
            st["contig_start1"] = qs + 1
            st["contig_end1"] = max(qs + 1, qe)
            st["strand"] = strand

    # Hit tuple: (qname, ka, qs, qe, strand, tname, tlen, ts, te, nmatch, blen)
    def _flush_unitig(hits: list[tuple[str, float, int, int, str, str, int, int, int, int, int]]) -> None:
        if not hits:
            return
        hits.sort(key=lambda h: (-h[9], -(h[9] / float(max(1, h[10]))), h[5]))
        kept_spans: list[tuple[int, int, str, int]] = []
        for h in hits:
            qname, ka, qs, qe, strand, tname, tlen, ts, te, nmatch, blen = h
            sp = max(1, qe - qs)
            overlaps_kept = False
            for ks, ke, _kt, _km in kept_spans:
                ov = min(qe, ke) - max(qs, ks)
                if ov > 0 and ov * 2 >= min(sp, max(1, ke - ks)):
                    overlaps_kept = True
                    break
            if overlaps_kept:
                continue
            ambig = False
            for o in hits:
                if o[5] == tname:
                    continue
                ov2 = min(qe, o[3]) - max(qs, o[2])
                if ov2 > 0 and ov2 * 2 >= min(sp, max(1, o[3] - o[2])) and o[9] >= nmatch:
                    ambig = True
                    break
            kept_spans.append((qs, qe, tname, nmatch))
            _credit(qname, ka, qs, qe, strand, tname, tlen, ts, te, nmatch, blen, ambig)

    p_aln = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p_flt = subprocess.Popen(
        [str(prep_bin), "--filter-mapped-sam"],
        stdin=p_aln.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert p_aln.stdout is not None
    p_aln.stdout.close()

    cur_qname: str | None = None
    cur_hits: list[tuple[str, float, int, int, str, str, int, int, int, int, int]] = []
    try:
        assert p_flt.stdout is not None
        for raw_ln in p_flt.stdout:
            cols = raw_ln.rstrip("\r\n").split("\t")
            if len(cols) < 11:
                continue
            qname = cols[0]
            try:
                flag = int(cols[1])
                tname = cols[2]
                pos1 = int(cols[3])
                cigar = cols[5]
            except ValueError:
                continue
            if tname == "*" or cigar == "*" or pos1 <= 0:
                continue
            tlen = ref_lens.get(tname)
            if tlen is None:
                continue
            parsed_lu = parse_lu_qname(qname)
            if parsed_lu is not None:
                ka, sample_rlen = parsed_lu
            else:
                ka = 2.0
            sp_info = _parse_cigar_spans(cigar, flag)
            if sp_info is None:
                continue
            qs, qe, _qlen, ref_span, blen = sp_info
            if blen < min_blen:
                continue
            nm = 0
            for extra in cols[11:]:
                if extra.startswith("NM:i:"):
                    try:
                        nm = max(0, int(extra[5:]))
                    except ValueError:
                        nm = 0
                    break
            nmatch = max(0, blen - nm)
            if (nmatch / float(blen)) < min_ident:
                continue
            if cur_qname is not None and qname != cur_qname:
                _flush_unitig(cur_hits)
                cur_hits = []
            cur_qname = qname
            ts = pos1 - 1
            te = ts + ref_span
            strand = "-" if (flag & 16) else "+"
            cur_hits.append((qname, ka, qs, qe, strand, tname, tlen, ts, te, nmatch, blen))
        _flush_unitig(cur_hits)
    finally:
        if p_flt.stdout is not None:
            p_flt.stdout.close()
        p_flt.wait()
        p_aln.wait()

    if not stats_map:
        return pd.DataFrame(columns=tsv_cols)

    kpb = effective_kmer_per_base(sample_rlen)
    tname_order = list(stats_map.keys())
    raw_means = np.array(
        [float(ka_cov[tn].sum()) / float(max(1, int(stats_map[tn]["gene_len"]))) for tn in tname_order],
        dtype=np.float64,
    )
    true_kcovs = invert_logan_poisson_ge2(raw_means)

    rows: list[dict[str, Any]] = []
    for idx_t, tname in enumerate(tname_order):
        st = stats_map[tname]
        arr = ka_cov[tname]
        tlen = int(st["gene_len"])
        cov_mask_bool = arr > 0.0
        cov_b = int(np.count_nonzero(cov_mask_bool))
        if cov_b == 0:
            continue
        mean_depth = float(true_kcovs[idx_t]) / kpb
        hit_reads = max(1, int(round(mean_depth * float(tlen) / max(31.0, sample_rlen))))
        ambig_frac = min(1.0, float(st["ambig_ka_weight"]) / max(1e-9, float(st["ka_weight_sum"])))
        ambig_reads = min(hit_reads, int(round(hit_reads * ambig_frac)))

        mask64 = 0
        nz_idx = np.flatnonzero(cov_mask_bool)
        bins = np.minimum(63, (nz_idx.astype(np.int64) * 64) // max(1, tlen))
        for b_i in np.unique(bins):
            mask64 |= (1 << int(b_i))
        est_id = min(1.0, float(st["matched_w"]) / max(1e-9, float(st["aligned_w"])))
        rows.append(
            {
                "gene_id": tname,
                "gene_len": tlen,
                "hit_reads": hit_reads,
                "covered_bases": cov_b,
                "coverage_frac": round(cov_b / float(max(1, tlen)), 6),
                "mean_depth": round(mean_depth, 4),
                "est_identity": round(est_id, 6),
                "best_contig": st["best_contig"],
                "contig_start1": int(st["contig_start1"]),
                "contig_end1": int(st["contig_end1"]),
                "strand": st["strand"],
                "kmer_hit_frac": round(est_id ** 15, 6),
                "cov_mask64": f"{mask64:016x}",
                "ambig_reads": ambig_reads,
            }
        )

    if not rows:
        return pd.DataFrame(columns=tsv_cols)
    return pd.DataFrame(rows, columns=tsv_cols)


def pileup_strains_logan_unitigs(
    plain_markers_fa: Path,
    unitig_fastx: Path,
    work_dir: Path,
    *,
    min_ident: float = 0.95,
    min_alen: int = 31,
    threads: int = 4,
) -> pd.DataFrame:
    """Compute ka-weighted 4-allele (A/C/G/T) strain marker pileup from abundance-tagged Logan unitigs."""
    cols_out = ["marker_id", "pos0", "A", "C", "G", "T"]
    if not plain_markers_fa.is_file() or not unitig_fastx.is_file() or unitig_fastx.stat().st_size == 0:
        return pd.DataFrame(columns=cols_out)

    prep_bin = compile_prep_meta_unitigs_bin()
    idx_cache = work_dir / "_logan_strain_idx"
    plain_fa, ref_lens, aligner, _ = _ensure_Plain_Ref_And_Index(plain_markers_fa, idx_cache)
    aln_cmd = _build_unitig_align_cmd(aligner, plain_fa, unitig_fastx, threads)
    eff_min_alen = min(31, max(25, int(min_alen)))

    # Accumulate 4-allele integer depth per hit marker: marker_id -> np.ndarray shape (tlen, 4)
    pile_arrays: dict[str, np.ndarray] = {}
    base_to_idx = {"A": 0, "C": 1, "G": 2, "T": 3}

    def _apply_hit(h: tuple[float, float, str, int, int, str, str]) -> None:
        ka, rlen, tname, tlen, pos1, cigar, seq = h
        arr = pile_arrays.get(tname)
        if arr is None:
            arr = np.zeros((tlen, 4), dtype=np.int32)
            pile_arrays[tname] = arr
        kpb = effective_kmer_per_base(rlen)
        w = max(2, int(round(ka / kpb)))
        q_i = 0
        r_i = pos1 - 1
        slen = len(seq)
        for n_s, op in _CIGAR_OP_RE.findall(cigar):
            n = int(n_s)
            if op == "S":
                q_i += n
            elif op == "I":
                q_i += n
            elif op in ("D", "N"):
                r_i += n
            elif op in ("M", "=", "X"):
                for _ in range(n):
                    if 0 <= q_i < slen and 0 <= r_i < tlen:
                        bi = base_to_idx.get(seq[q_i])
                        if bi is not None:
                            arr[r_i, bi] += w
                    q_i += 1
                    r_i += 1

    p_aln = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p_flt = subprocess.Popen(
        [str(prep_bin), "--filter-mapped-sam"],
        stdin=p_aln.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert p_aln.stdout is not None
    p_aln.stdout.close()

    cur_q: str | None = None
    cur_cands: list[tuple[int, float, tuple[float, float, str, int, int, str, str]]] = []
    try:
        assert p_flt.stdout is not None
        for raw_ln in p_flt.stdout:
            cols = raw_ln.rstrip("\r\n").split("\t")
            if len(cols) < 11:
                continue
            qname = cols[0]
            try:
                flag = int(cols[1])
                tname = cols[2]
                pos1 = int(cols[3])
                cigar = cols[5]
                seq = cols[9].upper()
            except ValueError:
                continue
            if tname == "*" or cigar == "*" or seq == "*" or pos1 <= 0:
                continue
            tlen = ref_lens.get(tname)
            if tlen is None:
                continue
            sp_info = _parse_cigar_spans(cigar, flag)
            if sp_info is None:
                continue
            _qs, _qe, _qlen, _rspan, blen = sp_info
            if blen < eff_min_alen:
                continue
            nm = 0
            for extra in cols[11:]:
                if extra.startswith("NM:i:"):
                    try:
                        nm = max(0, int(extra[5:]))
                    except ValueError:
                        nm = 0
                    break
            nmatch = max(0, blen - nm)
            ident = nmatch / float(blen)
            if ident < float(min_ident):
                continue
            parsed_lu = parse_lu_qname(qname)
            ka, rlen = parsed_lu if parsed_lu is not None else (2.0, 125.0)
            if cur_q is not None and qname != cur_q:
                if cur_cands:
                    cur_cands.sort(key=lambda x: (-x[0], -x[1], x[2][2]))
                    _apply_hit(cur_cands[0][2])
                cur_cands = []
            cur_q = qname
            cur_cands.append((nmatch, ident, (ka, rlen, tname, tlen, pos1, cigar, seq)))
        if cur_cands:
            cur_cands.sort(key=lambda x: (-x[0], -x[1], x[2][2]))
            _apply_hit(cur_cands[0][2])
    finally:
        if p_flt.stdout is not None:
            p_flt.stdout.close()
        p_flt.wait()
        p_aln.wait()

    if not pile_arrays:
        return pd.DataFrame(columns=cols_out)

    dfs: list[pd.DataFrame] = []
    for tname in sorted(pile_arrays.keys()):
        arr = pile_arrays[tname]
        nz = np.flatnonzero(arr.sum(axis=1) > 0)
        if nz.size == 0:
            continue
        sub = arr[nz]
        dfs.append(
            pd.DataFrame(
                {
                    "marker_id": tname,
                    "pos0": nz.astype(np.int32),
                    "A": sub[:, 0],
                    "C": sub[:, 1],
                    "G": sub[:, 2],
                    "T": sub[:, 3],
                }
            )
        )
    if not dfs:
        return pd.DataFrame(columns=cols_out)
    return pd.concat(dfs, ignore_index=True)


def write_multiplicity_weighted_unitigs_for_sylph(unitig_fastx: Path, dst_fa: Path, max_copies: int = 128) -> int:
    """Emit depth-multiplicity FASTA copies so Sylph's k-mer Poisson depth model reflects unitig ka abundances."""
    n_written = 0
    pb_hdr = ""
    with open_text_any(unitig_fastx) as fi, open(dst_fa, "w", encoding="utf-8") as fo:
        while True:
            hdr = pb_hdr if pb_hdr else fi.readline()
            pb_hdr = ""
            if not hdr:
                break
            s_hdr = hdr.strip()
            if not s_hdr:
                continue
            if s_hdr.startswith("@"):
                seq = fi.readline().strip()
                _ = fi.readline()
                _ = fi.readline()
                qname = s_hdr[1:].split(None, 1)[0]
            elif s_hdr.startswith(">"):
                qname = s_hdr[1:].split(None, 1)[0]
                parts: list[str] = []
                while True:
                    nxt = fi.readline()
                    if not nxt:
                        break
                    if nxt.startswith(">"):
                        pb_hdr = nxt
                        break
                    parts.append(nxt.strip())
                seq = "".join(parts)
            else:
                continue
            if len(seq) < 31:
                continue
            parsed = parse_lu_qname(qname)
            if parsed is not None:
                ka, rlen = parsed
                copies = min(max_copies, max(1, int(round(ka / effective_kmer_per_base(rlen)))))
            else:
                copies = 1
            for c_i in range(copies):
                fo.write(f">{qname}_c{c_i}\n{seq}\n")
                n_written += 1
    return n_written
