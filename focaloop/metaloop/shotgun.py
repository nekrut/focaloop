"""MetaLoop Shotgun Metagenomics Engine (Stages B1-B5):

  - B1: Streaming C99 (k=31, s=15) open-syncmer + short-read k-mer host depletion + read QC (0 B BAMs)
  - B2: Taxonomic profiling via Sylph FracMinHash, Kraken2, or marker-normalized best-hit containment + ANI
  - B3: Conserved marker-gene category and gene-family profiling (marker_gene_category_cpm, RPK + CPM)
  - B4: Single-best-allele colored 21-mer AMR & Virulence Factor read baiting + argNorm-style ARO harmonization
  - B5: Zero-SAM/Zero-BAM piped minimap2 -> C99 4-allele strain pileup & SameStr-style shared-strain detection
"""

from __future__ import annotations

import ctypes
import gzip
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import warnings

import numpy as np
import pandas as pd

from .db_resolver import (
    ResolvedReference,
    get_db_cache_dir,
    resolve_amr_vf_db,
    resolve_host_genome_fasta,
    resolve_metaloop_data_asset,
    resolve_shotgun_sketch_db,
)
from .io_ingest import SampleReadInput, open_text_any, sanitize_identifier
from .logan_meta import (
    effective_kmer_per_base,
    is_logan_unitigs_stream,
    parse_lu_qname,
    pileup_strains_logan_unitigs,
    scan_baits_logan_unitigs,
    write_multiplicity_weighted_unitigs_for_sylph,
)
from .native import MetaHostStatsC, compile_meta_depth_stream_bin, load_meta_core


# ---------------------------------------------------------------------------
# Stage B1: Streaming Host Depletion & Read QC
# ---------------------------------------------------------------------------

def _load_or_build_host_syncmers(
    lib: ctypes.CDLL,
    host_fasta: Path | None,
    host_dbkey: str = "",
) -> tuple[ctypes.POINTER(ctypes.c_uint64), int, str]:
    cache_dir = get_db_cache_dir() / "host_sketches"
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    if host_fasta is not None:
        hf_p = Path(host_fasta)
        if not hf_p.is_file():
            raise ValueError(f"Requested host reference FASTA file not found: {hf_p}")

    clean_dbk = (host_dbkey or "").strip()
    explicit_dbk = bool(clean_dbk) and clean_dbk.lower() not in (
        "auto",
        "default",
        "bundled",
        "phix_human",
        "phix_human_compact",
    )

    resolved_fa = resolve_host_genome_fasta(host_fasta, clean_dbk)
    if resolved_fa is not None and resolved_fa.is_file():
        st = resolved_fa.stat()
        sk_file = cache_dir / f"{sanitize_identifier(resolved_fa.stem)}_{st.st_size}.msync"
        ptr = ctypes.POINTER(ctypes.c_uint64)()
        cnt = ctypes.c_size_t()
        if sk_file.is_file() and lib.meta_load_syncmer_sketch(str(sk_file).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            return ptr, int(cnt.value), f"reference:{resolved_fa.name}"
        if lib.meta_build_syncmer_sketch(str(resolved_fa).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            lib.meta_save_syncmer_sketch(str(sk_file).encode("utf-8"), ptr, cnt.value)
            return ptr, int(cnt.value), f"reference:{resolved_fa.name}"
        if host_fasta is not None or explicit_dbk:
            raise ValueError(f"Failed to build host syncmer sketch from resolved reference {resolved_fa}")

    if explicit_dbk:
        raise ValueError(
            f"Requested host genome dbkey {clean_dbk!r} could not be resolved to a local FASTA reference. "
            "Provide --host-fasta or set FOCALOOP_GENOME_CACHE rather than substituting the human+PhiX sketch."
        )

    bundled_sk = resolve_metaloop_data_asset("host_phix_human_compact.msync", required=False)
    if bundled_sk is not None and bundled_sk.is_file():
        ptr = ctypes.POINTER(ctypes.c_uint64)()
        cnt = ctypes.c_size_t()
        if lib.meta_load_syncmer_sketch(str(bundled_sk).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(cnt)) == 0:
            return ptr, int(cnt.value), "bundled:phix_human_compact"

    return ctypes.POINTER(ctypes.c_uint64)(), 0, "none"


def deplete_host_cohort(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    host_fasta: Path | None = None,
    host_dbkey: str = "",
    min_syncmer_hits: int = 2,
    min_len: int = 30,
    min_mean_q: float = 7.0,
    emit_clean_fastqs: bool = True,
) -> tuple[list[SampleReadInput], pd.DataFrame, str]:
    """Stream-filter host/PhiX reads across all samples with 0 B BAMs written to disk."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    sync_ptr, sync_n, host_label = _load_or_build_host_syncmers(lib, host_fasta, host_dbkey)

    cleaned_samples: list[SampleReadInput] = []
    qc_rows: list[dict[str, Any]] = []
    try:
        for idx, s in enumerate(samples):
            safe_id = f"{idx}_{sanitize_identifier(s.sample_id)}"
            out_r1 = (work_dir / f"{safe_id}_clean_R1.fastq.gz") if emit_clean_fastqs else None
            out_r2 = (work_dir / f"{safe_id}_clean_R2.fastq.gz") if (emit_clean_fastqs and s.r2) else None
            hst = MetaHostStatsC()
            rc = lib.meta_deplete_host_fastq(
                str(s.r1).encode("utf-8"),
                str(s.r2).encode("utf-8") if s.r2 else None,
                str(out_r1).encode("utf-8") if out_r1 else None,
                str(out_r2).encode("utf-8") if out_r2 else None,
                sync_ptr if sync_n > 0 else None,
                sync_n,
                int(min_syncmer_hits),
                int(min_len),
                float(min_mean_q),
                ctypes.byref(hst),
            )
            if rc != 0:
                raise RuntimeError(f"Host depletion failed on sample {s.sample_id}")

            tot_r = max(1, int(hst.total_reads))
            host_pct = 100.0 * float(hst.host_reads) / float(tot_r)
            qc_rows.append(
                {
                    "sample_id": s.sample_id,
                    "total_reads": int(hst.total_reads),
                    "host_reads": int(hst.host_reads),
                    "retained_reads": int(hst.retained_reads),
                    "host_pct": round(host_pct, 4),
                    "total_bases": int(hst.total_bases),
                    "retained_bases": int(hst.retained_bases),
                    "mean_read_len": round(float(hst.mean_len), 2),
                    "read_n50": int(hst.n50_len),
                    "max_read_len": int(hst.max_len),
                    "mean_phred": round(float(hst.mean_phred), 2),
                }
            )
            if emit_clean_fastqs and out_r1 is not None:
                if not out_r1.is_file() or out_r1.stat().st_size == 0:
                    out_r1.write_bytes(gzip.compress(b""))
                if out_r2 is not None and (not out_r2.is_file() or out_r2.stat().st_size == 0):
                    out_r2.write_bytes(gzip.compress(b""))
                cleaned_samples.append(
                    SampleReadInput(
                        sample_id=s.sample_id,
                        r1=out_r1,
                        r2=out_r2,
                        group=s.group,
                    )
                )
            else:
                cleaned_samples.append(s)
    finally:
        if sync_n > 0 and bool(sync_ptr):
            lib.meta_free_buffer(sync_ptr)

    return cleaned_samples, pd.DataFrame(qc_rows), host_label


# ---------------------------------------------------------------------------
# Stage B2: Taxonomic Profiling (Sylph / Kraken2 / Multi-Marker Containment)
# ---------------------------------------------------------------------------

def _parse_marker_headers(marker_fasta: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    cur_id: str | None = None
    cur_len = 0
    with open_text_any(marker_fasta) as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_id is not None and cur_id in meta:
                    meta[cur_id]["marker_len"] = max(1, cur_len)
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                clade = parts[1] if len(parts) >= 2 else parts[0]
                taxid = parts[2] if len(parts) >= 3 else "2"
                sgb = parts[3] if len(parts) >= 4 else ""
                meta[raw] = {"clade_name": clade, "ncbi_taxid": taxid, "sgb_id": sgb, "marker_len": 0}
                cur_id = raw
                cur_len = 0
            elif cur_id is not None:
                cur_len += len(ln.strip())
        if cur_id is not None and cur_id in meta:
            meta[cur_id]["marker_len"] = max(1, cur_len)
    return meta


def _probe_fastx_chemistry(fastx_path: Path, max_records: int = 64) -> tuple[float, float, bool]:
    """Probe up to max_records from FASTQ/FASTA and return (median_len, mean_phred, is_fasta)."""
    if not fastx_path.is_file() or fastx_path.stat().st_size == 0:
        return 0.0, 40.0, False
    lens: list[int] = []
    q_sum = 0
    q_cnt = 0
    is_fasta = False
    with open_text_any(fastx_path) as fh:
        first = fh.readline()
        if not first:
            return 0.0, 40.0, False
        if first.startswith(">"):
            is_fasta = True
            cur_l = 0
            for ln in fh:
                if ln.startswith(">"):
                    if cur_l > 0:
                        lens.append(cur_l)
                        if len(lens) >= max_records:
                            break
                    cur_l = 0
                else:
                    cur_l += len(ln.strip())
            if cur_l > 0 and len(lens) < max_records:
                lens.append(cur_l)
        else:
            seq_ln = fh.readline().strip()
            _ = fh.readline()
            qual_ln = fh.readline().strip()
            if seq_ln:
                lens.append(len(seq_ln))
                q_sum += sum(max(0, ord(c) - 33) for c in qual_ln)
                q_cnt += len(qual_ln)
            l_idx = 0
            for ln in fh:
                mod = l_idx & 3
                if mod == 1:
                    s = ln.strip()
                    lens.append(len(s))
                elif mod == 3:
                    q = ln.strip()
                    q_sum += sum(max(0, ord(c) - 33) for c in q)
                    q_cnt += len(q)
                    if len(lens) >= max_records:
                        break
                l_idx += 1
    if not lens:
        return 0.0, 40.0, is_fasta
    mq = 40.0 if is_fasta else (q_sum / float(max(1, q_cnt)))
    return float(np.median(lens)), mq, is_fasta


_CIGAR_OP_RE = re.compile(r"([0-9]+)([MIDNSHP=X])")


def _scan_baits_minimap2_paf(
    ref_fasta: Path,
    r1: Path,
    r2: Path | None,
    *,
    preset: str,
    threads: int = 4,
    is_marker_mode: bool = False,
) -> pd.DataFrame | None:
    """Align long reads (>=400 bp) or contigs against AMR/marker targets via minimap2 -c PAF CIGAR verification."""
    mm2 = shutil.which("minimap2")
    if not mm2 or not ref_fasta.is_file() or not r1.is_file():
        return None

    ref_lens: dict[str, int] = {}
    cur_id: str | None = None
    cur_len = 0
    with open_text_any(ref_fasta) as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_id is not None:
                    ref_lens[cur_id] = max(1, cur_len)
                cur_id = ln[1:].strip().split()[0]
                cur_len = 0
            elif cur_id is not None:
                cur_len += len(ln.strip())
        if cur_id is not None:
            ref_lens[cur_id] = max(1, cur_len)
    if not ref_lens:
        return None

    def _launch_mm2(px: str) -> subprocess.Popen[str]:
        cmd = [
            mm2,
            "-x",
            px,
            "-c",
            "-k",
            "13",
            "-w",
            "4",
            "-m",
            "24",
            "-N",
            "8",
            "-p",
            "0.92",
            "-t",
            str(max(1, int(threads))),
            str(ref_fasta),
            str(r1),
        ]
        if r2 is not None and r2.is_file():
            cmd.append(str(r2))
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    proc = _launch_mm2(preset)
    first_lines: list[str] = []
    assert proc.stdout is not None
    for _ in range(4):
        ln0 = proc.stdout.readline()
        if not ln0:
            break
        first_lines.append(ln0)
    if not first_lines and preset == "map-hifi":
        rc0 = proc.wait()
        if rc0 != 0:
            proc = _launch_mm2("asm20")
            assert proc.stdout is not None

    cov_arrays: dict[str, np.ndarray] = {}
    stats_map: dict[str, dict[str, Any]] = {}
    min_ident = 0.84 if is_marker_mode else 0.70

    def _credit_hit(rec: tuple[str, int, int, int, str, int, int, int, int, int], is_ambig: bool) -> None:
        qname, _qlen, qs, qe, strand, tlen, ts, te, nmatch, blen = rec[:10]
        tname = rec_tname_map[id(rec)]
        arr = cov_arrays.get(tname)
        if arr is None:
            arr = np.zeros(tlen, dtype=np.int32)
            cov_arrays[tname] = arr
            stats_map[tname] = {
                "gene_len": tlen,
                "hit_reads": 0,
                "matched_bases": 0,
                "aligned_bases": 0,
                "best_span": 0,
                "best_contig": qname,
                "contig_start1": qs + 1,
                "contig_end1": qe,
                "strand": strand,
                "ambig_reads": 0,
            }
        ts_c = max(0, min(tlen, ts))
        te_c = max(ts_c, min(tlen, te))
        if te_c > ts_c:
            arr[ts_c:te_c] += 1
        st = stats_map[tname]
        st["hit_reads"] += 1
        st["matched_bases"] += nmatch
        st["aligned_bases"] += blen
        if is_ambig:
            st["ambig_reads"] += 1
        qspan = max(1, qe - qs)
        if qspan > st["best_span"]:
            st["best_span"] = qspan
            st["best_contig"] = qname
            st["contig_start1"] = qs + 1
            st["contig_end1"] = max(qs + 1, qe)
            st["strand"] = strand

    rec_tname_map: dict[int, str] = {}

    def _flush_query(q_hits: list[tuple[str, int, int, int, str, int, int, int, int, int]]) -> None:
        if not q_hits:
            return
        qlen = q_hits[0][1]
        # Deterministic tie-break on (-nmatch, -ident, target_name) for 100% FASTA-order invariance
        q_hits.sort(key=lambda r: (-r[8], -(r[8] / float(max(1, r[9]))), rec_tname_map[id(r)]))
        if qlen <= 1800:
            best = q_hits[0]
            best_t = rec_tname_map[id(best)]
            ambig = any(
                rec_tname_map[id(o)] != best_t and (o[8] >= best[8])
                for o in q_hits[1:]
            )
            _credit_hit(best, ambig)
        else:
            kept_spans: list[tuple[int, int]] = []
            for h in q_hits:
                qs, qe = h[2], h[3]
                sp = max(1, qe - qs)
                overlaps = False
                for ks, ke in kept_spans:
                    ov = min(qe, ke) - max(qs, ks)
                    if ov > 0 and ov * 2 >= min(sp, max(1, ke - ks)):
                        overlaps = True
                        break
                if not overlaps:
                    kept_spans.append((qs, qe))
                    _credit_hit(h, False)
        for h in q_hits:
            rec_tname_map.pop(id(h), None)

    cur_qkey: tuple[str, int] | None = None
    cur_hits: list[tuple[str, int, int, int, str, int, int, int, int, int]] = []

    def _consume_line(raw_ln: str) -> None:
        nonlocal cur_qkey, cur_hits
        cols = raw_ln.rstrip("\r\n").split("\t")
        if len(cols) < 12:
            return
        qname = cols[0]
        try:
            qlen = int(cols[1])
            qs = int(cols[2])
            qe = int(cols[3])
            strand = cols[4] if cols[4] in ("+", "-") else "+"
            tname = cols[5]
            tlen = ref_lens.get(tname, int(cols[6]))
            ts = int(cols[7])
            te = int(cols[8])
            nmatch = int(cols[9])
            blen = max(1, int(cols[10]))
        except ValueError:
            return

        # Recompute exact alignment columns from cg:Z CIGAR when present
        for extra in cols[12:]:
            if extra.startswith("cg:Z:"):
                cigar_cols = 0
                for n_s, op_c in _CIGAR_OP_RE.findall(extra[5:]):
                    if op_c in ("M", "I", "D", "=", "X"):
                        cigar_cols += int(n_s)
                if cigar_cols > 0:
                    blen = max(cigar_cols, nmatch)
                break

        if blen < 45 or (nmatch / float(blen)) < min_ident:
            return

        qkey = (qname, qlen)
        if cur_qkey is not None and qkey != cur_qkey:
            _flush_query(cur_hits)
            cur_hits = []
        cur_qkey = qkey
        rec = (qname, qlen, qs, qe, strand, tlen, ts, te, nmatch, blen)
        rec_tname_map[id(rec)] = tname
        cur_hits.append(rec)

    try:
        for ln0 in first_lines:
            _consume_line(ln0)
        assert proc.stdout is not None
        for ln in proc.stdout:
            _consume_line(ln)
        _flush_query(cur_hits)
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        rc = proc.wait()

    if rc != 0:
        return None

    tsv_cols = [
        "gene_id", "gene_len", "hit_reads", "covered_bases", "coverage_frac",
        "mean_depth", "est_identity", "best_contig", "contig_start1",
        "contig_end1", "strand", "kmer_hit_frac", "cov_mask64", "ambig_reads",
    ]
    rows: list[dict[str, Any]] = []
    for tname, st in stats_map.items():
        arr = cov_arrays[tname]
        tlen = int(st["gene_len"])
        cov_mask_bool = arr > 0
        cov_b = int(np.count_nonzero(cov_mask_bool))
        if cov_b == 0:
            continue
        depth_sum = int(arr.sum())
        mask64 = 0
        nz_idx = np.flatnonzero(cov_mask_bool)
        bins = np.minimum(63, (nz_idx.astype(np.int64) * 64) // max(1, tlen))
        for b_i in np.unique(bins):
            mask64 |= (1 << int(b_i))
        est_id = min(1.0, float(st["matched_bases"]) / float(max(1, st["aligned_bases"])))
        rows.append(
            {
                "gene_id": tname,
                "gene_len": tlen,
                "hit_reads": int(st["hit_reads"]),
                "covered_bases": cov_b,
                "coverage_frac": round(cov_b / float(max(1, tlen)), 6),
                "mean_depth": round(depth_sum / float(max(1, tlen)), 4),
                "est_identity": round(est_id, 6),
                "best_contig": st["best_contig"],
                "contig_start1": int(st["contig_start1"]),
                "contig_end1": int(st["contig_end1"]),
                "strand": st["strand"],
                "kmer_hit_frac": round(est_id ** 15, 6),
                "cov_mask64": f"{mask64:016x}",
                "ambig_reads": int(st["ambig_reads"]),
            }
        )
    if not rows:
        return pd.DataFrame(columns=tsv_cols)
    return pd.DataFrame(rows, columns=tsv_cols)


def _scan_baits_hybrid(
    lib: ctypes.CDLL,
    ref_fasta: Path,
    r1: Path,
    r2: Path | None,
    tsv_path: Path,
    *,
    kmer_size: int = 21,
    min_read_kmer_hits: int = 2,
    is_marker_mode: bool = False,
    threads: int = 4,
) -> tuple[pd.DataFrame, float, bool]:
    """Run abundance-weighted Logan unitig alignment, minimap2 -c PAF for long reads/contigs, or C99 gapped anchor chaining."""
    if r2 is None and is_logan_unitigs_stream(r1):
        lu_df = scan_baits_logan_unitigs(
            ref_fasta,
            r1,
            tsv_path.parent,
            threads=threads,
            is_marker_mode=is_marker_mode,
        )
        return lu_df, 40.0, True

    med_len, mean_q, is_fa = _probe_fastx_chemistry(r1)
    if med_len >= 400.0 or is_fa:
        preset = "asm20" if is_fa else ("map-hifi" if mean_q >= 20.0 else "map-ont")
        mm2_df = _scan_baits_minimap2_paf(
            ref_fasta,
            r1,
            r2,
            preset=preset,
            threads=threads,
            is_marker_mode=is_marker_mode,
        )
        if mm2_df is not None:
            return mm2_df, mean_q, is_fa

    eff_k = 17 if (med_len >= 400.0 and mean_q < 20.0 and not is_marker_mode) else int(kmer_size)
    rc = lib.meta_scan_amr_baits(
        str(ref_fasta).encode("utf-8"),
        str(r1).encode("utf-8"),
        str(r2).encode("utf-8") if r2 else None,
        eff_k,
        int(min_read_kmer_hits),
        str(tsv_path).encode("utf-8"),
    )
    if rc != 0:
        tsv_path.unlink(missing_ok=True)
        raise RuntimeError(f"Bait scan failed on {r1.name!r} (rc={rc})")
    if not tsv_path.is_file():
        return pd.DataFrame(), mean_q, is_fa
    df = pd.read_csv(tsv_path, sep="\t", dtype={"cov_mask64": str})
    tsv_path.unlink(missing_ok=True)
    return df, mean_q, is_fa


def profile_shotgun_taxonomy(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    explicit_db: str | Path | None = None,
    loc_key: str = "",
    threads: int = 4,
    kraken2_confidence: float = 0.05,
    kraken2_min_reads: int = 3,
    min_marker_breadth: float = 0.20,
    marker_state: dict[str, Any] | None = None,
    warnings_out: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Profile microbial clade relative abundances AND marker-normalized integer read counts across shotgun samples."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    explicit_requested = bool(explicit_db) or (
        bool(loc_key) and str(loc_key).strip().lower() not in ("", "auto", "default")
    )
    resolved = resolve_shotgun_sketch_db(explicit_db, loc_key)
    sids = [s.sample_id for s in samples]

    def _bundled_markers_ref() -> ResolvedReference:
        m_path = resolve_metaloop_data_asset("shotgun_species_markers.fasta.gz", required=True)
        assert m_path is not None
        return ResolvedReference(
            role="shotgun_taxonomy",
            tier="bundled_compact",
            label="bundled:compact_refseq_markers_73sp",
            path=m_path,
        )

    # 1. CVMFS / explicit Kraken2 database directory (skipped during incremental marker_state wave accumulation)
    is_k2_dir = (marker_state is None) and resolved.path.is_dir() and (resolved.path / "hash.k2d").is_file()
    kraken2_bin = shutil.which("kraken2")
    if is_k2_dir and not kraken2_bin:
        if explicit_requested:
            raise RuntimeError(
                f"Kraken2 database {resolved.path} was explicitly requested, but the 'kraken2' executable is not installed on PATH"
            )
        resolved = _bundled_markers_ref()
        is_k2_dir = False

    if is_k2_dir and kraken2_bin:
        long_rows_k: list[dict[str, Any]] = []
        rel_map_k: dict[str, dict[str, float]] = {}
        cnt_map_k: dict[str, dict[str, int]] = {}
        k2_ok = True
        eff_min_k2_reads = max(1, int(kraken2_min_reads))
        for idx, s in enumerate(samples):
            rep_p = work_dir / f"k2_{idx}.report"
            is_lu_s = (s.r2 is None) and is_logan_unitigs_stream(s.r1)
            out_k2_p = (work_dir / f"k2_{idx}.out") if is_lu_s else None
            cmd = [
                kraken2_bin,
                "--db",
                str(resolved.path),
                "--threads",
                str(max(1, threads)),
                "--confidence",
                f"{max(0.0, float(kraken2_confidence)):.4f}",
                "--report",
                str(rep_p),
                "--output",
                str(out_k2_p) if out_k2_p is not None else "-",
            ]
            if s.r2:
                cmd.extend(["--paired", str(s.r1), str(s.r2)])
            else:
                cmd.append(str(s.r1))
            res_k2 = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if res_k2.returncode != 0:
                if out_k2_p is not None:
                    out_k2_p.unlink(missing_ok=True)
                stderr_snip = (res_k2.stderr or "").replace("\x3b", ",").replace("\r", " ").replace("\n", " ").strip()[:240]
                if explicit_requested:
                    raise RuntimeError(
                        f"Kraken2 failed on sample {s.sample_id!r} (rc={res_k2.returncode}): {stderr_snip}"
                    )
                warn_msg = (
                    f"Auto-resolved Kraken2 exited non-zero on sample {s.sample_id!r} (rc={res_k2.returncode}: "
                    f"{stderr_snip or 'no stderr'}) - falling back to bundled prokaryotic species markers."
                )
                warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
                if warnings_out is not None and warn_msg not in warnings_out:
                    warnings_out.append(warn_msg)
                k2_ok = False
                break
            if rep_p.is_file():
                sample_sp: list[tuple[str, float, int]] = []
                if is_lu_s and out_k2_p is not None and out_k2_p.is_file():
                    # Map every Kraken2 report node (including subspecies S1/S2 children) to its enclosing species S
                    taxid_to_sp: dict[str, str] = {}
                    cur_sp_name = ""
                    cur_sp_indent = -1
                    for ln in rep_p.read_text(encoding="utf-8", errors="replace").splitlines():
                        cols = ln.split("\t")
                        if len(cols) < 6:
                            continue
                        rank_c = cols[3].strip()
                        tid_c = cols[4].strip()
                        raw_nm = cols[5]
                        indent = len(raw_nm) - len(raw_nm.lstrip(" "))
                        if rank_c == "S":
                            cur_sp_name = "s__" + "_".join(raw_nm.strip().split())
                            cur_sp_indent = indent
                            taxid_to_sp[tid_c] = cur_sp_name
                        elif cur_sp_name and indent > cur_sp_indent and rank_c.startswith("S"):
                            taxid_to_sp[tid_c] = cur_sp_name
                        elif indent <= cur_sp_indent:
                            cur_sp_name = ""
                            cur_sp_indent = -1
                    sp_eq_reads: dict[str, float] = {}
                    tot_eq_all = 0.0
                    with open(out_k2_p, "r", encoding="utf-8", errors="replace") as kfh:
                        for kln in kfh:
                            kcols = kln.rstrip("\r\n").split("\t")
                            if len(kcols) < 4:
                                continue
                            status_c, qn_c, tid_c, len_c = kcols[0], kcols[1], kcols[2], kcols[3]
                            try:
                                ulen = max(31, int(len_c.split("|")[0]))
                            except ValueError:
                                ulen = 31
                            plu = parse_lu_qname(qn_c)
                            ka_v, rlen_v = plu if plu is not None else (2.0, 125.0)
                            eq_r = max(1.0, (ka_v / effective_kmer_per_base(rlen_v)) * float(ulen) / rlen_v)
                            tot_eq_all += eq_r
                            if status_c == "C" and tid_c in taxid_to_sp:
                                sp_n = taxid_to_sp[tid_c]
                                sp_eq_reads[sp_n] = sp_eq_reads.get(sp_n, 0.0) + eq_r
                    out_k2_p.unlink(missing_ok=True)
                    for sp_name, eq_f in sorted(sp_eq_reads.items(), key=lambda kv: -kv[1]):
                        rcnt = max(1, int(round(eq_f)))
                        pct = (100.0 * eq_f / max(1.0, tot_eq_all))
                        if rcnt >= eff_min_k2_reads and (rcnt >= 3 or pct >= 0.01):
                            sample_sp.append((sp_name, pct, rcnt))
                else:
                    for ln in rep_p.read_text(encoding="utf-8", errors="replace").splitlines():
                        cols = ln.split("\t")
                        if len(cols) >= 6 and cols[3].strip() == "S":
                            pct = float(cols[0].strip())
                            rcnt = int(cols[1].strip())
                            sp_name = "s__" + "_".join(cols[5].strip().split())
                            if rcnt >= eff_min_k2_reads and (rcnt >= 3 or pct >= 0.01):
                                sample_sp.append((sp_name, pct, rcnt))
                tot_sp_reads = sum(rc for _, _, rc in sample_sp)
                for sp_name, raw_pct, rcnt in sample_sp:
                    rel_pct = (100.0 * rcnt / float(tot_sp_reads)) if tot_sp_reads > 0 else raw_pct
                    rel_map_k.setdefault(sp_name, {})[s.sample_id] = round(rel_pct, 5)
                    cnt_map_k.setdefault(sp_name, {})[s.sample_id] = rcnt
                    long_rows_k.append(
                        {
                            "sample_id": s.sample_id,
                            "clade_name": sp_name,
                            "Taxonomic_abundance": round(rel_pct, 5),
                            "Sequence_abundance": round(raw_pct, 5),
                            "Adjusted_ANI": np.nan,
                            "Eff_cov": np.nan,
                            "hit_reads": rcnt,
                        }
                    )
        if k2_ok:
            abund_df = pd.DataFrame.from_dict(rel_map_k, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0) if rel_map_k else pd.DataFrame(0.0, index=["Unclassified"], columns=sids)
            cnt_df = pd.DataFrame.from_dict(cnt_map_k, orient="index").reindex(columns=sids, fill_value=0).fillna(0).astype(int) if cnt_map_k else pd.DataFrame(0, index=["Unclassified"], columns=sids)
            return abund_df, cnt_df, pd.DataFrame(long_rows_k), f"{resolved.tier}:{resolved.label}"
        resolved = _bundled_markers_ref()

    # 2. CVMFS / explicit Sylph sketch database (.syldb / .sylsp, skipped during incremental marker_state waves)
    is_sylph_db = (marker_state is None) and resolved.path.is_file() and resolved.path.suffix in (".syldb", ".sylsp")
    sylph_bin = shutil.which("sylph")
    if is_sylph_db and not sylph_bin:
        if explicit_requested:
            raise RuntimeError(
                f"Sylph sketch database {resolved.path} was explicitly requested, but the 'sylph' executable is not installed on PATH"
            )
        resolved = _bundled_markers_ref()
        is_sylph_db = False

    if is_sylph_db and sylph_bin:
        out_tsv = work_dir / "sylph_profile.tsv"
        cmd = [sylph_bin, "profile", str(resolved.path), "-t", str(max(1, threads)), "-o", str(out_tsv)]
        path_to_sid: dict[str, str] = {}
        tmp_lu_sylph: list[Path] = []
        for idx_sy, s in enumerate(samples):
            if s.r2 is None and is_logan_unitigs_stream(s.r1):
                mult_fa = work_dir / f"sylph_lu_mult_{idx_sy}_{sanitize_identifier(s.sample_id)}.fa"
                write_multiplicity_weighted_unitigs_for_sylph(s.r1, mult_fa)
                tmp_lu_sylph.append(mult_fa)
                path_to_sid[str(mult_fa)] = s.sample_id
                path_to_sid[mult_fa.name] = s.sample_id
                cmd.extend(["-r", str(mult_fa)])
            else:
                path_to_sid[str(s.r1)] = s.sample_id
                path_to_sid[s.r1.name] = s.sample_id
                if s.r2:
                    cmd.extend(["-1", str(s.r1), "-2", str(s.r2)])
                else:
                    cmd.extend(["-r", str(s.r1)])
        try:
            res_sy = subprocess.run(cmd, capture_output=True, text=True)
        finally:
            for tf in tmp_lu_sylph:
                tf.unlink(missing_ok=True)
        if res_sy.returncode != 0:
            if explicit_requested:
                raise RuntimeError(f"Sylph profiling failed (rc={res_sy.returncode}): {res_sy.stderr.strip()}")
            warn_sy = (
                f"Auto-resolved Sylph exited non-zero (rc={res_sy.returncode}) - "
                "falling back to bundled prokaryotic species markers."
            )
            warnings.warn(warn_sy, RuntimeWarning, stacklevel=2)
            if warnings_out is not None and warn_sy not in warnings_out:
                warnings_out.append(warn_sy)
            resolved = _bundled_markers_ref()
        elif out_tsv.is_file() and out_tsv.stat().st_size > 0:
            sdf = pd.read_csv(out_tsv, sep="\t")
            if not sdf.empty and "Contig_name" in sdf.columns and "Sample_file" in sdf.columns:
                sdf["sample_id"] = sdf["Sample_file"].map(lambda v: path_to_sid.get(str(v), path_to_sid.get(Path(str(v)).name, str(v))))
                piv = sdf.pivot_table(index="Contig_name", columns="sample_id", values="Taxonomic_abundance", aggfunc="sum", fill_value=0.0).reindex(columns=sids, fill_value=0.0)
                seq_col = "Sequence_abundance" if "Sequence_abundance" in sdf.columns else "Taxonomic_abundance"
                seq_pct = sdf.pivot_table(index="Contig_name", columns="sample_id", values=seq_col, aggfunc="sum", fill_value=0.0).reindex(columns=sids, fill_value=0.0)
                tot_reads_by_sid: dict[str, int] = {}
                for s in samples:
                    hst_c = MetaHostStatsC()
                    if s.r1.is_file() and lib.meta_deplete_host_fastq(
                        str(s.r1).encode("utf-8"),
                        str(s.r2).encode("utf-8") if s.r2 else None,
                        None,
                        None,
                        None,
                        0,
                        0,
                        0,
                        0.0,
                        ctypes.byref(hst_c),
                    ) == 0:
                        tot_reads_by_sid[s.sample_id] = int(hst_c.total_reads)
                    else:
                        tot_reads_by_sid[s.sample_id] = 0
                tot_vec = np.array([tot_reads_by_sid.get(sid, 0) for sid in sids], dtype=float)
                cnt_df = pd.DataFrame(
                    np.maximum(np.rint((seq_pct.to_numpy(dtype=float) / 100.0) * tot_vec[None, :]), 0).astype(int),
                    index=seq_pct.index,
                    columns=sids,
                )
                return piv, cnt_df, sdf, f"{resolved.tier}:{resolved.label}"

    # 3. Marker-Normalized Single-Best-Hit Containment & ANI Profiling
    if resolved.path.is_file() and resolved.path.suffix not in (".syldb", ".sylsp"):
        marker_fa = resolved.path
    else:
        resolved = _bundled_markers_ref()
        marker_fa = resolved.path

    if marker_state is not None and "hdr_meta" in marker_state and marker_state.get("marker_fa") == str(marker_fa):
        hdr_meta = marker_state["hdr_meta"]
        clade_markers = marker_state["clade_markers"]
    else:
        hdr_meta = _parse_marker_headers(marker_fa)
        clade_markers = {}
        for gid, m_info in hdr_meta.items():
            cn0 = (
                f"{m_info['clade_name']}|{m_info['sgb_id']}"
                if (m_info["sgb_id"] and m_info["sgb_id"] not in m_info["clade_name"])
                else str(m_info["clade_name"])
            )
            clade_markers.setdefault(cn0, []).append((gid, int(m_info.get("marker_len", 1000))))
        if marker_state is not None:
            marker_state["marker_fa"] = str(marker_fa)
            marker_state["hdr_meta"] = hdr_meta
            marker_state["clade_markers"] = clade_markers
            marker_state.setdefault("per_sample", {})
            marker_state.setdefault("sample_phred", {})

    long_rows: list[dict[str, Any]] = []
    clade_sample_abund: dict[str, dict[str, float]] = {}
    clade_sample_reads: dict[str, dict[str, int]] = {}

    for idx, s in enumerate(samples):
        sid = s.sample_id
        mean_q_s = 35.0
        if s.r1.is_file() and s.r1.stat().st_size > 0:
            hit_tsv = work_dir / f"tax_hits_{idx}_{sanitize_identifier(sid)}.tsv"
            hdf_raw, mean_q_s, _ = _scan_baits_hybrid(
                lib,
                marker_fa,
                s.r1,
                s.r2,
                hit_tsv,
                kmer_size=21,
                min_read_kmer_hits=2,
                is_marker_mode=True,
                threads=threads,
            )
        else:
            hdf_raw = pd.DataFrame()

        if marker_state is not None:
            s_acc: dict[str, dict[str, Any]] = marker_state["per_sample"].setdefault(sid, {})
            if not hdf_raw.empty:
                marker_state["sample_phred"][sid] = mean_q_s
                for row in hdf_raw.itertuples(index=False):
                    hr = int(row.hit_reads)
                    if hr < 1 or float(row.est_identity) < 0.85:
                        continue
                    gid = str(row.gene_id)
                    glen = max(1, int(row.gene_len))
                    raw_m = str(getattr(row, "cov_mask64", "") or "").strip()
                    m_val = 0
                    if raw_m and raw_m.lower() != "nan":
                        try:
                            m_val = int(raw_m, 16)
                        except ValueError:
                            m_val = 0
                    ent = s_acc.get(gid)
                    if ent is None:
                        s_acc[gid] = {
                            "gene_len": glen,
                            "hit_reads": hr,
                            "depth_bases": float(row.mean_depth) * glen,
                            "ident_num": hr * float(row.est_identity),
                            "max_cov_bases": int(row.covered_bases),
                            "cov_mask64": m_val,
                        }
                    else:
                        ent["hit_reads"] += hr
                        ent["depth_bases"] += float(row.mean_depth) * glen
                        ent["ident_num"] += hr * float(row.est_identity)
                        ent["max_cov_bases"] = max(int(ent["max_cov_bases"]), int(row.covered_bases))
                        ent["cov_mask64"] |= m_val
            mean_q_s = float(marker_state["sample_phred"].get(sid, mean_q_s))
            acc_rows = []
            for gid, ent in s_acc.items():
                glen = int(ent["gene_len"])
                mask_cnt = bin(int(ent["cov_mask64"])).count("1")
                est_cov_b = max(int(ent["max_cov_bases"]), int(round((mask_cnt / 64.0) * glen)))
                est_cov_b = min(glen, est_cov_b)
                cov_f = est_cov_b / float(glen)
                est_id = float(ent["ident_num"]) / float(max(1, int(ent["hit_reads"])))
                if cov_f >= 0.20 or est_cov_b >= 100:
                    acc_rows.append(
                        (gid, glen, int(ent["hit_reads"]), est_cov_b, cov_f, float(ent["depth_bases"]) / float(glen), est_id)
                    )
            if not acc_rows:
                continue
            hdf = pd.DataFrame(
                acc_rows,
                columns=["gene_id", "gene_len", "hit_reads", "covered_bases", "coverage_frac", "mean_depth", "est_identity"],
            )
        else:
            if hdf_raw.empty:
                continue
            hdf = hdf_raw[
                (hdf_raw["hit_reads"] >= 1)
                & ((hdf_raw["coverage_frac"] >= 0.20) | (hdf_raw["covered_bases"] >= 100))
                & (hdf_raw["est_identity"] >= 0.85)
            ].copy()
            if hdf.empty:
                continue

        marker_depth_hit: dict[str, float] = {}
        clade_ani_vals: dict[str, list[float]] = {}
        clade_raw_reads: dict[str, int] = {}
        clade_hit_markers: dict[str, int] = {}
        for row in hdf.itertuples(index=False):
            gid = str(row.gene_id)
            m_info = hdr_meta.get(gid, {"clade_name": gid, "ncbi_taxid": "2", "sgb_id": "", "marker_len": int(row.gene_len)})
            cname = str(m_info["clade_name"])
            if m_info["sgb_id"] and m_info["sgb_id"] not in cname:
                cname = f"{cname}|{m_info['sgb_id']}"
            marker_depth_hit[gid] = float(row.mean_depth)
            clade_ani_vals.setdefault(cname, []).append(100.0 * float(row.est_identity))
            clade_raw_reads[cname] = clade_raw_reads.get(cname, 0) + int(row.hit_reads)
            clade_hit_markers[cname] = clade_hit_markers.get(cname, 0) + 1

        # Species-level median ANI gate rejects off-panel 85-90% congeners while preserving 95% strains and 5%-indel ONT reads
        min_species_ani = 92.5 if mean_q_s >= 22.0 else 89.5
        clade_ani: dict[str, float] = {}
        clade_depths: dict[str, float] = {}
        for cname, n_hit_m in clade_hit_markers.items():
            m_list = clade_markers.get(cname, [])
            total_m = max(1, len(m_list))
            min_req_m = min(total_m, max(3, min(10, int(math.ceil(float(min_marker_breadth) * total_m)))))
            if n_hit_m < min_req_m:
                continue
            med_ani = float(np.median(np.asarray(clade_ani_vals[cname], dtype=float)))
            if med_ani < min_species_ani:
                continue
            clade_ani[cname] = med_ani
            all_d = np.sort(np.array([marker_depth_hit.get(gid, 0.0) for gid, _ in m_list], dtype=float))
            lo = int(0.10 * total_m)
            hi = max(lo + 1, int(math.ceil(0.90 * total_m)))
            trimmed_d = float(np.mean(all_d[lo:hi]))
            if trimmed_d <= 0.0:
                trimmed_d = float(np.mean(all_d))
            if trimmed_d > 0.0:
                clade_depths[cname] = trimmed_d

        if not clade_depths:
            continue

        tot_depth = max(sum(clade_depths.values()), 1e-9)
        tot_raw_reads = sum(clade_raw_reads.get(cn, 0) for cn in clade_depths)
        for cname, dval in sorted(clade_depths.items(), key=lambda kv: -kv[1]):
            rel_frac = dval / tot_depth
            rel_pct = 100.0 * rel_frac
            norm_reads = max(1, int(round(rel_frac * tot_raw_reads))) if tot_raw_reads > 0 else 1
            clade_sample_abund.setdefault(cname, {})[sid] = round(rel_pct, 5)
            clade_sample_reads.setdefault(cname, {})[sid] = norm_reads
            long_rows.append(
                {
                    "sample_id": sid,
                    "clade_name": cname,
                    "Taxonomic_abundance": round(rel_pct, 5),
                    "Sequence_abundance": round(rel_pct, 5),
                    "Adjusted_ANI": round(clade_ani[cname], 3),
                    "Eff_cov": round(dval, 4),
                    "hit_reads": norm_reads,
                    "raw_marker_reads": int(clade_raw_reads[cname]),
                    "markers_hit": int(clade_hit_markers[cname]),
                    "markers_total": int(len(clade_markers.get(cname, []))),
                }
            )

    if clade_sample_abund:
        abund_df = pd.DataFrame.from_dict(clade_sample_abund, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
        reads_df = pd.DataFrame.from_dict(clade_sample_reads, orient="index").reindex(columns=sids, fill_value=0).fillna(0).astype(int)
    else:
        abund_df = pd.DataFrame(0.0, index=["Unclassified"], columns=sids)
        reads_df = pd.DataFrame(0, index=["Unclassified"], columns=sids)

    return abund_df, reads_df, pd.DataFrame(long_rows), f"{resolved.tier}:{resolved.label}"


# ---------------------------------------------------------------------------
# Stage B3: Conserved Marker-Gene Category & Gene-Family Profiling (CPM)
# ---------------------------------------------------------------------------

def profile_shotgun_pathways(
    samples: list[SampleReadInput],
    work_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify conserved marker-gene category abundance (`marker_gene_category_cpm`) and gene-family RPK/CPM across shotgun samples."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)
    func_ref = resolve_amr_vf_db(None, panel="functional")
    sids = [s.sample_id for s in samples]
    empty_cat = pd.DataFrame(columns=["category_id", "category_name", "metric", *sids])
    empty_gf = pd.DataFrame(columns=["gene_family", "category_id", *sids])
    if not func_ref.path.is_file() or func_ref.path.stat().st_size < 100:
        return empty_cat, empty_gf

    hdr_map: dict[str, tuple[str, str, str]] = {}
    with open_text_any(func_ref.path) as fh:
        for ln in fh:
            if ln.startswith(">"):
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                gfam = parts[0].split("_")[0]
                cat_id = parts[1] if len(parts) > 1 else "CAT_UNCLASSIFIED"
                cat_name = parts[2] if len(parts) > 2 else cat_id
                hdr_map[raw] = (gfam, cat_id, cat_name)

    gfam_rpk: dict[str, dict[str, float]] = {}
    gfam_to_cat: dict[str, tuple[str, str]] = {}
    cat_rpk: dict[str, dict[str, float]] = {}
    cat_names: dict[str, str] = {}

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        if s.r2 is None and is_logan_unitigs_stream(s.r1):
            df = scan_baits_logan_unitigs(func_ref.path, s.r1, work_dir, is_marker_mode=False)
        else:
            tsv_p = work_dir / f"func_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
            rc = lib.meta_scan_amr_baits(
                str(func_ref.path).encode("utf-8"),
                str(s.r1).encode("utf-8"),
                str(s.r2).encode("utf-8") if s.r2 else None,
                21,
                3,
                str(tsv_p).encode("utf-8"),
            )
            if rc != 0:
                tsv_p.unlink(missing_ok=True)
                raise RuntimeError(f"Marker-gene category bait scan failed on sample {s.sample_id!r} (rc={rc})")
            if not tsv_p.is_file():
                continue
            df = pd.read_csv(tsv_p, sep="\t")
            tsv_p.unlink(missing_ok=True)
        if df.empty:
            continue
        for row in df.itertuples(index=False):
            if int(row.hit_reads) < 1 or float(row.covered_bases) < 60:
                continue
            gfam, cat_id, cat_name = hdr_map.get(str(row.gene_id), (str(row.gene_id), "CAT_CORE", "Conserved_housekeeping"))
            rpk = float(row.hit_reads) / max(0.1, float(row.gene_len) / 1000.0)
            gfam_to_cat[gfam] = (cat_id, cat_name)
            cat_names[cat_id] = cat_name
            gfam_rpk.setdefault(gfam, {})[s.sample_id] = gfam_rpk.get(gfam, {}).get(s.sample_id, 0.0) + rpk
            cat_rpk.setdefault(cat_id, {})[s.sample_id] = cat_rpk.get(cat_id, {}).get(s.sample_id, 0.0) + rpk

    if not cat_rpk:
        return empty_cat, empty_gf

    cat_mat = pd.DataFrame.from_dict(cat_rpk, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
    col_tot = cat_mat.sum(axis=0).replace(0.0, 1.0)
    cat_cpm = (cat_mat.div(col_tot, axis=1) * 1_000_000.0).round(3)
    cat_cpm.insert(0, "metric", "marker_gene_category_cpm")
    cat_cpm.insert(0, "category_name", [cat_names.get(cid, cid) for cid in cat_cpm.index])
    cat_cpm = cat_cpm.reset_index(names="category_id")

    gf_mat = pd.DataFrame.from_dict(gfam_rpk, orient="index").reindex(columns=sids, fill_value=0.0).fillna(0.0)
    gf_tot = gf_mat.sum(axis=0).replace(0.0, 1.0)
    gf_cpm = (gf_mat.div(gf_tot, axis=1) * 1_000_000.0).round(3)
    gf_cpm.insert(0, "category_id", [gfam_to_cat.get(g, ("CAT_CORE", ""))[0] for g in gf_cpm.index])
    gf_cpm = gf_cpm.reset_index(names="gene_family")

    return cat_cpm, gf_cpm


# ---------------------------------------------------------------------------
# Stage B4: Single-Best-Allele Colored AMR & VF Profiling + ARO Harmonization
# ---------------------------------------------------------------------------

_GENERIC_CLASS_AROS = frozenset({"ARO:3000000", "ARO:3000004", "ARO:3000016", "ARO:3000050"})
_BLA_FAM_RE = re.compile(r"^bla(CTX-M|[A-Za-z]+)-[0-9][A-Za-z0-9._-]*$")
_MCR_SUB_RE = re.compile(r"^(mcr-[0-9]+)\.[0-9A-Za-z._-]+$")
_TET_MOSAIC_RE = re.compile(r"^(tet\([^)]+\))-[0-9]+$")
_AAC_SUB_RE = re.compile(r"^(aac\([^)]+\)-[A-Za-z]+)(?:[0-9]|-).*$")
_ARO_TOKEN_RE = re.compile(r"(ARO:[0-9]{4,})")
_NCBI_ELEM_TYPES = frozenset({"AMR", "VIRULENCE", "STRESS", "EFFLUX", "BIOCIDE", "METAL", "ACID", "HEAT", "POINT"})


def _canonical_amr_family(gene_symbol: str) -> str:
    """Map an AMR allele symbol (such as blaCTX-M-15 or tet(M)_v2) to its canonical gene family."""
    sym = re.sub(r"_(?:v)?[0-9]+$", "", str(gene_symbol or "").strip())
    m_bla = _BLA_FAM_RE.match(sym)
    if m_bla:
        return f"bla{m_bla.group(1)}"
    for rx in (_MCR_SUB_RE, _TET_MOSAIC_RE, _AAC_SUB_RE):
        m = rx.match(sym)
        if m:
            return m.group(1)
    return sym


def _norm_allele_symbol(gene_symbol: str) -> str:
    """Strip only technical database copy suffixes (_1, _v2) while preserving clinical allele numbers (-1, -15, -48, -cr)."""
    return re.sub(r"_(?:v)?[0-9]+$", "", str(gene_symbol or "").strip())


def parse_amr_fasta_header(raw_header: str, default_panel: str = "amr") -> dict[str, str]:
    """Parse bundled MetaLoop, NCBI AMRFinderPlus AMR_CDS (9-14 pipes), CARD, or ABRicate FASTA headers."""
    full = str(raw_header or "").strip().lstrip(">").strip()
    if not full:
        return {
            "raw_id": "",
            "gene_symbol": "unknown",
            "aro_id": "ARO:3000000",
            "drug_class": default_panel,
            "mechanism": default_panel,
        }
    raw_id = full.split()[0]

    # 1. ABRicate ~~~ header format: >db~~~gene_symbol~~~accession~~~drug_class
    if "~~~" in full:
        tparts = [p.strip() for p in raw_id.split("~~~")]
        db_p = (tparts[0] or "ABR").upper()
        sym = tparts[1] if len(tparts) > 1 and tparts[1] else raw_id
        acc = tparts[2].split(":")[0] if len(tparts) > 2 and tparts[2] else sym
        dcls = tparts[3] if len(tparts) > 3 and tparts[3] else default_panel
        m_aro = _ARO_TOKEN_RE.search(full)
        return {
            "raw_id": raw_id,
            "gene_symbol": sym,
            "aro_id": m_aro.group(1) if m_aro else f"{db_p}:{acc}",
            "drug_class": dcls,
            "mechanism": dcls,
        }

    parts = [p.strip() for p in full.split("|")]
    m_aro = _ARO_TOKEN_RE.search(full)

    # 2. CARD FASTA header: >gb|DQ302097.1|+|0-876|ARO:3001878|CTX-M-15 [Klebsiella pneumoniae]
    if len(parts) >= 5 and parts[0].lower() in ("gb", "emb", "dbj", "ref", "lcl") and m_aro is not None:
        aro_idx = next((i for i, p in enumerate(parts) if _ARO_TOKEN_RE.search(p)), -1)
        sym_raw = parts[aro_idx + 1] if (aro_idx >= 0 and aro_idx + 1 < len(parts)) else parts[-1]
        sym = sym_raw.split("[")[0].strip().split()[0] if sym_raw.strip() else raw_id
        return {
            "raw_id": raw_id,
            "gene_symbol": sym,
            "aro_id": m_aro.group(1),
            "drug_class": default_panel,
            "mechanism": default_panel,
        }

    # 3. NCBI AMRFinderPlus AMR_CDS multi-pipe header (9-14 pipe-delimited columns)
    is_coord_like = len(parts) >= 6 and all(
        re.fullmatch(r"[0-9]+|[+-]|\.", p or "") is not None for p in parts[2:5]
    )
    has_ncbi_elem = len(parts) >= 8 and any(p.upper() in _NCBI_ELEM_TYPES for p in parts[5:])
    if is_coord_like or has_ncbi_elem:
        sym_idx = 2
        while sym_idx < len(parts) and re.fullmatch(r"[0-9]+|[+-]|\.", parts[sym_idx] or "") is not None:
            sym_idx += 1
        sym = parts[sym_idx].split()[0] if (sym_idx < len(parts) and parts[sym_idx].strip()) else parts[0]
        elem_idx = next(
            (i for i in range(max(sym_idx + 1, 5), len(parts)) if parts[i].upper() in _NCBI_ELEM_TYPES),
            -1,
        )
        dcls = default_panel
        mech = default_panel
        if elem_idx >= 0:
            cls_idx = elem_idx + 1
            while cls_idx < len(parts) and (
                parts[cls_idx].upper() in _NCBI_ELEM_TYPES or parts[cls_idx].lower() in ("core", "plus", "na", "")
            ):
                cls_idx += 1
            if cls_idx < len(parts) and parts[cls_idx]:
                dcls = parts[cls_idx].split()[0] if " " not in parts[cls_idx] else parts[cls_idx]
            if cls_idx + 1 < len(parts) and parts[cls_idx + 1]:
                mech = parts[cls_idx + 1]
            else:
                mech = dcls
        acc_ref = parts[1] if (len(parts) > 1 and parts[1] and parts[1] != "NA") else parts[0]
        return {
            "raw_id": raw_id,
            "gene_symbol": sym,
            "aro_id": m_aro.group(1) if m_aro else f"NCBI:{acc_ref}",
            "drug_class": dcls,
            "mechanism": mech,
        }

    # 4. Bundled MetaLoop 4-pipe header: >gene_symbol|ARO:...|drug_class|mechanism
    id_parts = [p.strip() for p in raw_id.split("|")]
    return {
        "raw_id": raw_id,
        "gene_symbol": id_parts[0] if id_parts[0] else raw_id,
        "aro_id": id_parts[1] if len(id_parts) > 1 and id_parts[1] else (m_aro.group(1) if m_aro else "ARO:3000000"),
        "drug_class": id_parts[2] if len(id_parts) > 2 and id_parts[2] else default_panel,
        "mechanism": id_parts[3] if len(id_parts) > 3 and id_parts[3] else default_panel,
    }


def _ref_seq_identity(seq_a: str, seq_b: str) -> float:
    """Fast nucleotide sequence identity check used to tell >=98% redundant alleles apart from distinct subfamilies."""
    if not seq_a or not seq_b:
        return 0.0
    if seq_a == seq_b:
        return 1.0
    la, lb = len(seq_a), len(seq_b)
    if abs(la - lb) > 0.04 * max(la, lb):
        return 0.0
    if la == lb:
        matches = sum(1 for ca, cb in zip(seq_a, seq_b) if ca == cb)
        return matches / float(la)
    # Bounded k-mer Jaccard screen before exact alignment
    ka = {seq_a[i : i + 15] for i in range(0, max(1, la - 14), 3)}
    kb = {seq_b[i : i + 15] for i in range(0, max(1, lb - 14), 3)}
    if not ka or not kb or (len(ka & kb) / float(min(len(ka), len(kb)))) < 0.65:
        return 0.0
    import difflib as _difflib
    return _difflib.SequenceMatcher(None, seq_a, seq_b, autojunk=False).ratio()


def profile_amr_and_vf(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    explicit_amr_fa: str | Path | None = None,
    min_coverage_frac: float = 0.60,
    min_identity: float = 0.80,
    threads: int = 4,
) -> pd.DataFrame:
    """Detect AMR and Virulence Factor genes while preserving clinically distinct subfamilies and co-carried alleles."""
    lib, _ = load_meta_core()
    work_dir.mkdir(parents=True, exist_ok=True)

    panels = [
        ("amr", resolve_amr_vf_db(explicit_amr_fa, panel="amr")),
        ("vfdb", resolve_amr_vf_db(None, panel="vfdb")),
    ]
    amr_cols = [
        "sample_id",
        "panel",
        "gene_id",
        "gene_family",
        "aro_id",
        "drug_class",
        "mechanism",
        "gene_len",
        "hit_reads",
        "covered_bases",
        "coverage_pct",
        "mean_depth",
        "identity_pct",
    ]

    all_hits: list[dict[str, Any]] = []
    for panel_name, ref in panels:
        if not ref.path.is_file():
            continue
        hdr_map: dict[str, dict[str, str]] = {}
        ref_seqs: dict[str, str] = {}
        cur_rid: str | None = None
        cur_chunks: list[str] = []
        with open_text_any(ref.path) as fh:
            for ln in fh:
                if ln.startswith(">"):
                    if cur_rid is not None:
                        ref_seqs[cur_rid] = "".join(cur_chunks).upper()
                    parsed = parse_amr_fasta_header(ln, default_panel=panel_name)
                    cur_rid = parsed["raw_id"]
                    hdr_map[cur_rid] = parsed
                    cur_chunks = []
                elif cur_rid is not None:
                    cur_chunks.append(ln.strip())
            if cur_rid is not None:
                ref_seqs[cur_rid] = "".join(cur_chunks).upper()

        for idx, s in enumerate(samples):
            if not s.r1.is_file() or s.r1.stat().st_size == 0:
                continue
            tsv_p = work_dir / f"{panel_name}_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
            df, _mean_q, _is_fa = _scan_baits_hybrid(
                lib,
                ref.path,
                s.r1,
                s.r2,
                tsv_p,
                kmer_size=21,
                min_read_kmer_hits=2,
                is_marker_mode=False,
                threads=threads,
            )
            if df.empty:
                continue

            ident_floor = max(0.70, float(min_identity) - 0.08)
            cand_items: list[tuple[Any, dict[str, str], str, str]] = []
            for row in df.itertuples(index=False):
                if int(row.hit_reads) < 1 or float(row.est_identity) < ident_floor:
                    continue
                rid_s = str(row.gene_id)
                info = hdr_map.get(rid_s) or parse_amr_fasta_header(rid_s, default_panel=panel_name)
                gfam = _canonical_amr_family(info["gene_symbol"]) if panel_name == "amr" else info["gene_symbol"]
                norm_sym = _norm_allele_symbol(info["gene_symbol"])
                cand_items.append((row, info, gfam, norm_sym))

            # Deterministic sort by (-read*ident, -coverage_frac, gene_symbol, raw_id) for 100% FASTA-order invariance
            cand_items.sort(
                key=lambda item: (
                    -round(int(item[0].hit_reads) * float(item[0].est_identity), 6),
                    -round(float(item[0].coverage_frac), 6),
                    item[1]["gene_symbol"],
                    str(item[0].gene_id),
                )
            )

            def _parse_mask64(r_obj: Any) -> int:
                raw_m = str(getattr(r_obj, "cov_mask64", "") or "").strip()
                if raw_m and raw_m.lower() != "nan":
                    try:
                        return int(raw_m, 16)
                    except ValueError:
                        return 0
                return 0

            # Cluster ONLY duplicate technical allele copies OR >=98%-identical redundant reference sequences
            # when reads do not show unambiguous >=99.5%-identity discriminating support on both clinical variants.
            clusters: list[list[tuple[Any, dict[str, str], str, str]]] = []
            shared_sibling_mask: dict[int, int] = {}
            for item in cand_items:
                row_i, info_i, gfam_i, nsym_i = item
                seq_i = ref_seqs.get(str(row_i.gene_id), "")
                unambig_i = int(row_i.hit_reads) - int(getattr(row_i, "ambig_reads", 0) or 0)
                has_disc_reads_i = unambig_i >= 2 and float(row_i.est_identity) >= 0.995
                merged_into: list[tuple[Any, dict[str, str], str, str]] | None = None
                for cl in clusters:
                    row_0, _info_0, gfam_0, nsym_0 = cl[0]
                    if gfam_i != gfam_0:
                        continue
                    if nsym_i == nsym_0:
                        merged_into = cl
                        break
                    seq_0 = ref_seqs.get(str(row_0.gene_id), "")
                    if _ref_seq_identity(seq_i, seq_0) >= 0.98:
                        unambig_0 = int(row_0.hit_reads) - int(getattr(row_0, "ambig_reads", 0) or 0)
                        has_disc_reads_0 = unambig_0 >= 2 and float(row_0.est_identity) >= 0.995
                        if has_disc_reads_i and has_disc_reads_0:
                            # Co-carried point-mutant clinical variants (e.g. blaKPC-2 + blaKPC-3) share conserved flanks
                            m_both = _parse_mask64(row_i) | _parse_mask64(row_0)
                            shared_sibling_mask[id(item)] = shared_sibling_mask.get(id(item), 0) | m_both
                            shared_sibling_mask[id(cl[0])] = shared_sibling_mask.get(id(cl[0]), 0) | m_both
                        else:
                            merged_into = cl
                            break
                if merged_into is not None:
                    merged_into.append(item)
                else:
                    clusters.append([item])

            for cl_items in clusters:
                cl_items.sort(
                    key=lambda item: (
                        -round(int(item[0].hit_reads) * float(item[0].est_identity), 6),
                        -round(float(item[0].coverage_frac), 6),
                        item[1]["gene_symbol"],
                        str(item[0].gene_id),
                    )
                )
                best_row, best_info, gfam, _ = cl_items[0]
                cl_reads = sum(int(r.hit_reads) for r, _, _, _ in cl_items)

                union_mask = 0
                for it_c in cl_items:
                    union_mask |= _parse_mask64(it_c[0]) | shared_sibling_mask.get(id(it_c), 0)
                union_bin_frac = float(bin(union_mask).count("1")) / 64.0 if union_mask else 0.0
                eff_cov_frac = (
                    float(best_row.coverage_frac)
                    if (len(cl_items) == 1 and id(cl_items[0]) not in shared_sibling_mask)
                    else max(float(best_row.coverage_frac), min(1.0, union_bin_frac))
                )
                max_cov_b = max(int(r.covered_bases) for r, _, _, _ in cl_items)
                if cl_reads < 2 and not (eff_cov_frac >= 0.85 and max_cov_b >= 400):
                    continue

                cl_ident = sum(int(r.hit_reads) * float(r.est_identity) for r, _, _, _ in cl_items) / float(max(1, cl_reads))
                if eff_cov_frac < float(min_coverage_frac):
                    continue
                if cl_ident < float(min_identity):
                    continue

                # Preserve the specific winning enzyme symbol (e.g. blaOXA-48, blaCTX-M-15, blaKPC-2, aac(6')-Ib-cr)
                rep_gene_id = _norm_allele_symbol(best_info["gene_symbol"]) or best_info["gene_symbol"]
                rep_aro_id = best_info["aro_id"]
                if rep_aro_id in _GENERIC_CLASS_AROS and len(cl_items) > 1:
                    specific_aros = sorted(
                        {inf["aro_id"] for _, inf, _, _ in cl_items if inf["aro_id"] not in _GENERIC_CLASS_AROS}
                    )
                    if specific_aros:
                        rep_aro_id = specific_aros[0]

                gene_len_rep = int(best_row.gene_len)
                cov_bases_rep = max(int(best_row.covered_bases), int(round(eff_cov_frac * gene_len_rep)))
                cov_bases_rep = min(gene_len_rep, cov_bases_rep)
                cl_depth = sum(float(r.mean_depth) * float(r.gene_len) for r, _, _, _ in cl_items) / float(max(1, gene_len_rep))

                all_hits.append(
                    {
                        "sample_id": s.sample_id,
                        "panel": panel_name,
                        "gene_id": rep_gene_id,
                        "gene_family": gfam,
                        "aro_id": rep_aro_id,
                        "drug_class": best_info["drug_class"],
                        "mechanism": best_info["mechanism"],
                        "gene_len": gene_len_rep,
                        "hit_reads": cl_reads,
                        "covered_bases": cov_bases_rep,
                        "coverage_pct": round(100.0 * eff_cov_frac, 2),
                        "mean_depth": round(cl_depth, 3),
                        "identity_pct": round(100.0 * cl_ident, 2),
                    }
                )

    if not all_hits:
        return pd.DataFrame(columns=amr_cols)
    all_hits.sort(key=lambda d: (str(d["sample_id"]), str(d["panel"]), -float(d["hit_reads"]), str(d["gene_id"])))
    return pd.DataFrame(all_hits, columns=amr_cols)


# ---------------------------------------------------------------------------
# Stage B5: Zero-SAM/Zero-BAM Piped SameStr-style Shared-Strain Allele Comparison
# ---------------------------------------------------------------------------

def detect_shared_strains(
    samples: list[SampleReadInput],
    work_dir: Path,
    *,
    marker_fasta: Path | None = None,
    min_ident: float = 0.95,
    min_alen: int = 50,
    min_bq: int = 20,
    min_mapq: int = 5,
    min_pos_cov: int = 2,
    min_var_cov: int = 2,
    min_var_frac: float = 0.05,
    min_overlap_bp: int = 200,
    min_similarity: float = 0.999,
    threads: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pipe minimap2 SAM directly into C99 meta_depth_stream --strain-pileup (0 B SAM and 0 B BAM on disk!)."""
    events_cols = ["sample_a", "sample_b", "clade", "similarity", "overlap_bp", "resolution", "sufficient_overlap", "shared", "event"]
    if len(samples) < 2:
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    mm2 = shutil.which("minimap2")
    if not mm2:
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    stream_bin = compile_meta_depth_stream_bin()
    work_dir.mkdir(parents=True, exist_ok=True)
    m_fa = (
        marker_fasta
        if (marker_fasta and marker_fasta.is_file())
        else resolve_metaloop_data_asset("shotgun_species_markers.fasta.gz", required=False)
    )
    if m_fa is None or not m_fa.is_file():
        return pd.DataFrame(columns=events_cols), pd.DataFrame()

    plain_m = work_dir / "strain_markers.fa"
    contig_to_clade: dict[str, str] = {}
    with open_text_any(m_fa) as fi, open(plain_m, "w", encoding="utf-8") as fo:
        for ln in fi:
            if ln.startswith(">"):
                raw = ln[1:].strip().split()[0]
                parts = raw.split("|")
                sgb = parts[3] if len(parts) >= 4 and parts[3] else (parts[1] if len(parts) >= 2 else raw)
                contig_to_clade[raw] = sgb
                fo.write(f">{raw}\n")
            else:
                fo.write(ln)

    sample_alleles: dict[str, dict[str, dict[tuple[str, int], tuple[int, int]]]] = {}
    snv_stat_rows: list[dict[str, Any]] = []

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            continue
        if s.r2 is None and is_logan_unitigs_stream(s.r1):
            pdf = pileup_strains_logan_unitigs(
                plain_m,
                s.r1,
                work_dir,
                min_ident=min_ident,
                min_alen=min(31, int(min_alen)),
                threads=threads,
            )
        else:
            pile_tsv = work_dir / f"pile_{idx}_{sanitize_identifier(s.sample_id)}.tsv"
            aln_err_log = work_dir / f"mm2_strain_{idx}.log"

            aln_cmd = [mm2, "-a", "-x", "sr", "-t", str(max(1, threads)), "--secondary=no", str(plain_m), str(s.r1)]
            if s.r2 and s.r2.is_file():
                aln_cmd.append(str(s.r2))
            pile_cmd = [
                str(stream_bin),
                "--strain-pileup",
                str(plain_m),
                str(pile_tsv),
                "-",
                f"{float(min_ident):.4f}",
                str(int(min_alen)),
                str(int(min_bq)),
                str(max(0, int(min_mapq))),
            ]

            with open(aln_err_log, "w", encoding="utf-8") as ferr:
                p_aln = subprocess.Popen(aln_cmd, stdout=subprocess.PIPE, stderr=ferr)
                p_pile = subprocess.Popen(pile_cmd, stdin=p_aln.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                assert p_aln.stdout is not None
                p_aln.stdout.close()
                _, pile_err = p_pile.communicate()
                rc_aln = p_aln.wait()

            aln_err_log.unlink(missing_ok=True)
            if rc_aln != 0 or p_pile.returncode != 0:
                pile_tsv.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Strain pileup pipeline failed on {s.sample_id} (mm2={rc_aln}, pile={p_pile.returncode}): "
                    f"{pile_err.decode('utf-8', errors='replace')}"
                )

            if not pile_tsv.is_file():
                continue
            pdf = pd.read_csv(pile_tsv, sep="\t")
            pile_tsv.unlink(missing_ok=True)
        if pdf.empty:
            continue

        by_clade: dict[str, dict[tuple[str, int], tuple[int, int]]] = {}
        poly_by_clade: dict[str, int] = {}
        eff_min_pos = max(1, int(min_pos_cov))
        for row in pdf.itertuples(index=False):
            c4 = (int(row.A), int(row.C), int(row.G), int(row.T))
            tot = sum(c4)
            if tot < eff_min_pos:
                continue
            mask = 0
            n_alleles = 0
            max_i = int(np.argmax(c4))
            for b_i, cnt in enumerate(c4):
                if (cnt >= min_var_cov and cnt / float(tot) >= min_var_frac) or (tot < min_var_cov and b_i == max_i):
                    mask |= (1 << b_i)
                    n_alleles += 1
            if mask == 0:
                mask = (1 << max_i)
            clade = contig_to_clade.get(str(row.marker_id), str(row.marker_id))
            by_clade.setdefault(clade, {})[(str(row.marker_id), int(row.pos0))] = (mask, max_i)
            if n_alleles >= 2:
                poly_by_clade[clade] = poly_by_clade.get(clade, 0) + 1

        sample_alleles[s.sample_id] = by_clade
        for cld, pos_map in by_clade.items():
            snv_stat_rows.append(
                {
                    "sample_id": s.sample_id,
                    "clade": cld,
                    "covered_positions": len(pos_map),
                    "polymorphic_sites": poly_by_clade.get(cld, 0),
                }
            )

    plain_m.unlink(missing_ok=True)

    all_clades = sorted({c for sm in sample_alleles.values() for c in sm.keys()})
    sids = [s.sample_id for s in samples]
    events: list[dict[str, Any]] = []
    for cld in all_clades:
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                sa, sb = sids[i], sids[j]
                ma = sample_alleles.get(sa, {}).get(cld)
                mb = sample_alleles.get(sb, {}).get(cld)
                if not ma or not mb:
                    continue
                shared_keys = set(ma.keys()) & set(mb.keys())
                ov = len(shared_keys)
                if ov < min_overlap_bp:
                    continue
                agree = 0
                for k in shared_keys:
                    mask_a, maj_a = ma[k]
                    mask_b, maj_b = mb[k]
                    mono_a = (mask_a & (mask_a - 1)) == 0
                    mono_b = (mask_b & (mask_b - 1)) == 0
                    if mono_a or mono_b:
                        if (mask_a & mask_b) != 0:
                            agree += 1
                    elif maj_a == maj_b:
                        agree += 1
                sim = agree / float(ov)
                is_shared = bool(sim >= min_similarity)
                events.append(
                    {
                        "sample_a": sa,
                        "sample_b": sb,
                        "clade": cld,
                        "similarity": round(sim, 6),
                        "overlap_bp": ov,
                        "resolution": "strain-level" if ov >= 1000 else "marker-snv",
                        "sufficient_overlap": True,
                        "shared": is_shared,
                        "event": "shared_strain" if is_shared else "distinct_strain",
                    }
                )

    return pd.DataFrame(events, columns=events_cols), pd.DataFrame(snv_stat_rows)
