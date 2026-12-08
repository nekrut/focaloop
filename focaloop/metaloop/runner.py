"""Unified Galaxy and CLI orchestrator for Focaloop MetaLoop."""

from __future__ import annotations

import ctypes
import difflib
import gzip
import hashlib
import io
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd

from .. import __version__
from ..archive import pack_state
from ..engine import STATE_META, write_json
from ..hooks import HypothesisLedger, partition_biological_holdout
from ..state import FocaloopStateStore
from .amplicon import (
    _build_unique_kmer_index,
    _canonical_minimizer_sketch,
    _fast_ont_seq_identity,
    _is_truthy_neg_control,
    _is_truthy_pos_control,
    _sketch_overlap,
    agglomerate_by_rank,
    build_amplicon_phylogeny_with_method,
    classify_sequences_8mer_nb,
    compute_diversity_suite,
    demux_emp_multiplexed,
    denoise_amplicon_cohort,
    extract_formula_variables,
    filter_amplicon_sample_to_fastq,
    load_taxonomy_reference_table,
    pack_qza_demux_archive,
    permanova_test,
    quantify_holdout_reads_on_asvs,
    run_decontam_prevalence,
    run_maaslin3_models,
    run_mmuphin_batch_adjust,
)
from .db_resolver import resolve_amplicon_taxonomy_db, resolve_shotgun_sketch_db
from .io_ingest import (
    SampleReadInput,
    clean_sample_id,
    deduplicate_identifiers,
    extract_qza_demux_reads,
    merge_otu_table_collection,
    open_text_any,
    read_feature_table_any,
    read_sample_metadata_tsv,
    resolve_sra_accession_list,
    sanitize_identifier,
    sniff_file_kind,
)
from .logan_meta import (
    LoganMetaSampleSpec,
    resolve_metaloop_logan_cohort,
    stage_logan_meta_cohort,
)
from .mag import (
    annotate_mag_and_gene_catalog,
    assemble_metagenome_unit,
    classify_mags_gtdb_ncbi,
    compute_coverm_relative_abundance,
    dereplicate_mags_skani,
    ensemble_bin_and_refine,
    evaluate_amber_biobox,
    stream_jgi_depth_matrix,
)
from .native import MetaSensorConfigC, MetaSensorReportC, load_meta_core
from .report_html import render_metaloop_report
from .shotgun import (
    deplete_host_cohort,
    detect_shared_strains,
    profile_amr_and_vf,
    profile_shotgun_pathways,
    profile_shotgun_taxonomy,
)

MODALITY_NAMES = {0: "amplicon", 1: "shotgun", 2: "mag"}
CHEM_NAMES = {0: "illumina", 1: "hifi", 2: "ont_hq", 3: "ont_legacy", 4: "fasta"}

ASSOC_SCHEMA_COLS = [
    "feature",
    "metadata",
    "value",
    "name",
    "coef",
    "stderr",
    "pval_individual",
    "qval_individual",
    "model",
    "N",
    "N_not_zero",
]
AMR_SCHEMA_COLS = [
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
MAG_SUMMARY_SCHEMA_COLS = [
    "genome",
    "unit_id",
    "bin_id",
    "completeness",
    "contamination",
    "score",
    "size_bp",
    "n50",
    "n_contigs",
    "gc_pct",
    "primary_cluster",
    "is_representative",
    "gtdb_taxonomy",
    "ncbi_taxid",
    "fastani_ani",
]


def _sense_first_sample(r1: Path, r2: Path | None = None) -> dict[str, Any]:
    lib, _ = load_meta_core()
    cfg = MetaSensorConfigC(max_reads=25000, seed=42, host_syncmers=None, n_host_syncmers=0)
    rep = MetaSensorReportC()
    rc = lib.meta_sense_fastq(
        str(r1).encode("utf-8"),
        str(r2).encode("utf-8") if r2 else None,
        ctypes.byref(cfg),
        ctypes.byref(rep),
    )
    if rc != 0:
        if r2 is not None:
            raise RuntimeError(
                f"Paired FASTQ validation failed on {r1.name} and {r2.name} — mate record counts or QNAME stems do not match"
            )
        return {"modality": "shotgun", "chemistry": "illumina", "reads_sampled": 0}
    return {
        "modality": MODALITY_NAMES.get(int(rep.modality), "shotgun"),
        "chemistry": CHEM_NAMES.get(int(rep.chemistry), "illumina"),
        "reads_sampled": int(rep.reads_sampled),
        "mean_len": round(float(rep.mean_len), 1),
        "median_len": round(float(rep.median_len), 1),
        "mean_phred": round(float(rep.mean_phred), 2),
        "entropy_5p": round(float(rep.entropy_5p), 3),
        "primer_match_frac": round(float(rep.primer_match_frac), 4),
        "unique_syncmer_ratio": round(float(rep.unique_syncmer_ratio), 4),
        "rrna_hit_frac": round(float(rep.rrna_hit_frac), 4),
    }


_META_SAMPLE_ID_CANDS = ("element_identifier", "sample_id", "sample-id", "sample", "sample_alias", "sampleid")
_META_NA_TOKENS = frozenset({"", "NA", "na", "N/A", "n/a", "nan", "NaN", "None", "null", "NULL", "<NA>"})
_META_BASELINE_EXACT = frozenset(
    {
        "control",
        "ctrl",
        "ctl",
        "wt",
        "wildtype",
        "wild_type",
        "wild-type",
        "normal",
        "healthy",
        "baseline",
        "mock",
        "vehicle",
        "untreated",
        "uninfected",
        "unstimulated",
        "dmso",
        "pbs",
        "saline",
        "water",
        "sham",
        "placebo",
        "naive",
        "pre",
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
_META_BASELINE_PREFIXES = (
    "ctrl",
    "control",
    "wt_",
    "wt-",
    "wildtype",
    "norm",
    "healthy",
    "base",
    "mock",
    "veh",
    "untreat",
    "sham",
    "placebo",
)
_META_COMMON_FACTOR_COLS = (
    "condition",
    "group",
    "treatment",
    "genotype",
    "phenotype",
    "status",
    "disease",
    "state",
    "arm",
    "cohort",
    "site",
    "valley",
    "diet",
    "timepoint",
    "strain",
    "tissue",
    "cell_type",
)
_META_COV_TERM_RE = re.compile(r"^(?:C\(\s*([A-Za-z0-9_.-]+)\s*\)|([A-Za-z0-9_.-]+))$")


def _is_meta_baseline_level(lvl: str) -> bool:
    norm = str(lvl or "").strip().lower().strip("_- ")
    if not norm:
        return False
    if norm in _META_BASELINE_EXACT:
        return True
    return any(norm.startswith(pref) for pref in _META_BASELINE_PREFIXES)


def _read_metaloop_metadata_df(path: str | Path) -> pd.DataFrame:
    """Read sample metadata TSV/CSV supporting `element_identifier` or `sample_id` in any column position."""
    with open_text_any(path) as fh:
        lines = [ln.rstrip("\r\n") for ln in fh if ln.strip()]
    if not lines:
        return pd.DataFrame()
    sep = "\t" if "\t" in lines[0] else ","
    hdr_raw = lines[0]
    if hdr_raw.startswith("#"):
        hdr_raw = hdr_raw.lstrip("#").strip()
    cols = [c.strip() for c in hdr_raw.split(sep)]
    data_rows: list[list[str]] = []
    for ln in lines[1:]:
        if ln.startswith("#q2:") or ln.startswith("#"):
            continue
        vals = [v.strip() for v in ln.split(sep)]
        if len(vals) < len(cols):
            vals.extend([""] * (len(cols) - len(vals)))
        data_rows.append(vals[: len(cols)])
    df = pd.DataFrame(data_rows, columns=cols)
    if len(df.columns) > 0 and not df.empty:
        low_map = {str(c).lower(): str(c) for c in df.columns}
        id_col = next((low_map[cand] for cand in _META_SAMPLE_ID_CANDS if cand in low_map), str(df.columns[0]))
        raw_ids = [str(x) for x in df[id_col]]
        clean_ids = deduplicate_identifiers(raw_ids)
        df["sample_id"] = clean_ids
        df = df.set_index("sample_id", drop=False)
    return df


def _pick_sample_group_from_meta(meta_df: pd.DataFrame | None, sid: str) -> str:
    if meta_df is None or meta_df.empty or sid not in meta_df.index:
        return "cohort"
    row_s = meta_df.loc[sid]
    if isinstance(row_s, pd.DataFrame):
        row_s = row_s.iloc[0]
    low_map = {str(c).lower(): str(c) for c in meta_df.columns}
    for cand in ("condition", "group", *_META_COMMON_FACTOR_COLS):
        if cand in low_map:
            v = str(row_s[low_map[cand]]).strip()
            if v and v not in _META_NA_TOKENS:
                return v
    for c in meta_df.columns:
        if str(c).lower() not in _META_SAMPLE_ID_CANDS:
            v = str(row_s[c]).strip()
            if v and v not in _META_NA_TOKENS:
                return v
    return "cohort"


def _collect_samples(
    *,
    reads: Sequence[str | Path] | None = None,
    reads_r1: Sequence[str | Path] | None = None,
    reads_r2: Sequence[str | Path] | None = None,
    read_ids: Sequence[str] | None = None,
    single_read_ids: Sequence[str] | None = None,
    sra_accession_list: str | Path | None = None,
    manifest_path: str | Path | None = None,
    demux_qza: str | Path | None = None,
    mux_r1: str | Path | None = None,
    mux_r2: str | Path | None = None,
    barcodes_fq: str | Path | None = None,
    barcode_col: str = "barcode-sequence",
    revcomp_barcodes: bool | None = None,
    max_barcode_mismatches: int = 1,
    include_empty_demux: bool = False,
    out_demux_qza: str | Path | None = None,
    disallow_local_manifest_paths: bool = False,
    work_dir: Path,
) -> tuple[list[SampleReadInput], pd.DataFrame | None, dict[str, Any]]:
    meta_df = _read_metaloop_metadata_df(manifest_path) if (manifest_path and Path(manifest_path).is_file()) else None
    demux_info: dict[str, Any] = {}

    if barcodes_fq and mux_r1 and meta_df is not None:
        samples, demux_info = demux_emp_multiplexed(
            Path(barcodes_fq),
            Path(mux_r1),
            Path(mux_r2) if mux_r2 else None,
            meta_df,
            barcode_col,
            work_dir / "emp_demux",
            revcomp_barcodes=revcomp_barcodes,
            max_mismatches=max_barcode_mismatches,
            include_empty_samples=include_empty_demux,
        )
        if out_demux_qza:
            pack_qza_demux_archive(samples, Path(out_demux_qza), paired=bool(mux_r2))
        return samples, meta_df, demux_info

    if demux_qza and Path(demux_qza).is_file():
        samples = extract_qza_demux_reads(demux_qza, work_dir / "qza_demux")
        return samples, meta_df, demux_info

    samples: list[SampleReadInput] = []
    if sra_accession_list and Path(sra_accession_list).is_file():
        pe_sra, se_sra = resolve_sra_accession_list(sra_accession_list, work_dir / "sra_ingest")
        samples.extend(pe_sra)
        samples.extend(se_sra)

    if reads_r1 and reads_r2:
        if len(reads_r1) != len(reads_r2):
            raise ValueError(f"Mismatched --reads-r1 ({len(reads_r1)}) and --reads-r2 ({len(reads_r2)}) lengths")
        for idx, (p1, p2) in enumerate(zip(reads_r1, reads_r2)):
            sid = clean_sample_id(read_ids[idx]) if (read_ids and idx < len(read_ids)) else clean_sample_id(str(p1))
            grp = _pick_sample_group_from_meta(meta_df, sid)
            samples.append(SampleReadInput(sample_id=sid, r1=Path(p1), r2=Path(p2), group=grp))

    if reads:
        if not samples and len(reads) == 1 and sniff_file_kind(reads[0]) == "qza":
            samples = extract_qza_demux_reads(reads[0], work_dir / "qza_demux")
            return samples, meta_df, demux_info

        offset = len(samples)
        raw_ids: list[str] = []
        for i, p in enumerate(reads):
            if single_read_ids and i < len(single_read_ids):
                raw_ids.append(single_read_ids[i])
            elif read_ids and (offset + i) < len(read_ids):
                raw_ids.append(read_ids[offset + i])
            else:
                raw_ids.append(Path(p).name)

        if not samples:
            r1_map: dict[str, Path] = {}
            r2_map: dict[str, Path] = {}
            has_pairs = any("_R2" in x or "_reverse" in x.lower() for x in raw_ids)
            if has_pairs and len(reads) % 2 == 0:
                for p, rid in zip(reads, raw_ids):
                    sid = clean_sample_id(rid.split("_L001_")[0] if "_L001_" in rid else rid)
                    if "_R2" in rid or "_reverse" in rid.lower():
                        r2_map[sid] = Path(p)
                    else:
                        r1_map[sid] = Path(p)
                if r1_map and set(r1_map.keys()) == set(r2_map.keys()):
                    for sid in r1_map:
                        grp = _pick_sample_group_from_meta(meta_df, sid)
                        samples.append(SampleReadInput(sample_id=sid, r1=r1_map[sid], r2=r2_map[sid], group=grp))
                    dedup = deduplicate_identifiers([s.sample_id for s in samples])
                    for s_obj, d_id in zip(samples, dedup):
                        s_obj.sample_id = d_id
                    if out_demux_qza:
                        pack_qza_demux_archive(samples, Path(out_demux_qza), paired=True)
                    return samples, meta_df, demux_info

        for idx, p in enumerate(reads):
            sid = clean_sample_id(raw_ids[idx])
            grp = _pick_sample_group_from_meta(meta_df, sid)
            samples.append(SampleReadInput(sample_id=sid, r1=Path(p), group=grp))

    if samples:
        dedup = deduplicate_identifiers([s.sample_id for s in samples])
        for s_obj, d_id in zip(samples, dedup):
            s_obj.sample_id = d_id
        if out_demux_qza:
            pack_qza_demux_archive(samples, Path(out_demux_qza), paired=any(s.r2 is not None for s in samples))
        return samples, meta_df, demux_info

    # Local manifest path resolution (strictly blocked when --disallow-local-manifest-paths is active)
    if meta_df is not None and not meta_df.empty:
        cols_low = {c.lower(): c for c in meta_df.columns}
        r1_c = next((cols_low[k] for k in ("r1", "forward", "run_or_url", "filepath") if k in cols_low), None)
        r2_c = next((cols_low[k] for k in ("r2", "reverse") if k in cols_low), None)
        grp_c = next((cols_low[k] for k in ("condition", "group", "site", "valley", "treatment") if k in cols_low), None)
        if r1_c:
            if disallow_local_manifest_paths:
                raise PermissionError(
                    f"Manifest column {r1_c!r} references filesystem paths, which is disallowed under --disallow-local-manifest-paths"
                )
            mdir = Path(manifest_path).parent if manifest_path else Path(".")
            for sid, row in meta_df.iterrows():
                v1 = str(row[r1_c]).strip()
                if not v1:
                    continue
                p1 = Path(v1) if Path(v1).is_file() else (mdir / v1)
                if not p1.is_file():
                    continue
                p2 = None
                if r2_c and str(row[r2_c]).strip():
                    v2 = str(row[r2_c]).strip()
                    cand2 = Path(v2) if Path(v2).is_file() else (mdir / v2)
                    if cand2.is_file():
                        p2 = cand2
                grp = sanitize_identifier(str(row[grp_c]), default="cohort") if grp_c else "cohort"
                samples.append(SampleReadInput(sample_id=sanitize_identifier(str(sid)), r1=p1, r2=p2, group=grp))
            if samples:
                dedup = deduplicate_identifiers([s.sample_id for s in samples])
                for s_obj, d_id in zip(samples, dedup):
                    s_obj.sample_id = d_id

    return samples, meta_df, demux_info


def _qname_stem(header_line: str) -> str:
    s = header_line.strip()
    if s.startswith(("@", ">")):
        s = s[1:]
    tok = s.split(None, 1)[0] if s else ""
    if len(tok) > 3 and tok[-3] in ("_", ".", "-") and tok[-2] in ("R", "r") and tok[-1] in ("1", "2"):
        tok = tok[:-3]
    elif len(tok) > 2 and tok[-2] in ("/", ".", "_", "-") and tok[-1] in ("0", "1", "2"):
        tok = tok[:-2]
    return tok


class _SmallChunkRawReader(io.RawIOBase):
    """4 KiB-chunked raw file reader so streaming gzip decompression never over-reads past wave byte targets."""

    def __init__(self, path: Path, max_chunk: int = 4096) -> None:
        self._fh = open(path, "rb", buffering=0)
        self._mc = max(512, int(max_chunk))
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        mv = memoryview(b)[: self._mc]
        n = self._fh.readinto(mv)
        if n:
            self.bytes_read += int(n)
        return 0 if n is None else int(n)

    def read(self, size: int = -1) -> bytes:
        lim = self._mc if (size is None or size < 0 or size > self._mc) else int(size)
        data = self._fh.read(lim)
        self.bytes_read += len(data)
        return data

    def close(self) -> None:
        if not self.closed:
            self._fh.close()
            super().close()


def _open_chunked_text_fastq(path: Path, max_chunk: int = 4096) -> tuple[_SmallChunkRawReader, io.TextIOBase]:
    with open(path, "rb") as probe:
        magic = probe.read(2)
    raw = _SmallChunkRawReader(path, max_chunk=max_chunk)
    if magic == b"\x1f\x8b":
        txt: io.TextIOBase = io.TextIOWrapper(gzip.GzipFile(fileobj=raw), encoding="ascii", errors="replace")
    else:
        txt = io.TextIOWrapper(io.BufferedReader(raw, buffer_size=max_chunk), encoding="ascii", errors="replace")
    return raw, txt


class _SampleWaveStreamState:
    """Incrementally streams single-end or paired-end FASTQ records across compressed byte-fraction waves in lockstep."""

    def __init__(
        self,
        sample: SampleReadInput,
        out_dir: Path,
        idx: int,
        *,
        split_technical_holdout: bool = False,
        holdout_per_mille: int = 100,
        seed: int = 42,
    ) -> None:
        self.sample = sample
        self.out_dir = out_dir
        self.idx = int(idx)
        self.paired = bool(sample.r2 is not None and sample.r2.is_file())
        self.split_technical_holdout = bool(split_technical_holdout)
        self.holdout_per_mille = int(holdout_per_mille)
        self.seed = int(seed + idx)
        self.eof = False
        self.n_disc = 0
        self.n_hold = 0

        out_dir.mkdir(parents=True, exist_ok=True)
        self.safe_s = f"{idx}_{sanitize_identifier(sample.sample_id)}"
        self.disc_r1 = out_dir / f"{self.safe_s}_wave_disc_R1.fastq.gz"
        self.disc_r2 = (out_dir / f"{self.safe_s}_wave_disc_R2.fastq.gz") if self.paired else None
        self.hold_r1 = out_dir / f"{self.safe_s}_wave_hold_R1.fastq.gz"
        self.hold_r2 = (out_dir / f"{self.safe_s}_wave_hold_R2.fastq.gz") if self.paired else None
        for p in (self.disc_r1, self.disc_r2, self.hold_r1, self.hold_r2):
            if p is not None:
                p.write_bytes(b"")

        self.size_r1 = sample.r1.stat().st_size if sample.r1.is_file() else 0
        self.size_r2 = sample.r2.stat().st_size if (self.paired and sample.r2 is not None) else 0
        self.total_file_bytes = self.size_r1 + self.size_r2

        if self.size_r1 == 0:
            self.eof = True
            self._raw1: _SmallChunkRawReader | None = None
            self._txt1: io.TextIOBase | None = None
            self._raw2: _SmallChunkRawReader | None = None
            self._txt2: io.TextIOBase | None = None
        else:
            self._raw1, self._txt1 = _open_chunked_text_fastq(sample.r1)
            if self.paired and sample.r2 is not None:
                self._raw2, self._txt2 = _open_chunked_text_fastq(sample.r2)
            else:
                self._raw2, self._txt2 = None, None
        self._pb1: str = ""
        self._pb2: str = ""

    @property
    def bytes_consumed(self) -> int:
        if self.eof:
            return self.total_file_bytes
        b1 = self._raw1.bytes_read if self._raw1 is not None else 0
        b2 = self._raw2.bytes_read if self._raw2 is not None else 0
        return min(self.total_file_bytes, b1 + b2)

    @property
    def total_records(self) -> int:
        return self.n_disc + self.n_hold

    def _stream_into_targets(
        self,
        frac: float,
        dst_d1: Path,
        dst_d2: Path | None,
        *,
        append_mode: bool,
    ) -> int:
        if self.eof or self._txt1 is None or self._raw1 is None:
            return 0
        target_b1 = self.size_r1 if frac >= 0.999999 else int(math.ceil(max(0.0, float(frac)) * self.size_r1))
        drain_all = frac >= 0.999999
        mode_gz = "at" if append_mode else "wt"
        n_new_disc = 0

        f_d1 = gzip.open(dst_d1, mode_gz, encoding="ascii", compresslevel=1)
        f_d2 = gzip.open(dst_d2, mode_gz, encoding="ascii", compresslevel=1) if dst_d2 is not None else None
        f_h1 = gzip.open(self.hold_r1, "at", encoding="ascii", compresslevel=1) if self.split_technical_holdout else None
        f_h2 = (
            gzip.open(self.hold_r2, "at", encoding="ascii", compresslevel=1)
            if (self.split_technical_holdout and self.hold_r2 is not None)
            else None
        )
        try:
            def _next_fastx(txt_io: io.TextIOBase, pb_attr: str, fname: str) -> tuple[str, str, str, str] | None:
                pb = getattr(self, pb_attr, "")
                while True:
                    hdr = pb if pb else txt_io.readline()
                    pb = ""
                    if not hdr:
                        setattr(self, pb_attr, "")
                        return None
                    if hdr.strip() == "":
                        continue
                    break
                if hdr.startswith("@"):
                    s_ln = txt_io.readline()
                    p_ln = txt_io.readline()
                    q_ln = txt_io.readline()
                    if not s_ln or not p_ln or not q_ln or not p_ln.startswith("+"):
                        raise RuntimeError(f"Truncated or malformed FASTQ record in {fname}")
                    seq_s = s_ln.rstrip("\r\n")
                    qual_s = q_ln.rstrip("\r\n")
                    if not seq_s or len(seq_s) != len(qual_s):
                        raise RuntimeError(f"Truncated or malformed FASTQ record in {fname}")
                    setattr(self, pb_attr, "")
                    return (hdr.rstrip("\r\n") + "\n", seq_s + "\n", "+\n", qual_s + "\n")
                if hdr.startswith(">"):
                    seq_parts: list[str] = []
                    nxt = ""
                    while True:
                        ln = txt_io.readline()
                        if not ln:
                            break
                        if ln.startswith(">"):
                            nxt = ln
                            break
                        st_ln = ln.strip()
                        if st_ln:
                            seq_parts.append(st_ln)
                    setattr(self, pb_attr, nxt)
                    seq_s = "".join(seq_parts)
                    if not seq_s:
                        raise RuntimeError(f"Truncated or empty FASTA record in {fname}")
                    fq_hdr = "@" + hdr[1:].rstrip("\r\n") + "\n"
                    return (fq_hdr, seq_s + "\n", "+\n", ("I" * len(seq_s)) + "\n")
                raise RuntimeError(f"Truncated or malformed FASTQ/FASTA record in {fname}")

            while drain_all or self._raw1.bytes_read < target_b1 or self.total_records == 0:
                rec1 = _next_fastx(self._txt1, "_pb1", self.sample.r1.name)
                rec2 = (
                    _next_fastx(self._txt2, "_pb2", self.sample.r2.name if self.sample.r2 else "")
                    if self._txt2 is not None
                    else None
                )
                if self.paired and (rec1 is None) != (rec2 is None):
                    raise RuntimeError(
                        f"Paired FASTQ mate EOF mismatch on sample {self.sample.sample_id!r} "
                        f"({self.sample.r1.name} vs {self.sample.r2.name if self.sample.r2 else ''})"
                    )
                if rec1 is None:
                    self.eof = True
                    break
                h1, s1, p1, q1 = rec1
                if rec2 is not None:
                    h2, s2, p2, q2 = rec2
                    if _qname_stem(h1) != _qname_stem(h2):
                        raise RuntimeError(
                            f"Paired FASTQ QNAME mismatch on sample {self.sample.sample_id!r}: "
                            f"{_qname_stem(h1)!r} vs {_qname_stem(h2)!r}"
                        )
                else:
                    h2 = s2 = p2 = q2 = ""

                rec_idx = self.n_disc + self.n_hold
                to_hold = False
                if self.split_technical_holdout and self.holdout_per_mille > 0:
                    mix = ((rec_idx + 1) * 0x9E3779B97F4A7C15 + (self.seed * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                    mix = ((mix ^ (mix >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                    to_hold = int(mix % 1000) < self.holdout_per_mille

                if to_hold and f_h1 is not None:
                    f_h1.write(h1 + s1 + p1 + q1)
                    if f_h2 is not None:
                        f_h2.write(h2 + s2 + p2 + q2)
                    self.n_hold += 1
                else:
                    f_d1.write(h1 + s1 + p1 + q1)
                    if f_d2 is not None:
                        f_d2.write(h2 + s2 + p2 + q2)
                    self.n_disc += 1
                    n_new_disc += 1
        finally:
            f_d1.close()
            if f_d2 is not None:
                f_d2.close()
            if f_h1 is not None:
                f_h1.close()
            if f_h2 is not None:
                f_h2.close()

        # Ultra-tiny 1-read edge case where the sole read routed to holdout: copy to discovery so sample isn't empty
        if self.eof and self.n_disc == 0 and self.n_hold > 0:
            shutil.copy2(self.hold_r1, dst_d1)
            if self.hold_r2 is not None and dst_d2 is not None:
                shutil.copy2(self.hold_r2, dst_d2)
            self.hold_r1.write_bytes(b"")
            if self.hold_r2 is not None:
                self.hold_r2.write_bytes(b"")
            n_new_disc = self.n_hold
            self.n_disc = self.n_hold
            self.n_hold = 0

        return n_new_disc

    def advance_to_fraction(self, frac: float) -> int:
        self._stream_into_targets(frac, self.disc_r1, self.disc_r2, append_mode=True)
        return self.total_records

    def advance_delta_to_fraction(self, frac: float, wave_tag: str) -> tuple[SampleReadInput | None, int]:
        """Stream strictly new records up to frac into transient compressed delta files (for 1.0x incremental processing)."""
        d1 = self.out_dir / f"{self.safe_s}_{wave_tag}_delta_R1.fastq.gz"
        d2 = (self.out_dir / f"{self.safe_s}_{wave_tag}_delta_R2.fastq.gz") if self.paired else None
        n_new = self._stream_into_targets(frac, d1, d2, append_mode=False)
        if n_new <= 0:
            d1.unlink(missing_ok=True)
            if d2 is not None:
                d2.unlink(missing_ok=True)
            return None, 0
        return (
            SampleReadInput(
                sample_id=self.sample.sample_id,
                r1=d1,
                r2=d2,
                long_read=self.sample.long_read,
                group=self.sample.group,
            ),
            n_new,
        )

    def unlink_wave_files(self) -> None:
        for p in (self.disc_r1, self.disc_r2, self.hold_r1, self.hold_r2):
            if p is not None:
                p.unlink(missing_ok=True)

    def disc_input(self) -> SampleReadInput:
        return SampleReadInput(
            sample_id=self.sample.sample_id,
            r1=self.disc_r1,
            r2=self.disc_r2,
            long_read=self.sample.long_read,
            group=self.sample.group,
        )

    def hold_input(self) -> SampleReadInput:
        return SampleReadInput(
            sample_id=self.sample.sample_id,
            r1=self.hold_r1,
            r2=self.hold_r2 if (self.hold_r2 is not None and self.n_hold > 0) else None,
            long_read=None,
            group=self.sample.group,
        )

    def close(self) -> None:
        for obj in (self._txt1, self._txt2, self._raw1, self._raw2):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass


def _compute_wave_divergence_metrics(
    prev_counts: pd.DataFrame | None,
    curr_counts: pd.DataFrame,
    extra_singletons_by_sample: dict[str, tuple[int, int]] | None = None,
    min_reads_for_gt: int = 200,
) -> dict[str, float]:
    """Compute Good-Turing singleton unseen fraction (f1 / N), Bray-Curtis, base-2 JSD, and richness delta across samples."""
    sids = list(curr_counts.columns)
    if not sids:
        return {"max_gt": 1.0, "mean_bc": 1.0, "max_bc": 1.0, "mean_jsd": 1.0, "max_jsd": 1.0, "max_rel_richness": 1.0}

    gt_vals: list[float] = []
    for sid in sids:
        col = curr_counts[sid].to_numpy(dtype=float) if not curr_counts.empty else np.zeros(0, dtype=float)
        tbl_f1 = int(np.sum(col == 1.0))
        tbl_n = float(np.sum(col))
        if extra_singletons_by_sample and sid in extra_singletons_by_sample:
            unabs_f1, merged_n = extra_singletons_by_sample[sid]
            denom_n = max(tbl_n, float(merged_n))
            f1_tot = tbl_f1 + max(0, int(unabs_f1))
        else:
            denom_n = tbl_n
            f1_tot = tbl_f1
        if denom_n < float(min_reads_for_gt):
            gt_vals.append(1.0)
        else:
            gt_vals.append(float(f1_tot) / denom_n)

    if prev_counts is None:
        return {
            "max_gt": float(np.max(gt_vals)) if gt_vals else 1.0,
            "mean_bc": 1.0,
            "max_bc": 1.0,
            "mean_jsd": 1.0,
            "max_jsd": 1.0,
            "max_rel_richness": 1.0,
        }

    union_idx = sorted(set(prev_counts.index.astype(str)) | set(curr_counts.index.astype(str)))
    union_idx = [u for u in union_idx if u != "Unclassified"]
    if not union_idx:
        return {
            "max_gt": float(np.max(gt_vals)) if gt_vals else 1.0,
            "mean_bc": 1.0,
            "max_bc": 1.0,
            "mean_jsd": 1.0,
            "max_jsd": 1.0,
            "max_rel_richness": 1.0,
        }

    p_df = prev_counts.reindex(index=union_idx, columns=sids, fill_value=0.0).astype(float)
    c_df = curr_counts.reindex(index=union_idx, columns=sids, fill_value=0.0).astype(float)
    bc_vals: list[float] = []
    jsd_vals: list[float] = []
    rich_vals: list[float] = []
    for sid in sids:
        vp = p_df[sid].to_numpy(dtype=float)
        vc = c_df[sid].to_numpy(dtype=float)
        sp = float(vp.sum())
        sc = float(vc.sum())
        if sp <= 0.0 or sc <= 0.0:
            bc_vals.append(1.0)
            jsd_vals.append(1.0)
            rich_vals.append(1.0)
            continue
        obs_p = max(1, int(np.sum(vp > 0.0)))
        obs_c = int(np.sum(vc > 0.0))
        rich_vals.append(abs(obs_c - obs_p) / float(obs_p))
        pp = vp / sp
        pc = vc / sc
        bc = 0.5 * float(np.sum(np.abs(pc - pp)))
        mm = 0.5 * (pp + pc)
        nz_p = pp > 0.0
        nz_c = pc > 0.0
        kl_p = float(np.sum(pp[nz_p] * np.log2(pp[nz_p] / mm[nz_p])))
        kl_c = float(np.sum(pc[nz_c] * np.log2(pc[nz_c] / mm[nz_c])))
        jsd = max(0.0, 0.5 * (kl_p + kl_c))
        bc_vals.append(bc)
        jsd_vals.append(jsd)

    return {
        "max_gt": float(np.max(gt_vals)) if gt_vals else 1.0,
        "mean_bc": float(np.mean(bc_vals)) if bc_vals else 1.0,
        "max_bc": float(np.max(bc_vals)) if bc_vals else 1.0,
        "mean_jsd": float(np.mean(jsd_vals)) if jsd_vals else 1.0,
        "max_jsd": float(np.max(jsd_vals)) if jsd_vals else 1.0,
        "max_rel_richness": float(np.max(rich_vals)) if rich_vals else 1.0,
    }


def _split_fastq_cohort_holdout(
    samples: list[SampleReadInput],
    split_dir: Path,
    holdout_per_mille: int = 100,
    seed: int = 42,
) -> tuple[list[SampleReadInput], list[SampleReadInput]]:
    """Deterministically partition raw FASTQ reads into 90% discovery and 10% technical holdout BEFORE any downstream step."""
    lib, _ = load_meta_core()
    split_dir.mkdir(parents=True, exist_ok=True)
    disc_list: list[SampleReadInput] = []
    hold_list: list[SampleReadInput] = []

    for idx, s in enumerate(samples):
        if not s.r1.is_file() or s.r1.stat().st_size == 0:
            disc_list.append(s)
            empty_fq = split_dir / f"empty_hold_{idx}.fastq.gz"
            empty_fq.write_bytes(b"")
            hold_list.append(SampleReadInput(sample_id=s.sample_id, r1=empty_fq, r2=None, group=s.group))
            continue

        safe_s = f"{idx}_{sanitize_identifier(s.sample_id)}"
        d_r1 = split_dir / f"{safe_s}_disc_R1.fastq.gz"
        d_r2 = (split_dir / f"{safe_s}_disc_R2.fastq.gz") if s.r2 else None
        h_r1 = split_dir / f"{safe_s}_hold_R1.fastq.gz"
        h_r2 = (split_dir / f"{safe_s}_hold_R2.fastq.gz") if s.r2 else None

        n_disc = ctypes.c_uint64()
        n_hold = ctypes.c_uint64()
        rc = lib.meta_split_fastq_holdout(
            str(s.r1).encode("utf-8"),
            str(s.r2).encode("utf-8") if s.r2 else None,
            str(d_r1).encode("utf-8"),
            str(d_r2).encode("utf-8") if d_r2 else None,
            str(h_r1).encode("utf-8"),
            str(h_r2).encode("utf-8") if h_r2 else None,
            int(holdout_per_mille),
            int(seed + idx),
            ctypes.byref(n_disc),
            ctypes.byref(n_hold),
        )
        if rc != 0:
            raise RuntimeError(
                f"FASTQ holdout split failed on sample {s.sample_id!r} (rc={rc}) — check paired mate EOF parity and QNAME stems"
            )
        if int(n_disc.value) > 0:
            disc_list.append(SampleReadInput(sample_id=s.sample_id, r1=d_r1, r2=d_r2, long_read=s.long_read, group=s.group))
            hold_list.append(SampleReadInput(sample_id=s.sample_id, r1=h_r1, r2=h_r2, long_read=None, group=s.group))
        else:
            # Ultra-tiny 1-read input edge case: keep original in discovery and empty holdout
            disc_list.append(s)
            h_r1.write_bytes(b"")
            hold_list.append(SampleReadInput(sample_id=s.sample_id, r1=h_r1, r2=None, group=s.group))

    return disc_list, hold_list


def _split_precomputed_counts_holdout(counts_df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split raw precomputed integer counts into technical 90/10 discovery/holdout."""
    rng = np.random.default_rng(seed)
    arr = counts_df.to_numpy(dtype=float)
    if arr.size > 0:
        if not np.all(np.isfinite(arr)) or float(np.min(arr)) < 0.0:
            raise ValueError("Feature count table contains negative or non-finite values")
        if float(np.max(np.abs(arr - np.rint(arr)))) > 1e-4:
            warnings.warn(
                "Precomputed feature table contains non-integer values — rounding to nearest integer counts.",
                RuntimeWarning,
                stacklevel=2,
            )
    mat = np.maximum(np.rint(arr), 0).astype(np.int64)
    hold = rng.binomial(mat, 0.10)
    disc = mat - hold
    return (
        pd.DataFrame(disc, index=counts_df.index, columns=counts_df.columns),
        pd.DataFrame(hold, index=counts_df.index, columns=counts_df.columns),
    )


def _partition_cohort_sample_ids(
    sample_ids: Sequence[str],
    meta_df: pd.DataFrame | None,
    *,
    enable_bio_holdout: bool = False,
    formula: str = "",
    contrast: str = "",
    beta_group_col: str = "",
    group_col: str = "",
    neg_control_col: str = "",
    pos_control_col: str = "",
    batch_col: str = "",
    warnings_out: list[str] | None = None,
) -> tuple[list[str], list[str], str]:
    """Opt-in biological sample holdout (>= 6 samples/arm -> >= 4 discovery and >= 2 holdout per arm, else technical_split)."""
    sids = [str(s) for s in sample_ids]
    if not enable_bio_holdout:
        return list(sids), [], "technical_split"
    # Never partition biological samples when no association formula or contrast was requested
    if not str(formula or "").strip() and not str(contrast or "").strip():
        return list(sids), [], "technical_split"
    if meta_df is None or meta_df.empty or len(sids) < 12:
        if meta_df is not None and not meta_df.empty:
            w_msg = (
                f"Biological sample holdout (--enable-bio-holdout) requires at least 6 biological replicates per arm "
                f"(cohort has {len(sids)} total samples) - retaining 100% of samples in primary discovery."
            )
            warnings.warn(w_msg, UserWarning, stacklevel=2)
            if warnings_out is not None:
                warnings_out.append(w_msg)
        return list(sids), [], "technical_split"

    _NA_SET = {"", "NA", "na", "N/A", "n/a", "nan", "NaN", "None", "null", "NULL", "<NA>"}
    ctrl_sids: set[str] = set()
    if neg_control_col and neg_control_col in meta_df.columns:
        for s in sids:
            if s in meta_df.index and _is_truthy_neg_control(meta_df.loc[s, neg_control_col]):
                ctrl_sids.add(s)
    if pos_control_col and pos_control_col in meta_df.columns:
        for s in sids:
            if s in meta_df.index and _is_truthy_pos_control(meta_df.loc[s, pos_control_col]):
                ctrl_sids.add(s)

    bio_sids = [s for s in sids if s not in ctrl_sids and s in meta_df.index]
    if len(bio_sids) < 12:
        w_msg = (
            f"Biological sample holdout (--enable-bio-holdout) requires at least 6 biological replicates per arm "
            f"(got {len(bio_sids)} biological samples) - retaining 100% of samples in primary discovery."
        )
        warnings.warn(w_msg, UserWarning, stacklevel=2)
        if warnings_out is not None:
            warnings_out.append(w_msg)
        return list(sids), [], "technical_split"

    chosen_col: str | None = None
    if contrast:
        c_parts = contrast.replace("=", ":").split(":")
        if len(c_parts) == 3 and c_parts[0] in meta_df.columns:
            chosen_col = c_parts[0]
    if chosen_col is None and formula:
        try:
            fvars = extract_formula_variables(formula)
        except ValueError:
            fvars = []
        for col in reversed(fvars):
            if col in meta_df.columns and col != batch_col:
                vals = [str(meta_df.loc[s, col]).strip() for s in bio_sids if str(meta_df.loc[s, col]).strip() not in _NA_SET]
                if 2 <= len(set(vals)) <= max(2, len(bio_sids) // 6):
                    chosen_col = col
                    break
        if chosen_col is None:
            for col in fvars:
                if col in meta_df.columns:
                    vals = [str(meta_df.loc[s, col]).strip() for s in bio_sids if str(meta_df.loc[s, col]).strip() not in _NA_SET]
                    if 2 <= len(set(vals)) <= max(2, len(bio_sids) // 6):
                        chosen_col = col
                        break

    if chosen_col is None or chosen_col not in meta_df.columns:
        return list(sids), [], "technical_split"

    samples_by_grp: dict[str, list[str]] = {}
    for s in bio_sids:
        gv = str(meta_df.loc[s, chosen_col]).strip()
        if gv not in _NA_SET:
            samples_by_grp.setdefault(gv, []).append(s)

    if len(samples_by_grp) < 2:
        return list(sids), [], "technical_split"

    min_arm = min(len(v) for v in samples_by_grp.values())
    if min_arm < 6:
        w_msg = (
            f"Biological sample holdout (--enable-bio-holdout) requires at least 6 replicates per arm "
            f"(smallest arm on {chosen_col!r} has {min_arm}) - retaining 100% of samples in primary discovery."
        )
        warnings.warn(w_msg, UserWarning, stacklevel=2)
        if warnings_out is not None:
            warnings_out.append(w_msg)
        return list(sids), [], "technical_split"

    disc_map, hold_map, h_kind = partition_biological_holdout(
        samples_by_grp, min_per_arm=6, holdout_fraction=0.34
    )
    if h_kind != "biological_sample":
        return list(sids), [], "technical_split"

    hold_set = {s for v in hold_map.values() for s in v}
    if not hold_set:
        return list(sids), [], "technical_split"
    # Keep controls and NA-covariate samples in discovery so decontam sees all blanks
    disc_list = [s for s in sids if s not in hold_set]
    hold_list = [s for s in sids if s in hold_set]
    return disc_list, hold_list, "biological_sample"


def _resolve_subject_series(
    meta_df: pd.DataFrame | None,
    subject_col: str = "",
) -> tuple[pd.Series | None, str]:
    """Resolve explicit --subject-col or auto-detect repeated-measures subject_id/participant_id/host_subject_id."""
    if meta_df is None or meta_df.empty:
        if subject_col and str(subject_col).strip():
            raise ValueError(f"Requested --subject-col {subject_col!r} requires sample metadata (--manifest)")
        return None, ""
    req = str(subject_col or "").strip()
    if req:
        if req in meta_df.columns:
            return meta_df[req], req
        low_map = {c.lower(): c for c in meta_df.columns}
        if req.lower() in low_map:
            col_m = low_map[req.lower()]
            return meta_df[col_m], col_m
        raise ValueError(f"Requested --subject-col {req!r} not found in metadata columns {list(meta_df.columns)}")
    low_map = {c.lower(): c for c in meta_df.columns}
    for cand in ("subject_id", "participant_id", "host_subject_id", "subject", "donor_id"):
        if cand in low_map:
            col_c = low_map[cand]
            vals = [str(v).strip() for v in meta_df[col_c].tolist() if pd.notna(v) and str(v).strip() not in ("", "NA", "nan", "None")]
            if 1 < len(set(vals)) < len(vals):
                return meta_df[col_c], col_c
    return None, ""


def _resolve_beta_group_col(
    meta_df: pd.DataFrame | None,
    beta_group_col: str,
    contrast: str,
    formula: str,
    subject_col_used: str = "",
    batch_col: str = "",
) -> str:
    if meta_df is None or meta_df.empty:
        return ""
    if beta_group_col and beta_group_col in meta_df.columns:
        return beta_group_col
    if contrast:
        c_parts = contrast.replace("=", ":").split(":")
        if len(c_parts) == 3 and c_parts[0] in meta_df.columns:
            return c_parts[0]
    if formula:
        try:
            fvars = extract_formula_variables(formula)
        except ValueError:
            fvars = []
        for col in reversed(fvars):
            if col in meta_df.columns and col not in (subject_col_used, batch_col):
                uniq_v = {str(v).strip() for v in meta_df[col].tolist() if pd.notna(v) and str(v).strip() not in ("", "NA", "nan", "None")}
                if 2 <= len(uniq_v) < len(meta_df):
                    return col
    return ""


def _check_metadata_overlap(
    sample_cols: Sequence[str],
    meta_df: pd.DataFrame | None,
    formula: str,
    contrast: str,
) -> list[str]:
    if meta_df is None or meta_df.empty:
        return []
    common = [str(s) for s in sample_cols if str(s) in meta_df.index]
    if formula or contrast:
        if len(common) == 0:
            raise ValueError(
                f"Zero sample IDs overlap between abundance table {list(sample_cols)[:8]} "
                f"and sample metadata {list(meta_df.index)[:8]} for model {formula or contrast!r}"
            )
        if len(common) < 3:
            if len(sample_cols) >= 3 and len(meta_df) >= 3:
                raise ValueError(
                    f"Fewer than 3 sample IDs overlap ({len(common)}) between abundance table ({len(sample_cols)} samples) "
                    f"and sample metadata ({len(meta_df)} samples) for model {formula or contrast!r}"
                )
            warnings.warn(
                f"Cohort has only {len(common)} overlapping samples for {formula or contrast!r} — "
                "skipping MaAsLin3-like regression (requires at least 3 samples).",
                RuntimeWarning,
                stacklevel=2,
            )
    return common


def _apply_decontam_and_batch(
    disc_state_df: pd.DataFrame,
    hold_state_df: pd.DataFrame,
    abund_df: pd.DataFrame,
    meta_df: pd.DataFrame | None,
    sdir: Path,
    *,
    neg_control_col: str = "",
    pos_control_col: str = "",
    decontam_threshold: float = 0.1,
    batch_col: str = "",
    formula: str = "",
    is_proportional_abund: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply discovery-only decontam-style blank filtering and MMUPHin-style batch adjustment to amplicon or shotgun matrices."""
    if meta_df is not None and (neg_control_col or pos_control_col) and not disc_state_df.empty:
        disc_clean, decontam_df = run_decontam_prevalence(
            disc_state_df, meta_df, neg_control_col or None, pos_control_col or None, threshold=decontam_threshold
        )
        decontam_df.to_csv(sdir / "decontam_results.tsv", sep="\t", index=False)
        dropped_sids = set(disc_state_df.columns) - set(disc_clean.columns)
        keep_f = [f for f in disc_clean.index if f in abund_df.index]
        keep_hold_s = [s for s in hold_state_df.columns if s not in dropped_sids]
        keep_abund_s = [s for s in abund_df.columns if s not in dropped_sids]
        disc_state_df = disc_clean
        hold_state_df = hold_state_df.reindex(index=keep_f, columns=keep_hold_s, fill_value=0)
        if is_proportional_abund:
            keep_abund_f = [f for f in abund_df.index if f in set(keep_f)]
            abund_df = abund_df.reindex(index=keep_abund_f, columns=keep_abund_s, fill_value=0.0)
            col_s = abund_df.sum(axis=0).replace(0.0, 1.0)
            abund_df = (abund_df.div(col_s, axis=1) * 100.0).round(5)
        else:
            abund_df = abund_df.reindex(index=keep_f, columns=keep_abund_s, fill_value=0)

    if meta_df is not None and batch_col and batch_col in meta_df.columns and not disc_state_df.empty:
        try:
            covs = extract_formula_variables(formula) if formula else []
        except ValueError:
            covs = []
        disc_state_df = run_mmuphin_batch_adjust(disc_state_df, meta_df, batch_col, covar_cols=covs)
        if not hold_state_df.empty and hold_state_df.to_numpy(dtype=float).sum() > 0:
            hold_state_df = run_mmuphin_batch_adjust(hold_state_df, meta_df, batch_col, covar_cols=covs)
        if is_proportional_abund:
            comb_counts = (
                disc_state_df.add(hold_state_df, fill_value=0)
                if set(disc_state_df.columns) == set(hold_state_df.columns)
                else pd.concat([disc_state_df, hold_state_df], axis=1)
            )
            comb_adj = run_mmuphin_batch_adjust(comb_counts, meta_df, batch_col, covar_cols=covs)
            comb_adj.to_csv(sdir / "mmuphin_batch_adjusted.tsv", sep="\t")
            col_s = comb_adj.sum(axis=0).replace(0.0, 1.0)
            abund_df = (comb_adj.div(col_s, axis=1) * 100.0).reindex(columns=abund_df.columns, fill_value=0.0).round(5)
        else:
            abund_df = run_mmuphin_batch_adjust(abund_df, meta_df, batch_col, covar_cols=covs)
            abund_df.to_csv(sdir / "mmuphin_batch_adjusted.tsv", sep="\t")

    return disc_state_df, hold_state_df, abund_df


def _align_metadata_to_sample_ids(meta_df: pd.DataFrame | None, sample_cols: Sequence[str]) -> pd.DataFrame | None:
    """Align sample metadata (including non-leading `element_identifier` columns or Qiita `<study_id>.<sample_name>` prefixes)."""
    if meta_df is None or meta_df.empty or not sample_cols:
        return meta_df
    s_set = {str(c) for c in sample_cols}
    direct_hits = sum(1 for c in sample_cols if str(c) in meta_df.index)
    if direct_hits < max(1, len(sample_cols) // 2):
        low_map = {str(c).lower(): str(c) for c in meta_df.columns}
        for id_cand in _META_SAMPLE_ID_CANDS:
            if id_cand in low_map:
                cand_col = low_map[id_cand]
                cand_ids = deduplicate_identifiers([str(x) for x in meta_df[cand_col]])
                cand_hits = sum(1 for cid in cand_ids if cid in s_set)
                if cand_hits > direct_hits:
                    re_df = meta_df.copy()
                    re_df["sample_id"] = cand_ids
                    re_df = re_df.set_index("sample_id", drop=False)
                    meta_df = re_df
                    direct_hits = cand_hits
                    break
    if direct_hits >= max(1, len(sample_cols) // 2):
        return meta_df
    stripped_map = {str(c): re.sub(r"^[0-9]+\.", "", str(c)) for c in sample_cols}
    strip_hits = sum(1 for s_val in stripped_map.values() if s_val in meta_df.index)
    if strip_hits > direct_hits and strip_hits >= max(1, len(sample_cols) // 2):
        rows = []
        for col_id, base_id in stripped_map.items():
            if base_id in meta_df.index:
                r = meta_df.loc[base_id].copy()
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0].copy()
                r["sample_id"] = col_id
                r.name = col_id
                rows.append(r)
        if rows:
            return pd.DataFrame(rows)
    return meta_df


def _resolve_metaloop_contrast_and_covariates(
    meta_df: pd.DataFrame | None,
    sample_ids: Sequence[str] | None,
    *,
    raw_contrast: str,
    raw_formula: str,
    raw_reference_levels: str,
    raw_batch_col: str,
    raw_beta_group_col: str,
    covariates: str,
    subject_col: str = "",
    neg_control_col: str = "",
    pos_control_col: str = "",
    barcode_col: str = "barcode-sequence",
) -> tuple[str, str, str, str, str]:
    """Resolve `contrast='auto'` / `'<col>:auto'` and wire `covariates` into `formula` and `batch_col` when `formula` is empty."""
    has_meta = meta_df is not None and not meta_df.empty
    low_map = {str(c).lower(): str(c) for c in meta_df.columns} if has_meta else {}

    def _match_col(col_req: str) -> str:
        c_s = str(col_req or "").strip()
        if not has_meta:
            return c_s
        assert meta_df is not None
        if c_s in meta_df.columns:
            return c_s
        if c_s.lower() in low_map:
            return low_map[c_s.lower()]
        return c_s

    cov_specs: list[tuple[str, bool]] = []
    if covariates and str(covariates).strip():
        cleaned_cov = str(covariates).strip()
        if cleaned_cov.startswith("~"):
            cleaned_cov = cleaned_cov[1:].strip()
        cleaned_cov = re.sub(r"C\(\s*([^)]+?)\s*\)", lambda m: f"C({m.group(1).strip()})", cleaned_cov)
        for part in re.split(r"[,+\s]+", cleaned_cov):
            tok = part.strip()
            if not tok:
                continue
            m_c = _META_COV_TERM_RE.match(tok)
            if not m_c:
                raise ValueError(
                    f"Invalid covariate {tok!r} in --covariates: enter metadata column names such as 'batch' or 'C(batch)'."
                )
            was_cat = m_c.group(1) is not None
            raw_cn = m_c.group(1) or m_c.group(2) or ""
            cname = _match_col(raw_cn)
            if has_meta:
                assert meta_df is not None
                if cname not in meta_df.columns:
                    raise ValueError(
                        f"Covariate column {raw_cn!r} not found in sample metadata columns {list(meta_df.columns)}"
                    )
            if all(ex_cn != cname for ex_cn, _ in cov_specs):
                cov_specs.append((cname, was_cat))

    eff_batch_col = _match_col(raw_batch_col) if str(raw_batch_col or "").strip() else ""
    if not eff_batch_col and cov_specs:
        for cname, _ in cov_specs:
            if cname.lower() in ("batch", "batch_id", "run_batch", "sequencing_batch") or cname.lower().startswith("batch"):
                eff_batch_col = cname
                break

    eff_ref_levels = str(raw_reference_levels or "").strip()
    eff_beta_col = _match_col(raw_beta_group_col) if str(raw_beta_group_col or "").strip() else ""
    eff_formula = str(raw_formula or "").strip()
    c_str = str(raw_contrast or "").strip()

    is_auto = False
    auto_fac_req = ""
    if c_str.lower() == "auto":
        is_auto = True
    elif (":" in c_str or "=" in c_str) and c_str.replace("=", ":").split(":")[-1].strip().lower() == "auto":
        parts_a = c_str.replace("=", ":").split(":")
        if len(parts_a) == 2:
            is_auto = True
            auto_fac_req = parts_a[0].strip()

    eff_contrast = ""
    multi_lvl_fac = ""
    if is_auto:
        if has_meta:
            assert meta_df is not None
            sub_meta = meta_df
            if sample_ids:
                hit_s = [str(s) for s in sample_ids if str(s) in meta_df.index]
                if hit_s:
                    sub_meta = meta_df.loc[hit_s]
            neg_c = _match_col(neg_control_col) if neg_control_col else ""
            pos_c = _match_col(pos_control_col) if pos_control_col else ""
            keep_bio = pd.Series(True, index=sub_meta.index)
            if neg_c and neg_c in sub_meta.columns:
                keep_bio &= ~sub_meta[neg_c].map(_is_truthy_neg_control)
            if pos_c and pos_c in sub_meta.columns:
                keep_bio &= ~sub_meta[pos_c].map(_is_truthy_pos_control)
            if bool(keep_bio.any()):
                sub_meta = sub_meta.loc[keep_bio]

            if auto_fac_req:
                fac_col = _match_col(auto_fac_req)
                if fac_col not in sub_meta.columns:
                    raise ValueError(
                        f"Grouping column {auto_fac_req!r} not found in sample metadata columns {list(meta_df.columns)}"
                    )
            else:
                excl_low = {
                    *_META_SAMPLE_ID_CANDS,
                    "r1",
                    "r2",
                    "forward",
                    "reverse",
                    "run_or_url",
                    "filepath",
                    str(barcode_col or "").lower(),
                    eff_batch_col.lower(),
                    str(subject_col or "").lower(),
                    neg_c.lower(),
                    pos_c.lower(),
                    *(cn.lower() for cn, _ in cov_specs),
                } - {""}
                fac_col = ""
                for cand in ("condition", "group"):
                    if cand in low_map and cand not in excl_low:
                        fac_col = low_map[cand]
                        break
                if not fac_col:
                    for cand in _META_COMMON_FACTOR_COLS:
                        if cand in low_map and cand not in excl_low:
                            fac_col = low_map[cand]
                            break
                if not fac_col:
                    rem_cols = [str(c) for c in sub_meta.columns if str(c).lower() not in excl_low]
                    for rc in rem_cols:
                        rc_lvls = {
                            str(v).strip()
                            for v in sub_meta[rc].tolist()
                            if pd.notna(v) and str(v).strip() not in _META_NA_TOKENS
                        }
                        if len(rc_lvls) >= 2:
                            fac_col = rc
                            break
                    if not fac_col and rem_cols:
                        fac_col = rem_cols[0]

            if fac_col and fac_col in sub_meta.columns:
                lvls = list(
                    dict.fromkeys(
                        str(v).strip()
                        for v in sub_meta[fac_col].tolist()
                        if pd.notna(v) and str(v).strip() not in _META_NA_TOKENS
                    )
                )
                if len(lvls) == 2:
                    l0, l1 = lvls[0], lvls[1]
                    b0, b1 = _is_meta_baseline_level(l0), _is_meta_baseline_level(l1)
                    if b0 and not b1:
                        test_lvl, ref_lvl = l1, l0
                    elif b1 and not b0:
                        test_lvl, ref_lvl = l0, l1
                    else:
                        test_lvl, ref_lvl = l0, l1
                    eff_contrast = f"{fac_col}:{test_lvl}:{ref_lvl}"
                    if not eff_ref_levels:
                        eff_ref_levels = f"{fac_col},{ref_lvl}"
                elif len(lvls) >= 3:
                    ref_lvl = next((lv for lv in lvls if _is_meta_baseline_level(lv)), lvls[0])
                    eff_contrast = ""
                    multi_lvl_fac = fac_col
                    if not eff_ref_levels:
                        eff_ref_levels = f"{fac_col},{ref_lvl}"
                    if not eff_beta_col:
                        eff_beta_col = fac_col
    elif c_str:
        c_parts = c_str.replace("=", ":").split(":")
        if len(c_parts) == 3:
            fac_m = _match_col(c_parts[0])
            eff_contrast = f"{fac_m}:{c_parts[1].strip()}:{c_parts[2].strip()}"
        else:
            eff_contrast = c_str

    if not eff_formula:
        main_fac = ""
        if eff_contrast:
            c_parts = eff_contrast.replace("=", ":").split(":")
            if len(c_parts) == 3:
                main_fac = c_parts[0]
                if not eff_ref_levels:
                    eff_ref_levels = f"{c_parts[0]},{c_parts[2]}"
            elif len(c_parts) == 2 and has_meta:
                assert meta_df is not None
                for col in meta_df.columns:
                    vals_s = set(meta_df[col].astype(str))
                    if c_parts[0] in vals_s and c_parts[1] in vals_s:
                        main_fac = str(col)
                        if not eff_ref_levels:
                            eff_ref_levels = f"{col},{c_parts[1]}"
                        break
        elif multi_lvl_fac:
            main_fac = multi_lvl_fac

        cov_patsy_terms: list[str] = []
        for cname, was_cat in cov_specs:
            if cname == main_fac:
                continue
            q_col = cname if cname.isidentifier() else f'Q("{cname}")'
            force_c = was_cat
            if (
                not force_c
                and has_meta
                and cname.lower() in ("batch", "batch_id", "run_batch", "sequencing_batch", "donor", "donor_id", "subject", "subject_id")
            ):
                assert meta_df is not None
                vals_c = [
                    str(v).strip()
                    for v in meta_df[cname].tolist()
                    if pd.notna(v) and str(v).strip() not in _META_NA_TOKENS
                ]
                if vals_c and all(re.match(r"^-?\d+$", v) is not None for v in vals_c):
                    force_c = True
            pt = f"C({q_col})" if force_c else q_col
            if pt not in cov_patsy_terms:
                cov_patsy_terms.append(pt)

        if main_fac:
            main_term = main_fac if main_fac.isidentifier() else f'Q("{main_fac}")'
            eff_formula = " + ".join([*cov_patsy_terms, main_term])
        elif cov_patsy_terms:
            eff_formula = " + ".join(cov_patsy_terms)

    return eff_contrast, eff_formula, eff_ref_levels, eff_batch_col, eff_beta_col


def _record_initial_ledger_query(
    store: FocaloopStateStore,
    disc_counts: pd.DataFrame,
    hold_counts: pd.DataFrame,
    meta_df: pd.DataFrame | None,
    formula: str,
    reference_levels: str,
    contrast: str,
    *,
    holdout_kind: str = "technical_split",
) -> dict[str, Any] | None:
    """Evaluate and persist primary q0001 hypothesis into HypothesisLedger using independent discovery and holdout counts."""
    ledger = HypothesisLedger.from_store(store, alpha_budget=0.05)
    if meta_df is None or meta_df.empty or (not formula and not contrast):
        return None
    if disc_counts.empty or disc_counts.shape[1] < 3:
        return None

    d_all, _ = run_maaslin3_models(
        disc_counts, meta_df, formula=formula, reference_levels=reference_levels, max_qval=1.0
    )
    if d_all.empty:
        return None

    has_hold = not hold_counts.empty and hold_counts.shape[1] >= 3 and hold_counts.to_numpy(dtype=float).sum() > 0
    h_all, _ = (
        run_maaslin3_models(hold_counts, meta_df, formula=formula, reference_levels=reference_levels, max_qval=1.0)
        if has_hold
        else (pd.DataFrame(), pd.DataFrame())
    )

    top_r = d_all.iloc[0]
    f_name = str(top_r["feature"])
    m_kind = str(top_r.get("model", "abundance"))
    m_meta = str(top_r.get("metadata", ""))
    m_name = str(top_r.get("name", ""))
    d_est = float(top_r["coef"])
    d_p = float(top_r["pval_individual"])

    if not h_all.empty:
        h_match = h_all[
            (h_all["feature"].astype(str) == f_name)
            & (h_all["model"].astype(str) == m_kind)
            & (h_all["metadata"].astype(str) == m_meta)
            & (h_all["name"].astype(str) == m_name)
        ]
    else:
        h_match = pd.DataFrame()

    if not h_match.empty and np.isfinite(float(h_match.iloc[0]["pval_individual"])):
        h_est = float(h_match.iloc[0]["coef"])
        h_p = float(h_match.iloc[0]["pval_individual"])
    else:
        h_est = 0.0
        h_p = 1.0

    n_cand = max(1, len(d_all))
    spec = f"meta_assoc({contrast or formula}:{f_name}:{m_name})"
    qv = ledger.evaluate_query(
        "q0001",
        "metaloop_init",
        spec,
        d_est,
        d_p,
        h_est,
        h_p,
        store=store,
        holdout_kind=holdout_kind,
        n_candidates_selected_from=n_cand,
    )
    return qv.__dict__


def run_metaloop_galaxy(
    *,
    mode: str = "auto",  # "auto" | "amplicon" | "shotgun" | "mag"
    reads: Sequence[str | Path] | None = None,
    reads_r1: Sequence[str | Path] | None = None,
    reads_r2: Sequence[str | Path] | None = None,
    read_ids: Sequence[str] | None = None,
    single_read_ids: Sequence[str] | None = None,
    sra_accession_list: str | Path | None = None,
    long_reads: Sequence[str | Path] | None = None,
    long_read_ids: Sequence[str] | None = None,
    manifest_path: str | Path | None = None,
    disallow_local_manifest_paths: bool = False,
    feature_table_path: str | Path | None = None,
    otu_tables: Sequence[str | Path] | None = None,
    otu_table_ids: Sequence[str] | None = None,
    rep_seqs_path: str | Path | None = None,
    tree_in_path: str | Path | None = None,
    demux_qza: str | Path | None = None,
    mux_r1: str | Path | None = None,
    mux_r2: str | Path | None = None,
    barcodes_fq: str | Path | None = None,
    barcode_col: str = "barcode-sequence",
    revcomp_barcodes: bool | None = None,
    max_barcode_mismatches: int = 1,
    include_empty_demux: bool = False,
    out_demux_qza: str | Path | None = None,
    assemblies: Sequence[str | Path] | None = None,
    assembly_ids: Sequence[str] | None = None,
    biobox_path: str | Path | None = None,
    host_fasta: str | Path | None = None,
    host_dbkey: str = "",
    host_ncbi_accession: str | None = None,
    taxonomy_db: str | Path | None = None,
    taxonomy_loc_key: str = "",
    marker_type: str = "ssu",
    amr_db: str | Path | None = None,
    amr_min_identity: float = 0.80,
    # Amplicon parameters
    trim_left_f: int = 0,
    trim_left_r: int = 0,
    trunc_len_f: int = 0,
    trunc_len_r: int = 0,
    fwd_primer: str = "",
    rev_primer: str = "",
    sampling_depth: int | None = None,
    beta_group_col: str = "",
    subject_col: str = "",
    neg_control_col: str = "",
    pos_control_col: str = "",
    decontam_threshold: float = 0.1,
    batch_col: str = "",
    covariates: str = "",
    formula: str = "",
    reference_levels: str = "",
    contrast: str = "",
    agglom_rank: str = "",
    maaslin_normalization: str = "TSS",
    maaslin_transform: str = "LOG",
    max_qval: float = 0.25,
    # Shotgun / Strain parameters
    run_strain_sharing: bool = True,
    min_strain_overlap: int = 200,
    min_strain_similarity: float = 0.999,
    # MAG parameters
    assembler: str = "megahit",
    group_col: str = "",
    binning_strategy: str = "single",  # "single" | "multi" | "both"
    min_contig_len: int = 200,
    min_mag_completeness: float = 40.0,
    max_mag_contamination: float = 10.0,
    contamination_weight: float = 2.0,
    ani_threshold: float = 0.95,
    build_gene_catalog: bool = False,
    # Adaptive wave stopping, holdout, Logan unitigs & byte budget parameters
    logan_mode: str = "auto",
    logan_min_ka: float = 0.0,
    max_byte_fraction: float = 1.0,
    adaptive_stop: bool = True,
    enable_bio_holdout: bool = False,
    # Outputs & state
    out_abundance: str | Path | None = None,
    out_taxonomy: str | Path | None = None,
    out_assoc: str | Path | None = None,
    out_pathways: str | Path | None = None,
    out_amr: str | Path | None = None,
    out_mag_summary: str | Path | None = None,
    out_gene_catalog: str | Path | None = None,
    out_host_depleted_dir: str | Path | None = None,
    out_mags_dir: str | Path | None = None,
    out_tree: str | Path | None = None,
    out_report: str | Path,
    state_dir: str | Path,
    state_archive: str | Path | None = None,
    threads: int = 4,
) -> dict[str, Any]:
    """Execute Focaloop MetaLoop across amplicon, shotgun, or mag modes and emit a queryable state archive."""
    if not (0.0 < float(max_byte_fraction) <= 1.0):
        raise ValueError(f"max_byte_fraction must be in (0.0, 1.0], got {max_byte_fraction!r}")
    cap_frac = float(max_byte_fraction)
    do_adaptive = bool(adaptive_stop)

    t0 = time.time()
    sdir = Path(state_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    tmp_parent = (
        Path(os.environ["TMPDIR"])
        if (os.environ.get("TMPDIR") and Path(os.environ["TMPDIR"]).is_dir())
        else sdir.resolve().parent
    )
    work_dir = Path(tempfile.mkdtemp(prefix=".metaloop_work_", dir=str(tmp_parent)))

    try:
        pre_meta_df = (
            _read_metaloop_metadata_df(manifest_path)
            if (manifest_path and Path(manifest_path).is_file())
            else None
        )
        quant_route, logan_specs = resolve_metaloop_logan_cohort(
            logan_mode=logan_mode,
            mode=mode,
            reads=reads,
            reads_r1=reads_r1,
            reads_r2=reads_r2,
            read_ids=read_ids,
            single_read_ids=single_read_ids,
            sra_accession_list=sra_accession_list,
            manifest_path=manifest_path,
            meta_df=pre_meta_df,
            feature_table_path=feature_table_path,
            otu_tables=otu_tables,
            demux_qza=demux_qza,
            mux_r1=mux_r1,
            assemblies=assemblies,
            disallow_local_manifest_paths=disallow_local_manifest_paths,
            pick_group_fn=_pick_sample_group_from_meta,
        )
        logan_telemetry: dict[str, dict[str, Any]] = {}
        if quant_route == "logan_unitigs":
            samples, logan_telemetry = stage_logan_meta_cohort(
                logan_specs,
                work_dir,
                logan_min_ka=logan_min_ka,
            )
            meta_df = pre_meta_df
            demux_info = {}
        else:
            samples, meta_df, demux_info = _collect_samples(
                reads=reads,
                reads_r1=reads_r1,
                reads_r2=reads_r2,
                read_ids=read_ids,
                single_read_ids=single_read_ids,
                sra_accession_list=sra_accession_list,
                manifest_path=manifest_path,
                demux_qza=demux_qza,
                mux_r1=mux_r1,
                mux_r2=mux_r2,
                barcodes_fq=barcodes_fq,
                barcode_col=barcode_col,
                revcomp_barcodes=revcomp_barcodes,
                max_barcode_mismatches=max_barcode_mismatches,
                include_empty_demux=include_empty_demux,
                out_demux_qza=out_demux_qza,
                disallow_local_manifest_paths=disallow_local_manifest_paths,
                work_dir=work_dir,
            )

        raw_contrast_in = contrast
        raw_formula_in = formula
        raw_ref_levels_in = reference_levels
        raw_batch_col_in = batch_col
        raw_beta_group_col_in = beta_group_col

        if samples and meta_df is not None:
            meta_df = _align_metadata_to_sample_ids(meta_df, [s.sample_id for s in samples])
        if meta_df is not None or not (otu_tables or feature_table_path):
            contrast, formula, reference_levels, batch_col, beta_group_col = _resolve_metaloop_contrast_and_covariates(
                meta_df,
                [s.sample_id for s in samples] if samples else None,
                raw_contrast=raw_contrast_in,
                raw_formula=raw_formula_in,
                raw_reference_levels=raw_ref_levels_in,
                raw_batch_col=raw_batch_col_in,
                raw_beta_group_col=raw_beta_group_col_in,
                covariates=covariates,
                subject_col=subject_col,
                neg_control_col=neg_control_col,
                pos_control_col=pos_control_col,
                barcode_col=barcode_col,
            )

        sensor_info: dict[str, Any] = {}
        eff_mode = mode.strip().lower()
        if quant_route == "logan_unitigs":
            eff_mode = "shotgun"
            tot_u_kept = sum(int(v.get("n_unitigs_kept", 0)) for v in logan_telemetry.values())
            sensor_info = {
                "modality": "shotgun",
                "chemistry": "logan_unitigs",
                "quantification_route": "logan_unitigs",
                "reads_sampled": int(tot_u_kept),
            }
        elif eff_mode not in ("amplicon", "shotgun", "mag"):
            if feature_table_path or otu_tables:
                eff_mode = "amplicon"
                quant_route = "precomputed_table"
            elif assemblies:
                eff_mode = "mag"
                quant_route = "assemblies" if not samples else "raw_reads"
            elif samples:
                sensor_info = _sense_first_sample(samples[0].r1, samples[0].r2)
                eff_mode = str(sensor_info.get("modality", "shotgun"))
            else:
                eff_mode = "amplicon"
        elif samples:
            sensor_info = _sense_first_sample(samples[0].r1, samples[0].r2)
        elif eff_mode == "mag" and assemblies:
            quant_route = "assemblies"

        abund_df = pd.DataFrame()
        disc_state_df = pd.DataFrame()
        hold_state_df = pd.DataFrame()
        full_state_df = pd.DataFrame()
        tax_df = pd.DataFrame()
        alpha_df = pd.DataFrame()
        beta_dict: dict[str, pd.DataFrame] = {}
        assoc_df = pd.DataFrame(columns=ASSOC_SCHEMA_COLS)
        pathway_df = pd.DataFrame()
        amr_df = pd.DataFrame(columns=AMR_SCHEMA_COLS)
        strain_df = pd.DataFrame()
        strain_hold_df = pd.DataFrame()
        mag_df = pd.DataFrame(columns=MAG_SUMMARY_SCHEMA_COLS)
        quast_df = pd.DataFrame()
        wave_df = pd.DataFrame()
        tree_nwk = ""
        db_tier_label = "bundled_compact"
        holdout_kind = "technical_split"
        stop_reason = "full_stream"
        waves_executed = 1
        pct_streamed = 100.0
        warnings_list: list[str] = []
        disc_sample_ids: list[str] = []
        holdout_sample_ids: list[str] = []
        subj_series: pd.Series | None = None
        resolved_subj_col = ""
        extra_meta: dict[str, Any] = {"demux": demux_info}

        if meta_df is not None or (subject_col and str(subject_col).strip() and not (otu_tables or feature_table_path)):
            subj_series, resolved_subj_col = _resolve_subject_series(meta_df, subject_col)

        # ===================================================================
        # MODE 1: AMPLICON
        # ===================================================================
        if eff_mode == "amplicon":
            sensed_chem = str(sensor_info.get("chemistry", "illumina"))
            if otu_tables:
                bundle = merge_otu_table_collection(otu_tables, otu_table_ids)
                if meta_df is None and bundle.sample_metadata is not None:
                    meta_df = bundle.sample_metadata
                meta_df = _align_metadata_to_sample_ids(meta_df, list(bundle.counts_df.columns))
                contrast, formula, reference_levels, batch_col, beta_group_col = _resolve_metaloop_contrast_and_covariates(
                    meta_df,
                    list(bundle.counts_df.columns),
                    raw_contrast=raw_contrast_in,
                    raw_formula=raw_formula_in,
                    raw_reference_levels=raw_ref_levels_in,
                    raw_batch_col=raw_batch_col_in,
                    raw_beta_group_col=raw_beta_group_col_in,
                    covariates=covariates,
                    subject_col=subject_col,
                    neg_control_col=neg_control_col,
                    pos_control_col=pos_control_col,
                    barcode_col=barcode_col,
                )
                disc_sids, hold_sids, holdout_kind = _partition_cohort_sample_ids(
                    list(bundle.counts_df.columns),
                    meta_df,
                    enable_bio_holdout=enable_bio_holdout,
                    formula=formula,
                    contrast=contrast,
                    beta_group_col=beta_group_col,
                    neg_control_col=neg_control_col,
                    pos_control_col=pos_control_col,
                    batch_col=batch_col,
                    warnings_out=warnings_list,
                )
                disc_sample_ids = list(disc_sids)
                if holdout_kind == "biological_sample" and hold_sids:
                    holdout_sample_ids = list(hold_sids)
                    disc_raw = bundle.counts_df[disc_sids].copy()
                    hold_raw = bundle.counts_df[hold_sids].copy()
                else:
                    holdout_kind = "technical_split"
                    disc_raw, hold_raw = _split_precomputed_counts_holdout(bundle.counts_df)
                full_raw = bundle.counts_df.copy()
                stop_reason = "precomputed_table"
            elif feature_table_path and Path(feature_table_path).is_file():
                bundle = read_feature_table_any(
                    feature_table_path,
                    rep_seqs_path=rep_seqs_path,
                    tree_path=tree_in_path,
                    metadata_path=manifest_path,
                )
                if meta_df is None and bundle.sample_metadata is not None:
                    meta_df = bundle.sample_metadata
                meta_df = _align_metadata_to_sample_ids(meta_df, list(bundle.counts_df.columns))
                contrast, formula, reference_levels, batch_col, beta_group_col = _resolve_metaloop_contrast_and_covariates(
                    meta_df,
                    list(bundle.counts_df.columns),
                    raw_contrast=raw_contrast_in,
                    raw_formula=raw_formula_in,
                    raw_reference_levels=raw_ref_levels_in,
                    raw_batch_col=raw_batch_col_in,
                    raw_beta_group_col=raw_beta_group_col_in,
                    covariates=covariates,
                    subject_col=subject_col,
                    neg_control_col=neg_control_col,
                    pos_control_col=pos_control_col,
                    barcode_col=barcode_col,
                )
                disc_sids, hold_sids, holdout_kind = _partition_cohort_sample_ids(
                    list(bundle.counts_df.columns),
                    meta_df,
                    enable_bio_holdout=enable_bio_holdout,
                    formula=formula,
                    contrast=contrast,
                    beta_group_col=beta_group_col,
                    neg_control_col=neg_control_col,
                    pos_control_col=pos_control_col,
                    batch_col=batch_col,
                    warnings_out=warnings_list,
                )
                disc_sample_ids = list(disc_sids)
                if holdout_kind == "biological_sample" and hold_sids:
                    holdout_sample_ids = list(hold_sids)
                    disc_raw = bundle.counts_df[disc_sids].copy()
                    hold_raw = bundle.counts_df[hold_sids].copy()
                else:
                    holdout_kind = "technical_split"
                    disc_raw, hold_raw = _split_precomputed_counts_holdout(bundle.counts_df)
                full_raw = bundle.counts_df.copy()
                stop_reason = "precomputed_table"
            else:
                if not samples:
                    raise ValueError("Amplicon mode requires FASTQ reads, multiplexed EMP files, or a feature table")
                all_sids = [s.sample_id for s in samples]
                disc_sids, hold_sids, holdout_kind = _partition_cohort_sample_ids(
                    all_sids,
                    meta_df,
                    enable_bio_holdout=enable_bio_holdout,
                    formula=formula,
                    contrast=contrast,
                    beta_group_col=beta_group_col,
                    neg_control_col=neg_control_col,
                    pos_control_col=pos_control_col,
                    batch_col=batch_col,
                    warnings_out=warnings_list,
                )
                disc_sample_ids = list(disc_sids)
                hold_sid_set = set(hold_sids)
                if holdout_kind == "biological_sample" and hold_sid_set:
                    holdout_sample_ids = list(hold_sids)
                    raw_disc_samples = [s for s in samples if s.sample_id not in hold_sid_set]
                    raw_hold_samples = [s for s in samples if s.sample_id in hold_sid_set]
                    do_tech_split = False
                else:
                    holdout_kind = "technical_split"
                    raw_disc_samples = list(samples)
                    raw_hold_samples = []
                    do_tech_split = len(samples) >= 2

                # Progressive multi-wave streaming with Good-Turing + Bray-Curtis/JSD + richness convergence gate
                disc_streamers = [
                    _SampleWaveStreamState(
                        s,
                        work_dir / "wave_amp_disc",
                        idx,
                        split_technical_holdout=do_tech_split,
                        holdout_per_mille=100,
                        seed=42,
                    )
                    for idx, s in enumerate(raw_disc_samples)
                ]
                hold_streamers = [
                    _SampleWaveStreamState(
                        s,
                        work_dir / "wave_amp_hold",
                        idx,
                        split_technical_holdout=False,
                        seed=1042,
                    )
                    for idx, s in enumerate(raw_hold_samples)
                ]
                cum_amp_dir = work_dir / "asv_cum_filt"
                cum_amp_dir.mkdir(parents=True, exist_ok=True)
                cum_filt_state: dict[str, tuple[Path, dict[str, int], bool]] = {}
                for idx_a, s_a in enumerate(raw_disc_samples):
                    cf_p = cum_amp_dir / f"{idx_a}_{sanitize_identifier(s_a.sample_id)}_cum_filt.fastq.gz"
                    cf_p.write_bytes(b"")
                    cum_filt_state[s_a.sample_id] = (cf_p, {"input": 0, "filtered": 0, "merged": 0}, False)

                def _filter_and_append_amp_wave(target_frac: float, wtag: str) -> float:
                    for idx_a, st in enumerate(disc_streamers):
                        d_in, _ = st.advance_delta_to_fraction(target_frac, wtag)
                        if d_in is None:
                            continue
                        d_filt = cum_amp_dir / f"{idx_a}_{sanitize_identifier(d_in.sample_id)}_{wtag}_dfilt.fastq.gz"
                        try:
                            d_st, d_ont = filter_amplicon_sample_to_fastq(
                                d_in,
                                d_filt,
                                trim_left_f=trim_left_f,
                                trim_left_r=trim_left_r,
                                trunc_len_f=trunc_len_f,
                                trunc_len_r=trunc_len_r,
                                fwd_primer=fwd_primer,
                                rev_primer=rev_primer,
                                chemistry=sensed_chem,
                            )
                            cf_p, acc_d, prev_ont = cum_filt_state[d_in.sample_id]
                            for k_st in ("input", "filtered", "merged"):
                                acc_d[k_st] = int(acc_d.get(k_st, 0)) + int(d_st.get(k_st, 0))
                            if d_filt.is_file() and d_filt.stat().st_size > 0 and int(d_st.get("merged", 0)) > 0:
                                with open(cf_p, "ab") as fo_c, open(d_filt, "rb") as fi_d:
                                    shutil.copyfileobj(fi_d, fo_c)
                            cum_filt_state[d_in.sample_id] = (cf_p, acc_d, bool(prev_ont or d_ont))
                        finally:
                            d_filt.unlink(missing_ok=True)
                            d_in.r1.unlink(missing_ok=True)
                            if d_in.r2 is not None:
                                d_in.r2.unlink(missing_ok=True)
                    return float(np.median([st.total_records for st in disc_streamers])) if disc_streamers else 0.0

                try:
                    wave_schedule = [0.25 * cap_frac, 0.55 * cap_frac, 0.80 * cap_frac, 1.0 * cap_frac] if do_adaptive else [cap_frac]
                    wave_rows: list[dict[str, Any]] = []
                    prev_wave_counts: pd.DataFrame | None = None
                    last_frac_used = cap_frac
                    bundle = None
                    stats_df = pd.DataFrame()
                    w_sched_idx = 0
                    w_counter = 0

                    while w_sched_idx < len(wave_schedule):
                        w_frac = wave_schedule[w_sched_idx]
                        w_sched_idx += 1
                        w_counter += 1
                        med_reads = _filter_and_append_amp_wave(w_frac, f"w{w_counter}")
                        if w_counter == 1 and do_adaptive and len(wave_schedule) > 1 and med_reads < 11000.0:
                            # Cohort is below the >= 50,000 reads/sample saturation floor: drain remaining delta in Wave 1
                            med_reads = _filter_and_append_amp_wave(cap_frac, "w1_rest")
                            last_frac_used = cap_frac
                            bundle, stats_df = denoise_amplicon_cohort(
                                raw_disc_samples,
                                work_dir / "asv_disc_w1_full",
                                trim_left_f=trim_left_f,
                                trim_left_r=trim_left_r,
                                trunc_len_f=trunc_len_f,
                                trunc_len_r=trunc_len_r,
                                fwd_primer=fwd_primer,
                                rev_primer=rev_primer,
                                chemistry=sensed_chem,
                                threads=threads,
                                prebuilt_filtered=cum_filt_state,
                            )
                            waves_executed = 1
                            stop_reason = "max_byte_fraction_cap" if cap_frac < 1.0 else "below_saturation_floor_full_stream"
                            break

                        last_frac_used = w_frac
                        bundle, stats_df = denoise_amplicon_cohort(
                            raw_disc_samples,
                            work_dir / f"asv_disc_w{w_counter}",
                            trim_left_f=trim_left_f,
                            trim_left_r=trim_left_r,
                            trunc_len_f=trunc_len_f,
                            trunc_len_r=trunc_len_r,
                            fwd_primer=fwd_primer,
                            rev_primer=rev_primer,
                            chemistry=sensed_chem,
                            threads=threads,
                            prebuilt_filtered=cum_filt_state,
                        )
                        extra_f1: dict[str, tuple[int, int]] = {}
                        for sr in stats_df.to_dict(orient="records"):
                            sid_r = str(sr["sample_id"])
                            m_cnt = int(sr.get("merged", 0))
                            d_cnt = int(sr.get("denoised", 0))
                            extra_f1[sid_r] = (max(0, m_cnt - d_cnt), m_cnt)

                        tot_b = sum(st.total_file_bytes for st in disc_streamers)
                        cons_b = sum(st.bytes_consumed for st in disc_streamers)
                        pct_now = (100.0 * cons_b / float(tot_b)) if tot_b > 0 else 100.0
                        div_m = _compute_wave_divergence_metrics(prev_wave_counts, bundle.counts_df, extra_f1, min_reads_for_gt=500)
                        wave_rows.append(
                            {
                                "wave": w_counter,
                                "target_fraction": round(w_frac, 4),
                                "pct_streamed": round(pct_now, 2),
                                "median_reads": int(round(med_reads)),
                                "max_good_turing_unseen": round(div_m["max_gt"], 6),
                                "mean_bray_curtis": round(div_m["mean_bc"], 6),
                                "max_bray_curtis": round(div_m["max_bc"], 6),
                                "mean_jsd": round(div_m["mean_jsd"], 6),
                                "max_jsd": round(div_m["max_jsd"], 6),
                                "max_rel_richness_delta": round(div_m["max_rel_richness"], 6),
                            }
                        )
                        prev_wave_counts = bundle.counts_df.copy()
                        waves_executed = w_counter

                        if (
                            do_adaptive
                            and w_counter == 1
                            and w_sched_idx < len(wave_schedule) - 1
                            and div_m["max_gt"] >= 0.03
                        ):
                            # High Wave-1 singleton tail: skip intermediate 55% and 80% reruns and jump to full cap_frac
                            w_sched_idx = len(wave_schedule) - 1
                            continue

                        if (
                            do_adaptive
                            and w_counter >= 2
                            and w_sched_idx < len(wave_schedule)
                            and div_m["max_gt"] < 0.005
                            and div_m["max_bc"] < 0.01
                            and div_m["max_jsd"] < 0.01
                            and div_m["max_rel_richness"] <= 0.05
                        ):
                            stop_reason = "converged_good_turing_and_composition"
                            break
                    else:
                        stop_reason = "max_byte_fraction_cap" if cap_frac < 1.0 else ("adaptive_stop_disabled" if not do_adaptive else "exhausted_stream")

                    if hold_streamers:
                        for hst in hold_streamers:
                            hst.advance_to_fraction(last_frac_used)
                        hold_wave_inputs = [hst.disc_input() for hst in hold_streamers]
                    elif do_tech_split:
                        hold_wave_inputs = [st.hold_input() for st in disc_streamers]
                    else:
                        hold_wave_inputs = []

                    all_streamers = disc_streamers + hold_streamers
                    tot_cohort_b = sum(st.total_file_bytes for st in all_streamers)
                    cons_cohort_b = sum(st.bytes_consumed for st in all_streamers)
                    pct_streamed = round((100.0 * cons_cohort_b / float(tot_cohort_b)) if tot_cohort_b > 0 else 100.0, 2)
                    if wave_rows:
                        wave_df = pd.DataFrame(wave_rows)
                        wave_df.to_csv(sdir / "wave_telemetry.tsv", sep="\t", index=False)
                        extra_meta["wave_telemetry"] = wave_rows

                    assert bundle is not None
                    disc_raw = bundle.counts_df
                    if holdout_kind == "biological_sample" and hold_wave_inputs:
                        # Denoise held-out biological samples de novo so novel ASVs in holdout samples are never lost
                        hold_bundle, hold_stats_df = denoise_amplicon_cohort(
                            hold_wave_inputs,
                            work_dir / "asv_hold_denovo",
                            trim_left_f=trim_left_f,
                            trim_left_r=trim_left_r,
                            trunc_len_f=trunc_len_f,
                            trunc_len_r=trunc_len_r,
                            fwd_primer=fwd_primer,
                            rev_primer=rev_primer,
                            chemistry=sensed_chem,
                            threads=threads,
                        )
                        is_ont_chem = sensed_chem in ("ont", "ont_hq", "ont_legacy")
                        seq_to_fid: dict[str, str] = {sq: fid for fid, sq in bundle.sequences.items()}
                        ont_fid_meta: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
                        if is_ont_chem:
                            for ex_sq, ex_fid in seq_to_fid.items():
                                ont_fid_meta[ex_fid] = (
                                    _canonical_minimizer_sketch(ex_sq, k=11, w=5),
                                    _build_unique_kmer_index(ex_sq, k=9),
                                )
                        next_asv_num = len(bundle.sequences) + 1
                        hold_fid_remap: dict[str, str] = {}
                        for h_fid, h_seq in hold_bundle.sequences.items():
                            matched_fid = seq_to_fid.get(h_seq)
                            if matched_fid is None and is_ont_chem:
                                h_sk = _canonical_minimizer_sketch(h_seq, k=11, w=5)
                                for ex_seq, ex_fid in seq_to_fid.items():
                                    if abs(len(h_seq) - len(ex_seq)) <= 0.03 * max(len(h_seq), len(ex_seq)):
                                        ex_sk, ex_idx = ont_fid_meta[ex_fid]
                                        if _sketch_overlap(h_sk, ex_sk) >= 0.70 and _fast_ont_seq_identity(ex_seq, h_seq, a_idx=ex_idx) >= 0.993:
                                            matched_fid = ex_fid
                                            break
                            if matched_fid is None:
                                while f"ASV{next_asv_num}" in bundle.sequences:
                                    next_asv_num += 1
                                matched_fid = f"ASV{next_asv_num}"
                                next_asv_num += 1
                                bundle.sequences[matched_fid] = h_seq
                                seq_to_fid[h_seq] = matched_fid
                                if is_ont_chem:
                                    ont_fid_meta[matched_fid] = (
                                        _canonical_minimizer_sketch(h_seq, k=11, w=5),
                                        _build_unique_kmer_index(h_seq, k=9),
                                    )
                            hold_fid_remap[h_fid] = matched_fid

                        union_fids = list(bundle.sequences.keys())
                        hold_acc = pd.DataFrame(0, index=union_fids, columns=hold_sids, dtype=np.int64)
                        for h_fid in hold_bundle.counts_df.index:
                            dst_fid = hold_fid_remap.get(str(h_fid))
                            if dst_fid is not None and dst_fid in hold_acc.index:
                                for h_col in hold_bundle.counts_df.columns:
                                    if h_col in hold_acc.columns:
                                        hold_acc.loc[dst_fid, h_col] += int(hold_bundle.counts_df.loc[h_fid, h_col])
                        hold_raw = hold_acc
                        stats_df = pd.concat([stats_df, hold_stats_df], ignore_index=True)
                    elif hold_wave_inputs and bundle.sequences:
                        hold_raw = quantify_holdout_reads_on_asvs(
                            hold_wave_inputs,
                            bundle.sequences,
                            work_dir / "asv_hold",
                            trim_left_f=trim_left_f,
                            trim_left_r=trim_left_r,
                            trunc_len_f=trunc_len_f,
                            trunc_len_r=trunc_len_r,
                            fwd_primer=fwd_primer,
                            rev_primer=rev_primer,
                        )
                    elif holdout_kind == "biological_sample":
                        hold_raw = pd.DataFrame(0, index=disc_raw.index, columns=hold_sids, dtype=np.int64)
                    else:
                        hold_raw = pd.DataFrame(0, index=disc_raw.index, columns=disc_raw.columns, dtype=np.int64)
                finally:
                    for st in disc_streamers + hold_streamers:
                        st.close()
                        st.unlink_wave_files()
                    shutil.rmtree(cum_amp_dir, ignore_errors=True)

                if holdout_kind == "biological_sample" and not hold_raw.empty:
                    comb_cols = [s.sample_id for s in samples if s.sample_id in set(disc_raw.columns) | set(hold_raw.columns)]
                    union_rows = list(bundle.sequences.keys()) if bundle.sequences else sorted(set(disc_raw.index) | set(hold_raw.index))
                    full_raw = (
                        pd.concat(
                            [disc_raw.reindex(index=union_rows, fill_value=0), hold_raw.reindex(index=union_rows, fill_value=0)],
                            axis=1,
                        )
                        .reindex(columns=comb_cols, fill_value=0)
                        .astype(np.int64)
                    )
                else:
                    full_raw = disc_raw.add(hold_raw, fill_value=0).astype(np.int64)
                extra_meta["denoise_stats"] = stats_df.to_dict(orient="records")
                stats_df.to_csv(sdir / "denoise_stats.tsv", sep="\t", index=False)

            abund_df = full_raw.copy()
            disc_state_df = disc_raw.copy()
            hold_state_df = hold_raw.copy()
            meta_df = _align_metadata_to_sample_ids(meta_df, list(abund_df.columns))
            subj_series, resolved_subj_col = _resolve_subject_series(meta_df, subject_col)
            if resolved_subj_col:
                extra_meta["subject_col"] = resolved_subj_col
            tax_df = bundle.taxonomy_df if bundle.taxonomy_df is not None else pd.DataFrame()

            # Taxonomic classification across single or multi-marker reference catalogs (ssu, lsu, its_unite, its_itsonedb)
            if tax_df.empty and bundle.sequences:
                raw_mtypes = [m.strip().lower() for m in str(marker_type or "ssu").split(",") if m.strip()]
                if not raw_mtypes or "all" in raw_mtypes:
                    mtypes = ["ssu", "lsu", "its_unite", "its_itsonedb"]
                else:
                    mtypes = []
                    for m in raw_mtypes:
                        if m == "its":
                            for sub_m in ("its_unite", "its_itsonedb"):
                                if sub_m not in mtypes:
                                    mtypes.append(sub_m)
                        elif m in ("ssu", "lsu", "its_unite", "its_itsonedb") and m not in mtypes:
                            mtypes.append(m)
                    if not mtypes:
                        mtypes = ["ssu"]

                if len(mtypes) > 1 and taxonomy_db and str(taxonomy_db).strip():
                    warn_mt = (
                        f"Explicit taxonomy_db={taxonomy_db!r} was ignored because multi-marker classification "
                        f"({','.join(mtypes)}) requires distinct per-marker reference catalogs."
                    )
                    warnings.warn(warn_mt, RuntimeWarning, stacklevel=2)
                    warnings_list.append(warn_mt)

                per_marker_tax: dict[str, pd.DataFrame] = {}
                tier_labels: list[str] = []
                for m_fam in mtypes:
                    ref_db = resolve_amplicon_taxonomy_db(
                        taxonomy_db if len(mtypes) == 1 else None, taxonomy_loc_key, marker_type=m_fam
                    )
                    tier_labels.append(f"{ref_db.tier}:{ref_db.label}")
                    ref_df = load_taxonomy_reference_table(ref_db)
                    t_m = classify_sequences_8mer_nb(bundle.sequences, ref_df, threads=threads)
                    t_m.to_csv(sdir / f"taxonomy_{m_fam}.tsv", sep="\t", index_label="feature_id")
                    per_marker_tax[m_fam] = t_m

                db_tier_label = ",".join(tier_labels)
                if len(mtypes) == 1:
                    tax_df = per_marker_tax[mtypes[0]]
                else:
                    best_rows = []
                    best_idx = []
                    for fid in bundle.sequences:
                        best_m = mtypes[0]
                        best_conf = -1.0
                        best_depth = -1
                        for m_fam in mtypes:
                            t_m = per_marker_tax[m_fam]
                            if fid in t_m.index:
                                r_m = t_m.loc[fid]
                                conf_v = float(r_m.get("Confidence", 0.0))
                                depth_v = sum(
                                    1
                                    for rk_c in ("Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species")
                                    if rk_c in r_m and str(r_m[rk_c]).strip() not in ("", "Unclassified")
                                )
                                if (depth_v, conf_v) > (best_depth, best_conf):
                                    best_depth = depth_v
                                    best_conf = conf_v
                                    best_m = m_fam
                        row_d = per_marker_tax[best_m].loc[fid].to_dict()
                        row_d["Marker"] = best_m
                        best_rows.append(row_d)
                        best_idx.append(fid)
                    tax_df = pd.DataFrame(best_rows, index=best_idx)
                    extra_meta["classified_markers"] = mtypes

            disc_state_df, hold_state_df, abund_df = _apply_decontam_and_batch(
                disc_state_df,
                hold_state_df,
                abund_df,
                meta_df,
                sdir,
                neg_control_col=neg_control_col,
                pos_control_col=pos_control_col,
                decontam_threshold=decontam_threshold,
                batch_col=batch_col,
                formula=formula,
                is_proportional_abund=False,
            )
            full_state_df = abund_df.copy()

            # Midpoint-rooted phylogeny & alpha/beta diversity
            tree_nwk = bundle.tree_newick or ""
            if not tree_nwk and bundle.sequences and (out_tree is not None or sampling_depth is not None or len(bundle.sequences) <= 350):
                keep_seqs = {k: v for k, v in bundle.sequences.items() if k in abund_df.index}
                tree_nwk, tree_method = build_amplicon_phylogeny_with_method(keep_seqs, work_dir / "phylo", threads=threads)
                extra_meta["tree_method"] = tree_method

            if abund_df.shape[1] >= 1 and abund_df.shape[0] >= 1:
                div_res = compute_diversity_suite(abund_df, tree_nwk or None, sampling_depth=sampling_depth)
                alpha_df = div_res["alpha"]
                beta_dict = div_res["beta"]
                if div_res.get("rarefaction_depth") is not None:
                    extra_meta["rarefaction_depth"] = div_res["rarefaction_depth"]
                if div_res.get("dropped_samples"):
                    extra_meta["rarefaction_dropped_samples"] = list(div_res["dropped_samples"])
                    warnings_list.append(
                        f"Rarefaction at depth {div_res['rarefaction_depth']} excluded low-depth sample(s): "
                        + ", ".join(div_res["dropped_samples"][:10])
                    )
                alpha_df.to_csv(sdir / "alpha_diversity.tsv", sep="\t", index=False)
                for b_name, b_df in beta_dict.items():
                    b_df.to_csv(sdir / f"beta_{b_name}.tsv", sep="\t")
                eff_beta_col = _resolve_beta_group_col(
                    meta_df, beta_group_col, contrast, formula, resolved_subj_col, batch_col
                )
                if eff_beta_col and meta_df is not None and eff_beta_col in meta_df.columns:
                    pm_rows = []
                    for b_name, b_df in beta_dict.items():
                        pm = permanova_test(b_df, meta_df[eff_beta_col], n_perm=199, strata=subj_series)
                        pm_rows.append({"metric": b_name, "group_col": eff_beta_col, **pm})
                    pd.DataFrame(pm_rows).to_csv(sdir / "permanova_results.tsv", sep="\t", index=False)
                    extra_meta["permanova"] = pm_rows

            # Two-part MaAsLin3-like multivariable association fitted STRICTLY on discovery counts!
            if meta_df is not None and (formula or contrast):
                overlap_c = _check_metadata_overlap(list(abund_df.columns), meta_df, formula, contrast)
                if len(overlap_c) >= 3:
                    asv_all, asv_sig = run_maaslin3_models(
                        disc_state_df,
                        meta_df,
                        formula=formula,
                        reference_levels=reference_levels,
                        normalization=maaslin_normalization,
                        transform=maaslin_transform,
                        max_qval=max_qval,
                    )
                    asv_all.to_csv(sdir / "maaslin3_all.tsv", sep="\t", index=False)
                    asv_sig.to_csv(sdir / "maaslin3_significant.tsv", sep="\t", index=False)
                    assoc_df = asv_all

                    if agglom_rank:
                        rank_mat = agglomerate_by_rank(disc_state_df, tax_df, agglom_rank)
                        rk_all, rk_sig = run_maaslin3_models(
                            rank_mat,
                            meta_df,
                            formula=formula,
                            reference_levels=reference_levels,
                            normalization=maaslin_normalization,
                            transform=maaslin_transform,
                            max_qval=max_qval,
                        )
                        rk_all.to_csv(sdir / "maaslin3_taxrank_all.tsv", sep="\t", index=False)
                        rk_sig.to_csv(sdir / "maaslin3_taxrank_significant.tsv", sep="\t", index=False)
                        assoc_df = rk_all

        # ===================================================================
        # MODE 2: SHOTGUN METAGENOMICS
        # ===================================================================
        elif eff_mode == "shotgun":
            if not samples:
                raise ValueError("Shotgun mode requires at least one FASTQ sample")

            if not host_fasta and host_ncbi_accession and str(host_ncbi_accession).strip():
                from ..ncbi_ref import fetch_ncbi_assembly

                fetched_host = fetch_ncbi_assembly(
                    str(host_ncbi_accession).strip(),
                    work_dir / "ncbi_host",
                    need_annotation=False,
                )
                host_fasta = Path(fetched_host["fasta"])
                if not host_dbkey:
                    host_dbkey = str(fetched_host.get("accession") or host_ncbi_accession).strip()

            all_sids = [s.sample_id for s in samples]
            disc_sids, hold_sids, holdout_kind = _partition_cohort_sample_ids(
                all_sids,
                meta_df,
                enable_bio_holdout=enable_bio_holdout,
                formula=formula,
                contrast=contrast,
                beta_group_col=beta_group_col,
                neg_control_col=neg_control_col,
                pos_control_col=pos_control_col,
                batch_col=batch_col,
                warnings_out=warnings_list,
            )
            disc_sample_ids = list(disc_sids)
            hold_sid_set = set(hold_sids)
            if holdout_kind == "biological_sample" and hold_sid_set:
                holdout_sample_ids = list(hold_sids)
                raw_disc_samples = [s for s in samples if s.sample_id not in hold_sid_set]
                raw_hold_samples = [s for s in samples if s.sample_id in hold_sid_set]
                do_tech_split = False
            else:
                holdout_kind = "technical_split"
                raw_disc_samples = list(samples)
                raw_hold_samples = []
                do_tech_split = len(samples) >= 2

            if quant_route == "logan_unitigs":
                clean_disc, qc_disc_df, host_lbl = deplete_host_cohort(
                    raw_disc_samples,
                    work_dir / "host_clean_logan_disc",
                    host_fasta=Path(host_fasta) if host_fasta else None,
                    host_dbkey=host_dbkey,
                    min_len=31,
                    min_mean_q=0.0,
                )
                if raw_hold_samples:
                    clean_hold, qc_hold_df, _ = deplete_host_cohort(
                        raw_hold_samples,
                        work_dir / "host_clean_logan_hold",
                        host_fasta=Path(host_fasta) if host_fasta else None,
                        host_dbkey=host_dbkey,
                        min_len=31,
                        min_mean_q=0.0,
                    )
                    host_qc_df = pd.concat([qc_disc_df, qc_hold_df], ignore_index=True)
                else:
                    clean_hold = []
                    host_qc_df = qc_disc_df.copy()

                if not host_qc_df.empty:
                    host_qc_df["quantification_route"] = "logan_unitigs"
                    host_qc_df["logan_compressed_bytes"] = [
                        int(logan_telemetry.get(str(sid_v), {}).get("logan_compressed_bytes", 0))
                        for sid_v in host_qc_df["sample_id"]
                    ]
                    host_qc_df["est_equiv_reads"] = [
                        int(logan_telemetry.get(str(sid_v), {}).get("est_equiv_reads", 0))
                        for sid_v in host_qc_df["sample_id"]
                    ]
                host_qc_df.to_csv(sdir / "host_qc_stats.tsv", sep="\t", index=False)
                extra_meta["host_qc"] = host_qc_df.to_dict(orient="records")
                extra_meta["host_reference"] = host_lbl
                extra_meta["logan_telemetry"] = logan_telemetry

                if out_host_depleted_dir:
                    hd_dir = Path(out_host_depleted_dir)
                    hd_dir.mkdir(parents=True, exist_ok=True)
                    for ch_s in clean_disc + clean_hold:
                        sid_clean = sanitize_identifier(ch_s.sample_id)
                        dst1 = hd_dir / f"{sid_clean}.fastqsanger.gz"
                        if ch_s.r1.is_file():
                            shutil.copy2(ch_s.r1, dst1)

                abund_df, reads_logan_disc, sylph_long_df, db_tier_label = profile_shotgun_taxonomy(
                    clean_disc,
                    work_dir / "shotgun_tax_logan_disc",
                    explicit_db=taxonomy_db,
                    loc_key=taxonomy_loc_key,
                    threads=threads,
                    warnings_out=warnings_list,
                )
                stop_reason = "logan_unitigs_complete"
                waves_executed = 1
                pct_streamed = 100.0
                logan_pre_split_hold: pd.DataFrame | None = None
                if holdout_kind == "technical_split" and do_tech_split and not reads_logan_disc.empty:
                    reads_disc, logan_pre_split_hold = _split_precomputed_counts_holdout(reads_logan_disc)
                else:
                    reads_disc = reads_logan_disc
            else:
                logan_pre_split_hold = None
                disc_streamers = [
                    _SampleWaveStreamState(
                        s,
                        work_dir / "wave_sh_disc",
                        idx,
                        split_technical_holdout=do_tech_split,
                        holdout_per_mille=100,
                        seed=42,
                    )
                    for idx, s in enumerate(raw_disc_samples)
                ]
                hold_streamers = [
                    _SampleWaveStreamState(
                        s,
                        work_dir / "wave_sh_hold",
                        idx,
                        split_technical_holdout=False,
                        seed=1042,
                    )
                    for idx, s in enumerate(raw_hold_samples)
                ]

                cum_clean_dir = work_dir / "host_clean_disc"
                cum_clean_dir.mkdir(parents=True, exist_ok=True)
                clean_disc = [
                    SampleReadInput(
                        sample_id=s_d.sample_id,
                        r1=cum_clean_dir / f"{idx_d}_{sanitize_identifier(s_d.sample_id)}_clean_R1.fastq.gz",
                        r2=(cum_clean_dir / f"{idx_d}_{sanitize_identifier(s_d.sample_id)}_clean_R2.fastq.gz") if s_d.r2 is not None else None,
                        long_read=s_d.long_read,
                        group=s_d.group,
                    )
                    for idx_d, s_d in enumerate(raw_disc_samples)
                ]
                for cd_s in clean_disc:
                    cd_s.r1.write_bytes(b"")
                    if cd_s.r2 is not None:
                        cd_s.r2.write_bytes(b"")
                clean_disc_by_sid = {cd_s.sample_id: cd_s for cd_s in clean_disc}

                empty_gz = gzip.compress(b"")

                def _is_nonempty_gz_part(p: Path) -> bool:
                    if not p.is_file():
                        return False
                    sz = p.stat().st_size
                    if sz == 0:
                        return False
                    if sz > max(64, len(empty_gz)):
                        return True
                    with open(p, "rb") as fh_chk:
                        head = fh_chk.read(64)
                    return bool(head) and head != empty_gz

                sh_probe_ref = resolve_shotgun_sketch_db(taxonomy_db, taxonomy_loc_key)
                use_incremental_markers = bool(
                    sh_probe_ref.path.is_file() and sh_probe_ref.path.suffix not in (".syldb", ".sylsp")
                )
                sh_marker_state: dict[str, Any] | None = {} if use_incremental_markers else None
                empty_wave_r1 = cum_clean_dir / "_empty_wave_delta.fastq.gz"
                empty_wave_r1.write_bytes(b"")

                def _deplete_and_append_wave(
                    target_frac: float, wtag: str
                ) -> tuple[float, pd.DataFrame | None, str, list[SampleReadInput], Path | None]:
                    delta_inputs: list[SampleReadInput] = []
                    for st in disc_streamers:
                        d_in, _ = st.advance_delta_to_fraction(target_frac, wtag)
                        if d_in is not None:
                            delta_inputs.append(d_in)
                    med_r = float(np.median([st.total_records for st in disc_streamers])) if disc_streamers else 0.0
                    if not delta_inputs:
                        aligned_empty = [
                            SampleReadInput(sample_id=s_d.sample_id, r1=empty_wave_r1, r2=None, group=s_d.group)
                            for s_d in raw_disc_samples
                        ]
                        return med_r, None, "bundled:phix_human_compact", aligned_empty, None
                    d_clean_dir = work_dir / f"host_clean_delta_{wtag}"
                    d_clean, d_qc_df, h_lbl = deplete_host_cohort(
                        delta_inputs,
                        d_clean_dir,
                        host_fasta=Path(host_fasta) if host_fasta else None,
                        host_dbkey=host_dbkey,
                    )
                    for d_in in delta_inputs:
                        d_in.r1.unlink(missing_ok=True)
                        if d_in.r2 is not None:
                            d_in.r2.unlink(missing_ok=True)
                    d_by_sid = {dc.sample_id: dc for dc in d_clean}
                    aligned_delta: list[SampleReadInput] = []
                    for s_d in raw_disc_samples:
                        dc = d_by_sid.get(s_d.sample_id)
                        if dc is not None and _is_nonempty_gz_part(dc.r1):
                            cum_t = clean_disc_by_sid[dc.sample_id]
                            with open(cum_t.r1, "ab") as fo1, open(dc.r1, "rb") as fi1:
                                shutil.copyfileobj(fi1, fo1)
                            if dc.r2 is not None and cum_t.r2 is not None and _is_nonempty_gz_part(dc.r2):
                                with open(cum_t.r2, "ab") as fo2, open(dc.r2, "rb") as fi2:
                                    shutil.copyfileobj(fi2, fo2)
                            aligned_delta.append(dc)
                        else:
                            aligned_delta.append(
                                SampleReadInput(sample_id=s_d.sample_id, r1=empty_wave_r1, r2=None, group=s_d.group)
                            )
                    return med_r, d_qc_df, h_lbl, aligned_delta, d_clean_dir

                def _accumulate_qc_df(acc_df: pd.DataFrame, delta_df: pd.DataFrame | None) -> pd.DataFrame:
                    if delta_df is None or delta_df.empty:
                        return acc_df
                    if acc_df.empty:
                        out_q = delta_df.copy()
                    else:
                        out_q = acc_df.set_index("sample_id")
                        add_q = delta_df.set_index("sample_id")
                        for c_sum in ("total_reads", "host_reads", "retained_reads", "total_bases", "retained_bases"):
                            for sid_q in add_q.index:
                                if sid_q in out_q.index:
                                    out_q.loc[sid_q, c_sum] = int(out_q.loc[sid_q, c_sum]) + int(add_q.loc[sid_q, c_sum])
                                else:
                                    out_q.loc[sid_q] = add_q.loc[sid_q]
                        out_q = out_q.reset_index()
                    out_q["host_pct"] = (100.0 * out_q["host_reads"] / np.maximum(1, out_q["total_reads"])).round(4)
                    return out_q

                export_tail_clean_by_sid: dict[str, SampleReadInput] = {}
                try:
                    wave_schedule = [0.25 * cap_frac, 0.55 * cap_frac, 0.80 * cap_frac, 1.0 * cap_frac] if do_adaptive else [cap_frac]
                    wave_rows_sh: list[dict[str, Any]] = []
                    prev_sh_counts: pd.DataFrame | None = None
                    last_frac_used = cap_frac
                    qc_disc_df = pd.DataFrame()
                    host_lbl = "bundled:phix_human_compact"
                    reads_disc = pd.DataFrame()
                    sylph_long_df = pd.DataFrame()
                    w_sched_idx = 0
                    w_counter = 0

                    while w_sched_idx < len(wave_schedule):
                        w_frac = wave_schedule[w_sched_idx]
                        w_sched_idx += 1
                        w_counter += 1
                        med_reads, d_qc, host_lbl, d_samples_w, d_dir_w = _deplete_and_append_wave(w_frac, f"w{w_counter}")
                        qc_disc_df = _accumulate_qc_df(qc_disc_df, d_qc)

                        if w_counter == 1 and do_adaptive and len(wave_schedule) > 1 and med_reads < 11000.0:
                            if d_dir_w is not None:
                                shutil.rmtree(d_dir_w, ignore_errors=True)
                            med_reads, d_qc2, host_lbl, _d_samples2, d_dir2 = _deplete_and_append_wave(cap_frac, "w1_rest")
                            if d_dir2 is not None:
                                shutil.rmtree(d_dir2, ignore_errors=True)
                            qc_disc_df = _accumulate_qc_df(qc_disc_df, d_qc2)
                            last_frac_used = cap_frac
                            abund_df, reads_disc, sylph_long_df, db_tier_label = profile_shotgun_taxonomy(
                                clean_disc,
                                work_dir / "shotgun_tax_disc",
                                explicit_db=taxonomy_db,
                                loc_key=taxonomy_loc_key,
                                threads=threads,
                                warnings_out=warnings_list,
                            )
                            waves_executed = 1
                            stop_reason = "max_byte_fraction_cap" if cap_frac < 1.0 else "below_saturation_floor_full_stream"
                            break

                        last_frac_used = w_frac
                        try:
                            abund_df, reads_disc, sylph_long_df, db_tier_label = profile_shotgun_taxonomy(
                                d_samples_w if sh_marker_state is not None else clean_disc,
                                work_dir / f"shotgun_tax_disc_w{w_counter}",
                                explicit_db=taxonomy_db,
                                loc_key=taxonomy_loc_key,
                                threads=threads,
                                marker_state=sh_marker_state,
                                warnings_out=warnings_list,
                            )
                        finally:
                            if d_dir_w is not None:
                                shutil.rmtree(d_dir_w, ignore_errors=True)
                        tot_b = sum(st.total_file_bytes for st in disc_streamers)
                        cons_b = sum(st.bytes_consumed for st in disc_streamers)
                        pct_now = (100.0 * cons_b / float(tot_b)) if tot_b > 0 else 100.0
                        real_w = [c for c in reads_disc.index if c != "Unclassified"]
                        eval_mat = reads_disc.loc[real_w] if real_w else reads_disc
                        div_m = _compute_wave_divergence_metrics(prev_sh_counts, eval_mat, None, min_reads_for_gt=200)
                        wave_rows_sh.append(
                            {
                                "wave": w_counter,
                                "target_fraction": round(w_frac, 4),
                                "pct_streamed": round(pct_now, 2),
                                "median_reads": int(round(med_reads)),
                                "max_good_turing_unseen": round(div_m["max_gt"], 6),
                                "mean_bray_curtis": round(div_m["mean_bc"], 6),
                                "max_bray_curtis": round(div_m["max_bc"], 6),
                                "mean_jsd": round(div_m["mean_jsd"], 6),
                                "max_jsd": round(div_m["max_jsd"], 6),
                                "max_rel_richness_delta": round(div_m["max_rel_richness"], 6),
                            }
                        )
                        prev_sh_counts = eval_mat.copy()
                        waves_executed = w_counter

                        if (
                            do_adaptive
                            and w_counter == 1
                            and w_sched_idx < len(wave_schedule) - 1
                            and div_m["max_gt"] >= 0.03
                        ):
                            # High Wave-1 singleton tail: skip intermediate 55% and 80% reruns and jump to full cap_frac
                            w_sched_idx = len(wave_schedule) - 1
                            continue

                        if (
                            do_adaptive
                            and w_counter >= 2
                            and w_sched_idx < len(wave_schedule)
                            and div_m["max_gt"] < 0.005
                            and div_m["max_bc"] < 0.01
                            and div_m["max_jsd"] < 0.01
                            and div_m["max_rel_richness"] <= 0.05
                        ):
                            stop_reason = "converged_good_turing_and_composition"
                            break
                    else:
                        stop_reason = "max_byte_fraction_cap" if cap_frac < 1.0 else ("adaptive_stop_disabled" if not do_adaptive else "exhausted_stream")

                    for cd_s in clean_disc:
                        if cd_s.r1.stat().st_size == 0:
                            cd_s.r1.write_bytes(gzip.compress(b""))
                        if cd_s.r2 is not None and cd_s.r2.stat().st_size == 0:
                            cd_s.r2.write_bytes(gzip.compress(b""))

                    if qc_disc_df.empty:
                        qc_disc_df = pd.DataFrame(
                            [
                                {
                                    "sample_id": s_d.sample_id,
                                    "total_reads": 0,
                                    "host_reads": 0,
                                    "retained_reads": 0,
                                    "host_pct": 0.0,
                                    "total_bases": 0,
                                    "retained_bases": 0,
                                }
                                for s_d in raw_disc_samples
                            ]
                        )

                    if hold_streamers:
                        for hst in hold_streamers:
                            hst.advance_to_fraction(last_frac_used)
                        hold_wave_inputs = [hst.disc_input() for hst in hold_streamers]
                    elif do_tech_split:
                        hold_wave_inputs = [st.hold_input() for st in disc_streamers]
                    else:
                        hold_wave_inputs = []

                    all_streamers = disc_streamers + hold_streamers
                    tot_cohort_b = sum(st.total_file_bytes for st in all_streamers)
                    cons_cohort_b = sum(st.bytes_consumed for st in all_streamers)
                    pct_streamed = round((100.0 * cons_cohort_b / float(tot_cohort_b)) if tot_cohort_b > 0 else 100.0, 2)
                    if wave_rows_sh:
                        wave_df = pd.DataFrame(wave_rows_sh)
                        wave_df.to_csv(sdir / "wave_telemetry.tsv", sep="\t", index=False)
                        extra_meta["wave_telemetry"] = wave_rows_sh

                    if hold_wave_inputs:
                        clean_hold, qc_hold_df, _ = deplete_host_cohort(
                            hold_wave_inputs,
                            work_dir / "host_clean_hold",
                            host_fasta=Path(host_fasta) if host_fasta else None,
                            host_dbkey=host_dbkey,
                        )
                        if holdout_kind == "biological_sample":
                            host_qc_df = pd.concat([qc_disc_df, qc_hold_df], ignore_index=True)
                        else:
                            host_qc_df = qc_disc_df.copy()
                            for c_sum in ("total_reads", "host_reads", "retained_reads", "total_bases", "retained_bases"):
                                host_qc_df[c_sum] = qc_disc_df[c_sum].to_numpy(dtype=np.int64) + qc_hold_df[c_sum].to_numpy(dtype=np.int64)
                            host_qc_df["host_pct"] = (100.0 * host_qc_df["host_reads"] / np.maximum(1, host_qc_df["total_reads"])).round(4)
                    else:
                        clean_hold = []
                        host_qc_df = qc_disc_df

                    # When out_host_depleted_dir is requested, drain and host-deplete 100% of any remaining unread tail
                    if out_host_depleted_dir:
                        tail_inputs: list[SampleReadInput] = []
                        for st in all_streamers:
                            if not st.eof:
                                st.split_technical_holdout = False
                                t_in, _ = st.advance_delta_to_fraction(1.0, "export_tail")
                                if t_in is not None:
                                    tail_inputs.append(t_in)
                        if tail_inputs:
                            t_clean_list, t_qc_df, _ = deplete_host_cohort(
                                tail_inputs,
                                work_dir / "host_clean_export_tail",
                                host_fasta=Path(host_fasta) if host_fasta else None,
                                host_dbkey=host_dbkey,
                            )
                            host_qc_df = _accumulate_qc_df(host_qc_df, t_qc_df)
                            for t_in in tail_inputs:
                                t_in.r1.unlink(missing_ok=True)
                                if t_in.r2 is not None:
                                    t_in.r2.unlink(missing_ok=True)
                            for tc in t_clean_list:
                                export_tail_clean_by_sid[tc.sample_id] = tc
                        extra_meta["host_depleted_export_pct"] = 100.0
                finally:
                    for st in disc_streamers + hold_streamers:
                        st.close()
                        st.unlink_wave_files()
                    empty_wave_r1.unlink(missing_ok=True)

                host_qc_df.to_csv(sdir / "host_qc_stats.tsv", sep="\t", index=False)
                extra_meta["host_qc"] = host_qc_df.to_dict(orient="records")
                extra_meta["host_reference"] = host_lbl

                if out_host_depleted_dir:
                    hd_dir = Path(out_host_depleted_dir)
                    hd_dir.mkdir(parents=True, exist_ok=True)
                    r1_parts_by_sid: dict[str, list[Path]] = {}
                    r2_parts_by_sid: dict[str, list[Path]] = {}
                    for idx_d, s_d in enumerate(raw_disc_samples):
                        p1_d = work_dir / "host_clean_disc" / f"{idx_d}_{sanitize_identifier(s_d.sample_id)}_clean_R1.fastq.gz"
                        p2_d = work_dir / "host_clean_disc" / f"{idx_d}_{sanitize_identifier(s_d.sample_id)}_clean_R2.fastq.gz"
                        if p1_d.is_file():
                            r1_parts_by_sid.setdefault(s_d.sample_id, []).append(p1_d)
                        if p2_d.is_file():
                            r2_parts_by_sid.setdefault(s_d.sample_id, []).append(p2_d)
                    for ch_s in clean_hold:
                        if ch_s.r1.is_file():
                            r1_parts_by_sid.setdefault(ch_s.sample_id, []).append(ch_s.r1)
                        if ch_s.r2 is not None and ch_s.r2.is_file():
                            r2_parts_by_sid.setdefault(ch_s.sample_id, []).append(ch_s.r2)
                    for sid_t, tc_s in export_tail_clean_by_sid.items():
                        if tc_s.r1.is_file():
                            r1_parts_by_sid.setdefault(sid_t, []).append(tc_s.r1)
                        if tc_s.r2 is not None and tc_s.r2.is_file():
                            r2_parts_by_sid.setdefault(sid_t, []).append(tc_s.r2)

                    for s_orig in samples:
                        sid_clean = sanitize_identifier(s_orig.sample_id)
                        if s_orig.r2 is not None:
                            dst1 = hd_dir / f"{sid_clean}_R1.fastqsanger.gz"
                            dst2 = hd_dir / f"{sid_clean}_R2.fastqsanger.gz"
                            with open(dst1, "wb") as fo1:
                                for src_p in r1_parts_by_sid.get(s_orig.sample_id, ()):
                                    if _is_nonempty_gz_part(src_p):
                                        with open(src_p, "rb") as fi1:
                                            shutil.copyfileobj(fi1, fo1)
                                if dst1.stat().st_size == 0:
                                    fo1.write(empty_gz)
                            with open(dst2, "wb") as fo2:
                                for src_p in r2_parts_by_sid.get(s_orig.sample_id, ()):
                                    if _is_nonempty_gz_part(src_p):
                                        with open(src_p, "rb") as fi2:
                                            shutil.copyfileobj(fi2, fo2)
                                if dst2.stat().st_size == 0:
                                    fo2.write(empty_gz)
                        else:
                            dst1 = hd_dir / f"{sid_clean}.fastqsanger.gz"
                            with open(dst1, "wb") as fo1:
                                for src_p in r1_parts_by_sid.get(s_orig.sample_id, ()):
                                    if _is_nonempty_gz_part(src_p):
                                        with open(src_p, "rb") as fi1:
                                            shutil.copyfileobj(fi1, fo1)
                                if dst1.stat().st_size == 0:
                                    fo1.write(empty_gz)

            if logan_pre_split_hold is not None:
                reads_hold = logan_pre_split_hold
            elif clean_hold:
                abund_hold_df, reads_hold, _, _ = profile_shotgun_taxonomy(
                    clean_hold,
                    work_dir / "shotgun_tax_hold",
                    explicit_db=taxonomy_db,
                    loc_key=taxonomy_loc_key,
                    threads=threads,
                    warnings_out=warnings_list,
                )
                if holdout_kind == "biological_sample":
                    union_clades = sorted(set(abund_df.index) | set(abund_hold_df.index))
                    ordered_sh_sids = [s.sample_id for s in samples if s.sample_id in set(abund_df.columns) | set(abund_hold_df.columns)]
                    abund_df = (
                        pd.concat(
                            [abund_df.reindex(index=union_clades, fill_value=0.0), abund_hold_df.reindex(index=union_clades, fill_value=0.0)],
                            axis=1,
                        )
                        .reindex(columns=ordered_sh_sids, fill_value=0.0)
                    )
            elif holdout_kind == "biological_sample":
                reads_hold = pd.DataFrame(0, index=reads_disc.index, columns=hold_sids, dtype=int)
            else:
                reads_hold = pd.DataFrame(0, index=reads_disc.index, columns=reads_disc.columns, dtype=int)

            sylph_long_df.to_csv(sdir / "shotgun_taxonomy_long.tsv", sep="\t", index=False)
            tax_df = pd.DataFrame({"clade_name": list(abund_df.index)}, index=abund_df.index)

            real_clades = [c for c in sorted(set(reads_disc.index) | set(reads_hold.index)) if c != "Unclassified"]
            if real_clades:
                disc_state_df = reads_disc.reindex(index=real_clades, fill_value=0).astype(int)
                hold_state_df = reads_hold.reindex(index=real_clades, fill_value=0).astype(int)
            else:
                disc_state_df = reads_disc.astype(int)
                hold_state_df = reads_hold.reindex(index=reads_disc.index, fill_value=0).astype(int)

            disc_state_df, hold_state_df, abund_df = _apply_decontam_and_batch(
                disc_state_df,
                hold_state_df,
                abund_df,
                meta_df,
                sdir,
                neg_control_col=neg_control_col,
                pos_control_col=pos_control_col,
                decontam_threshold=decontam_threshold,
                batch_col=batch_col,
                formula=formula,
                is_proportional_abund=True,
            )

            if holdout_kind == "biological_sample" and not hold_state_df.empty:
                ordered_bio_sids = [s.sample_id for s in samples if s.sample_id in set(disc_state_df.columns) | set(hold_state_df.columns)]
                full_state_df = pd.concat([disc_state_df, hold_state_df], axis=1).reindex(columns=ordered_bio_sids, fill_value=0).astype(int)
            else:
                full_state_df = disc_state_df.add(hold_state_df, fill_value=0).astype(int)

            all_clean_bio = clean_disc + (clean_hold if holdout_kind == "biological_sample" else [])
            pathway_df, genefam_df = profile_shotgun_pathways(all_clean_bio, work_dir / "shotgun_pathways")
            pathway_df.to_csv(sdir / "marker_gene_category_cpm.tsv", sep="\t", index=False)
            pathway_df.to_csv(sdir / "pathway_abundance.tsv", sep="\t", index=False)
            genefam_df.to_csv(sdir / "genefamily_abundance.tsv", sep="\t", index=False)

            amr_df = profile_amr_and_vf(
                all_clean_bio,
                work_dir / "amr_vf",
                explicit_amr_fa=amr_db,
                min_identity=amr_min_identity,
            )

            if run_strain_sharing and len(clean_disc) >= 2:
                strain_df, snv_stats_df = detect_shared_strains(
                    clean_disc,
                    work_dir / "samestr_disc",
                    min_overlap_bp=min_strain_overlap,
                    min_similarity=min_strain_similarity,
                    threads=threads,
                )
                strain_df.to_csv(sdir / "strain_events.tsv", sep="\t", index=False)
                snv_stats_df.to_csv(sdir / "strain_snv_stats.tsv", sep="\t", index=False)
                if len(clean_hold) >= 2:
                    strain_hold_df, _ = detect_shared_strains(
                        clean_hold,
                        work_dir / "samestr_hold",
                        min_overlap_bp=min_strain_overlap,
                        min_similarity=min_strain_similarity,
                        threads=threads,
                    )

            if resolved_subj_col:
                extra_meta["subject_col"] = resolved_subj_col
            if full_state_df.shape[1] >= 1 and full_state_df.to_numpy(dtype=float).sum() > 0:
                div_res = compute_diversity_suite(full_state_df, sampling_depth=sampling_depth)
                alpha_df = div_res["alpha"]
                beta_dict = div_res["beta"]
                if div_res.get("rarefaction_depth") is not None:
                    extra_meta["rarefaction_depth"] = div_res["rarefaction_depth"]
                if div_res.get("dropped_samples"):
                    extra_meta["rarefaction_dropped_samples"] = list(div_res["dropped_samples"])
                    warnings_list.append(
                        f"Rarefaction at depth {div_res['rarefaction_depth']} excluded low-depth sample(s): "
                        + ", ".join(div_res["dropped_samples"][:10])
                    )
                eff_beta_col = _resolve_beta_group_col(
                    meta_df, beta_group_col, contrast, formula, resolved_subj_col, batch_col
                )
                if eff_beta_col and meta_df is not None and eff_beta_col in meta_df.columns:
                    pm_rows = []
                    for b_name, b_df in beta_dict.items():
                        pm = permanova_test(b_df, meta_df[eff_beta_col], n_perm=199, strata=subj_series)
                        pm_rows.append({"metric": b_name, "group_col": eff_beta_col, **pm})
                    pd.DataFrame(pm_rows).to_csv(sdir / "permanova_results.tsv", sep="\t", index=False)
                    extra_meta["permanova"] = pm_rows
                if meta_df is not None and (formula or contrast):
                    overlap_c = _check_metadata_overlap(list(full_state_df.columns), meta_df, formula, contrast)
                    if len(overlap_c) >= 3:
                        assoc_df, _ = run_maaslin3_models(
                            disc_state_df,
                            meta_df,
                            formula=formula,
                            reference_levels=reference_levels,
                            normalization=maaslin_normalization,
                            transform=maaslin_transform,
                            max_qval=max_qval,
                        )
            elif meta_df is not None and (formula or contrast):
                _check_metadata_overlap(list(abund_df.columns), meta_df, formula, contrast)

        # ===================================================================
        # MODE 3: METAGENOME-ASSEMBLED GENOMES (MAG)
        # ===================================================================
        elif eff_mode == "mag":
            asm_map: dict[str, Path] = {}
            if assemblies:
                raw_aids = [
                    clean_sample_id(assembly_ids[idx], strip_mate_suffix=False)
                    if (assembly_ids and idx < len(assembly_ids))
                    else clean_sample_id(str(ap), strip_mate_suffix=False)
                    for idx, ap in enumerate(assemblies)
                ]
                for aid, ap in zip(deduplicate_identifiers(raw_aids), assemblies):
                    asm_map[aid] = Path(ap)

            lr_map: dict[str, Path] = {}
            if long_reads:
                raw_lids = [
                    clean_sample_id(long_read_ids[idx], strip_mate_suffix=False)
                    if (long_read_ids and idx < len(long_read_ids))
                    else clean_sample_id(str(lp), strip_mate_suffix=False)
                    for idx, lp in enumerate(long_reads)
                ]
                for lid, lp in zip(deduplicate_identifiers(raw_lids), long_reads):
                    lr_map[lid] = Path(lp)

            # Assembly-only annotation / taxonomy fast-path when no reads are passed
            if asm_map and not samples:
                stop_reason = "assemblies_only"
                tax_df = classify_mags_gtdb_ncbi(asm_map, work_dir / "mag_tax", loc_key=taxonomy_loc_key, threads=threads)
                ann_res = annotate_mag_and_gene_catalog(
                    asm_map,
                    work_dir / "mag_ann",
                    amr_db=amr_db,
                    cluster_catalog=build_gene_catalog,
                    threads=threads,
                )
                mag_df = ann_res["mag_annotation_df"].merge(tax_df, left_on="genome", right_on="user_genome", how="left")
                amr_df = ann_res["amr_vf_df"]
                ann_res["plasmid_df"].to_csv(sdir / "plasmidfinder_summary.tsv", sep="\t", index=False)
                amr_df.to_csv(sdir / "amr_vf_summary.tsv", sep="\t", index=False)
                tax_df.to_csv(sdir / "gtdb_ncbi_summary.tsv", sep="\t", index=False)
                abund_df = pd.DataFrame({"assembly_bp": [int(r) for r in mag_df["length_bp"]]}, index=mag_df["genome"])
                if build_gene_catalog or out_gene_catalog:
                    shutil.copy2(ann_res["rep_cds_fasta"], sdir / "nonredundant_genes_95.fna")
                    if out_gene_catalog:
                        Path(out_gene_catalog).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(ann_res["rep_cds_fasta"], out_gene_catalog)
                if out_mags_dir:
                    md_dir = Path(out_mags_dir)
                    md_dir.mkdir(parents=True, exist_ok=True)
                    for aid, a_fa in sorted(asm_map.items()):
                        dst_fa = md_dir / f"{sanitize_identifier(aid)}.fasta"
                        with open_text_any(a_fa) as fi, open(dst_fa, "w", encoding="utf-8") as fo:
                            shutil.copyfileobj(fi, fo)
            else:
                all_sids = [s.sample_id for s in samples]
                disc_sids, hold_sids, holdout_kind = _partition_cohort_sample_ids(
                    all_sids,
                    meta_df,
                    enable_bio_holdout=enable_bio_holdout,
                    formula=formula,
                    contrast=contrast,
                    beta_group_col=beta_group_col,
                    group_col=group_col,
                    neg_control_col=neg_control_col,
                    pos_control_col=pos_control_col,
                    batch_col=batch_col,
                    warnings_out=warnings_list,
                )
                disc_sample_ids = list(disc_sids)
                hold_sid_set = set(hold_sids)
                if holdout_kind == "biological_sample" and hold_sid_set:
                    holdout_sample_ids = list(hold_sids)
                    disc_samples = [s for s in samples if s.sample_id not in hold_sid_set]
                    hold_samples = [s for s in samples if s.sample_id in hold_sid_set]
                elif len(samples) >= 2:
                    holdout_kind = "technical_split"
                    disc_samples, hold_samples = _split_fastq_cohort_holdout(samples, work_dir / "split_mag")
                else:
                    holdout_kind = "technical_split"
                    disc_samples = samples
                    hold_samples = []

                units: dict[str, list[SampleReadInput]] = {}
                if group_col and meta_df is not None and group_col in meta_df.columns:
                    for s in disc_samples:
                        raw_g = str(meta_df.loc[s.sample_id, group_col]) if s.sample_id in meta_df.index else s.sample_id
                        gval = sanitize_identifier(raw_g, default=s.sample_id)
                        units.setdefault(gval, []).append(s)
                elif asm_map and len(asm_map) == 1 and len(disc_samples) > 1 and next(iter(asm_map.keys())) not in {s.sample_id for s in disc_samples}:
                    only_u = next(iter(asm_map.keys()))
                    units[only_u] = list(disc_samples)
                else:
                    for s in disc_samples:
                        units.setdefault(s.sample_id, []).append(s)

                built_assemblies: dict[str, Path] = {}
                quast_rows: list[dict[str, Any]] = []
                jgi_by_unit: dict[str, pd.DataFrame] = {}
                all_refined_mags: dict[str, Path] = {}
                mag_qual_rows: list[pd.DataFrame] = []
                mag_scores: dict[str, float] = {}

                for uid, u_samples in units.items():
                    safe_uid = sanitize_identifier(uid, default="unit")
                    cust_fa = asm_map.get(uid) or asm_map.get(safe_uid)
                    lr_fa = lr_map.get(uid) or lr_map.get(safe_uid) or (lr_map.get(u_samples[0].sample_id) if len(u_samples) == 1 else None)
                    asm_fa, q_metrics = assemble_metagenome_unit(
                        safe_uid,
                        u_samples,
                        work_dir / "assemblies",
                        assembler="custom" if cust_fa else assembler,
                        custom_fasta=cust_fa,
                        nanopore_fastq=lr_fa,
                        min_contig_len=min_contig_len,
                        threads=threads,
                    )
                    built_assemblies[safe_uid] = asm_fa
                    quast_rows.append(q_metrics)
                    shutil.copy2(asm_fa, sdir / f"{safe_uid}.final_contigs.fasta")

                    depth_samples = disc_samples if binning_strategy in ("multi", "both") and len(disc_samples) > 1 else u_samples
                    jgi_tsv = sdir / f"{safe_uid}.jgi_depth.tsv"
                    jgi_df, _, _ = stream_jgi_depth_matrix(
                        asm_fa, depth_samples, jgi_tsv, work_dir / f"depth_{safe_uid}", threads=threads
                    )
                    jgi_by_unit[safe_uid] = jgi_df

                    if binning_strategy == "both":
                        jgi_single_tsv = sdir / f"{safe_uid}.jgi_single_depth.tsv"
                        u_bcols = [f"{s.sample_id}.bam" for s in u_samples if f"{s.sample_id}.bam" in jgi_df.columns]
                        u_vcols = [f"{s.sample_id}.bam-var" for s in u_samples if f"{s.sample_id}.bam-var" in jgi_df.columns]
                        sing_df = jgi_df[["contigName", "contigLen"]].copy()
                        sing_mean = jgi_df[u_bcols].sum(axis=1).round(6) if u_bcols else jgi_df["totalAvgDepth"]
                        sing_var = jgi_df[u_vcols].mean(axis=1).round(6) if u_vcols else 0.0
                        sing_df["totalAvgDepth"] = sing_mean
                        sing_df[f"{safe_uid}.bam"] = sing_mean
                        sing_df[f"{safe_uid}.bam-var"] = sing_var
                        sing_df.to_csv(jgi_single_tsv, sep="\t", index=False)

                    bin_res = ensemble_bin_and_refine(
                        safe_uid,
                        asm_fa,
                        jgi_tsv,
                        work_dir / f"bins_{safe_uid}",
                        min_contig_len=max(500, min_contig_len),
                        min_completeness=min_mag_completeness,
                        max_contamination=max_mag_contamination,
                        contamination_weight=contamination_weight,
                        threads=threads,
                    )
                    bin_res["contigs2bin_df"].to_csv(sdir / f"{safe_uid}.contigs2bin.tsv", sep="\t", index=False, header=False)
                    bin_res["input_quality_df"].to_csv(sdir / f"{safe_uid}.input_bins_quality.tsv", sep="\t", index=False)
                    if not bin_res["refined_quality_df"].empty:
                        mag_qual_rows.append(bin_res["refined_quality_df"])
                        for row in bin_res["refined_quality_df"].itertuples(index=False):
                            g_key = f"{safe_uid}:{row.bin_id}"
                            all_refined_mags[g_key] = bin_res["refined_bins"][row.bin_id]
                            mag_scores[g_key] = float(row.score)

                    if biobox_path and Path(biobox_path).is_file():
                        from .mag import _read_fasta_dict

                        amber_res = evaluate_amber_biobox(
                            Path(biobox_path), _read_fasta_dict(asm_fa), bin_res["binner_sets"], bin_res["refined_bins"]
                        )
                        amber_res["summary"].to_csv(sdir / "amber_summary.tsv", sep="\t", index=False)
                        amber_res["bin_metrics"].to_csv(sdir / "amber_bin_metrics.tsv", sep="\t", index=False)
                        amber_res["genome_metrics"].to_csv(sdir / "amber_genome_metrics.tsv", sep="\t", index=False)

                quast_df = pd.DataFrame(quast_rows)
                quast_df.to_csv(sdir / "quast_summary.tsv", sep="\t", index=False)

                if mag_qual_rows:
                    mag_df = pd.concat(mag_qual_rows, ignore_index=True)
                    mag_df["genome"] = mag_df["unit_id"].astype(str) + ":" + mag_df["bin_id"].astype(str)
                    derep_df = dereplicate_mags_skani(
                        all_refined_mags, work_dir / "skani", ani_threshold=ani_threshold, quality_scores=mag_scores, threads=threads
                    )
                    derep_df.to_csv(sdir / "cluster_assignment.tsv", sep="\t", index=False)
                    mag_df = mag_df.merge(derep_df[["genome", "primary_cluster", "is_representative"]], on="genome", how="left")

                    rep_mags = {
                        r.genome: all_refined_mags[r.genome]
                        for r in derep_df.itertuples(index=False)
                        if r.is_representative and r.genome in all_refined_mags
                    }
                    if not rep_mags:
                        rep_mags = all_refined_mags

                    # Competitive cross-sample read mapping against the dereplicated representative MAG catalog!
                    rep_catalog_fa = work_dir / "rep_mags_catalog.fa"
                    seen_cat_contigs: set[str] = set()
                    with open(rep_catalog_fa, "w", encoding="utf-8") as fo:
                        for gname, gfa in sorted(rep_mags.items()):
                            safe_g = sanitize_identifier(gname.replace(":", "__"))
                            with open(gfa, "r", encoding="utf-8") as fi:
                                for ln in fi:
                                    if ln.startswith(">"):
                                        cid_raw = ln[1:].strip().split()[0]
                                        if cid_raw in seen_cat_contigs:
                                            cid_raw = f"{safe_g}__{cid_raw}"
                                        seen_cat_contigs.add(cid_raw)
                                        fo.write(f">{cid_raw}\n")
                                    else:
                                        fo.write(ln)

                    rep_disc_jgi_df, rep_disc_m, rep_disc_t = stream_jgi_depth_matrix(
                        rep_catalog_fa,
                        disc_samples,
                        sdir / "rep_mags.jgi_depth.tsv",
                        work_dir / "depth_rep_disc",
                        threads=threads,
                    )
                    coverm_df, mag_counts_disc = compute_coverm_relative_abundance(
                        rep_mags, {"rep_catalog": rep_disc_jgi_df}, rep_disc_t, rep_disc_m
                    )
                    coverm_df.to_csv(sdir / "coverm_abundance.tsv", sep="\t", index=False)
                    abund_df = coverm_df.set_index("Genome")
                    disc_state_df = mag_counts_disc

                    if hold_samples and rep_mags:
                        hold_jgi_df, hold_m_reads, hold_t_reads = stream_jgi_depth_matrix(
                            rep_catalog_fa, hold_samples, work_dir / "hold_jgi.tsv", work_dir / "depth_hold", threads=threads
                        )
                        hold_coverm_df, hold_state_df = compute_coverm_relative_abundance(
                            rep_mags, {"rep_catalog": hold_jgi_df}, hold_t_reads, hold_m_reads
                        )
                        if holdout_kind == "biological_sample":
                            hold_abund_part = hold_coverm_df.set_index("Genome")
                            ordered_mag_sids = [s.sample_id for s in samples if s.sample_id in set(abund_df.columns) | set(hold_abund_part.columns)]
                            abund_df = pd.concat([abund_df, hold_abund_part], axis=1).reindex(columns=ordered_mag_sids, fill_value=0.0)
                    elif holdout_kind == "biological_sample":
                        hold_state_df = pd.DataFrame(0, index=disc_state_df.index, columns=hold_sids, dtype=int)
                    else:
                        hold_state_df = pd.DataFrame(0, index=disc_state_df.index, columns=disc_state_df.columns, dtype=int)

                    if holdout_kind == "biological_sample" and not hold_state_df.empty:
                        ordered_mag_sids = [s.sample_id for s in samples if s.sample_id in set(disc_state_df.columns) | set(hold_state_df.columns)]
                        full_state_df = pd.concat([disc_state_df, hold_state_df], axis=1).reindex(columns=ordered_mag_sids, fill_value=0).astype(int)
                    else:
                        full_state_df = disc_state_df.add(hold_state_df, fill_value=0).astype(int)

                    if meta_df is not None and (formula or contrast) and not disc_state_df.empty:
                        overlap_c = _check_metadata_overlap(list(full_state_df.columns), meta_df, formula, contrast)
                        if len(overlap_c) >= 3:
                            assoc_df, _ = run_maaslin3_models(
                                disc_state_df,
                                meta_df,
                                formula=formula,
                                reference_levels=reference_levels,
                                normalization=maaslin_normalization,
                                transform=maaslin_transform,
                                max_qval=max_qval,
                            )

                    tax_df = classify_mags_gtdb_ncbi(rep_mags, work_dir / "mag_tax", loc_key=taxonomy_loc_key, threads=threads)
                    tax_df.to_csv(sdir / "gtdb_ncbi_summary.tsv", sep="\t", index=False)
                    mag_df = mag_df.merge(
                        tax_df[["user_genome", "gtdb_taxonomy", "ncbi_taxid", "fastani_ani"]],
                        left_on="genome",
                        right_on="user_genome",
                        how="left",
                    )
                    if out_mags_dir:
                        md_dir = Path(out_mags_dir)
                        md_dir.mkdir(parents=True, exist_ok=True)
                        for g_key, g_fa in sorted(all_refined_mags.items()):
                            shutil.copy2(g_fa, md_dir / f"{sanitize_identifier(g_key.replace(':', '_'))}.fasta")

                if (build_gene_catalog or out_gene_catalog or amr_db or out_amr) and built_assemblies:
                    cat_res = annotate_mag_and_gene_catalog(
                        built_assemblies,
                        work_dir / "gene_cat",
                        amr_db=amr_db,
                        cluster_catalog=bool(build_gene_catalog or out_gene_catalog),
                        threads=threads,
                    )
                    amr_df = cat_res["amr_vf_df"]
                    amr_df.to_csv(sdir / "amr_vf_summary.tsv", sep="\t", index=False)
                    extra_meta["gene_catalog"] = {
                        "total_predicted_cds": cat_res["total_predicted_cds"],
                        "nonredundant_genes_95": cat_res["nonredundant_genes_95"],
                    }
                    if build_gene_catalog or out_gene_catalog:
                        shutil.copy2(cat_res["rep_cds_fasta"], sdir / "nonredundant_genes_95.fna")
                        if out_gene_catalog:
                            Path(out_gene_catalog).parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(cat_res["rep_cds_fasta"], out_gene_catalog)

        # ===================================================================
        # Persist Parquet State Bundle (Strictly Real Counts, Zero unmapped, Genuine Holdout)
        # ===================================================================
        if not full_state_df.empty:
            clean_idx = [i for i in full_state_df.index if str(i).lower() != "unmapped"]
            full_clean = full_state_df.loc[clean_idx]
            disc_clean_p = disc_state_df.reindex(index=clean_idx, fill_value=0)
            hold_clean_p = hold_state_df.reindex(index=clean_idx, fill_value=0)
            full_clean.reset_index(names="feature_id").to_parquet(sdir / "feature_counts.parquet", index=False)
            disc_clean_p.reset_index(names="feature_id").to_parquet(sdir / "feature_counts_discovery.parquet", index=False)
            hold_clean_p.reset_index(names="feature_id").to_parquet(sdir / "feature_counts_holdout.parquet", index=False)

        if not tax_df.empty:
            tax_df.reset_index(names="feature_id").to_parquet(sdir / "taxonomy.parquet", index=False)
        if meta_df is not None and not meta_df.empty:
            meta_out_df = meta_df.reset_index(drop=True).copy()
            meta_out_df["quantification_route"] = quant_route
            meta_out_df.to_parquet(sdir / "sample_metadata.parquet", index=False)
        elif samples:
            pd.DataFrame(
                [
                    {"sample_id": s.sample_id, "group": s.group, "quantification_route": quant_route}
                    for s in samples
                ]
            ).to_parquet(sdir / "sample_metadata.parquet", index=False)
        if not pathway_df.empty:
            pathway_df.to_parquet(sdir / "pathway_abundance.parquet", index=False)
        if not amr_df.empty:
            amr_df.to_parquet(sdir / "amr_hits.parquet", index=False)
        if not strain_df.empty:
            strain_df.to_parquet(sdir / "strain_events.parquet", index=False)
            strain_df.to_parquet(sdir / "strain_events_discovery.parquet", index=False)
        if not strain_hold_df.empty:
            strain_hold_df.to_parquet(sdir / "strain_events_holdout.parquet", index=False)
        if not mag_df.empty:
            mag_df.to_parquet(sdir / "mag_summary.parquet", index=False)
        if tree_nwk:
            (sdir / "phylo_tree.nwk").write_text(tree_nwk + "\n", encoding="utf-8")

        # Persist initial HypothesisLedger state (q0001 when primary contrast/formula supplied)
        store = FocaloopStateStore(sdir)
        q0_verdict = _record_initial_ledger_query(
            store,
            disc_state_df,
            hold_state_df,
            meta_df,
            formula,
            reference_levels,
            contrast,
            holdout_kind=holdout_kind,
        )
        if q0_verdict is not None:
            extra_meta["initial_query_verdict"] = q0_verdict

        # Write requested Galaxy/CLI TSV & Newick outputs (preserving declared output schemas even when 0 rows)
        if len(assoc_df.columns) == 0:
            assoc_df = pd.DataFrame(columns=ASSOC_SCHEMA_COLS)
        if len(amr_df.columns) == 0:
            amr_df = pd.DataFrame(columns=AMR_SCHEMA_COLS)
        if len(mag_df.columns) == 0:
            mag_df = pd.DataFrame(columns=MAG_SUMMARY_SCHEMA_COLS)

        if out_abundance:
            Path(out_abundance).parent.mkdir(parents=True, exist_ok=True)
            abund_df.to_csv(out_abundance, sep="\t", index_label="feature_id")
        if out_taxonomy:
            Path(out_taxonomy).parent.mkdir(parents=True, exist_ok=True)
            tax_df.to_csv(out_taxonomy, sep="\t", index_label="feature_id")
        if out_assoc:
            Path(out_assoc).parent.mkdir(parents=True, exist_ok=True)
            assoc_df.to_csv(out_assoc, sep="\t", index=False)
        if out_pathways:
            Path(out_pathways).parent.mkdir(parents=True, exist_ok=True)
            pathway_df.to_csv(out_pathways, sep="\t", index=False)
        if out_amr:
            Path(out_amr).parent.mkdir(parents=True, exist_ok=True)
            amr_df.to_csv(out_amr, sep="\t", index=False)
        if out_mag_summary:
            Path(out_mag_summary).parent.mkdir(parents=True, exist_ok=True)
            mag_df.to_csv(out_mag_summary, sep="\t", index=False)
        if out_tree:
            Path(out_tree).parent.mkdir(parents=True, exist_ok=True)
            Path(out_tree).write_text((tree_nwk or "();") + "\n", encoding="utf-8")

        wall_s = round(time.time() - t0, 3)
        n_s_out = abund_df.shape[1] if not abund_df.empty else len(samples)
        n_f_out = len(mag_df) if (eff_mode == "mag" and not mag_df.empty) else len(abund_df)
        n_disc_out = len(disc_sample_ids) if disc_sample_ids else int(n_s_out)
        summary = {
            "effective_mode": eff_mode,
            "quantification_route": quant_route,
            "n_samples": int(n_s_out),
            "n_discovery_samples": int(n_disc_out),
            "n_holdout_samples": int(len(holdout_sample_ids)),
            "holdout_sample_ids": list(holdout_sample_ids),
            "enable_bio_holdout": bool(enable_bio_holdout),
            "subject_col": resolved_subj_col,
            "n_features": int(n_f_out),
            "n_pathways": int(len(pathway_df)),
            "n_marker_categories": int(len(pathway_df)),
            "n_amr_hits": int(len(amr_df)),
            "n_strain_events": int(len(strain_df)),
            "n_mags": int(len(mag_df)),
            "intermediate_bam_bytes": 0,
            "db_tier": db_tier_label,
            "holdout_kind": holdout_kind,
            "stop_reason": stop_reason,
            "waves_executed": int(waves_executed),
            "pct_streamed": float(pct_streamed),
            "warnings": list(warnings_list),
            "wall_seconds": wall_s,
        }

        state_doc = {
            "tool": "focaloop",
            "version": __version__,
            "engine": "metaloop",
            "blueprint_id": "metaloop",
            "modality": eff_mode,
            "summary": summary,
            "sensor": sensor_info,
            "extra": extra_meta,
        }
        write_json(sdir / STATE_META, state_doc)

        render_metaloop_report(
            out_report,
            summary=summary,
            sensor_info=sensor_info,
            abund_df=abund_df,
            tax_df=tax_df,
            alpha_df=alpha_df,
            assoc_df=assoc_df,
            pathway_df=pathway_df,
            amr_df=amr_df,
            strain_df=strain_df,
            mag_df=mag_df,
            quast_df=quast_df,
            wave_df=wave_df,
        )

        if state_archive:
            pack_state(sdir, state_archive)

        return state_doc
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
