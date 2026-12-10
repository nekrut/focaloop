#!/usr/bin/env python3
"""Independent expression arm for the Logan-versus-reads panel:
Salmon selective alignment (decoy-aware gentrome index) + tximport gene-level
aggregation + standalone PyDESeq2 (DeseqDataSet / DeseqStats).

Produces under ``out_dir``:
  - ``gene_counts.parquet`` (samples x group_id length-scaled gene counts)
  - ``raw_sum_counts.parquet`` (samples x group_id unscaled summed NumReads)
  - ``de.tsv`` (standalone PyDESeq2 differential expression table)
  - ``telemetry.json`` (wall time, input bytes, salmon version, mapping rates)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import re
import shutil
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

REPO = Path(__file__).resolve().parents[2]
import sys
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from focaloop.panexpr.catalog import AssemblySpec, Catalog, build_catalog, iter_features, load_fasta, tximport_gene_level  # noqa: E402
from focaloop.panexpr.solver import DE_EXCLUDED_BIOTYPES  # noqa: E402


def _sh(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stderr[-1200:]}")
    return res


def _detect_catalog_mode(gff_path: Path) -> str:
    n_seen = 0
    for feat in iter_features(gff_path):
        if feat.ftype in ("mRNA", "transcript", "lnc_RNA", "exon"):
            return "eukaryotic"
        n_seen += 1
        if n_seen >= 4000:
            break
    return "prokaryotic"


def build_decoy_gentrome_from_refs(
    ref_specs: list[tuple[str, Path, Path]],
    work_dir: Path,
    kmer_len: int = 31,
    threads: int = 16,
    existing_catalog_dir: Path | None = None,
) -> tuple[Path, pd.DataFrame, set[str]]:
    """Build a Salmon 2.x decoy-aware selective-alignment index from (assembly_id, fasta, gff) tuples.

    Returns (salmon_index_dir, tx_meta_df, excluded_group_ids).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    if existing_catalog_dir is not None and (existing_catalog_dir / "catalog.parquet").is_file():
        cat = Catalog.load(existing_catalog_dir)
    else:
        specs = [AssemblySpec(aid, fa, gff) for aid, fa, gff in ref_specs]
        mode = _detect_catalog_mode(Path(ref_specs[0][2]))
        cat = build_catalog(
            specs,
            mode=mode,
            primary_assembly=specs[0].assembly_id,
            tmp_dir=work_dir,
            decoys="none",
        )

    gentrome_fa = work_dir / "gentrome.fa"
    decoys_txt = work_dir / "decoys.txt"
    tx_rows: list[tuple[str, str, str]] = []
    excl_bt = set(DE_EXCLUDED_BIOTYPES)
    excluded_groups: set[str] = set()
    included_groups: set[str] = set()

    decoy_names: list[str] = []
    seen_ids: set[str] = set()
    with open(gentrome_fa, "w", encoding="utf-8") as fh:
        for t in cat.gene_targets:
            if not t.seq or len(t.seq) < max(15, kmer_len):
                continue
            if t.target_id in seen_ids:
                continue
            seen_ids.add(t.target_id)
            fh.write(f">{t.target_id}\n{t.seq}\n")
            tx_rows.append((t.target_id, t.group_id, str(t.biotype)))
            if str(t.biotype) in excl_bt or str(t.biotype).startswith("decoy"):
                excluded_groups.add(t.group_id)
            else:
                included_groups.add(t.group_id)
        for aid, fa, _gff in ref_specs:
            for ctg, seq in load_fasta(fa).items():
                if not seq or len(seq) < max(15, kmer_len):
                    continue
                nm = f"DECOY_GENOME_{aid}_{ctg}"
                if nm in seen_ids:
                    continue
                seen_ids.add(nm)
                decoy_names.append(nm)
                fh.write(f">{nm}\n{seq}\n")

    decoys_txt.write_text("\n".join(decoy_names) + "\n", encoding="utf-8")
    only_excluded = excluded_groups - included_groups

    idx_dir = work_dir / f"salmon_idx_k{kmer_len}"
    if idx_dir.exists():
        shutil.rmtree(idx_dir)
    cmd = [
        "salmon",
        "index",
        "-t",
        str(gentrome_fa),
        "-d",
        str(decoys_txt),
        "-i",
        str(idx_dir),
        "-k",
        str(kmer_len),
        "--keepDuplicates",
        "-p",
        str(max(1, threads)),
    ]
    _sh(cmd)
    gentrome_fa.unlink(missing_ok=True)
    tx_df = pd.DataFrame(tx_rows, columns=["target_id", "group_id", "biotype"])
    return idx_dir, tx_df, only_excluded


def run_standalone_pydeseq2(
    counts_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    contrast: list[str],
    design: str = "~condition",
    n_cpus: int = 4,
) -> pd.DataFrame:
    """Run standalone PyDESeq2 (DeseqDataSet + DeseqStats) without Focaloop's solver."""
    fac, lvl_a, lvl_b = contrast
    meta = meta_df.loc[counts_df.index].copy()
    raw_terms = [t.strip() for t in design.lstrip("~").split("+") if t.strip()]
    keep_terms: list[str] = []
    for col in raw_terms:
        if col not in meta.columns:
            raise ValueError(f"Design covariate {col!r} missing from manifest columns {list(meta.columns)}")
        meta[col] = meta[col].astype(str)
        if col == fac or meta[col].nunique() >= 2:
            keep_terms.append(col)
    if fac not in keep_terms:
        keep_terms.append(fac)
    eff_design = "~" + "+".join(keep_terms)

    int_counts = np.rint(np.clip(counts_df.to_numpy(dtype=np.float64), 0.0, None)).astype(np.int64)
    int_df = pd.DataFrame(int_counts, index=counts_df.index, columns=counts_df.columns)
    streamed = int_df.sum(axis=0)
    nz_mask = (int_df.sum(axis=0) >= 5) & ((int_df > 0).sum(axis=0) >= 2)
    tested_cols = int_df.columns[nz_mask]

    rows_out: list[dict[str, Any]] = []
    if len(tested_cols) > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dds = DeseqDataSet(
                counts=int_df.loc[:, tested_cols],
                metadata=meta,
                design=eff_design,
                refit_cooks=True,
                n_cpus=max(1, n_cpus),
                quiet=True,
            )
            dds.deseq2()
            ds = DeseqStats(
                dds,
                contrast=[fac, str(lvl_a), str(lvl_b)],
                n_cpus=max(1, n_cpus),
                quiet=True,
            )
            ds.summary()
            res = ds.results_df

        for gid in counts_df.columns:
            sr = float(streamed.loc[gid])
            if gid in res.index:
                r = res.loc[gid]
                lfc = float(r["log2FoldChange"]) if pd.notna(r["log2FoldChange"]) else np.nan
                se = float(r["lfcSE"]) if pd.notna(r["lfcSE"]) else np.nan
                pv = float(r["pvalue"]) if pd.notna(r["pvalue"]) else np.nan
                qv = float(r["padj"]) if pd.notna(r["padj"]) else np.nan
                bm = float(r["baseMean"]) if pd.notna(r["baseMean"]) else 0.0
                st = "ok" if pd.notna(qv) else ("low_count_filtered" if sr > 0 else "unexpressed")
            else:
                lfc = se = pv = qv = np.nan
                bm = 0.0
                st = "low_count_filtered" if sr > 0 else "unexpressed"
            rows_out.append({
                "group_id": str(gid),
                "base_mean": bm,
                "log2fc": lfc,
                "lfc_se_deseq2": se,
                "lfc_se_total": se,
                "ci95_low": (lfc - 1.96 * se) if (pd.notna(lfc) and pd.notna(se)) else np.nan,
                "ci95_high": (lfc + 1.96 * se) if (pd.notna(lfc) and pd.notna(se)) else np.nan,
                "pvalue": pv,
                "padj": qv,
                "streamed_reads": sr,
                "status": st,
            })
    else:
        for gid in counts_df.columns:
            sr = float(streamed.loc[gid])
            rows_out.append({
                "group_id": str(gid),
                "base_mean": 0.0,
                "log2fc": np.nan,
                "lfc_se_deseq2": np.nan,
                "lfc_se_total": np.nan,
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "pvalue": np.nan,
                "padj": np.nan,
                "streamed_reads": sr,
                "status": "unexpressed" if sr == 0 else "low_count_filtered",
            })
    return pd.DataFrame(rows_out)


def run_salmon_deseq2_arm(
    *,
    sample_fastqs: dict[str, dict[str, Any]],
    meta_df: pd.DataFrame,
    ref_specs: list[tuple[str, Path, Path]],
    contrast: list[str],
    design: str,
    out_dir: Path,
    work_dir: Path,
    median_read_len: float = 75.0,
    threads: int = 32,
    download_wall_s: float = 0.0,
    fastq_bytes: int = 0,
    existing_catalog_dir: Path | None = None,
) -> dict[str, Any]:
    """Quantify every sample with Salmon 2.x selective alignment, aggregate with tximport, and run PyDESeq2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if median_read_len < 36:
        kmer_len = 19
    elif median_read_len < 50:
        kmer_len = 23
    else:
        kmer_len = 31

    t_idx0 = time.monotonic()
    idx_dir, tx_df, only_excluded = build_decoy_gentrome_from_refs(
        ref_specs,
        work_dir / "idx_build",
        kmer_len=kmer_len,
        threads=threads,
        existing_catalog_dir=existing_catalog_dir,
    )
    idx_wall_s = time.monotonic() - t_idx0

    tx_df_keep = tx_df[~tx_df["group_id"].isin(only_excluded)].copy()
    tx2g = tx_df_keep.set_index("target_id")["group_id"]
    tx_ids = tx_df_keep["target_id"].tolist()

    samples = list(meta_df.index)
    # Run salmon quant concurrently across samples, capping workers to fit MemAvailable safely on large gentromes
    from concurrent.futures import ThreadPoolExecutor

    idx_bytes = sum(p.stat().st_size for p in idx_dir.rglob("*") if p.is_file())
    per_worker_bytes = int(idx_bytes * 1.5) + (3 << 30)
    avail_bytes = 0
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                avail_bytes = int(ln.split()[1]) * 1024
                break
    except Exception:
        avail_bytes = 0
    if avail_bytes > 0:
        ram_cap_workers = max(1, int((avail_bytes * 0.62) // max(1, per_worker_bytes)))
    else:
        ram_cap_workers = max(1, threads // 8)
    n_workers = min(len(samples), max(1, threads // 8), ram_cap_workers)
    per_thr = max(2, threads // n_workers)
    print(
        f"[salmon_independent] idx={idx_bytes / (1024**3):.2f} GiB, MemAvailable={avail_bytes / (1024**3):.1f} GiB -> "
        f"{n_workers} worker(s) x {per_thr} threads",
        flush=True,
    )
    quant_root = work_dir / "quants"
    quant_root.mkdir(parents=True, exist_ok=True)
    fetched_bytes_lock = []
    fetched_wall_list = []

    def _quant_one(sid: str) -> tuple[str, pd.DataFrame, dict[str, Any], int, float]:
        spec = sample_fastqs[sid]
        qdir = quant_root / re.sub(r"[^A-Za-z0-9_.-]", "_", sid)
        qdir.mkdir(parents=True, exist_ok=True)
        qsf_p = qdir / "out" / "quant.sf"
        minfo_p = qdir / "out" / "aux_info" / "meta_info.json"
        if qsf_p.is_file() and qsf_p.stat().st_size > 0:
            qsf = pd.read_csv(qsf_p, sep="\t")
            minfo = json.loads(minfo_p.read_text()) if minfo_p.is_file() else {}
            return sid, qsf, minfo, 0, 0.0
        local_bytes = 0
        dl_s = 0.0
        tmp_fq_dir: Path | None = None
        if "fetch_fn" in spec and callable(spec["fetch_fn"]):
            tmp_fq_dir = qdir / "tmp_fq"
            tmp_fq_dir.mkdir(parents=True, exist_ok=True)
            t_dl0 = time.monotonic()
            resolved_spec, local_bytes = spec["fetch_fn"](tmp_fq_dir)
            dl_s = time.monotonic() - t_dl0
        else:
            resolved_spec = spec
        try:
            cmd = ["salmon", "quant", "-i", str(idx_dir), "-l", "A", "-p", str(per_thr), "-o", str(qdir / "out"), "-q"]
            if resolved_spec["layout"] == "PAIRED":
                cmd += ["-1", *[str(p) for p in resolved_spec["r1"]], "-2", *[str(p) for p in resolved_spec["r2"]]]
            else:
                cmd += ["-r", *[str(p) for p in resolved_spec["se"]]]
            _sh(cmd)
            qsf = pd.read_csv(qsf_p, sep="\t")
            minfo = json.loads(minfo_p.read_text()) if minfo_p.is_file() else {}
            return sid, qsf, minfo, local_bytes, dl_s
        finally:
            if tmp_fq_dir is not None:
                shutil.rmtree(tmp_fq_dir, ignore_errors=True)

    t_q0 = time.monotonic()
    tx_counts_d: dict[str, pd.Series] = {}
    tx_lens_d: dict[str, pd.Series] = {}
    map_rates: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for sid, qsf, minfo, lb, dls in ex.map(_quant_one, samples):
            qsub = qsf.set_index("Name").reindex(tx_ids)
            tx_counts_d[sid] = qsub["NumReads"].fillna(0.0)
            tx_lens_d[sid] = qsub["EffectiveLength"].fillna(100.0)
            if "percent_mapped" in minfo:
                map_rates[sid] = float(minfo["percent_mapped"])
            if lb > 0:
                fetched_bytes_lock.append(lb)
            if dls > 0:
                fetched_wall_list.append(dls)
    quant_wall_s = time.monotonic() - t_q0
    # Free Salmon index from /dev/shm immediately after quant finishes, before tximport/PyDESeq2
    shutil.rmtree(idx_dir, ignore_errors=True)
    if fetched_bytes_lock and fastq_bytes == 0:
        fastq_bytes = int(sum(fetched_bytes_lock))

    tx_counts_mat = pd.DataFrame(tx_counts_d, index=tx_ids)[samples]
    tx_lens_mat = pd.DataFrame(tx_lens_d, index=tx_ids)[samples]
    txi = tximport_gene_level(tx_counts_mat, tx_lens_mat, tx2g)
    # samples x genes
    gene_counts = txi["counts_length_scaled"].T.loc[samples]
    raw_sum_counts = txi["counts"].T.loc[samples]

    t_de0 = time.monotonic()
    de_df = run_standalone_pydeseq2(
        gene_counts,
        meta_df.loc[samples],
        contrast=contrast,
        design=design,
        n_cpus=min(8, max(1, threads // 4)),
    )
    de_wall_s = time.monotonic() - t_de0

    pq.write_table(pa.Table.from_pandas(gene_counts, preserve_index=True), out_dir / "gene_counts.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(raw_sum_counts, preserve_index=True), out_dir / "raw_sum_counts.parquet", compression="zstd")
    de_df.to_csv(out_dir / "de.tsv", sep="\t", index=False)

    ver_res = subprocess.run(["salmon", "--version"], capture_output=True, text=True)
    salmon_ver = (ver_res.stdout or ver_res.stderr).strip()
    compute_wall_s = time.monotonic() - t0
    tel = {
        "pipeline": "salmon_selective_alignment_tximport_pydeseq2",
        "salmon_version": salmon_ver,
        "kmer_len": kmer_len,
        "download_wall_s": round(download_wall_s, 3),
        "index_wall_s": round(idx_wall_s, 3),
        "quant_wall_s": round(quant_wall_s, 3),
        "deseq2_wall_s": round(de_wall_s, 3),
        "compute_wall_s": round(compute_wall_s, 3),
        "total_wall_s": round(download_wall_s + compute_wall_s, 3),
        "input_bytes": int(fastq_bytes),
        "percent_mapped_median": round(float(np.median(list(map_rates.values()))), 3) if map_rates else None,
        "percent_mapped_by_sample": map_rates,
        "n_samples": len(samples),
        "n_genes": int(gene_counts.shape[1]),
        "n_de_padj05": int((de_df["padj"] < 0.05).sum()),
    }
    (out_dir / "telemetry.json").write_text(json.dumps(tel, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)
    return tel
