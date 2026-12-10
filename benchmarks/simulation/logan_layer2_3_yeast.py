#!/usr/bin/env python3
"""Layers 2 and 3 (real data, expression): Logan route versus raw-read route and
independent Salmon + tximport + DESeq2 across any public cohort.

Input under ``--root`` holds any subset of:
  logan          ``focaloop expressionloop --logan-mode logan_only`` (has ``state/``)
  raw_full       ``focaloop expressionloop --logan-mode off --no-adaptive-stop --no-zoom --max-byte-fraction 1.0`` (has ``state/``)
  salmon_deseq2  independent Salmon selective alignment + tximport + standalone PyDESeq2 (has ``gene_counts.parquet`` + ``de.tsv``)
  raw_default    optional Focaloop reads run with default adaptive stop (has ``state/``)

Defaults match the yeast 48-replicate study (ENA PRJEB5348: ``condition:snf2:wt``,
sanity gene ``YOR290C``, wild-type ``wt`` mock-group null splits), while CLI flags
generalise the scorer to any cohort in ``benchmarks/logan_panel/panel.yaml``.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import gzip
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from focaloop.panexpr.logan_expr import LOGAN_MIN_QUANTIFIABLE_KMER_COV  # noqa: E402
from focaloop.panexpr.solver import DE_EXCLUDED_BIOTYPES, de_with_uncertainty  # noqa: E402

_STATE: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, str]] = {}
_NULL_SHARED_GENES: pd.Index | None = None
_NULL_POOLS: list[list[str]] = []


def load_route(route_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None, pd.DataFrame | None, pd.DataFrame | None, str]:
    """Load gene counts, placement variance, condition, optional Logan k-mer coverage, optional precomputed DE, and kind."""
    sd = route_dir / "state"
    tc_pq = sd / "panexpr_state" / "target_counts.parquet"
    if tc_pq.is_file():
        t = pq.read_table(tc_pq).to_pandas()
        bt = t["biotype"].astype(str)
        t = t[~bt.str.startswith("decoy") & ~bt.isin(set(DE_EXCLUDED_BIOTYPES))]
        counts = t.pivot_table(index="sample", columns="group_id", values="effective_count", aggfunc="sum").fillna(0.0)
        avar = t.pivot_table(index="sample", columns="group_id", values="group_assignment_variance", aggfunc="sum").fillna(0.0)
        cond = t.drop_duplicates("sample").set_index("sample")["condition"].reindex(counts.index)
        cov_pq = sd / "panexpr_state" / "logan_gene_coverage.parquet"
        kcov: pd.DataFrame | None = None
        if cov_pq.is_file():
            ct = pq.read_table(cov_pq).to_pandas()
            if not ct.empty:
                kcov = ct.pivot_table(index="sample", columns="group_id", values="kmer_coverage", aggfunc="max")
            else:
                kcov = pd.DataFrame(0.0, index=counts.index, columns=counts.columns)
            kcov = kcov.reindex(index=counts.index, columns=counts.columns).fillna(0.0)
        pre_de: pd.DataFrame | None = None
        if (route_dir / "de.tsv").is_file():
            pre_de = pd.read_csv(route_dir / "de.tsv", sep="\t")
        return counts, avar.reindex(index=counts.index, columns=counts.columns).fillna(0.0), cond, kcov, pre_de, "focaloop"

    gc_pq = route_dir / "gene_counts.parquet"
    if gc_pq.is_file():
        counts = pq.read_table(gc_pq).to_pandas()
        avar = pd.DataFrame(0.0, index=counts.index, columns=counts.columns)
        pre_de = pd.read_csv(route_dir / "de.tsv", sep="\t") if (route_dir / "de.tsv").is_file() else None
        return counts, avar, None, None, pre_de, "standalone_pydeseq2"

    raise FileNotFoundError(f"No target_counts.parquet or gene_counts.parquet found under {route_dir}")


def load_manifest_metadata(manifest_path: Path | None, samples: list[str], fallback_cond: pd.Series | None) -> pd.DataFrame:
    if manifest_path is not None and manifest_path.is_file():
        df = pd.read_csv(manifest_path, sep="\t", dtype=str)
        sid_col = "sample_id" if "sample_id" in df.columns else df.columns[0]
        dedup = df.drop_duplicates(sid_col).set_index(sid_col)
        keep_cols = [c for c in dedup.columns if c not in {
            "run_or_url", "run_accession", "read_count", "base_count", "fastq_ftp",
            "fastq_bytes", "library_layout", "spots_with_mates",
        }]
        if not keep_cols:
            keep_cols = ["condition"]
        meta = dedup[keep_cols].reindex(samples).copy()
        if "condition" not in meta.columns and fallback_cond is not None:
            meta["condition"] = fallback_cond.reindex(samples).astype(str)
        return meta.fillna("NA")
    if fallback_cond is None:
        raise ValueError("Sample condition metadata unavailable; supply --manifest")
    return pd.DataFrame({"condition": fallback_cond.loc[samples].astype(str)}, index=samples)


def de(
    counts: pd.DataFrame,
    avar: pd.DataFrame,
    meta: pd.DataFrame,
    contrast: list[str],
    design: str = "~condition",
    kcov: pd.DataFrame | None = None,
    solver_kind: str = "focaloop",
) -> pd.DataFrame:
    if solver_kind == "standalone_pydeseq2":
        from benchmarks.logan_panel.salmon_independent import run_standalone_pydeseq2
        return run_standalone_pydeseq2(counts, meta, contrast=contrast, design=design, n_cpus=1)

    c_use = counts
    a_use = avar
    quant_ok: pd.Series | None = None
    if kcov is not None:
        fac, lvl_a, lvl_b = contrast
        cond_col = meta.loc[counts.index, fac].astype(str)
        a_s = [s for s in counts.index if cond_col.loc[s] == str(lvl_a)]
        b_s = [s for s in counts.index if cond_col.loc[s] == str(lvl_b)]
        k_sub = kcov.reindex(index=counts.index, columns=counts.columns).fillna(0.0)
        ca = k_sub.loc[a_s].mean(axis=0) if a_s else pd.Series(0.0, index=counts.columns)
        cb = k_sub.loc[b_s].mean(axis=0) if b_s else pd.Series(0.0, index=counts.columns)
        max_cov = pd.Series(np.maximum(ca.to_numpy(dtype=float), cb.to_numpy(dtype=float)), index=counts.columns)
        quant_ok = max_cov > LOGAN_MIN_QUANTIFIABLE_KMER_COV
        c_use = counts.copy()
        c_use.loc[:, ~quant_ok] = 0.0
        a_use = avar.copy()
        a_use.loc[:, ~quant_ok] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = de_with_uncertainty(c_use, a_use, meta, contrast, design, None, None, None, 1, 20.0)
    if quant_ok is not None and not out.empty:
        q_al = out["group_id"].astype(str).map(quant_ok).fillna(False).to_numpy(dtype=bool)
        has_sig = out["group_id"].astype(str).map(counts.sum(axis=0)).fillna(0.0).to_numpy(dtype=float) > 0.0
        out = out.copy()
        out.loc[~q_al, ["log2fc", "lfc_se_deseq2", "lfc_se_total", "ci95_low", "ci95_high", "pvalue", "padj"]] = np.nan
        out.loc[~q_al, "status"] = np.where(has_sig[~q_al], "not_quantifiable_low_kmer_coverage", "unexpressed")
    return out


def _null_split(task: tuple[str, int, int]) -> dict[str, Any]:
    route, seed, n_arm = task
    counts, avar, kcov, skind = _STATE[route]
    rng = np.random.default_rng(seed)
    eligible_pools = [p for p in _NULL_POOLS if len(p) >= 2 * n_arm]
    pool_samples = eligible_pools[int(rng.integers(0, len(eligible_pools)))]
    pick = list(rng.choice(pool_samples, 2 * n_arm, replace=False))
    a, b = pick[:n_arm], pick[n_arm:]
    meta = pd.DataFrame({"condition": ["a"] * n_arm + ["b"] * n_arm}, index=a + b)
    k_sub = kcov.loc[a + b] if kcov is not None else None
    d = de(counts.loc[a + b], avar.loc[a + b], meta, ["condition", "a", "b"], kcov=k_sub, solver_kind=skind)

    # Also compute p < 0.05 on the shared quantifiable gene set (logan kcov > 0.5 in this split)
    shared_p_lt_05 = 0
    shared_n_with_p = 0
    if "logan" in _STATE and _STATE["logan"][2] is not None:
        lg_kc = _STATE["logan"][2].loc[a + b]
        max_kc = np.maximum(lg_kc.loc[a].mean(axis=0).to_numpy(float), lg_kc.loc[b].mean(axis=0).to_numpy(float))
        q_genes = set(lg_kc.columns[max_kc > LOGAN_MIN_QUANTIFIABLE_KMER_COV].astype(str))
        d_sh = d[d["group_id"].astype(str).isin(q_genes)]
        ps = d_sh["pvalue"].to_numpy(dtype=float)
        oks = ~np.isnan(ps)
        shared_n_with_p = int(oks.sum())
        shared_p_lt_05 = int((ps[oks] < 0.05).sum())

    p = d["pvalue"].to_numpy(dtype=float)
    q = d["padj"].to_numpy(dtype=float)
    ok = ~np.isnan(p)
    return {
        "route": route,
        "seed": seed,
        "n_arm": n_arm,
        "n_with_p": int(ok.sum()),
        "n_in_bh": int((~np.isnan(q)).sum()),
        "n_calls": int((q < 0.05).sum()),
        "p_lt_05": int((p[ok] < 0.05).sum()),
        "p_lt_01": int((p[ok] < 0.01).sum()),
        "shared_n_with_p": shared_n_with_p,
        "shared_p_lt_05": shared_p_lt_05,
        "called": sorted(d.loc[q < 0.05, "group_id"].astype(str).tolist()),
    }


def compare_tables(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> dict[str, Any]:
    A = a.drop_duplicates("group_id").set_index("group_id")
    B = b.drop_duplicates("group_id").set_index("group_id")
    idx = A.index.intersection(B.index)
    A, B = A.loc[idx], B.loc[idx]
    ca, cb = (A["padj"] < 0.05), (B["padj"] < 0.05)
    both = A["log2fc"].notna() & B["log2fc"].notna()
    sr_a = A["streamed_reads"] if "streamed_reads" in A.columns else pd.Series(100.0, index=idx)
    sr_b = B["streamed_reads"] if "streamed_reads" in B.columns else pd.Series(100.0, index=idx)
    expr = both & (sr_a >= 20) & (sr_b >= 20)
    la, lb = A.loc[expr, "log2fc"], B.loc[expr, "log2fc"]
    strong = expr & (cb | ca)
    opp = strong & ca & cb & (np.sign(A["log2fc"]) != np.sign(B["log2fc"]))
    cb_expr = cb & expr
    slope = float(np.polyfit(B.loc[cb_expr, "log2fc"], A.loc[cb_expr, "log2fc"], 1)[0]) if int(cb_expr.sum()) > 10 else None
    pearson = float(np.corrcoef(la, lb)[0, 1]) if len(la) > 2 else None
    spearman = float(pd.Series(la.values).corr(pd.Series(lb.values), method="spearman")) if len(la) > 2 else None
    return {
        "genes_compared": int(len(idx)),
        f"calls_{name_a}": int(ca.sum()),
        f"calls_{name_b}": int(cb.sum()),
        "calls_both": int((ca & cb).sum()),
        f"only_{name_a}": int((ca & ~cb).sum()),
        f"only_{name_b}": int((~ca & cb).sum()),
        "jaccard": float((ca & cb).sum() / max(1, (ca | cb).sum())),
        "opposite_sign_among_both": int(opp.sum()),
        "lfc_pearson_expressed": pearson,
        "lfc_spearman_expressed": spearman,
        f"lfc_slope_{name_a}_on_{name_b}_among_{name_b}_calls": slope,
        "median_abs_lfc_diff_expressed": float((la - lb).abs().median()) if len(la) > 0 else None,
        f"tested_{name_a}": int(A["padj"].notna().sum()),
        f"tested_{name_b}": int(B["padj"].notna().sum()),
        f"not_quantifiable_{name_a}": int((A.get("status", pd.Series("", index=idx)) == "not_quantifiable_low_kmer_coverage").sum()),
    }


def count_agreement(logan: pd.DataFrame, ref_counts: pd.DataFrame, kcov: pd.DataFrame | None = None) -> dict[str, Any]:
    cols = logan.columns.union(ref_counts.columns)
    lg = logan.reindex(columns=cols).fillna(0.0)
    rw = ref_counts.reindex(index=lg.index, columns=cols).fillna(0.0)
    rw_row = rw.sum(axis=1).replace(0.0, np.nan)
    tot = (lg.sum(axis=1) / rw_row).dropna()
    l, r = lg.to_numpy(dtype=float), rw.to_numpy(dtype=float)
    ok = r >= 20
    ratio = l[ok] / r[ok] if ok.any() else np.array([np.nan])
    bins = {}
    for lo, hi in [(1, 5), (5, 10), (10, 20), (20, 50), (50, 200), (200, 1000), (1000, 1e12)]:
        m = (r >= lo) & (r < hi)
        if m.any():
            bins[f"{int(lo)}-{'inf' if hi > 1e9 else int(hi)}"] = {
                "n": int(m.sum()),
                "median_ratio": float(np.median(l[m] / r[m])),
                "frac_logan_zero": float((l[m] == 0).mean()),
            }

    kcov_bins = {}
    median_ratio_kcov_gt_05 = None
    if kcov is not None:
        kc = kcov.reindex(index=lg.index, columns=cols).fillna(0.0).to_numpy(dtype=float)
        m_gt05 = (kc > LOGAN_MIN_QUANTIFIABLE_KMER_COV) & (r >= 10)
        if m_gt05.any():
            median_ratio_kcov_gt_05 = float(np.median(l[m_gt05] / r[m_gt05]))
        for lo, hi in [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 1e12)]:
            mk = (kc >= lo) & (kc < hi) & (r >= 5)
            if mk.any():
                lbl = f"{lo:g}-{'inf' if hi > 1e9 else f'{hi:g}'}"
                kcov_bins[lbl] = {
                    "n": int(mk.sum()),
                    "median_kcov": float(np.median(kc[mk])),
                    "median_ratio": float(np.median(l[mk] / r[mk])),
                    "frac_logan_zero": float((l[mk] == 0).mean()),
                }

    per_gene = np.log2((l.sum(axis=0) + 1) / (r.sum(axis=0) + 1))
    exprg = r.sum(axis=0) >= 20 * max(1, l.shape[0])
    return {
        "library_total_ratio_logan_over_raw": {
            "min": float(tot.min()) if len(tot) else None,
            "median": float(tot.median()) if len(tot) else None,
            "max": float(tot.max()) if len(tot) else None,
        },
        "median_ratio_raw_ge20": float(np.nanmedian(ratio)) if ok.any() else None,
        "median_ratio_kcov_gt_05": median_ratio_kcov_gt_05,
        "frac_within_25pct_raw_ge20": float((np.abs(ratio - 1) <= 0.25).mean()) if ok.any() else None,
        "pearson_log_counts_raw_ge20": float(np.corrcoef(np.log2(l[ok] + 1), np.log2(r[ok] + 1))[0, 1]) if int(ok.sum()) > 2 else None,
        "by_raw_count": bins,
        "by_kmer_coverage": kcov_bins,
        "genes_expressed": int(exprg.sum()),
        "genes_logan_over_2x": int((per_gene[exprg] > 1).sum()),
        "genes_logan_under_half": int((per_gene[exprg] < -1).sum()),
        "logan_only_mass_frac": float(l[r == 0].sum() / max(1.0, l.sum())),
    }


def route_effect(logan: pd.DataFrame, raw: pd.DataFrame, samples: list[str]) -> dict[str, Any]:
    """Paired DE of route (Logan vs raw counts of the same libraries), blocking on the library."""
    cols = logan.columns.intersection(raw.columns)
    lg = logan.loc[samples, cols].copy()
    rw = raw.loc[samples, cols].copy()
    lg.index = [f"{s}__logan" for s in samples]
    rw.index = [f"{s}__raw" for s in samples]
    counts = pd.concat([lg, rw])
    meta = pd.DataFrame({"library": samples + samples, "route": ["logan"] * len(samples) + ["raw"] * len(samples)}, index=counts.index)
    avar = pd.DataFrame(0.0, index=counts.index, columns=counts.columns)
    d = de(counts, avar, meta, ["route", "logan", "raw"], design="~library+route")
    q = d["padj"].to_numpy(dtype=float)
    lfc = d["log2fc"].to_numpy(dtype=float)
    sig = q < 0.05
    return {
        "libraries": len(samples),
        "genes_tested": int((~np.isnan(q)).sum()),
        "route_associated_genes_fdr05": int(sig.sum()),
        "route_associated_abs_lfc_ge_0.5": int((sig & (np.abs(lfc) >= 0.5)).sum()),
        "route_associated_abs_lfc_ge_1": int((sig & (np.abs(lfc) >= 1.0)).sum()),
        "median_abs_route_lfc": float(np.nanmedian(np.abs(lfc))) if (~np.isnan(lfc)).any() else None,
        "top_route_genes": (
            d.loc[sig].assign(a=lambda x: x["log2fc"].abs()).sort_values("a", ascending=False)
            .head(15)[["group_id", "log2fc", "base_mean"]].round(3).to_dict("records")
        ),
    }


def score_ercc_and_taqman(
    tables: dict[str, pd.DataFrame],
    ercc_truth_txt: Path | None,
    taqman_truth_gz: Path | None,
    symbol_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score DE tables against SEQC ERCC92 Mix1/Mix2 ratios and SEQC TaqMan qPCR A/B fold changes."""
    out: dict[str, Any] = {}
    if ercc_truth_txt is not None and ercc_truth_txt.is_file():
        ercc_df = pd.read_csv(ercc_truth_txt, sep="\t")
        id_col = [c for c in ercc_df.columns if "ERCC" in c][0]
        ratio_col = [c for c in ercc_df.columns if "log2" in c.lower()][0]
        truth_ercc = ercc_df.set_index(id_col)[ratio_col].astype(float).to_dict()
        ercc_res = {}
        for rname, tbl in tables.items():
            sub = tbl.copy()
            sub["ercc_id"] = sub["group_id"].astype(str).map(
                lambda g: next((eid for eid in truth_ercc if eid == g or g.endswith(f":{eid}") or eid in g), "")
            )
            sub = sub[(sub["ercc_id"] != "") & sub["log2fc"].notna()]
            if len(sub) >= 8:
                t_v = sub["ercc_id"].map(truth_ercc).to_numpy(float)
                e_v = sub["log2fc"].to_numpy(float)
                slope = float(np.polyfit(t_v, e_v, 1)[0])
                ercc_res[rname] = {
                    "n_spikeins_quantified": int(len(sub)),
                    "pearson_r": float(np.corrcoef(t_v, e_v)[0, 1]),
                    "spearman_r": float(pd.Series(t_v).corr(pd.Series(e_v), method="spearman")),
                    "slope_on_truth": slope,
                    "rmse_lfc": float(np.sqrt(np.mean((e_v - t_v) ** 2))),
                }
        out["ercc_mix1_vs_mix2"] = ercc_res

    if taqman_truth_gz is not None and taqman_truth_gz.is_file():
        opener = gzip.open if str(taqman_truth_gz).endswith(".gz") else open
        with opener(taqman_truth_gz, "rt", encoding="utf-8", errors="replace") as fh:
            qdf = pd.read_csv(fh, sep="\t")
        sym_col = next((c for c in qdf.columns if c.lower() in ("symbol", "genesymbol", "gene_symbol", "gene", "entrezid", "refseq")), qdf.columns[0])
        a_cols = [c for c in qdf.columns if "_A_" in c or c.startswith("A_") or "SampleA" in c or c.endswith(".A")]
        b_cols = [c for c in qdf.columns if "_B_" in c or c.startswith("B_") or "SampleB" in c or c.endswith(".B")]
        if a_cols and b_cols:
            va = qdf[a_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            vb = qdf[b_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            # SEQC GSE56457 qPCR values are normalized expression (or linear 2^-dCt): check scale
            if float(va.dropna().max()) > 50.0:
                lfc_q = np.log2(np.clip(va, 1e-9, None) / np.clip(vb, 1e-9, None))
            else:
                lfc_q = va - vb
            qdf["_truth_lfc"] = lfc_q
            q_truth = qdf.dropna(subset=[sym_col, "_truth_lfc"]).groupby(qdf[sym_col].astype(str))["_truth_lfc"].median().to_dict()
            taq_res = {}
            for rname, tbl in tables.items():
                sub = tbl[tbl["log2fc"].notna()].copy()
                sub["_sym"] = sub["group_id"].astype(str).map(
                    lambda g: (symbol_map.get(g, "") if symbol_map else "") or g.replace("gene-", "")
                )
                sub = sub[sub["_sym"].isin(q_truth)]
                if len(sub) >= 20:
                    t_v = sub["_sym"].map(q_truth).to_numpy(float)
                    e_v = sub["log2fc"].to_numpy(float)
                    ok = np.isfinite(t_v) & np.isfinite(e_v) & (np.abs(t_v) < 20)
                    t_v, e_v = t_v[ok], e_v[ok]
                    if len(t_v) >= 20:
                        taq_res[rname] = {
                            "n_genes_matched": int(len(t_v)),
                            "pearson_r": float(np.corrcoef(t_v, e_v)[0, 1]),
                            "spearman_r": float(pd.Series(t_v).corr(pd.Series(e_v), method="spearman")),
                            "slope_on_taqman": float(np.polyfit(t_v, e_v, 1)[0]),
                            "median_abs_lfc_diff": float(np.median(np.abs(e_v - t_v))),
                        }
            out["seqc_taqman_qpcr"] = taq_res
    return out


def run_null_suite(
    state_map: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, str]],
    pools: list[list[str]],
    n_arm: int,
    splits: int,
    workers: int,
) -> dict[str, Any]:
    global _STATE, _NULL_POOLS
    _STATE = dict(state_map)
    _NULL_POOLS = [list(p) for p in pools if len(p) >= 2 * n_arm]
    if not _NULL_POOLS:
        return {"skipped": f"no homogeneous condition group has >= {2 * n_arm} samples"}

    tasks = [(r, 1000 + 100 * n_arm + i, n_arm) for r in _STATE for i in range(splits)]
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(_null_split, tasks)
    else:
        res = [_null_split(t) for t in tasks]

    null: dict[str, Any] = {}
    for r in _STATE:
        rs = [x for x in res if x["route"] == r]
        n_p = max(1, sum(x["n_with_p"] for x in rs))
        n_sp = sum(x["shared_n_with_p"] for x in rs)
        calls = np.array([x["n_calls"] for x in rs])
        null[r] = {
            "splits": len(rs),
            "n_per_arm": n_arm,
            "null_frac_p_lt_05": sum(x["p_lt_05"] for x in rs) / n_p,
            "null_frac_p_lt_01": sum(x["p_lt_01"] for x in rs) / n_p,
            "shared_quantifiable_null_frac_p_lt_05": (sum(x["shared_p_lt_05"] for x in rs) / n_sp) if n_sp > 0 else None,
            "mean_false_calls": float(calls.mean()),
            "median_false_calls": float(np.median(calls)),
            "max_false_calls": int(calls.max()),
            "frac_splits_with_false_call": float((calls > 0).mean()),
            "mean_genes_in_bh": float(np.mean([x["n_in_bh"] for x in rs])),
        }
    if "logan" in _STATE and "raw_full" in _STATE:
        by_seed: dict[int, dict[str, set[str]]] = {}
        for x in res:
            by_seed.setdefault(x["seed"], {})[x["route"]] = set(x["called"])
        lo = [len(v["logan"] - v["raw_full"]) for v in by_seed.values()]
        ro = [len(v["raw_full"] - v["logan"]) for v in by_seed.values()]
        null["paired_by_split"] = {
            "mean_false_calls_logan_only": float(np.mean(lo)),
            "mean_false_calls_raw_only": float(np.mean(ro)),
            "splits_logan_more": int(sum(len(v["logan"]) > len(v["raw_full"]) for v in by_seed.values())),
            "splits_raw_more": int(sum(len(v["logan"]) < len(v["raw_full"]) for v in by_seed.values())),
        }
    return null


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="directory holding logan/, raw_full/, salmon_deseq2/, and optional extra routes")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "logan_layer2_3_yeast.json")
    ap.add_argument("--cohort-id", default="E01_yeast_snf2")
    ap.add_argument("--cohort-label", default="ENA PRJEB5348 (yeast, 16 wild type + 6 snf2 deletion, 2 lanes each)")
    ap.add_argument("--contrast", default="condition:snf2:wt", help="factor:numerator:denominator")
    ap.add_argument("--design", default="~condition", help="Wilkinson formula, e.g. ~cell_line+condition")
    ap.add_argument("--manifest", type=Path, default=None, help="cohort manifest TSV for sample covariates")
    ap.add_argument("--sanity-gene", default=None, help="gene ID substring to record explicitly (defaults to YOR290C on E01_yeast_snf2)")
    ap.add_argument("--null-groups", default=None, help="comma-separated condition values for null splits (default: wt on E01, else auto)")
    ap.add_argument("--null-arms", default="8", help="comma-separated per-arm sample sizes for null splits (e.g. 8,20)")
    ap.add_argument("--null-root", type=Path, default=None, help="optional separate root directory holding a larger null cohort (e.g. 48 WT)")
    ap.add_argument("--splits", type=int, default=40)
    ap.add_argument("--n-arm", type=int, default=None, help="alias for single --null-arms value")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kpf-wrong-factor", type=float, default=21.0 / 70.0,
                    help="scale applied to Logan counts to emulate the read-length fallback (set <=0 to skip)")
    ap.add_argument("--extra-routes", nargs="*", default=[], help="further run directories under --root to compare with raw_full")
    ap.add_argument("--ercc-truth", type=Path, default=None)
    ap.add_argument("--taqman-truth", type=Path, default=None)
    ap.add_argument("--provenance-json", type=Path, default=None)
    args = ap.parse_args()

    contrast = [p.strip() for p in args.contrast.split(":")]
    if len(contrast) != 3:
        raise SystemExit(f"--contrast must be factor:num:den, got {args.contrast!r}")

    route_names = list(dict.fromkeys(["logan", "raw_full", "salmon_deseq2", "raw_default", *args.extra_routes]))
    routes: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series | None, pd.DataFrame | None, pd.DataFrame | None, str]] = {}
    for name in route_names:
        rdir = args.root / name
        if rdir.is_dir():
            try:
                routes[name] = load_route(rdir)
            except FileNotFoundError:
                continue
    if "logan" not in routes or "raw_full" not in routes:
        raise SystemExit("need both logan/ and raw_full/ directories under --root")

    lg_counts, lg_avar, lg_cond, lg_kcov, _lg_pre, _lg_kind = routes["logan"]
    rw_counts, rw_avar, rw_cond, rw_kcov, _rw_pre, _rw_kind = routes["raw_full"]
    samples = list(lg_counts.index)
    meta = load_manifest_metadata(args.manifest, samples, lg_cond if lg_cond is not None else rw_cond)

    out: dict[str, Any] = {
        "cohort_id": args.cohort_id,
        "cohort": args.cohort_label,
        "samples": len(samples),
        "design": args.design,
        "contrast": ":".join(contrast),
    }
    if args.provenance_json and args.provenance_json.is_file():
        out["provenance"] = json.loads(args.provenance_json.read_text())

    # ---- Layer 2: real contrast through each route ----
    tables: dict[str, pd.DataFrame] = {}
    for name, (c, a, _cnd, kc, pre_de, skind) in routes.items():
        if skind == "standalone_pydeseq2" and pre_de is not None:
            tables[name] = pre_de
        else:
            tables[name] = de(
                c.reindex(samples).fillna(0.0),
                a.reindex(samples).fillna(0.0),
                meta,
                contrast,
                design=args.design,
                kcov=(kc.reindex(samples).fillna(0.0) if kc is not None else None),
                solver_kind=skind,
            )

    if args.kpf_wrong_factor and args.kpf_wrong_factor > 0:
        scaled = lg_counts * args.kpf_wrong_factor
        tables["logan_wrong_read_length"] = de(
            scaled.loc[samples],
            (lg_avar * args.kpf_wrong_factor ** 2).loc[samples],
            meta,
            contrast,
            design=args.design,
            kcov=(lg_kcov.loc[samples] if lg_kcov is not None else None),
        )

    contrast_key = f"layer2_contrast_{contrast[1]}_vs_{contrast[2]}"
    c_block: dict[str, Any] = {
        "calls": {k: int((v["padj"] < 0.05).sum()) for k, v in tables.items()},
        "tested": {k: int(v["padj"].notna().sum()) for k, v in tables.items()},
        "logan_vs_raw_full": compare_tables(tables["logan"], tables["raw_full"], "logan", "raw_full"),
    }
    if "logan_wrong_read_length" in tables:
        c_block["logan_wrong_read_length_vs_raw_full"] = compare_tables(
            tables["logan_wrong_read_length"], tables["raw_full"], "logan", "raw_full"
        )
    if "salmon_deseq2" in tables:
        c_block["logan_vs_salmon_deseq2"] = compare_tables(
            tables["logan"], tables["salmon_deseq2"], "logan", "salmon_deseq2"
        )
        c_block["raw_full_vs_salmon_deseq2"] = compare_tables(
            tables["raw_full"], tables["salmon_deseq2"], "raw_full", "salmon_deseq2"
        )
    if "raw_default" in tables:
        c_block["raw_default_vs_raw_full"] = compare_tables(tables["raw_default"], tables["raw_full"], "raw_default", "raw_full")
        c_block["logan_vs_raw_default"] = compare_tables(tables["logan"], tables["raw_default"], "logan", "raw_default")
        if "salmon_deseq2" in tables:
            c_block["raw_default_vs_salmon_deseq2"] = compare_tables(
                tables["raw_default"], tables["salmon_deseq2"], "raw_default", "salmon_deseq2"
            )
    for name in args.extra_routes:
        if name in tables and name not in ("salmon_deseq2", "raw_default"):
            c_block[f"{name}_vs_raw_full"] = compare_tables(tables[name], tables["raw_full"], name, "raw_full")
            if "salmon_deseq2" in tables:
                c_block[f"{name}_vs_salmon_deseq2"] = compare_tables(tables[name], tables["salmon_deseq2"], name, "salmon_deseq2")

    sanity_gene = args.sanity_gene if args.sanity_gene is not None else ("YOR290C" if args.cohort_id == "E01_yeast_snf2" else "")
    if sanity_gene:
        sg_res = {}
        for k, v in tables.items():
            row = v[v["group_id"].astype(str).str.contains(sanity_gene, case=False, na=False)]
            if len(row):
                sg_res[k] = {
                    "group_id": str(row["group_id"].iloc[0]),
                    "log2fc": float(row["log2fc"].iloc[0]) if pd.notna(row["log2fc"].iloc[0]) else None,
                    "padj": float(row["padj"].iloc[0]) if pd.notna(row["padj"].iloc[0]) else None,
                }
        c_block[f"sanity_gene_{sanity_gene}"] = sg_res
        if args.cohort_id == "E01_yeast_snf2":
            c_block["deleted_gene_YOR290C"] = sg_res

    out[contrast_key] = c_block
    if args.cohort_id == "E01_yeast_snf2" and contrast_key != "layer2_contrast_snf2_vs_wt":
        out["layer2_contrast_snf2_vs_wt"] = c_block
    out["layer2_contrast"] = c_block

    out["layer2_count_agreement_logan_vs_raw_full"] = count_agreement(lg_counts, rw_counts, kcov=lg_kcov)
    if "salmon_deseq2" in routes:
        sal_counts = routes["salmon_deseq2"][0].reindex(samples).fillna(0.0)
        out["layer2_count_agreement_logan_vs_salmon_deseq2"] = count_agreement(lg_counts, sal_counts, kcov=lg_kcov)
        out["layer2_count_agreement_raw_full_vs_salmon_deseq2"] = count_agreement(rw_counts, sal_counts, kcov=None)
    out["layer2_route_effect_paired"] = route_effect(lg_counts, rw_counts, samples)

    if args.ercc_truth or args.taqman_truth:
        sym_map: dict[str, str] = {}
        cat_pq = args.root / "raw_full" / "state" / "panexpr_state" / "catalog" / "catalog.parquet"
        if cat_pq.is_file():
            cdf = pq.read_table(cat_pq, columns=["group_id", "symbol"]).to_pandas()
            sym_map = {str(r.group_id): str(r.symbol) for r in cdf.itertuples(index=False) if r.symbol}
        out["truth_anchor"] = score_ercc_and_taqman(tables, args.ercc_truth, args.taqman_truth, sym_map)

    # ---- Layer 3: mock-group null splits within homogeneous replicate groups ----
    if args.splits > 0 and (args.null_groups or "").lower() != "none":
        null_routes = routes
        null_meta = meta
        if args.null_root is not None and args.null_root.is_dir():
            null_routes = {}
            for name in ("logan", "raw_full", "salmon_deseq2"):
                if (args.null_root / name).is_dir():
                    try:
                        null_routes[name] = load_route(args.null_root / name)
                    except FileNotFoundError:
                        continue
            if "logan" in null_routes:
                ns = list(null_routes["logan"][0].index)
                null_meta = pd.DataFrame({"condition": ["wt"] * len(ns)}, index=ns)

        state_for_null: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, str]] = {}
        for name, (c, a, _cnd, kc, _pre, skind) in null_routes.items():
            state_for_null[name] = (c, a, kc, skind)
        if args.null_root is None and "logan_wrong_read_length" in tables:
            state_for_null["logan_wrong_read_length"] = (
                lg_counts * args.kpf_wrong_factor,
                lg_avar * args.kpf_wrong_factor ** 2,
                lg_kcov,
                "focaloop",
            )

        arm_list = [args.n_arm] if args.n_arm is not None else [int(x) for x in args.null_arms.split(",") if x.strip()]
        cond_series = null_meta[contrast[0]].astype(str) if contrast[0] in null_meta.columns else null_meta["condition"].astype(str)
        if args.null_groups and args.null_groups.lower() != "auto":
            want_grps = [g.strip() for g in args.null_groups.split(",") if g.strip()]
        elif args.cohort_id == "E01_yeast_snf2":
            want_grps = ["wt"]
        else:
            want_grps = sorted(cond_series.unique().tolist())
        pools = [[s for s in cond_series.index if cond_series.loc[s] == g] for g in want_grps]

        null_by_arm: dict[str, Any] = {}
        for n_arm in arm_list:
            null_by_arm[f"arm_{n_arm}"] = run_null_suite(state_for_null, pools, n_arm, args.splits, args.workers)
        if len(arm_list) == 1:
            out["layer3_wildtype_mock_groups"] = null_by_arm[f"arm_{arm_list[0]}"]
        else:
            out["layer3_wildtype_mock_groups"] = null_by_arm[f"arm_{arm_list[0]}"]
            out["layer3_mock_groups_by_arm"] = null_by_arm

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "layer2_route_effect_paired"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
