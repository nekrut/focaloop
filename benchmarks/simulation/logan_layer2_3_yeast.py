#!/usr/bin/env python3
"""Layers 2 and 3 (real data, expression): Logan route versus raw-read route on one public cohort.

Input is the state directory of ``focaloop expressionloop`` runs on the same manifest:
  logan      ``--logan-mode logan_only``
  raw_full   ``--logan-mode off --no-adaptive-stop --no-zoom --max-byte-fraction 1.0``
  raw_default (optional) ``--logan-mode off`` with shipped defaults

The cohort used here is the yeast 48-replicate study (ENA PRJEB5348): 16 wild-type and
6 snf2-deletion biological replicates, two sequencing lanes each.

Layer 2: agreement of the two routes on a real contrast (snf2 vs wild type) and a paired test
         for genes whose counts differ by route alone.
Layer 3: false-positive calibration under a real null, by splitting the 16 wild-type
         replicates into random mock groups.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from focaloop.panexpr.logan_expr import LOGAN_MIN_QUANTIFIABLE_KMER_COV  # noqa: E402
from focaloop.panexpr.solver import DE_EXCLUDED_BIOTYPES, de_with_uncertainty  # noqa: E402

_STATE: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]] = {}


def load_route(state_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame | None]:
    """Gene-level counts, placement variance, condition, and optional Logan k-mer coverage (samples x genes)."""
    t = pq.read_table(state_dir / "panexpr_state" / "target_counts.parquet").to_pandas()
    bt = t["biotype"].astype(str)
    t = t[~bt.str.startswith("decoy") & ~bt.isin(set(DE_EXCLUDED_BIOTYPES))]
    counts = t.pivot_table(index="sample", columns="group_id", values="effective_count", aggfunc="sum").fillna(0.0)
    avar = t.pivot_table(index="sample", columns="group_id", values="group_assignment_variance", aggfunc="sum").fillna(0.0)
    cond = t.drop_duplicates("sample").set_index("sample")["condition"]
    cov_pq = state_dir / "panexpr_state" / "logan_gene_coverage.parquet"
    kcov: pd.DataFrame | None = None
    if cov_pq.is_file():
        ct = pq.read_table(cov_pq).to_pandas()
        if not ct.empty:
            kcov = ct.pivot_table(index="sample", columns="group_id", values="kmer_coverage", aggfunc="max")
        else:
            kcov = pd.DataFrame(0.0, index=counts.index, columns=counts.columns)
        kcov = kcov.reindex(index=counts.index, columns=counts.columns).fillna(0.0)
    return counts, avar.reindex(index=counts.index, columns=counts.columns).fillna(0.0), cond.reindex(counts.index), kcov


def de(
    counts: pd.DataFrame,
    avar: pd.DataFrame,
    meta: pd.DataFrame,
    contrast: list[str],
    design: str = "~condition",
    kcov: pd.DataFrame | None = None,
) -> pd.DataFrame:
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


def _null_split(task: tuple[str, int, int]) -> dict:
    route, seed, n_arm = task
    counts, avar, kcov = _STATE[route]
    rng = np.random.default_rng(seed)
    wt = [s for s in counts.index if s.startswith("wt")]
    pick = list(rng.choice(wt, 2 * n_arm, replace=False))
    a, b = pick[:n_arm], pick[n_arm:]
    meta = pd.DataFrame({"condition": ["a"] * n_arm + ["b"] * n_arm}, index=a + b)
    k_sub = kcov.loc[a + b] if kcov is not None else None
    d = de(counts.loc[a + b], avar.loc[a + b], meta, ["condition", "a", "b"], kcov=k_sub)
    p = d["pvalue"].to_numpy(dtype=float)
    q = d["padj"].to_numpy(dtype=float)
    ok = ~np.isnan(p)
    return {"route": route, "seed": seed, "n_arm": n_arm, "n_with_p": int(ok.sum()), "n_in_bh": int((~np.isnan(q)).sum()),
            "n_calls": int((q < 0.05).sum()), "p_lt_05": int((p[ok] < 0.05).sum()), "p_lt_01": int((p[ok] < 0.01).sum()),
            "called": sorted(d.loc[q < 0.05, "group_id"].tolist())}


def compare_tables(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> dict:
    A = a.set_index("group_id")
    B = b.set_index("group_id")
    idx = A.index.intersection(B.index)
    A, B = A.loc[idx], B.loc[idx]
    ca, cb = (A["padj"] < 0.05), (B["padj"] < 0.05)
    both = A["log2fc"].notna() & B["log2fc"].notna()
    expr = both & (A["streamed_reads"] >= 20) & (B["streamed_reads"] >= 20)
    la, lb = A.loc[expr, "log2fc"], B.loc[expr, "log2fc"]
    strong = expr & (cb | ca)
    opp = strong & ca & cb & (np.sign(A["log2fc"]) != np.sign(B["log2fc"]))
    slope = float(np.polyfit(lb[cb[expr]], la[cb[expr]], 1)[0]) if int(cb[expr].sum()) > 10 else None
    return {
        "genes_compared": int(len(idx)),
        f"calls_{name_a}": int(ca.sum()), f"calls_{name_b}": int(cb.sum()),
        "calls_both": int((ca & cb).sum()), f"only_{name_a}": int((ca & ~cb).sum()), f"only_{name_b}": int((~ca & cb).sum()),
        "jaccard": float((ca & cb).sum() / max(1, (ca | cb).sum())),
        "opposite_sign_among_both": int(opp.sum()),
        "lfc_pearson_expressed": float(np.corrcoef(la, lb)[0, 1]),
        "lfc_spearman_expressed": float(pd.Series(la.values).corr(pd.Series(lb.values), method="spearman")),
        f"lfc_slope_{name_a}_on_{name_b}_among_{name_b}_calls": slope,
        "median_abs_lfc_diff_expressed": float((la - lb).abs().median()),
        f"tested_{name_a}": int(A["padj"].notna().sum()), f"tested_{name_b}": int(B["padj"].notna().sum()),
    }


def count_agreement(logan: pd.DataFrame, raw: pd.DataFrame) -> dict:
    cols = logan.columns.union(raw.columns)
    lg = logan.reindex(columns=cols).fillna(0.0)
    rw = raw.reindex(index=lg.index, columns=cols).fillna(0.0)
    tot = (lg.sum(axis=1) / rw.sum(axis=1))
    l, r = lg.to_numpy(), rw.to_numpy()
    ok = r >= 20
    ratio = l[ok] / r[ok]
    bins = {}
    for lo, hi in [(1, 5), (5, 10), (10, 20), (20, 50), (50, 200), (200, 1000), (1000, 1e12)]:
        m = (r >= lo) & (r < hi)
        if m.any():
            bins[f"{int(lo)}-{'inf' if hi > 1e9 else int(hi)}"] = {
                "n": int(m.sum()), "median_ratio": float(np.median(l[m] / r[m])),
                "frac_logan_zero": float((l[m] == 0).mean()),
            }
    per_gene = np.log2((l.sum(axis=0) + 1) / (r.sum(axis=0) + 1))
    exprg = r.sum(axis=0) >= 20 * l.shape[0]
    return {
        "library_total_ratio_logan_over_raw": {"min": float(tot.min()), "median": float(tot.median()), "max": float(tot.max())},
        "median_ratio_raw_ge20": float(np.median(ratio)),
        "frac_within_25pct_raw_ge20": float((np.abs(ratio - 1) <= 0.25).mean()),
        "pearson_log_counts_raw_ge20": float(np.corrcoef(np.log2(l[ok] + 1), np.log2(r[ok] + 1))[0, 1]),
        "by_raw_count": bins,
        "genes_expressed": int(exprg.sum()),
        "genes_logan_over_2x": int((per_gene[exprg] > 1).sum()),
        "genes_logan_under_half": int((per_gene[exprg] < -1).sum()),
        "logan_only_mass_frac": float(l[r == 0].sum() / max(1.0, l.sum())),
    }


def route_effect(logan: pd.DataFrame, raw: pd.DataFrame, samples: list[str]) -> dict:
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
        "libraries": len(samples), "genes_tested": int((~np.isnan(q)).sum()),
        "route_associated_genes_fdr05": int(sig.sum()),
        "route_associated_abs_lfc_ge_0.5": int((sig & (np.abs(lfc) >= 0.5)).sum()),
        "route_associated_abs_lfc_ge_1": int((sig & (np.abs(lfc) >= 1.0)).sum()),
        "median_abs_route_lfc": float(np.nanmedian(np.abs(lfc))),
        "top_route_genes": d.loc[sig].assign(a=lambda x: x["log2fc"].abs()).sort_values("a", ascending=False)
                            .head(15)[["group_id", "log2fc", "base_mean"]].round(3).to_dict("records"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="directory holding logan/, raw_full/ and optionally raw_default/")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "logan_layer2_3_yeast.json")
    ap.add_argument("--splits", type=int, default=40)
    ap.add_argument("--n-arm", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kpf-wrong-factor", type=float, default=21.0 / 70.0,
                    help="scale applied to Logan counts to emulate the read-length fallback (true k-mers per read / assumed)")
    ap.add_argument("--extra-routes", nargs="*", default=[], help="further run directories under --root to compare with raw_full")
    args = ap.parse_args()

    routes = {}
    for name in ("logan", "raw_full", "raw_default", *args.extra_routes):
        sd = args.root / name / "state"
        if (sd / "panexpr_state" / "target_counts.parquet").is_file():
            routes[name] = load_route(sd)
    if "logan" not in routes or "raw_full" not in routes:
        raise SystemExit("need both logan/ and raw_full/ state directories")
    lg_counts, lg_avar, cond, lg_kcov = routes["logan"]
    samples = list(lg_counts.index)
    meta = pd.DataFrame({"condition": cond.loc[samples].astype(str)}, index=samples)
    contrast = ["condition", "snf2", "wt"]
    out: dict = {"cohort": "ENA PRJEB5348 (yeast, 16 wild type + 6 snf2 deletion, 2 lanes each)", "samples": len(samples)}

    # ---- Layer 2: real contrast through each route ----
    tables = {}
    for name, (c, a, _cnd, kc) in routes.items():
        tables[name] = de(c.loc[samples], a.loc[samples], meta, contrast, kcov=(kc.loc[samples] if kc is not None else None))
    scaled = lg_counts * args.kpf_wrong_factor
    tables["logan_wrong_read_length"] = de(
        scaled.loc[samples],
        (lg_avar * args.kpf_wrong_factor ** 2).loc[samples],
        meta,
        contrast,
        kcov=(lg_kcov.loc[samples] if lg_kcov is not None else None),
    )
    out["layer2_contrast_snf2_vs_wt"] = {
        "calls": {k: int((v["padj"] < 0.05).sum()) for k, v in tables.items()},
        "tested": {k: int(v["padj"].notna().sum()) for k, v in tables.items()},
        "logan_vs_raw_full": compare_tables(tables["logan"], tables["raw_full"], "logan", "raw_full"),
        "logan_wrong_read_length_vs_raw_full": compare_tables(tables["logan_wrong_read_length"], tables["raw_full"], "logan", "raw_full"),
    }
    if "raw_default" in tables:
        out["layer2_contrast_snf2_vs_wt"]["raw_default_vs_raw_full"] = compare_tables(tables["raw_default"], tables["raw_full"], "raw_default", "raw_full")
        out["layer2_contrast_snf2_vs_wt"]["logan_vs_raw_default"] = compare_tables(tables["logan"], tables["raw_default"], "logan", "raw_default")
    for name in args.extra_routes:
        if name in tables:
            out["layer2_contrast_snf2_vs_wt"][f"{name}_vs_raw_full"] = compare_tables(tables[name], tables["raw_full"], name, "raw_full")
    # the deleted gene itself
    snf2 = {}
    for k, v in tables.items():
        row = v[v["group_id"].astype(str).str.contains("YOR290C")]
        if len(row):
            snf2[k] = {"log2fc": float(row["log2fc"].iloc[0]), "padj": float(row["padj"].iloc[0])}
    out["layer2_contrast_snf2_vs_wt"]["deleted_gene_YOR290C"] = snf2
    out["layer2_count_agreement_logan_vs_raw_full"] = count_agreement(lg_counts, routes["raw_full"][0])
    out["layer2_route_effect_paired"] = route_effect(lg_counts, routes["raw_full"][0], samples)

    # ---- Layer 3: mock-group null among wild-type replicates ----
    _STATE["logan"] = (lg_counts, lg_avar, lg_kcov)
    _STATE["raw_full"] = (routes["raw_full"][0], routes["raw_full"][1], routes["raw_full"][3])
    _STATE["logan_wrong_read_length"] = (scaled, lg_avar * args.kpf_wrong_factor ** 2, lg_kcov)
    if "raw_default" in routes:
        _STATE["raw_default"] = (routes["raw_default"][0], routes["raw_default"][1], routes["raw_default"][3])
    for name in args.extra_routes:
        if name in routes:
            _STATE[name] = (routes[name][0], routes[name][1], routes[name][3])
    tasks = [(r, 1000 + i, args.n_arm) for r in _STATE for i in range(args.splits)]
    with Pool(args.workers) as pool:
        res = pool.map(_null_split, tasks)
    null = {}
    for r in _STATE:
        rs = [x for x in res if x["route"] == r]
        n_p = sum(x["n_with_p"] for x in rs)
        calls = np.array([x["n_calls"] for x in rs])
        null[r] = {
            "splits": len(rs), "n_per_arm": args.n_arm,
            "null_frac_p_lt_05": sum(x["p_lt_05"] for x in rs) / n_p,
            "null_frac_p_lt_01": sum(x["p_lt_01"] for x in rs) / n_p,
            "mean_false_calls": float(calls.mean()), "median_false_calls": float(np.median(calls)),
            "max_false_calls": int(calls.max()), "frac_splits_with_false_call": float((calls > 0).mean()),
            "mean_genes_in_bh": float(np.mean([x["n_in_bh"] for x in rs])),
        }
    # same splits, so compare call sets split by split
    by_seed: dict[int, dict[str, set]] = {}
    for x in res:
        by_seed.setdefault(x["seed"], {})[x["route"]] = set(x["called"])
    lo = [len(v["logan"] - v["raw_full"]) for v in by_seed.values()]
    ro = [len(v["raw_full"] - v["logan"]) for v in by_seed.values()]
    null["paired_by_split"] = {"mean_false_calls_logan_only": float(np.mean(lo)), "mean_false_calls_raw_only": float(np.mean(ro)),
                               "splits_logan_more": int(sum(len(v["logan"]) > len(v["raw_full"]) for v in by_seed.values())),
                               "splits_raw_more": int(sum(len(v["logan"]) < len(v["raw_full"]) for v in by_seed.values()))}
    out["layer3_wildtype_mock_groups"] = null
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "layer2_route_effect_paired"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
