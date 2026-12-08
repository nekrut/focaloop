#!/usr/bin/env python3
"""Layer 1 (synthetic, expression): Logan unitig route versus raw-read route against known truth.

For each simulated cohort (3 vs 3 samples on the E. coli K-12 gene catalog):
  1. draw true fragment counts per gene (negative binomial, optional true changes),
  2. simulate unstranded 2x100 bp read pairs from the gene sequences,
  3. build Logan-format unitigs per sample (k=31, k-mers seen once dropped, mean abundance),
  4. raw route:   ``focaloop expressionloop --logan-mode off --no-adaptive-stop --no-zoom --max-byte-fraction 1.0``,
  5. Logan route: ``run_logan_expression_cohort`` on the same catalog with the local unitigs,
  6. score both count tables and both DE tables against the simulated truth.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import logan_synth as L  # noqa: E402

READ_LEN = 100
MIN_TEMPLATE = 150
ERR = 0.003
FRAG_MEAN = 200.0


def load_catalog(cat_dir: Path):
    from focaloop.panexpr.catalog import Catalog
    return Catalog.load(cat_dir)


def simulate_cohort(cat, out: Path, *, seed: int, pairs_per_sample: float, n_per_arm: int, frac_de: float,
                    disp: float, threads: int) -> dict:
    rng = np.random.default_rng(seed)
    genes = [t for t in cat.targets.values() if not t.is_decoy and len(t.seq) >= MIN_TEMPLATE]
    seqs = [L.encode(t.seq, rng) for t in genes]
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    concat = np.concatenate(seqs)
    g = len(genes)
    # abundance per gene is fragments, so longer genes are not automatically more covered per base
    pi = rng.lognormal(0.0, 1.6, g)
    pi /= pi.sum()
    is_de = np.zeros(g, dtype=bool)
    lfc = np.zeros(g)
    n_de = int(round(frac_de * g))
    if n_de:
        idx = rng.choice(g, n_de, replace=False)
        is_de[idx] = True
        lfc[idx] = rng.uniform(0.5, 2.0, n_de) * rng.choice([-1.0, 1.0], n_de)
    samples = [f"{c}{i + 1}" for c in ("a", "b") for i in range(n_per_arm)]
    cond = ["a"] * n_per_arm + ["b"] * n_per_arm
    truth = np.zeros((len(samples), g), dtype=np.int64)
    out.mkdir(parents=True, exist_ok=True)
    unitig_stats = {}
    for si, s in enumerate(samples):
        rate = pi * (2.0 ** lfc if cond[si] == "a" else 1.0)
        lib = pairs_per_sample * math.exp(rng.normal(0.0, 0.25))
        cnt = rng.poisson(rate * rng.gamma(1.0 / disp, disp, g) * lib)
        truth[si] = cnt
        tidx = np.repeat(np.arange(g), cnt)
        rng.shuffle(tidx)
        r1, r2 = out / f"{s}_1.fastq", out / f"{s}_2.fastq"
        w = L.ReadWriter(r1, r2)
        L.simulate_pairs(rng, concat, offs, lens, tidx, w, read_len=READ_LEN, frag_mean=FRAG_MEAN, err=ERR)
        w.close()
        unitig_stats[s] = L.build_logan_unitigs([r1, r2], out / f"{s}.unitigs.fa", s.upper(), threads=threads)
        unitig_stats[s]["fastq_bytes"] = r1.stat().st_size + r2.stat().st_size
    man = out / "manifest.tsv"
    man.write_text("sample_id\tcondition\n" + "".join(f"{s}\t{c}\n" for s, c in zip(samples, cond)))
    tdf = pd.DataFrame(truth, index=samples, columns=[t.group_id for t in genes])
    tdf.to_parquet(out / "truth_counts.parquet")
    meta = pd.DataFrame({
        "group_id": [t.group_id for t in genes], "gene_id": [t.gene_id for t in genes],
        "length": lens, "is_de": is_de, "true_lfc": lfc, "strand": [t.strand for t in genes],
        "contig": [t.contig for t in genes], "start": [t.start_1b for t in genes], "end": [t.end_1b for t in genes],
        "biotype": [t.biotype for t in genes],
    })
    meta.to_parquet(out / "truth_genes.parquet")
    return {"samples": samples, "cond": cond, "unitig_stats": unitig_stats}


def run_raw(out: Path, samples: list[str], ref_fa: Path, ref_gff: Path, threads: int) -> dict:
    raw = out / "raw"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir()
    cmd = [
        sys.executable, "-m", "focaloop.cli", "expressionloop", "--manifest", str(out / "manifest.tsv"),
        "--allow-local-manifest-paths", "--ref-fasta", str(ref_fa), "--ref-gtf", str(ref_gff),
        "--reads-r1", *[str(out / f"{s}_1.fastq") for s in samples],
        "--reads-r2", *[str(out / f"{s}_2.fastq") for s in samples],
        "--read-ids", *samples, "--contrast", "condition:a:b", "--organism-mode", "prokaryotic",
        "--logan-mode", "off", "--no-adaptive-stop", "--no-zoom", "--max-byte-fraction", "1.0", "--threads", str(threads),
        "--state-dir", str(raw / "state"), "--out-de", str(raw / "de.tsv"), "--out-report", str(raw / "report.html"),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    (raw / "log.txt").write_text(res.stdout + "\n" + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"raw route failed: {res.stderr[-1500:]}")
    return {"wall_s": time.time() - t0}


def run_logan(out: Path, samples: list[str], ref_gff: Path, threads: int) -> dict:
    from focaloop.panexpr.logan_expr import run_logan_expression_cohort
    from focaloop.runners_expression import resolve_expression_manifest
    lg = out / "logan"
    shutil.rmtree(lg, ignore_errors=True)
    lg.mkdir()
    cat = load_catalog(out / "raw" / "state" / "catalog")
    manifest, meta_df, _ = resolve_expression_manifest(
        out / "manifest.tsv",
        reads_r1=[str(out / f"{s}_1.fastq") for s in samples],
        reads_r2=[str(out / f"{s}_2.fastq") for s in samples],
        read_ids=samples, allow_local_manifest_paths=True,
    )
    umap = {r.run_id: out / f"{r.sample}.unitigs.fa" for r in manifest.rna_runs}
    for r in manifest.rna_runs:
        # the route reads k-mers per fragment from run metadata; supply the simulated read length
        r.extra["_ena_meta"] = {"kmers_per_frag": float(2 * (READ_LEN - 30))}
    logs: list[str] = []
    t0 = time.time()
    res = run_logan_expression_cohort(
        catalog=cat, manifest=manifest, sample_meta_df=meta_df, contrast_list=["condition", "a", "b"],
        design="~condition", gtf_path=ref_gff, work_dir=lg / "work", pan_state_dir=lg / "state",
        threads=threads, local_unitig_map=umap, log=logs.append,
    )
    res["de_raw"].to_csv(lg / "de_raw.tsv", sep="\t", index=False)
    (lg / "log.txt").write_text("\n".join(logs))
    return {"wall_s": time.time() - t0, "aligner": res.get("aligner"),
            "kpf": {k: v for k, v in (res.get("run_kpf") or {}).items()} if isinstance(res.get("run_kpf"), dict) else None}


def find_counts(state_root: Path) -> Path:
    hits = sorted(state_root.rglob("target_counts.parquet"))
    if not hits:
        raise FileNotFoundError(f"no target_counts.parquet under {state_root}")
    return hits[0]


def gene_counts(parquet: Path, samples: list[str]) -> pd.DataFrame:
    t = pq.read_table(parquet, columns=["sample", "group_id", "effective_count", "biotype"]).to_pandas()
    t = t[~t["biotype"].astype(str).str.startswith("decoy")]
    return t.pivot_table(index="sample", columns="group_id", values="effective_count", aggfunc="sum").reindex(samples).fillna(0.0)


def score_counts(est: pd.DataFrame, truth: pd.DataFrame, genes: pd.DataFrame) -> dict:
    cols = list(truth.columns)
    e = est.reindex(columns=cols).fillna(0.0).to_numpy(dtype=float)
    t = truth.to_numpy(dtype=float)
    tot_ratio = e.sum(axis=1) / np.maximum(1.0, t.sum(axis=1))
    ok = t >= 20
    ratio = e[ok] / t[ok]
    lr = np.log2(np.maximum(ratio, 1e-6))
    # detection by true depth bin
    bins = [(1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 200), (200, 1e12)]
    by_bin = {}
    for lo, hi in bins:
        m = (t >= lo) & (t < hi)
        if m.any():
            by_bin[f"{int(lo)}-{'inf' if hi > 1e9 else int(hi)}"] = {
                "n": int(m.sum()),
                "frac_detected": float((e[m] > 0).mean()),
                "median_ratio": float(np.median(e[m] / t[m])),
                "sum_ratio": float(e[m].sum() / t[m].sum()),
            }
    ln = genes.set_index("group_id").reindex(cols)["length"].to_numpy()
    by_len = {}
    for lo, hi in [(150, 300), (300, 600), (600, 1200), (1200, 2500), (2500, 1e9)]:
        m = ok & ((ln >= lo) & (ln < hi))[None, :]
        if m.any():
            by_len[f"{int(lo)}-{'inf' if hi > 1e8 else int(hi)}"] = {"n": int(m.sum()), "median_ratio": float(np.median(e[m] / t[m]))}
    # noise beyond Poisson: residual variance of est around truth on the count scale, relative to truth
    resid = (e[ok] - t[ok] * np.median(ratio))
    disp_like = float(np.median(resid ** 2 / np.maximum(t[ok], 1.0)))
    return {
        "library_total_ratio": [float(x) for x in tot_ratio],
        "median_ratio_ge20": float(np.median(ratio)),
        "iqr_log2_ratio_ge20": [float(np.percentile(lr, 25)), float(np.percentile(lr, 75))],
        "frac_within_10pct_ge20": float((np.abs(ratio - 1.0) <= 0.10).mean()),
        "frac_within_25pct_ge20": float((np.abs(ratio - 1.0) <= 0.25).mean()),
        "pearson_log_ge20": float(np.corrcoef(np.log2(e[ok] + 1), np.log2(t[ok] + 1))[0, 1]),
        "frac_zero_but_true_ge20": float((e[ok] == 0).mean()),
        "false_positive_mass_frac": float(e[t == 0].sum() / max(1.0, e.sum())),
        "median_sq_resid_over_truth": disp_like,
        "by_true_count": by_bin,
        "by_gene_length": by_len,
    }


def score_de(de: pd.DataFrame, genes: pd.DataFrame) -> dict:
    key = "group_id" if "group_id" in de.columns else None
    if key is None:
        for c in ("gene_id", "gene", "feature_id"):
            if c in de.columns:
                key = c
                break
    gcol = "group_id" if key == "group_id" else "gene_id"
    d = de.drop_duplicates(key).set_index(key)
    g = genes.set_index(gcol)
    d = d.reindex(g.index)
    padj = pd.to_numeric(d["padj"], errors="coerce").to_numpy()
    pval = pd.to_numeric(d["pvalue"], errors="coerce").to_numpy()
    lfc = pd.to_numeric(d["log2fc"] if "log2fc" in d.columns else d["log2FoldChange"], errors="coerce").to_numpy()
    is_de = g["is_de"].to_numpy()
    call = padj < 0.05
    n_calls = int(call.sum())
    null_p = pval[~is_de & ~np.isnan(pval)]
    alt = is_de & ~np.isnan(lfc)
    return {
        "n_tested": int((~np.isnan(padj)).sum()),
        "n_calls": n_calls,
        "n_false_calls": int((call & ~is_de).sum()),
        "fdp": float((call & ~is_de).sum() / n_calls) if n_calls else 0.0,
        "tpr": float((call & is_de).sum() / is_de.sum()) if is_de.sum() else None,
        "null_frac_p_lt_05": float((null_p < 0.05).mean()) if len(null_p) else None,
        "lfc_rmse_true_de": float(np.sqrt(np.mean((lfc[alt] - g["true_lfc"].to_numpy()[alt]) ** 2))) if alt.any() else None,
        "lfc_slope_true_de": float(np.polyfit(g["true_lfc"].to_numpy()[alt], lfc[alt], 1)[0]) if alt.sum() > 10 else None,
    }


def antisense_pairs(genes: pd.DataFrame) -> set[str]:
    """Genes overlapping another gene on the opposite strand by at least 31 bp."""
    out: set[str] = set()
    for _, df in genes.groupby("contig"):
        df = df.sort_values("start")
        rows = df[["group_id", "start", "end", "strand"]].to_numpy()
        for i in range(len(rows)):
            j = i + 1
            while j < len(rows) and rows[j][1] <= rows[i][2] - 30:
                if rows[j][3] != rows[i][3] and min(rows[i][2], rows[j][2]) - rows[j][1] + 1 >= 31:
                    out.add(rows[i][0])
                    out.add(rows[j][0])
                j += 1
    return out


def run_one(args, label: str, seed: int, pairs: float, frac_de: float) -> dict:
    out = args.work / label
    shutil.rmtree(out, ignore_errors=True)
    cat0 = load_catalog(args.catalog)
    sim = simulate_cohort(cat0, out, seed=seed, pairs_per_sample=pairs, n_per_arm=args.n_per_arm,
                          frac_de=frac_de, disp=args.disp, threads=args.threads)
    samples = sim["samples"]
    raw_info = run_raw(out, samples, args.ref_fasta, args.ref_gff, args.threads)
    logan_info = run_logan(out, samples, args.ref_gff, args.threads)
    truth = pd.read_parquet(out / "truth_counts.parquet")
    genes = pd.read_parquet(out / "truth_genes.parquet")
    raw_counts = gene_counts(find_counts(out / "raw" / "state"), samples)
    logan_counts = gene_counts(find_counts(out / "logan" / "state"), samples)
    raw_counts.to_parquet(out / "raw_counts.parquet")
    logan_counts.to_parquet(out / "logan_counts.parquet")
    anti = antisense_pairs(genes)
    tsub = truth[[c for c in truth.columns if c in anti]]
    rec = {
        "label": label, "seed": seed, "pairs_per_sample": pairs, "frac_de": frac_de,
        "n_genes": int(truth.shape[1]), "n_antisense_overlap_genes": len(anti),
        "raw": {"info": raw_info, "counts": score_counts(raw_counts, truth, genes),
                "de": score_de(pd.read_csv(out / "raw" / "de.tsv", sep="\t"), genes)},
        "logan": {"info": logan_info, "counts": score_counts(logan_counts, truth, genes),
                  "de": score_de(pd.read_csv(out / "logan" / "de_raw.tsv", sep="\t"), genes)},
        "antisense_subset": {
            "raw": score_counts(raw_counts, tsub, genes) if len(anti) else None,
            "logan": score_counts(logan_counts, tsub, genes) if len(anti) else None,
        },
        "wire": {
            "fastq_bytes": int(sum(v["fastq_bytes"] for v in sim["unitig_stats"].values())),
            "unitig_bytes": int(sum(v["bytes"] for v in sim["unitig_stats"].values())),
        },
    }
    if not args.keep_reads:
        for s in samples:
            for f in (out / f"{s}_1.fastq", out / f"{s}_2.fastq"):
                f.unlink(missing_ok=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, required=True, help="saved Catalog directory used as the transcript source")
    ap.add_argument("--ref-fasta", type=Path, required=True)
    ap.add_argument("--ref-gff", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "logan_layer1_expression.json")
    ap.add_argument("--n-per-arm", type=int, default=3)
    ap.add_argument("--disp", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--null-cohorts", type=int, default=3)
    ap.add_argument("--spike-cohorts", type=int, default=3)
    ap.add_argument("--pairs", type=float, default=1_000_000)
    ap.add_argument("--shallow-pairs", type=float, default=150_000)
    ap.add_argument("--keep-reads", action="store_true")
    ap.add_argument("--read-len", type=int, default=100)
    ap.add_argument("--err", type=float, default=0.003, help="per-base substitution rate")
    ap.add_argument("--frag-mean", type=float, default=None, help="mean fragment length (default: 2 x read length)")
    args = ap.parse_args()
    global READ_LEN, MIN_TEMPLATE, ERR, FRAG_MEAN
    READ_LEN, ERR = args.read_len, args.err
    MIN_TEMPLATE = max(150, READ_LEN)
    FRAG_MEAN = args.frag_mean if args.frag_mean is not None else 2.0 * READ_LEN
    plan = []
    for i in range(args.spike_cohorts):
        plan.append((f"spike_{i}", 100 + i, args.pairs, 0.10))
    for i in range(args.null_cohorts):
        plan.append((f"null_{i}", 200 + i, args.pairs, 0.0))
    if args.shallow_pairs > 0:
        plan.append(("spike_shallow", 300, args.shallow_pairs, 0.10))
    recs = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for label, seed, pairs, fde in plan:
        t0 = time.time()
        rec = run_one(args, label, seed, pairs, fde)
        rec["wall_s"] = time.time() - t0
        recs.append(rec)
        args.out.write_text(json.dumps({"description": "Layer 1 synthetic Logan vs raw, expression", "read_len": READ_LEN,
                                        "err": ERR, "frag_mean": FRAG_MEAN, "cohorts": recs}, indent=1) + "\n")
        print(f"{label}: raw median ratio {rec['raw']['counts']['median_ratio_ge20']:.3f}, "
              f"logan median ratio {rec['logan']['counts']['median_ratio_ge20']:.3f}, {rec['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
