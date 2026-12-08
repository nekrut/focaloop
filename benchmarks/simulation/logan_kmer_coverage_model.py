#!/usr/bin/env python3
"""Does per-accession k-mer coverage explain the Logan count compression?

Logan keeps a k-mer only when it is seen at least twice within one accession. If k-mer
coverage along a gene is Poisson with mean ``lam``, the expected surviving k-mer mass is
``lam * (1 - exp(-lam))``, so the Logan/raw count ratio should follow

    ratio = plateau * (1 - exp(-lam)),   lam = reads_per_accession * (read_len - 30) * mates / gene_length

where ``plateau`` absorbs k-mers lost to sequencing errors. This script bins real
(sample, gene) pairs by ``lam`` and compares the observed ratio with that curve.

Input: the ``logan/`` and ``raw_full/`` run directories used by ``logan_layer2_3_yeast.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--kmers-per-fragment", type=float, required=True, help="mates x (read length - 30)")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "logan_kmer_coverage_model.json")
    args = ap.parse_args()
    raw = pq.read_table(args.root / "raw_full" / "state" / "panexpr_state" / "target_counts.parquet").to_pandas()
    lg = pq.read_table(args.root / "logan" / "state" / "panexpr_state" / "target_counts.parquet").to_pandas()
    key = ["sample", "group_id"]
    r = raw.groupby(key).agg(raw=("effective_count", "sum"), length=("length_bp", "max")).reset_index()
    l = lg.groupby(key).agg(logan=("effective_count", "sum")).reset_index()
    # the abundance filter acts per accession, so coverage is per accession, not per sample
    acc_per_sample = lg.groupby("sample")["run_id"].nunique()
    m = r.merge(l, on=key, how="left").fillna({"logan": 0.0})
    m = m[(m.raw >= 5) & (m.length >= 200)].copy()
    m["lam"] = m.raw / m["sample"].map(acc_per_sample) * args.kmers_per_fragment / (m.length - 50)
    m["ratio"] = m.logan / m.raw
    edges = [0, 0.1, 0.2, 0.4, 0.8, 1.5, 3, 6, 12, 25, 50, 1e9]
    g = m.groupby(pd.cut(m.lam, edges), observed=True).agg(n=("ratio", "size"), lam=("lam", "median"), observed=("ratio", "median"))
    plateau = float(g.loc[g.lam > 6, "observed"].median())
    g["predicted"] = plateau * (1 - np.exp(-g.lam))
    sub = m[m.logan > 0]
    y = np.log(sub.ratio)
    by_len = {}
    for lo, hi in ((50, 100), (200, 400)):
        s = m[(m.raw >= lo) & (m.raw < hi)]
        by_len[f"raw_{lo}-{hi}"] = {str(k): round(float(v), 3) for k, v in
                                     s.groupby(pd.cut(s.length, [200, 600, 1200, 2500, 1e6]), observed=True).ratio.median().items()}
    out = {
        "plateau": plateau, "accessions_per_sample": int(acc_per_sample.median()),
        "bins": [{"n": int(x.n), "lam": round(float(x.lam), 3), "observed": round(float(x.observed), 3),
                  "predicted": round(float(x.predicted), 3)} for x in g.itertuples()],
        "max_abs_error": float((g.observed - g.predicted).abs().max()),
        "spearman_log_ratio_vs_count": float(pd.Series(np.log(sub.raw).values).corr(pd.Series(y.values), method="spearman")),
        "spearman_log_ratio_vs_kmer_coverage": float(pd.Series(np.log(sub.lam).values).corr(pd.Series(y.values), method="spearman")),
        "ratio_by_gene_length_at_fixed_count": by_len,
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
