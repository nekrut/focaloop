#!/usr/bin/env python3
"""Phase 3 pooled analysis across the 30-cohort Logan-versus-reads panel (PLAN.md).

Aggregates ``benchmarks/logan_panel/results/<cohort_id>.json`` into
``benchmarks/logan_panel/results/phase3_panel_summary.json`` covering:
  1. Operating range: LFC slope, DE Jaccard, count ratio, variant recall/precision,
     and metagenomic recall/precision as functions of read length and k-mer coverage.
  2. Model validation: split expression cohorts into odd-indexed discovery vs even-indexed
     holdout halves and evaluate out-of-cohort count-ratio stability across k-mer coverage bins.
  3. Calibration: mock-group null distributions (E01 8v8 & 20v20, E09 5v5, E14 5v5).
  4. Footprint: input bytes and wall-clock time per arm across Jetstream2 m3.2xl nodes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "phase3_panel_summary.json")
    args = ap.parse_args()

    files = sorted(p for p in args.results_dir.glob("*.json") if p.name != "phase3_panel_summary.json")
    cohorts = {p.stem: json.loads(p.read_text()) for p in files}

    expr_summary: list[dict[str, Any]] = []
    kcov_by_cohort: dict[str, dict[str, float]] = {}
    null_summary: dict[str, Any] = {}
    footprint_rows: list[dict[str, Any]] = []

    for cid, d in sorted(cohorts.items()):
        prov = d.get("provenance", {})
        if cid.startswith("E"):
            cblk = d.get("layer2_contrast") or next((v for k, v in d.items() if k.startswith("layer2_contrast_")), {})
            lv_rw = cblk.get("logan_vs_raw_full", {})
            lv_sa = cblk.get("logan_vs_salmon_deseq2", {})
            rw_sa = cblk.get("raw_full_vs_salmon_deseq2", {})
            ca_rw = d.get("layer2_count_agreement_logan_vs_raw_full", {})
            rl = prov.get("median_read_len_bp")
            am = prov.get("arm_metrics", {})
            lg_b = am.get("logan", {}).get("sum_logan_bytes") or am.get("logan", {}).get("total_logan_bytes") or am.get("logan", {}).get("sum_bytes_downloaded")
            rw_b = am.get("raw_full", {}).get("sum_bytes_downloaded") or am.get("raw_full", {}).get("total_bytes_downloaded")
            sa_b = am.get("salmon_deseq2", {}).get("input_bytes")
            lg_s = am.get("logan", {}).get("wall_s")
            rw_s = am.get("raw_full", {}).get("wall_s")
            sa_s = am.get("salmon_deseq2", {}).get("total_wall_s")

            expr_summary.append({
                "cohort_id": cid,
                "samples": d.get("samples"),
                "read_len_bp": rl,
                "calls_logan": cblk.get("calls", {}).get("logan"),
                "calls_raw_full": cblk.get("calls", {}).get("raw_full"),
                "calls_salmon_deseq2": cblk.get("calls", {}).get("salmon_deseq2"),
                "slope_logan_on_raw_full": lv_rw.get("lfc_slope_logan_on_raw_full_among_raw_full_calls"),
                "slope_logan_on_salmon_deseq2": lv_sa.get("lfc_slope_logan_on_salmon_deseq2_among_salmon_deseq2_calls"),
                "slope_raw_full_on_salmon_deseq2": rw_sa.get("lfc_slope_raw_full_on_salmon_deseq2_among_salmon_deseq2_calls"),
                "jaccard_logan_vs_raw_full": lv_rw.get("jaccard"),
                "jaccard_logan_vs_salmon_deseq2": lv_sa.get("jaccard"),
                "jaccard_raw_full_vs_salmon_deseq2": rw_sa.get("jaccard"),
                "opposite_sign_logan_vs_raw_full": lv_rw.get("opposite_sign_among_both"),
                "median_count_ratio_kcov_gt_05": ca_rw.get("median_ratio_kcov_gt_05"),
                "not_quantifiable_low_kcov": lv_rw.get("not_quantifiable_logan"),
                "truth_anchor": d.get("truth_anchor"),
            })
            kbins = ca_rw.get("by_kmer_coverage", {})
            if kbins:
                kcov_by_cohort[cid] = {k: float(v["median_ratio"]) for k, v in kbins.items() if v.get("median_ratio") is not None}
            if "layer3_mock_groups_by_arm" in d:
                null_summary[cid] = d["layer3_mock_groups_by_arm"]
            elif "layer3_wildtype_mock_groups" in d and "skipped" not in d["layer3_wildtype_mock_groups"]:
                null_summary[cid] = d["layer3_wildtype_mock_groups"]
            footprint_rows.append({
                "cohort_id": cid, "engine": "expression",
                "logan_bytes": lg_b, "reads_bytes": rw_b or sa_b,
                "byte_reduction_x": round((rw_b or sa_b) / lg_b, 2) if (lg_b and (rw_b or sa_b)) else None,
                "logan_wall_s": lg_s, "reads_full_wall_s": rw_s, "independent_wall_s": sa_s,
                "speedup_vs_reads_full_x": round(rw_s / lg_s, 2) if (lg_s and rw_s) else None,
                "speedup_vs_independent_x": round(sa_s / lg_s, 2) if (lg_s and sa_s) else None,
            })

    # Split-half model validation across expression cohorts
    e_ids = sorted(kcov_by_cohort)
    train_ids = e_ids[::2]
    test_ids = e_ids[1::2]
    all_bins = ["0-0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", "4-8", "8-inf"]
    split_half_validation = {"train_cohorts": train_ids, "test_cohorts": test_ids, "bins": {}}
    for b in all_bins:
        tr_vals = [kcov_by_cohort[c][b] for c in train_ids if b in kcov_by_cohort[c]]
        te_vals = [kcov_by_cohort[c][b] for c in test_ids if b in kcov_by_cohort[c]]
        if tr_vals and te_vals:
            pred = float(np.median(tr_vals))
            obs = float(np.median(te_vals))
            split_half_validation["bins"][b] = {
                "train_median_ratio": round(pred, 4),
                "test_median_ratio": round(obs, 4),
                "abs_prediction_error": round(abs(obs - pred), 4),
                "test_iqr": [round(float(np.percentile(te_vals, 25)), 4), round(float(np.percentile(te_vals, 75)), 4)],
            }

    var_summary: dict[str, Any] = {}
    meta_summary: dict[str, Any] = {}
    for cid, d in sorted(cohorts.items()):
        if cid.startswith("V"):
            var_summary[cid] = d.get("summary") or d.get("giab_v421_scores") or {
                "n_cells_or_isolates": len(d.get("cells") or d.get("isolates") or {}),
            }
            if "summary" in d and "total_logan_bytes" in d["summary"]:
                s = d["summary"]
                lw = s.get("total_wall_s_by_route", {}).get("logan")
                rw = s.get("total_wall_s_by_route", {}).get("raw")
                bw = s.get("total_wall_s_by_route", {}).get("baseline")
                lb = s.get("total_logan_bytes")
                fb = s.get("total_fastq_bytes")
                footprint_rows.append({
                    "cohort_id": cid, "engine": "variants",
                    "logan_bytes": lb, "reads_bytes": fb,
                    "byte_reduction_x": round(fb / lb, 2) if (lb and fb) else None,
                    "logan_wall_s": lw, "reads_full_wall_s": rw, "independent_wall_s": bw,
                    "speedup_vs_reads_full_x": round(rw / lw, 2) if (lw and rw) else None,
                    "speedup_vs_independent_x": round(bw / lw, 2) if (lw and bw) else None,
                })
        elif cid.startswith("M"):
            meta_summary[cid] = {
                "n_samples": d.get("n_samples"),
                "concordance": d.get("concordance"),
                "mock_truth_evaluation": d.get("mock_truth_evaluation"),
                "amr_panel_detection": d.get("amr_panel_detection"),
            }
            am = d.get("provenance", {}).get("arm_metrics", {})
            if "metaloop_logan" in am and "metaloop_reads" in am:
                lb = am["metaloop_logan"].get("input_bytes")
                fb = am["metaloop_reads"].get("input_bytes")
                lw = am["metaloop_logan"].get("total_wall_s")
                rw = am["metaloop_reads"].get("total_wall_s")
                sw = am.get("independent_sylph_reads", {}).get("total_wall_s")
                footprint_rows.append({
                    "cohort_id": cid, "engine": "metagenomics",
                    "logan_bytes": lb, "reads_bytes": fb,
                    "byte_reduction_x": round(fb / lb, 2) if (lb and fb) else None,
                    "logan_wall_s": lw, "reads_full_wall_s": rw, "independent_wall_s": sw,
                    "speedup_vs_reads_full_x": round(rw / lw, 2) if (lw and rw) else None,
                    "speedup_vs_independent_x": round(sw / lw, 2) if (lw and sw) else None,
                })

    summary = {
        "cohorts_completed": len(cohorts),
        "cohort_ids": sorted(cohorts),
        "expression_operating_range": expr_summary,
        "split_half_coverage_model_validation": split_half_validation,
        "null_calibration": null_summary,
        "variants_summary": var_summary,
        "metagenomics_summary": meta_summary,
        "footprint": footprint_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"Wrote Phase 3 summary ({len(cohorts)} cohorts) -> {args.out}")


if __name__ == "__main__":
    main()
