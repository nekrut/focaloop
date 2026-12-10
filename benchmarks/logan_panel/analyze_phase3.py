#!/usr/bin/env python3
"""Phase 3 pooled analysis across the 30-cohort Logan-versus-reads panel (PLAN.md).

Aggregates ``benchmarks/logan_panel/results/<cohort_id>.json`` into
``benchmarks/logan_panel/results/phase3_panel_summary.json`` covering:
  1. Operating range: LFC slope, DE Jaccard, count ratio, variant recall/precision,
     and metagenomic recall/precision as functions of read length and k-mer coverage.
  2. Model validation: split expression cohorts into odd-indexed discovery vs even-indexed
     holdout halves and evaluate out-of-cohort count-ratio stability across k-mer coverage bins.
  3. Adaptive-stop ablation (P2.13): compare raw_default (adaptive stop + zoom) against
     raw_matched_subsample (equal byte budget, no adaptive stop/zoom), raw_full, and salmon_deseq2.
  4. Calibration (P2.14): mock-group null distributions (E01 8v8 & 20v20, E09 5v5, E14 5v5).
  5. Footprint: input bytes and wall-clock time per arm across Jetstream2 m3.2xl nodes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def _clean_wall(arm_d: dict[str, Any], key: str = "wall_s") -> float | None:
    v = arm_d.get(key)
    if v is None:
        return None
    fv = float(v)
    if fv < 1.0 and arm_d.get("reused_checkpoint"):
        return float(arm_d["wall_seconds"]) if arm_d.get("wall_seconds") else None
    return round(fv, 3) if fv > 0 else None


def _summarize_v07_grid(d: dict[str, Any]) -> dict[str, Any]:
    raw_cells = d.get("cells", [])
    cell_list = list(raw_cells.values()) if isinstance(raw_cells, dict) else list(raw_cells)
    by_depth_af: dict[tuple[float, float], dict[str, list[float]]] = {}
    for c in cell_list:
        dp = float(c.get("depth", 0.0))
        af = float(c.get("af", 0.0))
        routes = c.get("routes", {})
        lg_r = routes.get("logan|min_wsaf_0.01", {})
        rw_r = routes.get("raw|min_wsaf_0.01", {})
        lg_def = routes.get("logan|default", {})
        rw_def = routes.get("raw|default", {})
        slot = by_depth_af.setdefault(
            (dp, af),
            {"logan_all": [], "raw_all": [], "logan_snv_iso": [], "raw_snv_iso": [], "logan_default": [], "raw_default": []},
        )
        if lg_r.get("recall") is not None:
            slot["logan_all"].append(float(lg_r["recall"]))
        if rw_r.get("recall") is not None:
            slot["raw_all"].append(float(rw_r["recall"]))
        lg_iso = (lg_r.get("by_class") or {}).get("snv_isolated", {}).get("recall")
        rw_iso = (rw_r.get("by_class") or {}).get("snv_isolated", {}).get("recall")
        if lg_iso is not None:
            slot["logan_snv_iso"].append(float(lg_iso))
        if rw_iso is not None:
            slot["raw_snv_iso"].append(float(rw_iso))
        if lg_def.get("recall") is not None:
            slot["logan_default"].append(float(lg_def["recall"]))
        if rw_def.get("recall") is not None:
            slot["raw_default"].append(float(rw_def["recall"]))
    out_grid: dict[str, Any] = {}
    for (dp, af), v in sorted(by_depth_af.items()):
        key = f"depth_{int(dp) if dp.is_integer() else dp}x_af_{af:.2f}"
        out_grid[key] = {
            "logan_min_wsaf_0.01_recall_median": round(float(np.median(v["logan_all"])), 4) if v["logan_all"] else None,
            "raw_min_wsaf_0.01_recall_median": round(float(np.median(v["raw_all"])), 4) if v["raw_all"] else None,
            "logan_min_wsaf_0.01_snv_isolated_recall_median": round(float(np.median(v["logan_snv_iso"])), 4) if v["logan_snv_iso"] else None,
            "raw_min_wsaf_0.01_snv_isolated_recall_median": round(float(np.median(v["raw_snv_iso"])), 4) if v["raw_snv_iso"] else None,
            "logan_default_wsaf_0.25_recall_median": round(float(np.median(v["logan_default"])), 4) if v["logan_default"] else None,
            "raw_default_wsaf_0.25_recall_median": round(float(np.median(v["raw_default"])), 4) if v["raw_default"] else None,
        }
    return {"n_cells": len(cell_list), "median_recall_across_read_lengths_by_depth_af": out_grid}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "phase3_panel_summary.json")
    args = ap.parse_args()

    files = sorted(p for p in args.results_dir.glob("*.json") if p.name != "phase3_panel_summary.json")
    cohorts = {p.stem: json.loads(p.read_text()) for p in files}

    expr_summary: list[dict[str, Any]] = []
    adaptive_ablation: dict[str, Any] = {}
    kcov_by_cohort: dict[str, dict[str, float]] = {}
    null_summary: dict[str, Any] = {}
    footprint_rows: list[dict[str, Any]] = []
    stage1_winners: dict[str, str] = {}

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
            lg_am = am.get("logan", {})
            rw_am = am.get("raw_full", {})
            sa_am = am.get("salmon_deseq2", {})

            if rw_am.get("winner"):
                stage1_winners[cid] = str(rw_am["winner"])

            lg_b = (
                lg_am.get("bytes_streamed_total")
                or lg_am.get("sum_logan_bytes")
                or lg_am.get("total_logan_bytes")
                or lg_am.get("sum_wire_bytes")
                or lg_am.get("sum_bytes_downloaded")
            )
            rw_b = (
                rw_am.get("bytes_streamed_total")
                or rw_am.get("total_archive_bytes")
                or rw_am.get("sum_bytes_downloaded")
                or rw_am.get("total_bytes_downloaded")
                or sa_am.get("fastq_bytes")
                or sa_am.get("input_bytes")
            )
            sa_b = sa_am.get("fastq_bytes") or sa_am.get("input_bytes")
            lg_s = _clean_wall(lg_am, "wall_s")
            rw_s = _clean_wall(rw_am, "wall_s")
            sa_s = _clean_wall(sa_am, "total_wall_s") or _clean_wall(sa_am, "wall_s")

            expr_summary.append({
                "cohort_id": cid,
                "samples": d.get("samples"),
                "read_len_bp": rl,
                "stage1_reads_winner": rw_am.get("winner"),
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
                "opposite_sign_logan_vs_salmon_deseq2": lv_sa.get("opposite_sign_among_both"),
                "median_count_ratio_kcov_gt_05": ca_rw.get("median_ratio_kcov_gt_05"),
                "not_quantifiable_low_kcov": lv_rw.get("not_quantifiable_logan"),
                "truth_anchor": d.get("truth_anchor"),
            })

            if "raw_default" in cblk.get("calls", {}) or "raw_default" in am:
                ad_am = am.get("raw_default", {})
                sub_am = am.get("raw_matched_subsample", {})
                adaptive_ablation[cid] = {
                    "calls": {
                        k: cblk.get("calls", {}).get(k)
                        for k in ("raw_default", "raw_matched_subsample", "raw_full", "salmon_deseq2", "logan")
                        if k in cblk.get("calls", {})
                    },
                    "raw_default_telemetry": {
                        k: ad_am.get(k)
                        for k in ("wall_s", "compute_wall_s", "pct_archive_streamed", "cohort_pct_archive_streamed", "bytes_streamed_total", "bytes_streamed_zoom", "stop_reason", "iterations")
                        if ad_am.get(k) is not None
                    },
                    "raw_matched_subsample_telemetry": {
                        k: sub_am.get(k)
                        for k in ("wall_s", "compute_wall_s", "pct_archive_streamed", "cohort_pct_archive_streamed", "bytes_streamed_total")
                        if sub_am.get(k) is not None
                    },
                    "raw_default_vs_raw_full": cblk.get("raw_default_vs_raw_full"),
                    "raw_matched_subsample_vs_raw_full": cblk.get("raw_matched_subsample_vs_raw_full"),
                    "raw_default_vs_salmon_deseq2": cblk.get("raw_default_vs_salmon_deseq2"),
                    "raw_matched_subsample_vs_salmon_deseq2": cblk.get("raw_matched_subsample_vs_salmon_deseq2"),
                }

            kbins = ca_rw.get("by_kmer_coverage", {})
            if kbins:
                kcov_by_cohort[cid] = {k: float(v["median_ratio"]) for k, v in kbins.items() if v.get("median_ratio") is not None}
            if "layer3_mock_groups_by_arm" in d:
                null_summary[cid] = d["layer3_mock_groups_by_arm"]
            elif "layer3_wildtype_mock_groups" in d and "skipped" not in d["layer3_wildtype_mock_groups"]:
                null_summary[cid] = d["layer3_wildtype_mock_groups"]
            footprint_rows.append({
                "cohort_id": cid,
                "engine": "expression",
                "logan_bytes": lg_b,
                "reads_bytes": rw_b or sa_b,
                "byte_reduction_x": round((rw_b or sa_b) / lg_b, 2) if (lg_b and (rw_b or sa_b)) else None,
                "logan_wall_s": lg_s,
                "reads_full_wall_s": rw_s,
                "independent_wall_s": sa_s,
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
            if cid == "V07_minority_mixtures":
                var_summary[cid] = _summarize_v07_grid(d)
            elif "giab_v421_scores" in d:
                var_summary[cid] = {
                    "t4_diploid_support_finding": d.get("t4_diploid_support_finding"),
                    "target_chromosomes": d.get("target_chromosomes"),
                    "giab_v421_scores": d["giab_v421_scores"],
                }
            elif "pf8_drug_resistance_sentinel_truth" in d:
                var_summary[cid] = {
                    "summary": d.get("summary"),
                    "pf8_drug_resistance_sentinel_truth": d["pf8_drug_resistance_sentinel_truth"],
                }
            elif "summary" in d:
                var_summary[cid] = d["summary"]
            else:
                var_summary[cid] = {
                    "n_isolates": len(d.get("isolates", {})),
                    "isolates_assembly_truth": {
                        k: v.get("assembly_alignment_truth") for k, v in (d.get("isolates") or {}).items()
                    },
                }

            if "summary" in d and "total_logan_bytes" in d["summary"]:
                s = d["summary"]
                lw = s.get("total_wall_s_by_route", {}).get("logan")
                rw = s.get("total_wall_s_by_route", {}).get("raw")
                bw = s.get("total_wall_s_by_route", {}).get("baseline")
                lb = s.get("total_logan_bytes")
                fb = s.get("total_fastq_bytes")
                footprint_rows.append({
                    "cohort_id": cid,
                    "engine": "variants",
                    "logan_bytes": lb,
                    "reads_bytes": fb,
                    "byte_reduction_x": round(fb / lb, 2) if (lb and fb) else None,
                    "logan_wall_s": lw,
                    "reads_full_wall_s": rw,
                    "independent_wall_s": bw,
                    "speedup_vs_reads_full_x": round(rw / lw, 2) if (lw and rw) else None,
                    "speedup_vs_independent_x": round(bw / lw, 2) if (lw and bw) else None,
                })
            elif "arm_metrics" in d and "logan_fullref_chr20_22" in d["arm_metrics"]:
                am_v = d["arm_metrics"]
                lg_v = am_v["logan_fullref_chr20_22"]
                rw_v = am_v.get("raw_full_diploid_wgs", {})
                bl_v = am_v.get("independent_bwa_mem2_bcftools", {})
                lb = lg_v.get("input_bytes")
                fb = rw_v.get("input_bytes") or bl_v.get("input_bytes")
                lw = round(float(lg_v.get("wall_s", 0.0)) + float(lg_v.get("download_wall_s", 0.0)), 3)
                rw = round(float(rw_v.get("wall_s", 0.0)) + float(rw_v.get("download_wall_s", 0.0)), 3) if rw_v else None
                bw = round(float(bl_v.get("wall_s", 0.0)) + float(bl_v.get("download_wall_s", 0.0)), 3) if bl_v else None
                footprint_rows.append({
                    "cohort_id": cid,
                    "engine": "variants",
                    "logan_bytes": lb,
                    "reads_bytes": fb,
                    "byte_reduction_x": round(fb / lb, 2) if (lb and fb) else None,
                    "logan_wall_s": lw,
                    "reads_full_wall_s": rw,
                    "independent_wall_s": bw,
                    "speedup_vs_reads_full_x": round(rw / lw, 2) if (lw and rw) else None,
                    "speedup_vs_independent_x": round(bw / lw, 2) if (lw and bw) else None,
                })
        elif cid.startswith("M"):
            meta_summary[cid] = {
                "n_samples": d.get("n_samples"),
                "concordance": d.get("concordance"),
                "mock_truth_evaluation": d.get("mock_truth_evaluation"),
                "amr_panel_detection": d.get("amr_panel_detection"),
                "zymo_strain_snvs": (
                    {
                        k: {
                            "fixed_snv": v.get("fixed_snv"),
                            "fixed_snv_isolated": v.get("fixed_snv_isolated"),
                            "baseline_member_coverage": v.get("baseline_member_coverage"),
                        }
                        for k, v in (d.get("zymo_strain_snvs") or {}).items()
                    }
                    if d.get("zymo_strain_snvs")
                    else None
                ),
            }
            am = d.get("provenance", {}).get("arm_metrics", {})
            if "metaloop_logan" in am and "metaloop_reads" in am:
                lb = am["metaloop_logan"].get("input_bytes")
                fb = am["metaloop_reads"].get("input_bytes")
                lw = am["metaloop_logan"].get("total_wall_s")
                rw = am["metaloop_reads"].get("total_wall_s")
                sw = am.get("independent_sylph_reads", {}).get("total_wall_s")
                footprint_rows.append({
                    "cohort_id": cid,
                    "engine": "metagenomics",
                    "logan_bytes": lb,
                    "reads_bytes": fb,
                    "byte_reduction_x": round(fb / lb, 2) if (lb and fb) else None,
                    "logan_wall_s": lw,
                    "reads_full_wall_s": rw,
                    "independent_wall_s": sw,
                    "speedup_vs_reads_full_x": round(rw / lw, 2) if (lw and rw) else None,
                    "speedup_vs_independent_x": round(sw / lw, 2) if (lw and sw) else None,
                })

    slopes_rw = [r["slope_logan_on_raw_full"] for r in expr_summary if r.get("slope_logan_on_raw_full") is not None]
    slopes_sa = [r["slope_logan_on_salmon_deseq2"] for r in expr_summary if r.get("slope_logan_on_salmon_deseq2") is not None]
    jacc_rw = [r["jaccard_logan_vs_raw_full"] for r in expr_summary if r.get("jaccard_logan_vs_raw_full") is not None]
    opp_rw = [int(r["opposite_sign_logan_vs_raw_full"]) for r in expr_summary if r.get("opposite_sign_logan_vs_raw_full") is not None]
    byte_reds = [r["byte_reduction_x"] for r in footprint_rows if r.get("byte_reduction_x") is not None]
    sp_rw = [r["speedup_vs_reads_full_x"] for r in footprint_rows if r.get("speedup_vs_reads_full_x") is not None]

    pooled_headline = {
        "n_expression_cohorts": len(expr_summary),
        "n_variant_cohorts": len(var_summary),
        "n_metagenomics_cohorts": len(meta_summary),
        "expression_lfc_slope_on_raw_full_median": round(float(np.median(slopes_rw)), 4) if slopes_rw else None,
        "expression_lfc_slope_on_salmon_deseq2_median": round(float(np.median(slopes_sa)), 4) if slopes_sa else None,
        "expression_de_jaccard_vs_raw_full_median": round(float(np.median(jacc_rw)), 4) if jacc_rw else None,
        "expression_total_opposite_sign_calls_vs_raw_full": int(sum(opp_rw)),
        "stage1_reads_winners_observed": stage1_winners,
        "byte_reduction_x_median": round(float(np.median(byte_reds)), 2) if byte_reds else None,
        "speedup_vs_reads_full_x_median": round(float(np.median(sp_rw)), 2) if sp_rw else None,
    }

    summary = {
        "cohorts_completed": len(cohorts),
        "cohort_ids": sorted(cohorts),
        "pooled_headline_metrics": pooled_headline,
        "expression_operating_range": expr_summary,
        "adaptive_stop_ablation": adaptive_ablation,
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
