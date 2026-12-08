"""Regression tests for December 2026 review P0 items (defaults, --no-adaptive-stop, floor, route mixing)."""

from __future__ import annotations

import math
from pathlib import Path

from focaloop.cli import build_parser
from focaloop.runners_expression import (
    DEFAULT_EXPRESSION_MAX_BYTE_FRACTION,
    resolve_effective_max_byte_fraction,
    run_expressionloop_galaxy,
)


def _write_synthetic_expr_cohort(tmp_path: Path, n_reads_per_sample: int = 12_000) -> tuple[Path, Path, Path]:
    """Create a small two-gene, 3-vs-3 RNA-seq cohort (~2 MB per sample) for byte-cap tests."""
    gene1 = ("ACGTAGCTAGCTGATCGATCGATCGTAGCTAGCTAGCGATCGATCGATCG" * 24)[:1200]
    gene2 = ("TTGGAACCTTAAGGCCGGAATTCCAAGGTTCCGGTTAACCGGTTAACCGG" * 24)[:1200]
    spacer = "A" * 200
    chrom = spacer + gene1 + spacer + gene2 + spacer
    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(f">chr1\n{chrom}\n", encoding="utf-8")

    g1_s, g1_e = 201, 1400
    g2_s, g2_e = 1601, 2800
    gtf = tmp_path / "ref.gtf"
    gtf.write_text(
        "\n".join([
            f'chr1\tsynth\texon\t{g1_s}\t{g1_e}\t.\t+\t.\tgene_id "G1"; transcript_id "G1.t1"; gene_name "G1";',
            f'chr1\tsynth\texon\t{g2_s}\t{g2_e}\t.\t+\t.\tgene_id "G2"; transcript_id "G2.t1"; gene_name "G2";',
        ]) + "\n",
        encoding="utf-8",
    )

    manifest_rows = ["sample_id\tcondition\trun_or_url\tlibrary_layout"]
    qual = "I" * 100
    for cond, g1_share in (("treated", 0.75), ("control", 0.35)):
        for rep in (1, 2, 3):
            sid = f"{cond}_{rep}"
            fq_p = tmp_path / f"{sid}.fastq"
            n1 = int(n_reads_per_sample * g1_share)
            n2 = n_reads_per_sample - n1
            lines: list[str] = []
            for idx in range(n1):
                off = (idx * 17) % (len(gene1) - 100)
                lines.append(f"@r1_{idx}\n{gene1[off:off + 100]}\n+\n{qual}\n")
            for idx in range(n2):
                off = (idx * 19) % (len(gene2) - 100)
                lines.append(f"@r2_{idx}\n{gene2[off:off + 100]}\n+\n{qual}\n")
            fq_p.write_text("".join(lines), encoding="ascii")
            manifest_rows.append(f"{sid}\t{cond}\t{fq_p}\tSINGLE")

    manifest_p = tmp_path / "manifest.tsv"
    manifest_p.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
    return ref_fa, gtf, manifest_p


def test_p0_1_and_p0_2_byte_cap_resolution() -> None:
    """Default byte cap stays 0.12 pending P0.1 approval, while --no-adaptive-stop lifts unspecified cap to 1.0."""
    assert math.isclose(DEFAULT_EXPRESSION_MAX_BYTE_FRACTION, 0.12)

    eff_default, explicit_default = resolve_effective_max_byte_fraction(None, adaptive_stop=True)
    assert math.isclose(eff_default, 0.12)
    assert explicit_default is False

    eff_no_adapt, explicit_no_adapt = resolve_effective_max_byte_fraction(None, adaptive_stop=False)
    assert math.isclose(eff_no_adapt, 1.0)
    assert explicit_no_adapt is False

    eff_both, explicit_both = resolve_effective_max_byte_fraction(0.25, adaptive_stop=False)
    assert math.isclose(eff_both, 0.25)
    assert explicit_both is True

    parser = build_parser()
    args_def = parser.parse_args([
        "expressionloop", "--manifest", "m.tsv", "--state-dir", "s", "--out-de", "d.tsv", "--out-report", "r.html",
    ])
    assert args_def.max_byte_fraction is None
    assert args_def.adaptive_stop is True

    args_noadapt = parser.parse_args([
        "expressionloop", "--manifest", "m.tsv", "--no-adaptive-stop",
        "--state-dir", "s", "--out-de", "d.tsv", "--out-report", "r.html",
    ])
    assert args_noadapt.max_byte_fraction is None
    assert args_noadapt.adaptive_stop is False


def test_p0_2_no_adaptive_stop_streams_full_archive_end_to_end(tmp_path: Path, capsys) -> None:
    """--no-adaptive-stop with no explicit --max-byte-fraction must read full archive depth, not 12%."""
    ref_fa, gtf, manifest_p = _write_synthetic_expr_cohort(tmp_path, n_reads_per_sample=25_000)

    meta_full = run_expressionloop_galaxy(
        manifest_path=manifest_p,
        ref_fasta=ref_fa,
        ref_gtf=gtf,
        contrast="condition:treated:control",
        out_de=tmp_path / "full_de.tsv",
        out_report=tmp_path / "full_report.html",
        state_dir=tmp_path / "full_state",
        allow_local_manifest_paths=True,
        logan_mode="off",
        adaptive_stop=False,
        max_byte_fraction=None,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=1_000,
        threads=2,
    )
    ls_full = meta_full["loop_summary"]
    assert math.isclose(ls_full["max_byte_fraction_effective"], 1.0)
    assert ls_full["user_set_max_byte_fraction"] is False
    assert ls_full["pct_archive_streamed"] >= 99.5
    assert ls_full["stop_reason"] != "budget_cap_reached"

    # Explicit --max-byte-fraction combined with --no-adaptive-stop must honor the explicit cap and log plainly
    meta_capped = run_expressionloop_galaxy(
        manifest_path=manifest_p,
        ref_fasta=ref_fa,
        ref_gtf=gtf,
        contrast="condition:treated:control",
        out_de=tmp_path / "cap_de.tsv",
        out_report=tmp_path / "cap_report.html",
        state_dir=tmp_path / "cap_state",
        allow_local_manifest_paths=True,
        logan_mode="off",
        adaptive_stop=False,
        max_byte_fraction=0.35,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=1_000,
        threads=2,
    )
    err_txt = capsys.readouterr().err
    ls_cap = meta_capped["loop_summary"]
    assert math.isclose(ls_cap["max_byte_fraction_effective"], 0.35)
    assert ls_cap["user_set_max_byte_fraction"] is True
    assert ls_cap["stop_reason"] == "budget_cap_reached"
    assert "explicit --max-byte-fraction=0.35" in err_txt
    assert "triggered:byte_cap" in ls_cap["binding_condition"]


def test_p0_3_depth_floor_calibration_and_binding_condition(tmp_path: Path) -> None:
    """Calibrated depth floor stops blocking compact eukaryotes and stop point varies with data."""
    import sys
    from focaloop.panexpr.loop import effective_min_mapped_per_sample

    # Compact eukaryote (~6,500 yeast groups) now requires ~0.98M mapped/sample rather than 4.9M
    assert effective_min_mapped_per_sample(400) == 0
    assert effective_min_mapped_per_sample(2_000) == 500_000
    assert effective_min_mapped_per_sample(6_500) == 975_000
    assert effective_min_mapped_per_sample(35_000) == 5_000_000
    assert effective_min_mapped_per_sample(6_500, override=1_250_000) == 1_250_000

    # Verify HTML report names the binding stop condition
    ref_fa, gtf, manifest_p = _write_synthetic_expr_cohort(tmp_path, n_reads_per_sample=25_000)
    rep_html = tmp_path / "p03_report.html"
    meta = run_expressionloop_galaxy(
        manifest_path=manifest_p,
        ref_fasta=ref_fa,
        ref_gtf=gtf,
        contrast="condition:treated:control",
        out_de=tmp_path / "p03_de.tsv",
        out_report=rep_html,
        state_dir=tmp_path / "p03_state",
        allow_local_manifest_paths=True,
        logan_mode="off",
        max_byte_fraction=1.0,
        min_mapped_per_sample=5_000,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=1_000,
        threads=2,
    )
    ls = meta["loop_summary"]
    assert ls["binding_condition"].startswith("triggered:")
    assert ls["effective_min_mapped_per_sample"] == 5_000
    html_txt = rep_html.read_text(encoding="utf-8")
    assert ls["binding_condition"] in html_txt

    # On cohorts deeper than the floor (same 750k floor on 5,000 genes, 20M reads/sample),
    # tight biological dispersion (disp0=0.012, high V_tech share) must stream deeper than
    # high biological dispersion (disp0=0.25, low V_tech share).
    sim_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "simulation"
    if str(sim_dir) not in sys.path:
        sys.path.insert(0, str(sim_dir))
    import sim_adaptive_sampling as sim

    high_disp = sim.run_replicate({
        "label": "high_disp",
        "spec": {"n_genes": 2000, "n_per_arm": 4, "disp0": 0.25, "lib_mean": 15e6, "frac_de": 0.10, "seed": 21},
        "loop": {"zoom": False},
    })
    tight_disp = sim.run_replicate({
        "label": "tight_disp",
        "spec": {"n_genes": 2000, "n_per_arm": 4, "disp0": 0.008, "lib_mean": 15e6, "frac_de": 0.10, "seed": 21},
        "loop": {"zoom": False},
    })
    assert high_disp["stop_reason"] == "converged_tech_var_below_bio_var"
    assert tight_disp["stop_reason"] == "converged_tech_var_below_bio_var"
    assert tight_disp["frac_global"] > high_disp["frac_global"] + 0.015

