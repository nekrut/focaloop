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
    tmp_path.mkdir(parents=True, exist_ok=True)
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
    """Default byte cap is 1.0 (owner-approved P0.1), and --no-adaptive-stop also resolves unspecified cap to 1.0."""
    assert math.isclose(DEFAULT_EXPRESSION_MAX_BYTE_FRACTION, 1.0)

    eff_default, explicit_default = resolve_effective_max_byte_fraction(None, adaptive_stop=True)
    assert math.isclose(eff_default, 1.0)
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
    """Default run and --no-adaptive-stop with no explicit --max-byte-fraction never stop on budget_cap_reached."""
    ref_fa, gtf, manifest_p = _write_synthetic_expr_cohort(tmp_path, n_reads_per_sample=25_000)

    meta_def = run_expressionloop_galaxy(
        manifest_path=manifest_p,
        ref_fasta=ref_fa,
        ref_gtf=gtf,
        contrast="condition:treated:control",
        out_de=tmp_path / "def_de.tsv",
        out_report=tmp_path / "def_report.html",
        state_dir=tmp_path / "def_state",
        allow_local_manifest_paths=True,
        logan_mode="off",
        adaptive_stop=True,
        max_byte_fraction=None,
        enable_zoom=False,
        kernel_names=["mappy"],
        n_tournament_reads=1_000,
        threads=2,
    )
    ls_def = meta_def["loop_summary"]
    assert math.isclose(ls_def["max_byte_fraction_effective"], 1.0)
    assert ls_def["user_set_max_byte_fraction"] is False
    assert ls_def["stop_reason"] not in ("budget_cap_reached", "converged_at_budget_cap")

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


def test_p0_4_forbid_mixed_logan_and_raw_cohorts(tmp_path: Path) -> None:
    """Forbid mixed Logan/raw cohorts in expressionloop and variationloop and record route per sample."""
    import json
    import pandas as pd
    import pyarrow.parquet as pq
    import focaloop.logan as logan_mod
    from focaloop.runners_variation import run_variationloop_galaxy

    ref_fa, gtf, raw_manifest_p = _write_synthetic_expr_cohort(tmp_path / "raw_base", n_reads_per_sample=4_000)
    raw_lines = raw_manifest_p.read_text(encoding="utf-8").strip().splitlines()
    hdr = raw_lines[0]
    rows = [ln.split("\t") for ln in raw_lines[1:]]

    # Build matching local Logan unitig FASTAs for all 6 samples
    ref_seq = "".join(
        ln.strip() for ln in ref_fa.read_text(encoding="utf-8").splitlines() if not ln.startswith(">")
    )
    g1_seq = ref_seq[200:1400]
    g2_seq = ref_seq[1600:2800]
    unitig_dir = tmp_path / "unitigs"
    unitig_dir.mkdir(parents=True, exist_ok=True)
    unitig_paths: dict[str, Path] = {}
    for idx_s, (sid, cond, _fq, _lay) in enumerate(rows):
        ka1 = 90.0 if cond == "treated" else 25.0
        ka2 = 30.0 + idx_s
        up = unitig_dir / f"{sid}.unitigs.fa"
        recs = []
        uid = 0
        for off in range(0, 900, 150):
            recs.append(f">{uid} ka:f:{ka1:.2f}\n{g1_seq[off:off + 200]}\n")
            uid += 1
            recs.append(f">{uid} ka:f:{ka2:.2f}\n{g2_seq[off:off + 200]}\n")
            uid += 1
        up.write_text("".join(recs), encoding="utf-8")
        unitig_paths[sid] = up

    # 1. Mixed local unitig FASTAs + local raw FASTQs must be refused even in --logan-mode auto
    mixed_manifest = tmp_path / "mixed_expr.tsv"
    mixed_rows = [hdr]
    for idx_s, (sid, cond, fq_s, lay) in enumerate(rows):
        src_s = str(unitig_paths[sid]) if idx_s < 3 else fq_s
        mixed_rows.append(f"{sid}\t{cond}\t{src_s}\t{lay}")
    mixed_manifest.write_text("\n".join(mixed_rows) + "\n", encoding="utf-8")

    mixed_de = tmp_path / "mixed_de.tsv"
    try:
        run_expressionloop_galaxy(
            manifest_path=mixed_manifest,
            ref_fasta=ref_fa,
            ref_gtf=gtf,
            contrast="condition:treated:control",
            out_de=mixed_de,
            out_report=tmp_path / "mixed_rep.html",
            state_dir=tmp_path / "mixed_state",
            allow_local_manifest_paths=True,
            logan_mode="auto",
            threads=2,
        )
    except ValueError as exc:
        assert "Mixed Logan unitig and raw-read samples" in str(exc)
    else:
        raise AssertionError("Expected ValueError on mixed Logan unitig + raw FASTQ cohort")
    assert not mixed_de.exists()

    # 2. Uniform local Logan unitig FASTAs refused under logan_mode='off', accepted under 'auto' with route recorded
    unif_u_manifest = tmp_path / "uniform_unitigs_expr.tsv"
    unif_u_manifest.write_text(
        "\n".join([hdr] + [f"{sid}\t{cond}\t{unitig_paths[sid]}\t{lay}" for sid, cond, _fq, lay in rows]) + "\n",
        encoding="utf-8",
    )
    try:
        run_expressionloop_galaxy(
            manifest_path=unif_u_manifest,
            ref_fasta=ref_fa,
            ref_gtf=gtf,
            contrast="condition:treated:control",
            out_de=tmp_path / "off_u_de.tsv",
            out_report=tmp_path / "off_u_rep.html",
            state_dir=tmp_path / "off_u_state",
            allow_local_manifest_paths=True,
            logan_mode="off",
            threads=2,
        )
    except ValueError as exc:
        assert "logan-mode off" in str(exc)
    else:
        raise AssertionError("Expected ValueError when local unitigs are passed with --logan-mode off")

    u_state_dir = tmp_path / "ok_u_state"
    u_meta = run_expressionloop_galaxy(
        manifest_path=unif_u_manifest,
        ref_fasta=ref_fa,
        ref_gtf=gtf,
        contrast="condition:treated:control",
        out_de=tmp_path / "ok_u_de.tsv",
        out_report=tmp_path / "ok_u_rep.html",
        state_dir=u_state_dir,
        allow_local_manifest_paths=True,
        logan_mode="auto",
        threads=2,
    )
    assert u_meta["quantification_route"] == "logan_unitigs"
    assert u_meta["loop_summary"]["quantification_route"] == "logan_unitigs"
    assert {s["quantification_route"] for s in u_meta["samples"]} == {"logan_unitigs"}
    sm_u_df = pq.read_table(u_state_dir / "sample_metadata.parquet").to_pandas()
    assert set(sm_u_df["quantification_route"].unique()) == {"logan_unitigs"}
    st_u_json = json.loads((u_state_dir / "focaloop_state.json").read_text(encoding="utf-8"))
    assert {s["quantification_route"] for s in st_u_json["samples"]} == {"logan_unitigs"}

    # 3. Partial INSDC Logan availability: refused in logan_only, whole-cohort raw fallback in auto
    # Supply fastq_ftp pointing to a local test URL / monkeypatched probe so no network is touched
    orig_probe = logan_mod.probe_logan_runs
    insdc_accs = [f"SRR90000{i}" for i in range(1, 7)]

    def _partial_probe(accessions, kind="unitigs", timeout=15.0, max_workers=8):
        accs_l = [str(a).upper() for a in accessions]
        avail = accs_l[:3]
        miss = accs_l[3:]
        return {
            "kind": kind,
            "probes": [{"accession": a, "available": (a in avail), "size_bytes": 4096 if a in avail else 0} for a in accs_l],
            "logan_runs": avail,
            "fallback_runs": miss,
            "stub_runs": [],
            "total_logan_bytes": 3 * 4096,
        }

    insdc_partial_manifest = tmp_path / "partial_insdc_expr.tsv"
    insdc_rows = ["sample_id\tcondition\trun_or_url\tfastq_ftp\tfastq_bytes\tread_count\tbase_count\tlibrary_layout"]
    for idx_s, (acc_s, (sid, cond, fq_s, _lay)) in enumerate(zip(insdc_accs, rows)):
        sz = Path(fq_s).stat().st_size
        insdc_rows.append(
            f"{sid}\t{cond}\t{acc_s}\thttps://ftp.sra.ebi.ac.uk/vol1/fastq/{acc_s}.fastq.gz\t{sz}\t4000\t400000\tSINGLE"
        )
    insdc_partial_manifest.write_text("\n".join(insdc_rows) + "\n", encoding="utf-8")

    try:
        logan_mod.probe_logan_runs = _partial_probe
        try:
            run_expressionloop_galaxy(
                manifest_path=insdc_partial_manifest,
                ref_fasta=ref_fa,
                ref_gtf=gtf,
                contrast="condition:treated:control",
                out_de=tmp_path / "part_only_de.tsv",
                out_report=tmp_path / "part_only_rep.html",
                state_dir=tmp_path / "part_only_state",
                logan_mode="logan_only",
                threads=2,
            )
        except ValueError as exc:
            assert "Logan unitigs are not available for all requested accessions" in str(exc)
        else:
            raise AssertionError("Expected ValueError on partial Logan coverage in logan_only mode")

        # In --logan-mode auto, partial INSDC Logan coverage (3/6) must fall back uniformly across all 6 samples
        import focaloop.panexpr.streamer as streamer_mod

        orig_open_stream = streamer_mod.open_run_stream
        local_fq_by_acc = {acc_s: Path(fq_s) for acc_s, (_sid, _cond, fq_s, _lay) in zip(insdc_accs, rows)}

        def _local_backed_open(run_obj, source_mode="auto", cache_dir=None):
            from focaloop.panexpr.manifest import FastqFile, Run

            lp = local_fq_by_acc[run_obj.run_id]
            redirected = Run(
                run_id=run_obj.run_id,
                sample=run_obj.sample,
                condition=run_obj.condition,
                layout=run_obj.layout,
                strategy=run_obj.strategy,
                read_count=run_obj.read_count,
                files=(FastqFile(url=str(lp), bytes=lp.stat().st_size, local_path=str(lp)),),
                extra=run_obj.extra,
            )
            return orig_open_stream(redirected, source_mode="local_bytes", cache_dir=cache_dir)

        import focaloop.panexpr.loop as loop_mod

        orig_loop_open = loop_mod.open_run_stream
        streamer_mod.open_run_stream = _local_backed_open
        loop_mod.open_run_stream = _local_backed_open
        try:
            part_auto_st = tmp_path / "part_auto_state"
            part_auto_meta = run_expressionloop_galaxy(
                manifest_path=insdc_partial_manifest,
                ref_fasta=ref_fa,
                ref_gtf=gtf,
                contrast="condition:treated:control",
                out_de=tmp_path / "part_auto_de.tsv",
                out_report=tmp_path / "part_auto_rep.html",
                state_dir=part_auto_st,
                logan_mode="auto",
                max_byte_fraction=1.0,
                enable_zoom=False,
                kernel_names=["mappy"],
                n_tournament_reads=500,
                threads=2,
            )
            assert part_auto_meta["quantification_route"] == "raw_reads"
            assert {s["quantification_route"] for s in part_auto_meta["samples"]} == {"raw_reads"}
            sm_pa_df = pq.read_table(part_auto_st / "sample_metadata.parquet").to_pandas()
            assert set(sm_pa_df["quantification_route"].unique()) == {"raw_reads"}
        finally:
            streamer_mod.open_run_stream = orig_open_stream
            loop_mod.open_run_stream = orig_loop_open

        # Uniform raw-read run records quantification_route == 'raw_reads' on every sample
        raw_st_dir = tmp_path / "unif_raw_state"
        raw_meta = run_expressionloop_galaxy(
            manifest_path=raw_manifest_p,
            ref_fasta=ref_fa,
            ref_gtf=gtf,
            contrast="condition:treated:control",
            out_de=tmp_path / "unif_raw_de.tsv",
            out_report=tmp_path / "unif_raw_rep.html",
            state_dir=raw_st_dir,
            allow_local_manifest_paths=True,
            logan_mode="auto",
            max_byte_fraction=1.0,
            enable_zoom=False,
            kernel_names=["mappy"],
            n_tournament_reads=500,
            threads=2,
        )
        assert raw_meta["quantification_route"] == "raw_reads"
        assert {s["quantification_route"] for s in raw_meta["samples"]} == {"raw_reads"}
        sm_raw_df = pq.read_table(raw_st_dir / "sample_metadata.parquet").to_pandas()
        assert set(sm_raw_df["quantification_route"].unique()) == {"raw_reads"}

        # 4. VariationLoop: refuse mixed local unitig FASTA + raw FASTQ, and refuse partial INSDC in logan_only
        var_mixed_manifest = tmp_path / "var_mixed.tsv"
        var_mixed_manifest.write_text(
            "sample_id\tgroup\tsource\n"
            f"s1\tgA\t{unitig_paths[rows[0][0]]}\n"
            f"s2\tgB\t{rows[3][2]}\n",
            encoding="utf-8",
        )
        try:
            run_variationloop_galaxy(
                analysis_mode="auto",
                manifest_path=var_mixed_manifest,
                ref_fasta=ref_fa,
                allow_local_manifest_paths=True,
                logan_mode="auto",
                state_dir=tmp_path / "var_mixed_st",
                out_variants=tmp_path / "var_mixed.tsv.out",
                out_report=tmp_path / "var_mixed.html",
                threads=2,
            )
        except ValueError as exc:
            assert "Mixed Logan unitig and raw-read" in str(exc)
        else:
            raise AssertionError("Expected ValueError on mixed unitig + FASTQ cohort in variationloop")

        try:
            run_variationloop_galaxy(
                analysis_mode="auto",
                sra_accessions=",".join(insdc_accs),
                ref_fasta=ref_fa,
                logan_mode="logan_only",
                state_dir=tmp_path / "var_part_st",
                out_variants=tmp_path / "var_part.tsv",
                out_report=tmp_path / "var_part.html",
                threads=2,
            )
        except ValueError as exc:
            assert "Logan unitigs are not available" in str(exc)
        else:
            raise AssertionError("Expected ValueError on partial Logan coverage in variationloop logan_only")
    finally:
        logan_mod.probe_logan_runs = orig_probe


def test_p2_13_expressionloop_zoom_disabled_by_default_and_opt_in() -> None:
    import inspect
    from focaloop.cli import build_parser
    from focaloop.panexpr.loop import LoopConfig
    from focaloop.runners_expression import run_expressionloop_galaxy

    assert LoopConfig(contrast=["condition", "treated", "control"]).zoom is False
    sig = inspect.signature(run_expressionloop_galaxy)
    assert sig.parameters["enable_zoom"].default is False

    parser = build_parser()
    base_args = [
        "expressionloop",
        "--manifest", "m.tsv",
        "--state-dir", "st",
        "--out-de", "de.tsv",
        "--out-report", "rep.html",
    ]
    a_def = parser.parse_args(base_args)
    assert a_def.no_zoom is True
    a_opt = parser.parse_args([*base_args, "--enable-zoom"])
    assert a_opt.no_zoom is False
    a_opt2 = parser.parse_args([*base_args, "--zoom"])
    assert a_opt2.no_zoom is False
    a_off = parser.parse_args([*base_args, "--enable-zoom", "--disable-zoom"])
    assert a_off.no_zoom is True



