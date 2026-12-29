"""`focaloop` command-line entry point across all Focaloop domain engines and warm-state operations."""

from __future__ import annotations

import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Any, Callable

import yaml

from . import __version__
from .blueprint import BlueprintError, load_blueprint, resolve_blueprint_path, validate_blueprint
from .engine import EXIT_ERROR, EXIT_OK, FocaloopRun, RunSpec


def _err(msg: str) -> None:
    print(f"focaloop: error: {msg}", file=sys.stderr)


def _call_supported(fn: Callable[..., Any], **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**kwargs)
    allowed = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**allowed)


def cmd_validate(a: argparse.Namespace) -> int:
    rc = EXIT_OK
    for ref in a.blueprints:
        try:
            path = resolve_blueprint_path(ref)
            doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            _err(f"{ref}: {exc}")
            rc = EXIT_ERROR
            continue
        errors = validate_blueprint(doc)
        if errors:
            rc = EXIT_ERROR
            print(f"INVALID {path}")
            for e in errors:
                print(f"  - {e}")
        else:
            print(f"OK {path} ({doc['id']} {doc['version']}, modality={doc['modality']})")
    return rc


def cmd_run(a: argparse.Namespace) -> int:
    try:
        bp = load_blueprint(a.blueprint)
    except (BlueprintError, FileNotFoundError) as exc:
        _err(str(exc))
        return EXIT_ERROR
    if bp.modality in ("query", "bait"):
        _err(f"blueprint modality {bp.modality!r} is served by 'focaloop {bp.modality}', not 'run'")
        return EXIT_ERROR
    contrast = tuple(a.contrast.split(":", 1)) if a.contrast else None
    try:
        if a.spec:
            spec = RunSpec.load(a.spec)
            if contrast:
                spec.contrast = contrast
        else:
            if not (a.targets and a.sample_sheet and a.reads):
                _err("either --spec or (--targets, --sample-sheet, --reads) is required")
                return EXIT_ERROR
            spec = RunSpec.from_sheet(a.targets, a.sample_sheet, a.reads, contrast, a.priors, a.variant_sites,
                                      a.read_ids)
        if a.priors and a.spec:
            spec.priors = Path(a.priors)
    except (OSError, ValueError, KeyError) as exc:
        _err(f"spec: {exc}")
        return EXIT_ERROR
    run = FocaloopRun(
        bp,
        spec,
        a.state_dir,
        a.out_table,
        a.out_telemetry,
        a.state_archive,
        a.max_bytes,
        enable_bio_holdout=a.enable_bio_holdout,
    )
    rc = run.execute()
    tel = run.telemetry
    print(f"focaloop run {bp.id}: status={tel['status']} kernel={tel.get('kernel')} "
          f"bytes={tel.get('total_consumed_bytes')} stop={tel.get('stop_reason')} traps={tel['trap_codes']}",
          file=sys.stderr)
    return rc


def cmd_panexpr(a: argparse.Namespace) -> int:
    from .galaxy_runners import run_panexpr_galaxy

    try:
        meta = _call_supported(
            run_panexpr_galaxy,
            manifest_path=a.manifest,
            ref_fasta=a.ref_fasta,
            ref_gtf=a.ref_gtf,
            contrast=a.contrast,
            out_de=a.out_de,
            out_report=a.out_report,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            secondary_fasta=a.secondary_fasta,
            secondary_gtf=a.secondary_gtf,
            primary_label=a.primary_label,
            secondary_label=a.secondary_label,
            reads=a.reads,
            read_ids=a.read_ids,
            organism_mode=a.organism_mode,
            source_mode=a.source_mode,
            design=a.design,
            max_byte_fraction=a.max_byte_fraction,
            v_tech_target=a.v_tech_target,
            delta_lfc_stop=a.delta_lfc_stop,
            enable_zoom=not a.no_zoom,
            threads=a.threads,
            kernel_names=a.kernels,
            n_tournament_reads=a.tournament_reads,
            disallow_local_manifest_paths=a.disallow_local_manifest_paths,
            allow_local_manifest_paths=a.allow_local_manifest_paths,
            enable_bio_holdout=a.enable_bio_holdout,
            adaptive_stop=a.adaptive_stop,
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    ls = meta["loop_summary"]
    print(
        f"focaloop panexpr: winner={ls['winner']} pct_streamed={ls['pct_archive_streamed']:.2f}% "
        f"stop={ls['stop_reason']} wall={ls['wall_seconds']:.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_malariavar(a: argparse.Namespace) -> int:
    from .galaxy_runners import run_malariavar_galaxy

    try:
        meta = run_malariavar_galaxy(
            manifest_path=a.manifest,
            out_drm=a.out_drm,
            out_variants=a.out_variants,
            out_report=a.out_report,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            ref_fasta=a.ref_fasta,
            mode=a.mode,
            target_depth=a.target_depth,
            mapper=a.mapper,
            threads=a.threads,
            streams=a.streams,
            sample_timeout_s=a.sample_timeout,
            disallow_local_manifest_paths=a.disallow_local_manifest_paths,
            allow_local_manifest_paths=(
                False if a.disallow_local_manifest_paths else (True if a.allow_local_manifest_paths else None)
            ),
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    sm = meta["summary"]
    print(
        f"focaloop malariavar: mode={sm['mode']} isolates={sm['n_isolates']} wall={sm['wall_s']:.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_expressionloop(a: argparse.Namespace) -> int:
    import json
    from .runners_expression import run_expressionloop_galaxy

    extra_refs: list[dict[str, str]] = []
    if a.extra_refs_json:
        raw_j = json.loads(Path(a.extra_refs_json).read_text(encoding="utf-8"))
        if isinstance(raw_j, list):
            extra_refs.extend(raw_j)
    for acc in a.extra_ncbi_accession or []:
        if str(acc).strip():
            extra_refs.append({"ncbi_accession": str(acc).strip()})

    try:
        meta = _call_supported(
            run_expressionloop_galaxy,
            manifest_path=a.manifest,
            ref_fasta=a.ref_fasta,
            ref_gtf=a.ref_gtf,
            ref_dbkey=a.ref_dbkey,
            ref_name=a.ref_name,
            ref_value=a.ref_value,
            auto_ref_gtf=a.auto_ref_gtf,
            ncbi_accession=a.ncbi_accession,
            contrast=a.contrast,
            out_de=a.out_de,
            out_report=a.out_report,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            out_transcripts=a.out_transcripts,
            secondary_fasta=a.secondary_fasta,
            secondary_gtf=a.secondary_gtf,
            primary_label=a.primary_label,
            secondary_label=a.secondary_label,
            extra_references=extra_refs or None,
            auto_expand_strains=a.auto_expand_strains,
            auto_expand_taxon=a.auto_expand_taxon,
            reads=a.reads,
            reads_r1=a.reads_r1,
            reads_r2=a.reads_r2,
            read_ids=a.read_ids,
            organism_mode=a.organism_mode,
            source_mode=a.source_mode,
            logan_mode=a.logan_mode,
            logan_min_ka=a.logan_min_ka,
            design=a.design,
            covariates=a.covariates,
            followup_contrasts=a.followup_contrasts,
            max_byte_fraction=a.max_byte_fraction,
            v_tech_target=a.v_tech_target,
            delta_lfc_stop=a.delta_lfc_stop,
            min_mapped_per_sample=a.min_mapped_per_sample,
            max_mapped_per_sample=a.max_mapped_per_sample,
            enable_zoom=not a.no_zoom,
            enable_abundant_filter=not a.no_abundant_filter,
            filter_mode=a.filter_mode,
            threads=a.threads,
            kernel_names=a.kernels,
            n_tournament_reads=a.tournament_reads,
            disallow_local_manifest_paths=a.disallow_local_manifest_paths,
            allow_local_manifest_paths=a.allow_local_manifest_paths,
            enable_bio_holdout=a.enable_bio_holdout,
            adaptive_stop=a.adaptive_stop,
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    ls = meta["loop_summary"]
    print(
        f"focaloop expressionloop: winner={ls['winner']} pct_streamed={ls['pct_archive_streamed']:.2f}% "
        f"stop={ls['stop_reason']} wall={ls['wall_seconds']:.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_variationloop(a: argparse.Namespace) -> int:
    from .runners_variation import run_variationloop_galaxy

    try:
        meta = _call_supported(
            run_variationloop_galaxy,
            analysis_mode=a.analysis_mode,
            out_variants=a.out_variants,
            out_report=a.out_report,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            out_vcf=a.out_vcf,
            out_drm=a.out_drm,
            manifest_path=a.manifest,
            ref_fasta=a.ref_fasta,
            ncbi_accession=a.ncbi_accession,
            sra_accessions=a.sra_accessions,
            logan_mode=a.logan_mode,
            logan_min_ka=a.logan_min_ka,
            logan_min_wsaf=a.min_wsaf,
            ploidy=a.ploidy,
            min_wsaf=a.min_wsaf,
            targets_bed=a.targets_bed,
            cram_pad_bp=a.cram_pad_bp,
            reads=a.reads,
            read_ids=a.read_ids,
            reads_r1=a.reads_r1,
            reads_r2=a.reads_r2,
            bam_path=a.bam,
            bam_ids=a.bam_ids,
            crai_path=a.crai,
            sample_name=a.sample_name,
            target_depth=a.target_depth,
            subsample_fraction=a.subsample_fraction,
            mapper=a.mapper,
            threads=a.threads,
            streams=a.streams,
            sample_timeout_s=a.sample_timeout,
            use_host_depletion=not a.no_host_depletion,
            host_depletion_mode=a.host_depletion_mode,
            enable_reassembly=not a.no_reassembly,
            min_mapq=a.min_mapq,
            min_bq=a.min_bq,
            snv_min_qual=a.snv_min_qual,
            indel_min_qual=a.indel_min_qual,
            dedup_bits=a.dedup_bits,
            allow_local_manifest_paths=(
                False if a.disallow_local_manifest_paths else (True if a.allow_local_manifest_paths else None)
            ),
            reference_label=a.reference_label,
            surveillance_panel=a.surveillance_panel,
            max_byte_fraction=a.max_byte_fraction,
            adaptive_stop=a.adaptive_stop,
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    sm = meta["summary"]
    n_cnt = sm.get("n_isolates", sm.get("n_samples", 0))
    print(
        f"focaloop variationloop: mode={sm['mode']} samples={n_cnt} wall={sm['wall_s']:.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_geneloop(a: argparse.Namespace) -> int:
    from .runners_geneloop import run_geneloop_galaxy

    try:
        meta = _call_supported(
            run_geneloop_galaxy,
            genome_fasta=a.genome,
            ncbi_accession=a.ncbi_accession,
            genome_dbkey=a.genome_dbkey,
            genome_name=a.genome_name,
            genome_value=a.genome_value,
            out_gff3=a.out_gff3,
            out_proteins=a.out_proteins,
            out_gtf=a.out_gtf,
            out_summary=a.out_summary,
            out_report=a.out_report,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            proteins_fasta=a.proteins,
            protein_source=a.protein_source,
            protein_query=a.protein_query,
            protein_max_species=a.protein_max_species,
            orthodb_mode=a.orthodb_mode,
            exclude_genus=a.exclude_genus,
            clade=a.clade,
            mode=a.mode,
            tiberius_weights=a.tiberius_weights,
            rna_manifest=a.rna_manifest,
            sra_accessions=a.sra_accessions,
            short_reads_1=a.short_reads_1,
            short_reads_2=a.short_reads_2,
            short_read_ids=a.short_read_ids,
            long_reads=a.long_reads,
            long_read_ids=a.long_read_ids,
            short_bams=a.short_bams,
            long_bams=a.long_bams,
            short_bam_ids=a.short_bam_ids,
            long_bam_ids=a.long_bam_ids,
            logan_mode=a.logan_mode,
            max_frac_spots=a.max_frac_spots,
            p0_stop=a.p0_stop,
            wave_spots=a.wave_spots,
            structural_ncrna=a.structural_ncrna,
            rfam_dir=a.rfam_dir,
            enable_zoom=a.enable_zoom,
            orphan_orf_scout=a.orphan_orf_scout,
            threads=a.threads,
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    bio = meta.get("biotypes") or {}
    print(
        f"focaloop geneloop: mode={meta.get('effective_mode')} clade={meta.get('clade')} "
        f"coding={bio.get('n_coding_genes', 0)} proteins={meta.get('proteins_emitted', 0)} "
        f"wall={meta.get('wall_seconds', 0.0):.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_assemblyloop(a: argparse.Namespace) -> int:
    from .runners_assemblyloop import run_assemblyloop_galaxy

    try:
        meta = _call_supported(
            run_assemblyloop_galaxy,
            out_primary=a.out_primary,
            out_haplotypes_dir=a.out_haplotypes_dir,
            out_organelle=a.out_organelle,
            out_pretext_dir=a.out_pretext_dir,
            out_summary=a.out_summary,
            out_report=a.out_report,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            long_reads=a.long_reads,
            sra_accessions=a.sra_accessions,
            tech=a.tech,
            mode=a.mode,
            genome_size_bp=a.genome_size_bp,
            hic_r1=a.hic_r1,
            hic_r2=a.hic_r2,
            hic_preset=a.hic_preset,
            paternal_reads=a.paternal_reads,
            maternal_reads=a.maternal_reads,
            paternal_sra=a.paternal_sra,
            maternal_sra=a.maternal_sra,
            ul_reads=a.ul_reads,
            ul_min_len=a.ul_min_len,
            max_ul_cov=a.max_ul_cov,
            ul_rate=a.ul_rate,
            ul_tip=a.ul_tip,
            resume_state=a.resume_state,
            compleasm_lineage=a.compleasm_lineage,
            budget=a.budget,
            max_long_cov=a.max_long_cov,
            wave_pairs=a.wave_pairs,
            aun_stop_tol=a.aun_stop_tol,
            memory_max_gib=a.memory_max_gib,
            aligner=a.aligner,
            sample_name=a.sample_name,
            threads=a.threads,
            reuse_work_dir=a.reuse_work_dir,
            ref_fasta=a.ref_fasta,
            ref_ncbi_accession=a.ref_ncbi_accession,
            ref_dbkey=a.ref_dbkey,
            ref_name=a.ref_name,
            ref_aligner=a.ref_aligner,
            out_chrom_align=a.out_chrom_align,
            out_cobionts=a.out_cobionts,
            enable_gap_closing=a.enable_gap_closing,
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    ps = meta["primary_stats"]
    print(
        f"focaloop assemblyloop: mode={meta['effective_mode']} n50={ps['n50']:,} "
        f"aun={ps['aun']:,.0f} stop={meta['stop_reason']} wall={meta['wall_seconds']:.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_chrom_align(a: argparse.Namespace) -> int:
    import html as _html
    import tempfile as _tempfile
    from .assemblyloop.chrom_align import run_chrom_to_chrom_alignability

    tmp_ctx = _tempfile.TemporaryDirectory(prefix="focaloop_chromalign_")
    try:
        ref_fa = a.ref_fasta
        eff_ref_label = (a.ref_label or a.ref_dbkey or "").strip()
        if not ref_fa and a.ref_ncbi_accession and str(a.ref_ncbi_accession).strip():
            from .ncbi_ref import fetch_ncbi_assembly

            fetched = fetch_ncbi_assembly(
                str(a.ref_ncbi_accession).strip(),
                Path(tmp_ctx.name) / "ncbi_ref",
                need_annotation=False,
            )
            ref_fa = str(fetched["fasta"])
            if not eff_ref_label or eff_ref_label == "reference":
                eff_ref_label = str(fetched.get("accession") or a.ref_ncbi_accession).strip()
        if not ref_fa:
            _err("Provide --ref-fasta or --ref-ncbi-accession for focaloop chrom-align.")
            return EXIT_ERROR
        if not eff_ref_label:
            eff_ref_label = "reference"

        svg_target = a.out_svg or (str(Path(tmp_ctx.name) / "synteny.svg") if a.out_report else None)
        res = run_chrom_to_chrom_alignability(
            asm_fasta=a.asm_fasta,
            ref_fasta=ref_fa,
            out_tsv=a.out_tsv,
            out_json=a.out_json,
            out_svg=svg_target,
            aligner=a.aligner,
            threads=a.threads,
            min_ref_chr_bp=a.min_ref_chr_bp,
            sample_label=a.sample_label,
            ref_label=eff_ref_label,
        )
        if a.out_report:
            svg_markup = str(res.get("synteny_svg") or "")
            if not svg_markup and svg_target and Path(svg_target).is_file():
                svg_markup = Path(svg_target).read_text(encoding="utf-8")
            tiers = res.get("tier_counts") or {}
            rows_html = "".join(
                f"<tr><td>{_html.escape(str(r['ref_chrom']))}</td>"
                f"<td>{int(r['ref_length_bp']):,}</td>"
                f"<td>{_html.escape(str(r['primary_asm_scaffold']))}</td>"
                f"<td>{float(r['ref_aligned_pct']):.2f}%</td>"
                f"<td>{float(r['primary_scaffold_ref_pct']):.2f}%</td>"
                f"<td>{float(r['gap_compressed_identity_pct']):.3f}%</td>"
                f"<td>{int(r['chr_nga50_bp']):,}</td>"
                f"<td>{float(r['collinearity_spearman_rho']):.3f}</td>"
                f"<td>{int(r['inversions_ge10kb'])}</td>"
                f"<td>{_html.escape(str(r['reliability_tier']))}</td></tr>"
                for r in (res.get("chromosomes") or [])
            )
            rep_html = (
                "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
                f"<title>Focaloop ChromAlign Report — {_html.escape(str(a.sample_label))}</title>"
                "<style>body{font-family:system-ui,-apple-system,sans-serif;margin:24px;color:#0f172a;background:#f8fafc}"
                ".container{max-width:1280px;margin:0 auto;background:#fff;padding:24px;border-radius:12px;box-shadow:0 1px 3px rgba(0,0,0,.08)}"
                ".cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}"
                ".card{border:1px solid #e2e8f0;border-radius:8px;padding:12px;background:#f8fafc}"
                ".card h3{margin:0 0 6px;font-size:13px;color:#475569}.big{font-size:22px;font-weight:700;color:#0f172a}"
                "table{width:100%;border-collapse:collapse;font-size:13px;margin-top:16px}"
                "th,td{border-bottom:1px solid #e2e8f0;padding:8px;text-align:left}th{background:#f1f5f9}</style></head>"
                f"<body><div class='container'><h1>Focaloop ChromAlign Report</h1>"
                f"<p>Query: <b>{_html.escape(str(a.sample_label))}</b> | Reference: <b>{_html.escape(str(eff_ref_label))}</b> | Aligner: <b>{_html.escape(str(res['aligner_used']))}</b></p>"
                "<div class='cards'>"
                f"<div class='card'><h3>Reference Aligned</h3><div class='big'>{float(res['ref_aligned_pct']):.2f}%</div><div>{int(res['ref_aligned_bp']):,} / {int(res['ref_eval_bp']):,} bp</div></div>"
                f"<div class='card'><h3>NGA50 / LGA50</h3><div class='big'>{int(res['nga50_bp']):,} bp</div><div>NGA90: {int(res['nga90_bp']):,} bp (LGA50={int(res['lga50'])})</div></div>"
                f"<div class='card'><h3>Gap-Compressed Identity</h3><div class='big'>{float(res['gap_compressed_identity_pct']):.3f}%</div><div>Ref Identity (QV-scale): {float(res['empirical_alignment_qv']):.1f}</div></div>"
                f"<div class='card'><h3>1:1 Chromosomes / Purity</h3><div class='big'>{tiers.get('1to1_complete', 0)} 1:1</div><div>Purity: {float(res['scaffold_chr_purity_pct']):.2f}% | Chimeras: {int(res['interchrom_chimera_count'])}</div></div>"
                "</div>"
                f"<div style='margin:16px 0'>{svg_markup}</div>"
                "<table><thead><tr><th>Reference Chrom</th><th>Length (bp)</th><th>Primary Scaffold</th><th>Ref Covered</th><th>Primary Covered</th><th>Gap-Comp ID</th><th>Chr NGA50 (bp)</th><th>Collinearity rho</th><th>Inversions (&gt;=10 kb)</th><th>Tier</th></tr></thead>"
                f"<tbody>{rows_html}</tbody></table></div></body></html>"
            )
            out_r = Path(a.out_report)
            out_r.parent.mkdir(parents=True, exist_ok=True)
            out_r.write_text(rep_html, encoding="utf-8")
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    finally:
        tmp_ctx.cleanup()
    print(
        f"focaloop chrom-align: aligner={res['aligner_used']} ref_aligned={res['ref_aligned_pct']:.2f}% "
        f"gc_id={res['gap_compressed_identity_pct']:.3f}% qv={res['empirical_alignment_qv']:.1f} "
        f"nga50={res['nga50_bp']:,}",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_chromatinloop(a: argparse.Namespace) -> int:
    from .chromatinloop.runner import run_chromatinloop_galaxy

    try:
        meta = _call_supported(
            run_chromatinloop_galaxy,
            assay=a.assay,
            ref_fasta=a.ref_fasta,
            ref_dbkey=a.ref_dbkey,
            ref_name=a.ref_name,
            ref_value=a.ref_value,
            ncbi_accession=a.ncbi_accession,
            ref_gtf=a.ref_gtf,
            auto_ref_gtf=a.auto_ref_gtf,
            spikein_fasta=a.spikein_fasta,
            spikein_ncbi_accession=a.spikein_ncbi_accession,
            blacklist_bed=a.blacklist_bed,
            manifest_path=a.manifest,
            disallow_local_manifest_paths=a.disallow_local_manifest_paths,
            reads=a.reads,
            reads_r1=a.reads_r1,
            reads_r2=a.reads_r2,
            read_ids=a.read_ids,
            single_read_ids=a.single_read_ids,
            group_a_label=a.group_a_label,
            group_b_reads=a.group_b_reads,
            group_b_r1=a.group_b_r1,
            group_b_r2=a.group_b_r2,
            group_b_ids=a.group_b_ids,
            group_b_label=a.group_b_label,
            control_reads=a.control_reads,
            control_r1=a.control_r1,
            control_r2=a.control_r2,
            control_ids=a.control_ids,
            bams=a.bams,
            bam_ids=a.bam_ids,
            input_peaks=a.input_peaks,
            bigwigs=a.bigwigs,
            bigwig_ids=a.bigwig_ids,
            bigwig_bin_size=a.bigwig_bin_size,
            pairs_files=a.pairs,
            contrast=a.contrast,
            design=a.design,
            covariates=a.covariates,
            min_mapq=a.min_mapq,
            qval=a.qval,
            broad_domains=a.broad,
            effective_genome_size=a.effective_genome_size,
            extsize=a.extsize,
            tn5_window=a.tn5_window,
            cutandrun_class=a.cutandrun_class,
            min_rep_overlap=a.min_rep_overlap,
            normalization=a.normalization,
            hic_preset=a.hic_preset,
            hic_bin_size=a.hic_bin_size,
            hic_cis_only=a.hic_cis_only,
            capture_bed=a.capture_bed,
            max_byte_fraction=a.max_byte_fraction,
            delta_lfc_stop=a.delta_lfc_stop,
            aligner=a.aligner,
            threads=a.threads,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            out_peaks=a.out_peaks,
            out_counts=a.out_counts,
            out_de=a.out_de,
            out_bigwigs_dir=a.out_bigwigs_dir,
            out_cool=a.out_cool,
            out_mcool=a.out_mcool,
            out_pairs=a.out_pairs,
            out_pretext=a.out_pretext,
            out_report=a.out_report,
            adaptive_stop=a.adaptive_stop,
            enable_bio_holdout=a.enable_bio_holdout,
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    sm = meta.get("summary") or {}
    print(
        f"focaloop chromatinloop: assay={meta.get('assay')} stop={sm.get('stop_reason')} "
        f"wall={sm.get('wall_seconds', 0.0):.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_metaloop(a: argparse.Namespace) -> int:
    from .metaloop.runner import run_metaloop_galaxy

    revcomp_val: bool | None = None
    if a.revcomp_barcodes == "true":
        revcomp_val = True
    elif a.revcomp_barcodes == "false":
        revcomp_val = False

    try:
        meta = _call_supported(
            run_metaloop_galaxy,
            mode=a.mode,
            reads=a.reads,
            reads_r1=a.reads_r1,
            reads_r2=a.reads_r2,
            read_ids=a.read_ids,
            single_read_ids=a.single_read_ids,
            sra_accession_list=a.sra_accession_list,
            long_reads=a.long_reads,
            long_read_ids=a.long_read_ids,
            manifest_path=a.manifest,
            disallow_local_manifest_paths=a.disallow_local_manifest_paths,
            feature_table_path=a.feature_table,
            otu_tables=a.otu_tables,
            otu_table_ids=a.otu_table_ids,
            rep_seqs_path=a.rep_seqs,
            tree_in_path=a.tree_in,
            demux_qza=a.demux_qza,
            mux_r1=a.mux_r1,
            mux_r2=a.mux_r2,
            barcodes_fq=a.barcodes,
            barcode_col=a.barcode_col,
            revcomp_barcodes=revcomp_val,
            max_barcode_mismatches=a.max_barcode_mismatches,
            include_empty_demux=a.include_empty_demux,
            out_demux_qza=a.out_demux_qza,
            assemblies=a.assemblies,
            assembly_ids=a.assembly_ids,
            biobox_path=a.biobox,
            host_fasta=a.host_fasta,
            host_dbkey=a.host_dbkey,
            host_ncbi_accession=a.host_ncbi_accession,
            taxonomy_db=a.taxonomy_db,
            taxonomy_loc_key=a.taxonomy_loc_key,
            marker_type=a.marker_type,
            amr_db=a.amr_db,
            trim_left_f=a.trim_left_f,
            trim_left_r=a.trim_left_r,
            trunc_len_f=a.trunc_len_f,
            trunc_len_r=a.trunc_len_r,
            fwd_primer=a.fwd_primer,
            rev_primer=a.rev_primer,
            sampling_depth=a.sampling_depth,
            neg_control_col=a.neg_control_col,
            pos_control_col=a.pos_control_col,
            decontam_threshold=a.decontam_threshold,
            batch_col=a.batch_col,
            covariates=a.covariates,
            subject_col=a.subject_col,
            formula=a.formula,
            reference_levels=a.reference_levels,
            contrast=a.contrast,
            agglom_rank=a.agglom_rank,
            maaslin_normalization=a.maaslin_normalization,
            maaslin_transform=a.maaslin_transform,
            max_qval=a.max_qval,
            run_strain_sharing=not a.no_strain_sharing,
            min_strain_overlap=a.min_strain_overlap,
            min_strain_similarity=a.min_strain_similarity,
            assembler=a.assembler,
            group_col=a.group_col,
            binning_strategy=a.binning_strategy,
            min_contig_len=a.min_contig_len,
            min_mag_completeness=a.min_mag_completeness,
            max_mag_contamination=a.max_mag_contamination,
            contamination_weight=a.contamination_weight,
            ani_threshold=a.ani_threshold,
            build_gene_catalog=a.build_gene_catalog,
            out_abundance=a.out_abundance,
            out_taxonomy=a.out_taxonomy,
            out_assoc=a.out_assoc,
            out_pathways=a.out_pathways,
            out_amr=a.out_amr,
            out_mag_summary=a.out_mag_summary,
            out_gene_catalog=a.out_gene_catalog,
            out_host_depleted_dir=a.out_host_depleted_dir,
            out_mags_dir=a.out_mags_dir,
            out_tree=a.out_tree,
            out_report=a.out_report,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            threads=a.threads,
            logan_mode=a.logan_mode,
            logan_min_ka=a.logan_min_ka,
            max_byte_fraction=a.max_byte_fraction,
            adaptive_stop=a.adaptive_stop,
            enable_bio_holdout=a.enable_bio_holdout,
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    sm = meta["summary"]
    print(
        f"focaloop metaloop: mode={sm['effective_mode']} samples={sm['n_samples']} "
        f"features={sm['n_features']} wall={sm['wall_seconds']:.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_backfillloop(a: argparse.Namespace) -> int:
    from .backfillloop.runner import run_backfillloop

    try:
        sm = run_backfillloop(
            assembly=a.assembly,
            order=a.order,
            targets_fa=a.targets_fa,
            defective_fa=a.defective_fa,
            self_anchor_fa=a.self_anchor_fa,
            orig_meta_tsv=a.orig_meta_tsv,
            clade_presence_tsv=a.clade_presence_tsv,
            pan_sentinels_fa=a.pan_sentinels_fa,
            target_sentinels_fa=a.target_sentinels_fa,
            taxonomy_tsv=a.taxonomy_tsv,
            contam_fa=a.contam_fa,
            contam_idx_json=a.contam_idx_json,
            phylo_fa=a.phylo_fa,
            phylo_idx_json=a.phylo_idx_json,
            fs_in_jsonl=a.fs_in_jsonl,
            runs_json=a.runs_json,
            allow_local_manifest_paths=a.allow_local_manifest_paths,
            scientific_name=a.scientific_name,
            tax_id=a.tax_id,
            enable_ena=not a.no_ena,
            max_candidates=a.max_candidates,
            squint_bin=a.squint_bin,
            seed_mode=a.seed_mode,
            murphy10=a.murphy10,
            min_ka=a.min_ka,
            min_ka_unanchored=a.min_ka_unanchored,
            min_len=a.min_len,
            min_mdl=a.min_mdl,
            min_margin=a.min_margin,
            relative_ka_frac=a.relative_ka_frac,
            polish_consensus=a.polish_consensus,
            clade_presence_min=a.clade_presence_min,
            contam_min_hits=a.contam_min_hits,
            contam_max_frac=a.contam_max_frac,
            min_pass_waves=a.min_pass_waves,
            max_pass_waves=a.max_pass_waves,
            max_probe_runs=a.max_probe_runs,
            gt_ucb_floor=a.gt_ucb_floor,
            novel_genes_per_10mb_floor=a.novel_genes_per_10mb_floor,
            rel_nt_gain_floor=a.rel_nt_gain_floor,
            patience=a.patience,
            adaptive_stop=a.adaptive_stop,
            threads=a.threads,
            state_dir=a.state_dir,
            state_archive=a.state_archive,
            out_patched_fa=a.out_patched_fa,
            out_provenance_tsv=a.out_provenance_tsv,
            out_frameshifts_tsv=a.out_frameshifts_tsv,
            out_sra_runs_tsv=a.out_sra_runs_tsv,
            out_contam_hits_tsv=a.out_contam_hits_tsv,
            out_summary_json=a.out_summary_json,
            out_report=a.out_report,
        )
    except Exception as exc:
        _err(str(exc))
        return EXIT_ERROR
    print(
        f"focaloop backfillloop: asm={sm['assembly']} patches={sm['n_accepted_patches']} "
        f"gain_nt={sm['total_net_gain_nt']} pass={sm['n_pass_runs']}/{sm['n_probed_runs']} "
        f"quar={sm['n_quarantined_runs']} cryptic={sm['n_cryptic_bleed_runs']} "
        f"stop={sm['stop_reason']} wall={sm['wall_s']:.1f}s",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_query(a: argparse.Namespace) -> int:
    import json
    from .ops import run_query

    contrast = a.contrast
    actor = a.actor or "human"
    hypothesis = a.hypothesis
    design = a.design
    subset = a.subset
    subject_col = a.subject_col
    if a.args_json:
        payload = json.loads(Path(a.args_json).read_text(encoding="utf-8"))
        contrast = contrast or payload.get("contrast") or None
        actor = payload.get("actor") or actor
        hypothesis = hypothesis or payload.get("hypothesis") or None
        design = design or payload.get("design") or None
        subset = subset or payload.get("subset") or None
        subject_col = subject_col or payload.get("subject_col") or ""
    if not contrast and a.mode in ("curate", "decon", "gaps", "backfill"):
        contrast = {
            "curate": "agp:summary",
            "decon": "decon:all",
            "gaps": "gaps:all",
            "backfill": "patches:summary",
        }[a.mode]
    if not contrast:
        _err("--contrast is required (via CLI flags or --args-json)")
        return EXIT_ERROR

    try:
        out = _call_supported(
            run_query,
            state_dir=a.state_dir,
            contrast=contrast,
            actor=actor,
            out_table=a.out_table,
            out_verdict=a.out_verdict,
            hypothesis=hypothesis,
            mode=a.mode,
            out_state_archive=a.out_state_archive,
            alpha_budget=a.alpha_budget,
            n_perm=a.n_perm,
            out_report=a.out_report,
            design=design,
            covariates=a.covariates,
            subset=subset,
            out_fasta=a.out_fasta,
            subject_col=subject_col,
        )
    except MemoryError:
        _err(
            "Out of memory while executing Focaloop Query. "
            "Restrict the query region with --hypothesis (for example chr1:1-1000000) or filter samples with --subset."
        )
        return EXIT_ERROR
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        _err(str(exc))
        return EXIT_ERROR
    v = out["verdict"]
    print(
        f"focaloop query {v['query_id']}: confirmed={v['confirmed']} "
        f"holdout_kind={v.get('holdout_kind', 'technical_split')} "
        f"wealth={v['alpha_wealth_after']:.4f} new_bytes=0",
        file=sys.stderr,
    )
    return EXIT_OK


def cmd_bait(a: argparse.Namespace) -> int:
    from .ops import run_bait

    try:
        df = run_bait(a.query_fasta, a.inputs, a.state_dir, a.out_tsv, a.probe_bytes, a.min_kmer_hits,
                      a.min_hit_reads, run_ids=a.run_ids)
    except (OSError, ValueError, RuntimeError) as exc:
        _err(str(exc))
        return EXIT_ERROR
    print(f"focaloop bait: {int(df['pass_gate'].sum())}/{len(df)} runs pass", file=sys.stderr)
    return EXIT_OK


def cmd_steer(a: argparse.Namespace) -> int:
    from .ops import run_steer

    try:
        out = run_steer(a.state_dir, a.coords_bed, a.out_bed, a.out_telemetry, a.min_precision,
                        out_state_archive=a.out_state_archive)
    except (OSError, ValueError, KeyError) as exc:
        _err(str(exc))
        return EXIT_ERROR
    print(f"focaloop steer: enrich={out['n_enrich_targets']} deplete={out['n_deplete_targets']} halt_run={out['halt_run']}",
          file=sys.stderr)
    return EXIT_OK


def cmd_fetch_data(a: argparse.Namespace) -> int:
    from .data_assets import (
        DataAssetError,
        VALID_GROUPS,
        fetch_data_assets,
        get_data_cache_dir,
        list_data_assets_status,
    )

    if a.status:
        rows = list_data_assets_status(verify_sha256=bool(a.verify))
        for r in rows:
            loc = r["path"] or "-"
            print(f"{r['status']:18s} {r['key']:58s} {loc}")
        missing = sum(1 for r in rows if r["status"] != ("verified" if a.verify else "present"))
        return EXIT_OK if missing == 0 else EXIT_ERROR

    groups = None if a.group == "all" else [a.group]
    if groups is not None and any(g not in VALID_GROUPS for g in groups):
        _err(f"unknown asset group: {a.group!r}")
        return EXIT_ERROR
    try:
        installed = fetch_data_assets(
            dest_dir=a.dest_dir,
            groups=groups,
            force=bool(a.force),
            url=a.url,
            archive_path=a.archive,
        )
    except (DataAssetError, OSError, ValueError) as exc:
        _err(str(exc))
        return EXIT_ERROR

    target_dir = get_data_cache_dir(a.dest_dir)
    print(f"focaloop fetch-data: verified {len(installed)} reference assets in {target_dir}", file=sys.stderr)
    return EXIT_OK


def _default_threads() -> int:
    raw = os.environ.get("GALAXY_SLOTS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 8


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="focaloop", description=__doc__)
    p.add_argument("--version", action="version", version=f"focaloop {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="strictly validate one or more blueprint.focaloop.yml files")
    v.add_argument("blueprints", nargs="+")
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("run", help="stream, map, condition and gate one study")
    r.add_argument("--blueprint", required=True, help="blueprint file or builtin id")
    r.add_argument("--spec", help="run spec YAML (targets, samples, contrast)")
    r.add_argument("--targets", help="target FASTA (alternative to --spec)")
    r.add_argument("--sample-sheet", help="TSV: sample, condition[, batch, run_id, ...] in --reads order")
    r.add_argument("--reads", nargs="+", help="FASTQ(.gz) paths, URLs or run accessions, one per sheet row")
    r.add_argument("--read-ids", nargs="+", help="sample ids for --reads (match sheet rows by name, not order)")
    r.add_argument("--contrast", help="A:B condition contrast")
    r.add_argument("--priors", help="external priors TSV (EXTERNAL_PRIORS_SCHEMA columns)")
    r.add_argument("--variant-sites", help="variant sites TSV (variants modality)")
    r.add_argument("--state-dir", required=True)
    r.add_argument("--state-archive", help="also write the state directory as .tar.zst")
    r.add_argument("--out-table", required=True)
    r.add_argument("--out-telemetry", required=True)
    r.add_argument("--max-bytes", type=int, help="override stop_gate.max_bytes")
    r.add_argument(
        "--enable-bio-holdout",
        action="store_true",
        dest="enable_bio_holdout",
        default=None,
        help="reserve independent biological replicates per arm for follow-up query confirmation when >=6 per arm exist",
    )
    r.add_argument(
        "--no-bio-holdout",
        action="store_false",
        dest="enable_bio_holdout",
        help="retain 100 percent of biological replicates in primary discovery (default)",
    )
    r.set_defaults(func=cmd_run)

    pe = sub.add_parser("panexpr", help="production 5-stage adaptive RNA-seq differential expression loop")
    pe.add_argument("--manifest", required=True, help="TSV/CSV sample manifest (sample_id, condition, run_or_url)")
    pe.add_argument("--disallow-local-manifest-paths", action="store_true", help="reject local filesystem paths in manifest rows")
    pe.add_argument("--allow-local-manifest-paths", action="store_true", help="allow local filesystem paths in manifest rows on CLI")
    pe.add_argument("--ref-fasta", required=True, help="primary reference genome FASTA(.gz)")
    pe.add_argument("--ref-gtf", required=True, help="primary reference annotation GTF/GFF3(.gz)")
    pe.add_argument("--secondary-fasta", help="optional secondary strain/assembly/virus FASTA(.gz)")
    pe.add_argument("--secondary-gtf", help="optional secondary strain/assembly/virus GTF/GFF3(.gz)")
    pe.add_argument("--primary-label", default="primary")
    pe.add_argument("--secondary-label", default="secondary")
    pe.add_argument("--reads", nargs="+", help="optional local/Galaxy History FASTQ(.gz) files")
    pe.add_argument("--read-ids", nargs="+", help="optional element identifiers matching --reads")
    pe.add_argument("--contrast", required=True, help="factor:treated:control or treated:control")
    pe.add_argument("--design", default="~condition", help="model formula (default: ~condition)")
    pe.add_argument("--organism-mode", choices=("auto", "eukaryotic", "prokaryotic"), default="auto")
    pe.add_argument("--source-mode", choices=("auto", "http_range", "sra_odp", "local_bytes"), default="auto")
    pe.add_argument(
        "--max-byte-fraction",
        type=float,
        default=None,
        help="max archive fraction (default: 1.0, allowing up to 100 percent of archive while stopping earlier on convergence)",
    )
    pe.add_argument("--v-tech-target", type=float, default=0.25, help="median V_tech/(V_tech+V_bio) stop gate")
    pe.add_argument("--delta-lfc-stop", type=float, default=0.05)
    pe.add_argument("--adaptive-stop", action="store_true", dest="adaptive_stop", default=True, help="enable adaptive variance-ratio early stopping")
    pe.add_argument(
        "--no-adaptive-stop",
        action="store_false",
        dest="adaptive_stop",
        help="disable early stopping and stream full archive depth (100 percent unless --max-byte-fraction is explicitly set)",
    )
    pe.add_argument("--no-zoom", action="store_true", help="disable Stage-5 31-mer borderline zoom")
    pe.add_argument(
        "--enable-bio-holdout",
        action="store_true",
        dest="enable_bio_holdout",
        default=False,
        help="reserve independent biological replicates per arm for follow-up query confirmation when >=6 per arm exist",
    )
    pe.add_argument(
        "--no-bio-holdout",
        action="store_false",
        dest="enable_bio_holdout",
        help="retain 100 percent of biological replicates in primary discovery (default)",
    )
    pe.add_argument("--threads", type=int, default=_default_threads())
    pe.add_argument("--kernels", nargs="+", help="optional subset of mapping kernels")
    pe.add_argument("--tournament-reads", type=int, default=25_000)
    pe.add_argument("--state-dir", required=True)
    pe.add_argument("--state-archive", help="output .focaloop.tar.zst state bundle")
    pe.add_argument("--out-de", required=True, help="output differential expression TSV")
    pe.add_argument("--out-report", required=True, help="output self-contained HTML report")
    pe.set_defaults(func=cmd_panexpr)

    mv = sub.add_parser("malariavar", help="production parasite variation and drug-resistance loop")
    mv.add_argument("--manifest", required=True, help="TSV/CSV isolate manifest")
    mv.add_argument("--disallow-local-manifest-paths", action="store_true", help="reject local filesystem paths in manifest rows")
    mv.add_argument("--allow-local-manifest-paths", action="store_true", help="allow local filesystem paths in manifest rows on CLI")
    mv.add_argument("--ref-fasta", help="optional reference FASTA(.gz)")
    mv.add_argument("--mode", choices=("auto", "focused_cram", "wgs_stream"), default="auto")
    mv.add_argument("--target-depth", type=float, default=24.0, help="target median core depth for wgs_stream stop gate")
    mv.add_argument("--mapper", choices=("auto", "strobealign", "minimap2", "bwa-mem2", "bwa"), default="auto")
    mv.add_argument("--threads", type=int, default=_default_threads())
    mv.add_argument("--streams", type=int, default=24)
    mv.add_argument("--sample-timeout", type=float, default=420.0)
    mv.add_argument("--state-dir", required=True)
    mv.add_argument("--state-archive", help="output .focaloop.tar.zst state bundle")
    mv.add_argument("--out-drm", required=True, help="output per-isolate surveillance TSV")
    mv.add_argument("--out-variants", required=True, help="output variant calls TSV")
    mv.add_argument("--out-report", required=True, help="output self-contained HTML report")
    mv.set_defaults(func=cmd_malariavar)

    el = sub.add_parser("expressionloop", help="adaptive RNA-seq differential gene and isoform expression")
    el.add_argument("--manifest", required=True, help="TSV/CSV sample manifest")
    el.add_argument("--disallow-local-manifest-paths", action="store_true", help="reject local filesystem paths in manifest rows")
    el.add_argument("--allow-local-manifest-paths", action="store_true", help="allow local filesystem paths in manifest rows on CLI")
    el.add_argument("--ref-fasta", help="primary reference genome FASTA(.gz)")
    el.add_argument("--ref-gtf", help="primary reference annotation GTF/GFF3(.gz)")
    el.add_argument("--ref-dbkey", default="", help="optional Galaxy dbkey for built-in CVMFS genome metadata")
    el.add_argument("--ref-name", default="", help="optional Galaxy display name for built-in CVMFS genome metadata")
    el.add_argument("--ref-value", default="", help="optional Galaxy data-table value for built-in CVMFS genome metadata")
    el.add_argument("--auto-ref-gtf", action="store_true", help="automatically fetch and verify matching RefSeq annotation for a built-in CVMFS genome")
    el.add_argument("--ncbi-accession", help="optional NCBI assembly accession (GCF_.../GCA_...) to fetch genome FASTA and matching GFF3")
    el.add_argument("--secondary-fasta", help="optional secondary strain/assembly/pathogen FASTA(.gz)")
    el.add_argument("--secondary-gtf", help="optional secondary strain/assembly/pathogen GTF/GFF3(.gz)")
    el.add_argument("--primary-label", default="primary")
    el.add_argument("--secondary-label", default="secondary")
    el.add_argument("--extra-refs-json", help="optional JSON list of additional reference dicts ({label, fasta, gtf, ncbi_accession})")
    el.add_argument("--extra-ncbi-accession", action="append", default=[], help="repeatable additional NCBI assembly accession(s) to join into ortholog catalog")
    el.add_argument("--auto-expand-strains", type=int, default=0, help="automatically fetch up to K distinct annotated RefSeq strains from NCBI (default: 0 = off)")
    el.add_argument("--auto-expand-taxon", default="", help="species name or NCBI taxonomy ID for --auto-expand-strains (inferred from primary --ncbi-accession if omitted)")
    el.add_argument("--reads", nargs="+", help="optional single-end FASTQ(.gz) files")
    el.add_argument("--reads-r1", nargs="+", help="optional paired R1 FASTQ(.gz) files")
    el.add_argument("--reads-r2", nargs="+", help="optional paired R2 FASTQ(.gz) files")
    el.add_argument("--read-ids", nargs="+", help="optional sample identifiers matching --reads or --reads-r1/--reads-r2")
    el.add_argument("--contrast", default="auto", help="auto, factor:auto, factor:groupA:groupB, or groupA:groupB")
    el.add_argument("--design", default="~condition", help="statistical model formula (default: ~condition)")
    el.add_argument("--covariates", default="", help="optional comma-separated sample sheet covariates to adjust for (for example batch or batch,sex)")
    el.add_argument("--followup-contrasts", nargs="*", help="optional comma-separated extra contrasts")
    el.add_argument("--organism-mode", choices=("auto", "eukaryotic", "prokaryotic"), default="auto")
    el.add_argument("--source-mode", choices=("auto", "http_range", "sra_odp", "local_bytes"), default="auto")
    el.add_argument("--logan-mode", choices=("auto", "logan_only", "off"), default="auto", help="stream pre-assembled Logan unitigs for public SRA/ENA runs when available")
    el.add_argument("--logan-min-ka", type=float, default=0.0, help="minimum k-mer abundance (ka) cutoff for Logan unitigs (default: 0.0)")
    el.add_argument(
        "--max-byte-fraction",
        type=float,
        default=None,
        help="max file fraction to read (0.005 to 1.0, default: 1.0, allowing up to 100 percent of archive while stopping earlier on convergence)",
    )
    el.add_argument("--v-tech-target", type=float, default=0.25, help="target sequencing-noise share of total variance")
    el.add_argument("--delta-lfc-stop", type=float, default=0.05)
    el.add_argument("--adaptive-stop", action="store_true", dest="adaptive_stop", default=True, help="enable adaptive variance-ratio early stopping")
    el.add_argument(
        "--no-adaptive-stop",
        action="store_false",
        dest="adaptive_stop",
        help="disable early stopping and stream full archive depth (100 percent unless --max-byte-fraction is explicitly set)",
    )
    el.add_argument("--min-mapped-per-sample", type=int, default=None)
    el.add_argument("--max-mapped-per-sample", type=int, default=None, help="optional hard ceiling on mapped fragments per sample")
    el.add_argument("--zoom", "--enable-zoom", action="store_false", dest="no_zoom", default=True, help="enable opt-in targeted scan for borderline genes")
    el.add_argument("--no-zoom", "--disable-zoom", action="store_true", dest="no_zoom", help="disable extra targeted scan so 100 percent of budget goes to uniform global waves (default)")
    el.add_argument("--abundant-filter", action="store_false", dest="no_abundant_filter", default=False, help="skip saturated abundant transcripts during borderline scan")
    el.add_argument("--no-abundant-filter", action="store_true", dest="no_abundant_filter", help="disable abundant-transcript filter")
    el.add_argument("--filter-mode", choices=("auto", "include", "deplete"), default="auto")
    el.add_argument(
        "--enable-bio-holdout",
        action="store_true",
        dest="enable_bio_holdout",
        default=False,
        help="reserve independent biological replicates per arm for follow-up query confirmation when >=6 per arm exist",
    )
    el.add_argument(
        "--no-bio-holdout",
        action="store_false",
        dest="enable_bio_holdout",
        help="retain 100 percent of biological replicates in primary discovery (default)",
    )
    el.add_argument("--threads", type=int, default=_default_threads())
    el.add_argument("--kernels", nargs="*", help="optional subset of aligners")
    el.add_argument("--tournament-reads", type=int, default=25_000)
    el.add_argument("--state-dir", required=True)
    el.add_argument("--state-archive", help="output .focaloop.tar.zst state bundle")
    el.add_argument("--out-de", required=True, help="output differential expression TSV")
    el.add_argument("--out-report", required=True, help="output self-contained HTML report")
    el.add_argument("--out-transcripts", help="optional output transcript abundance TSV")
    el.set_defaults(func=cmd_expressionloop)

    vl = sub.add_parser("variationloop", help="organism-agnostic variant calling from FASTQ, BAM, indexed CRAM, or Logan unitigs")
    vl.add_argument("--analysis-mode", choices=("auto", "focused_cram", "wgs_stream", "diploid_wgs", "logan_unitigs"), default="auto")
    vl.add_argument("--manifest", help="TSV/CSV sample manifest or optional group metadata sheet")
    vl.add_argument("--disallow-local-manifest-paths", action="store_true", help="reject local filesystem paths in manifest rows")
    vl.add_argument("--allow-local-manifest-paths", action="store_true", help="allow local filesystem paths in manifest rows on CLI")
    vl.add_argument("--sra-accessions", help="optional newline/comma/space-separated public SRA/ENA run accessions for direct Logan/streaming calling")
    vl.add_argument("--logan-mode", choices=("auto", "logan_only", "off"), default="auto", help="use pre-assembled Logan unitigs for public SRA/ENA runs when available")
    vl.add_argument("--logan-min-ka", default="adapt", help="Logan unitig k-mer abundance floor ('adapt' or numeric threshold)")
    vl.add_argument("--ploidy", choices=("haploid", "diploid"), default="diploid", help="calling model ploidy: 'haploid' for continuous WSAF mixtures (haploid parasites, bacteria, viruses, fungi) or 'diploid' for 0/1 and 1/1 genotypes (default: diploid)")
    vl.add_argument(
        "--min-wsaf",
        "--logan-min-wsaf",
        dest="min_wsaf",
        type=float,
        default=0.25,
        help=(
            "minimum within-sample allele fraction (WSAF) for haploid/mixed-clone calling and Logan unitigs "
            "(default: 0.25, lower to 0.02-0.05 for minority-clone mixtures). "
            "Depth sets the lowest detectable allele fraction (~4.3/depth on raw reads vs ~5.0/ka_depth on Logan k=31 unitigs, "
            "so Logan requires higher sequencing depth than raw reads for <10 percent minority alleles)"
        ),
    )
    vl.add_argument("--reads", nargs="+", help="optional local FASTQ(.gz) files for manifest matching")
    vl.add_argument("--read-ids", nargs="+", help="sample identifiers matching --reads or --reads-r1/--reads-r2")
    vl.add_argument("--reads-r1", nargs="+", help="one or more forward R1 FASTQ(.gz) files")
    vl.add_argument("--reads-r2", nargs="+", help="one or more reverse R2 FASTQ(.gz) files")
    vl.add_argument("--bam", nargs="+", help="one or more aligned BAM or CRAM files")
    vl.add_argument("--bam-ids", nargs="+", help="sample identifiers matching --bam")
    vl.add_argument("--crai", nargs="*", help="optional CRAM/BAM index (.crai or .bai) paths matching --bam")
    vl.add_argument("--sample-name", default=None, help="optional explicit sample name (auto-derived from input identifier when omitted)")
    vl.add_argument("--ref-fasta", help="reference genome FASTA(.gz)")
    vl.add_argument("--ncbi-accession", help="optional NCBI assembly accession (GCF_.../GCA_...) to fetch reference genome FASTA")
    vl.add_argument("--reference-label", help="display label for reference genome in reports")
    vl.add_argument("--targets-bed", help="optional target intervals BED")
    vl.add_argument("--cram-pad-bp", type=int, default=1000)
    vl.add_argument("--streams", type=int, default=24)
    vl.add_argument("--target-depth", type=float, default=24.0, help="target median coverage depth")
    vl.add_argument("--host-depletion-mode", choices=("auto", "on", "off"), default=None, help="host/off-target read or unitig pre-filtering policy")
    vl.add_argument("--host-depletion", action="store_false", dest="no_host_depletion", default=False, help="enable 31-mer target retention / host filtering")
    vl.add_argument("--no-host-depletion", action="store_true", dest="no_host_depletion", help="disable 31-mer host/off-target read filter")
    vl.add_argument("--mapper", choices=("auto", "strobealign", "minimap2", "bwa-mem2", "bwa"), default="auto")
    vl.add_argument("--subsample-fraction", type=float, default=1.0)
    vl.add_argument("--max-byte-fraction", type=float, default=1.0, help="maximum fraction of each input stream to read (0.01 to 1.0)")
    vl.add_argument("--adaptive-stop", action="store_true", dest="adaptive_stop", default=True, help="enable wave genotype-concordance stopping when streaming")
    vl.add_argument("--no-adaptive-stop", action="store_false", dest="adaptive_stop", help="disable wave stopping and process the full budget")
    vl.add_argument("--reassembly", action="store_false", dest="no_reassembly", default=False, help="enable local haplotype reassembly")
    vl.add_argument("--no-reassembly", action="store_true", dest="no_reassembly", help="disable local haplotype reassembly")
    vl.add_argument("--min-mapq", type=int, default=20)
    vl.add_argument("--min-bq", type=int, default=13)
    vl.add_argument("--snv-min-qual", type=float, default=20.0)
    vl.add_argument("--indel-min-qual", type=float, default=15.0)
    vl.add_argument("--dedup-bits", type=int, default=None, help="duplicate filter table size (default: automatic from genome length)")
    vl.add_argument("--sample-timeout", type=float, default=420.0)
    vl.add_argument("--surveillance-panel", choices=("none", "pf3d7"), default="none", help="optional organism-specific surveillance panel")
    vl.add_argument("--threads", type=int, default=_default_threads())
    vl.add_argument("--state-dir", required=True)
    vl.add_argument("--state-archive", help="output .focaloop.tar.zst state bundle")
    vl.add_argument("--out-variants", required=True, help="output variant calls TSV")
    vl.add_argument("--out-vcf", help="optional output VCF")
    vl.add_argument("--out-drm", help="optional output drug-resistance panel TSV")
    vl.add_argument("--out-report", required=True, help="output self-contained HTML report")
    vl.set_defaults(func=cmd_variationloop)

    gl = sub.add_parser("geneloop", help="adaptive eukaryotic structural genome annotation")
    gl.add_argument("--genome", help="target genome assembly FASTA(.gz)")
    gl.add_argument("--ncbi-accession", help="optional NCBI assembly accession (GCF_.../GCA_...) to fetch target genome FASTA")
    gl.add_argument("--genome-dbkey", default="", help="optional Galaxy cached genome dbkey for taxon inference")
    gl.add_argument("--genome-name", default="", help="optional Galaxy cached genome display name for taxon inference")
    gl.add_argument("--genome-value", default="", help="optional Galaxy cached genome value for taxon inference")
    gl.add_argument("--clade", default="vertebrates", help="organism clade preset")
    gl.add_argument("--mode", choices=("auto", "fast_evidence", "cpu_tiberius", "gpu_tiberius"), default="auto")
    gl.add_argument("--proteins", help="optional related-species homology protein FASTA(.gz)")
    gl.add_argument("--protein-source", choices=("", "none", "history", "ncbi", "orthodb"), default="", help="homology protein source mode")
    gl.add_argument("--protein-query", default="", help="optional taxonomic group or NCBI assembly accession(s) for auto-fetched homology proteins")
    gl.add_argument("--protein-max-species", type=int, default=0, help="maximum distinct species proteomes to auto-fetch from NCBI or OrthoDB")
    gl.add_argument("--orthodb-mode", choices=("representatives", "full_partition"), default="representatives", help="OrthoDB v12 retrieval strategy")
    gl.add_argument("--exclude-genus", default="", help="optional genus to strip from homology proteins")
    gl.add_argument("--tiberius-weights", help="optional Tiberius weights directory or .tar.gz archive")
    gl.add_argument("--rna-manifest", help="optional SRA/ENA RNA-seq run manifest")
    gl.add_argument("--sra-accessions", help="optional comma/space-separated public SRA/ENA RNA-seq run accessions")
    gl.add_argument("--short-reads-1", nargs="+", help="optional local short-read R1 or single-end FASTQs")
    gl.add_argument("--short-reads-2", nargs="+", help="optional local short-read R2 FASTQs")
    gl.add_argument("--short-read-ids", nargs="+", help="sample identifiers matching short-read FASTQs")
    gl.add_argument("--long-reads", nargs="+", help="optional local long-read FASTQs")
    gl.add_argument("--long-read-ids", nargs="+", help="sample identifiers matching long-read FASTQs")
    gl.add_argument("--short-bams", nargs="+", help="optional pre-aligned short-read RNA-seq BAMs")
    gl.add_argument("--long-bams", nargs="+", help="optional pre-aligned long-read RNA-seq BAMs")
    gl.add_argument("--short-bam-ids", nargs="+", help="sample identifiers matching short-read BAMs")
    gl.add_argument("--long-bam-ids", nargs="+", help="sample identifiers matching long-read BAMs")
    gl.add_argument("--logan-mode", choices=("auto", "logan_only", "off"), default="auto")
    gl.add_argument("--max-frac-spots", type=float, default=0.35)
    gl.add_argument("--p0-stop", type=float, default=0.005)
    gl.add_argument("--wave-spots", type=int, default=1_000_000)
    gl.add_argument("--structural-ncrna", choices=("auto", "on", "off"), default="auto")
    gl.add_argument("--rfam-dir", help="optional Rfam CM directory")
    gl.add_argument("--zoom", action="store_true", dest="enable_zoom", default=True,
                    help="enable micro-exon rescue and retrocopy filtering")
    gl.add_argument("--no-zoom", action="store_false", dest="enable_zoom",
                    help="disable micro-exon rescue and retrocopy filtering")
    gl.add_argument("--orphan-orf-scout", action="store_true", default=False,
                    help="scan unannotated intergenic windows for long conserved orphan ORFs")
    gl.add_argument("--threads", type=int, default=_default_threads())
    gl.add_argument("--state-dir", required=True)
    gl.add_argument("--state-archive", help="output .focaloop.tar.zst state bundle")
    gl.add_argument("--out-gff3", required=True, help="output annotation GFF3")
    gl.add_argument("--out-proteins", required=True, help="output predicted proteins FASTA")
    gl.add_argument("--out-gtf", required=True, help="output transcripts GTF")
    gl.add_argument("--out-summary", required=True, help="output summary metrics TSV")
    gl.add_argument("--out-report", required=True, help="output self-contained HTML report")
    gl.set_defaults(func=cmd_geneloop)

    al = sub.add_parser("assemblyloop", help="adaptive <=220 GiB closed-loop genome assembly (HiFi/ONT + wave Hi-C/Logan Trio + UL-ONT zoom)")
    al.add_argument("--long-reads", nargs="*", help="PacBio HiFi or ONT R10.4 FASTQ/FASTA(.gz) files")
    al.add_argument("--sra-accessions", help="optional public SRA/ENA long-read run accessions")
    al.add_argument("--tech", choices=("hifi", "ont"), default="hifi", help="long-read technology (hifi or ont)")
    al.add_argument("--mode", choices=("auto", "haploid", "primary_alt", "hic_diploid", "trio_diploid"), default="auto")
    al.add_argument("--genome-size-bp", type=int, default=0, help="optional expected haploid genome size in bp (0 = auto)")
    al.add_argument("--hic-r1", nargs="*", help="optional Hi-C forward R1 FASTQ(.gz) files")
    al.add_argument("--hic-r2", nargs="*", help="optional Hi-C reverse R2 FASTQ(.gz) files")
    al.add_argument("--hic-preset", choices=("auto", "arima_v2", "arima_v1", "dpnii_mboi", "hindiii", "mnase_dnase"), default="auto")
    al.add_argument("--paternal-reads", nargs="*", help="optional paternal short-read FASTQ(.gz) files for Trio phasing")
    al.add_argument("--maternal-reads", nargs="*", help="optional maternal short-read FASTQ(.gz) files for Trio phasing")
    al.add_argument("--paternal-sra", help="optional paternal SRA/ENA run accessions (streams Logan unitigs when available)")
    al.add_argument("--maternal-sra", help="optional maternal SRA/ENA run accessions (streams Logan unitigs when available)")
    al.add_argument("--ul-reads", nargs="*", help="optional Ultra-Long ONT reads for Stage-1 hifiasm --ul hybrid assembly and residual-span gap filling")
    al.add_argument("--ul-min-len", type=int, default=50_000, help="minimum Ultra-Long ONT read length in bp for Stage-1 hifiasm --ul (default: 50000)")
    al.add_argument("--max-ul-cov", type=float, default=35.0, help="Ultra-Long ONT coverage cap under --budget auto for Stage-1 hifiasm --ul (default: 35x)")
    al.add_argument("--ul-rate", type=float, default=0.2, help="maximum error rate for Stage-1 hifiasm --ul integration (default: 0.2)")
    al.add_argument("--ul-tip", type=int, default=6, help="tip trimming unitig threshold for Stage-1 hifiasm --ul integration (default: 6)")
    al.add_argument("--enable-gap-closing", action="store_true", dest="enable_gap_closing", default=False,
                    help="enable opt-in consensus-verified gap closing across scaffold gaps")
    al.add_argument("--disable-gap-closing", action="store_false", dest="enable_gap_closing",
                    help="disable scaffold gap closing (default)")
    al.add_argument("--resume-state", help="optional saved AssemblyLoop .focaloop.tar.zst state for incremental gap closing")
    al.add_argument("--compleasm-lineage", default="auto", help="Compleasm BUSCO lineage (for example aves, mammalia, fungi, or auto)")
    al.add_argument("--budget", choices=("auto", "exhaustive"), default="auto")
    al.add_argument("--max-long-cov", type=float, default=45.0, help="long-read coverage cap under --budget auto (default: 45x)")
    al.add_argument("--wave-pairs", type=int, default=25_000_000, help="Hi-C read pairs per convergence wave")
    al.add_argument("--aun-stop-tol", type=float, default=0.002, help="relative |delta auN|/auN stopping threshold (default: 0.002)")
    al.add_argument("--memory-max-gib", type=float, default=220.0, help="RAM ceiling in GiB for aligner and index scheduling")
    al.add_argument("--aligner", choices=("auto", "bwa_mem2_5sp", "strobealign_sp"), default="auto")
    al.add_argument("--ref-fasta", help="optional reference assembly FASTA(.gz) for chromosome-to-chromosome alignability")
    al.add_argument("--ref-ncbi-accession", help="optional NCBI assembly accession (GCF_.../GCA_...) for chromosome-to-chromosome alignability")
    al.add_argument("--ref-dbkey", default="", help="optional Galaxy cached genome dbkey for reference comparison")
    al.add_argument("--ref-name", default="", help="optional display label for reference assembly")
    al.add_argument("--ref-aligner", choices=("auto", "fastga", "minimap2"), default="auto", help="whole-genome aligner for reference comparison")
    al.add_argument("--out-chrom-align", help="optional output per-chromosome alignability TSV")
    al.add_argument("--sample-name", default="assembly")
    al.add_argument("--threads", type=int, default=_default_threads())
    al.add_argument("--reuse-work-dir", default="", help=argparse.SUPPRESS)
    al.add_argument("--state-dir", required=True)
    al.add_argument("--state-archive", help="output .focaloop.tar.zst warm state bundle")
    al.add_argument("--out-primary", required=True, help="output primary or Hap1 nuclear assembly FASTA")
    al.add_argument("--out-haplotypes-dir", required=True, help="output directory for haplotype FASTA collection")
    al.add_argument("--out-organelle", required=True, help="output circularized mitochondrial or plastid FASTA")
    al.add_argument("--out-cobionts", help="optional output confirmed microbial cobionts FASTA")
    al.add_argument("--out-pretext-dir", required=True, help="output directory for Pretext Hi-C contact maps")
    al.add_argument("--out-summary", required=True, help="output assembly and QC summary TSV")
    al.add_argument("--out-report", required=True, help="output self-contained HTML report")
    al.set_defaults(func=cmd_assemblyloop)

    ca = sub.add_parser("chrom-align", help="chromosome-to-chromosome reference alignability, empirical QV, and synteny dotplot")
    ca.add_argument("--asm-fasta", required=True, help="query assembly FASTA(.gz)")
    ca.add_argument("--ref-fasta", help="reference genome FASTA(.gz)")
    ca.add_argument("--ref-ncbi-accession", help="optional NCBI RefSeq or GenBank assembly accession (GCF_.../GCA_...)")
    ca.add_argument("--ref-dbkey", default="", help="optional Galaxy cached genome dbkey")
    ca.add_argument("--aligner", choices=("auto", "fastga", "minimap2"), default="auto", help="whole-genome aligner (default: auto)")
    ca.add_argument("--threads", type=int, default=_default_threads())
    ca.add_argument("--min-ref-chr-bp", type=int, default=0, help="minimum reference chromosome length in bp (0 = auto)")
    ca.add_argument("--sample-label", default="assembly", help="display label for query assembly")
    ca.add_argument("--ref-label", default="reference", help="display label for reference genome")
    ca.add_argument("--out-tsv", required=True, help="output per-chromosome alignability TSV")
    ca.add_argument("--out-json", help="optional output summary and per-chromosome metrics JSON")
    ca.add_argument("--out-svg", help="optional output vector Oxford synteny dotplot SVG")
    ca.add_argument("--out-report", help="optional self-contained HTML report")
    ca.set_defaults(func=cmd_chrom_align)

    cl = sub.add_parser("chromatinloop", help="unified 1D (ATAC/ChIP/CUT&RUN) and 3D (Hi-C) zero-BAM chromatin engine")
    cl.add_argument("--assay", choices=("auto", "atac", "chip", "cutandrun", "hic"), default="auto")
    cl.add_argument("--ref-fasta", help="primary reference genome FASTA(.gz)")
    cl.add_argument("--ref-dbkey", default="", help="optional Galaxy cached genome dbkey")
    cl.add_argument("--ref-name", default="", help="optional Galaxy cached genome display name")
    cl.add_argument("--ref-value", default="", help="optional Galaxy cached genome value")
    cl.add_argument("--ncbi-accession", help="optional NCBI assembly accession (GCF_.../GCA_...) for reference genome")
    cl.add_argument("--ref-gtf", help="optional GTF/GFF3(.gz) gene annotation for TSS enrichment and peak gene mapping")
    cl.add_argument("--auto-ref-gtf", action="store_true", help="auto-fetch matching RefSeq annotation for cached genome")
    cl.add_argument("--spikein-fasta", help="optional heterologous spike-in genome FASTA(.gz) for CUT&RUN scaling")
    cl.add_argument("--spikein-ncbi-accession", help="optional NCBI accession for heterologous spike-in genome")
    cl.add_argument("--blacklist-bed", help="optional blacklist intervals BED to exclude")
    cl.add_argument("--manifest", help="optional multi-factor sample manifest TSV/CSV")
    cl.add_argument("--disallow-local-manifest-paths", action="store_true", help="reject local filesystem paths in manifest rows")
    cl.add_argument("--reads", nargs="+", help="Group A single-end FASTQ(.gz) files")
    cl.add_argument("--reads-r1", nargs="+", help="Group A paired-end forward R1 FASTQ(.gz) files")
    cl.add_argument("--reads-r2", nargs="+", help="Group A paired-end reverse R2 FASTQ(.gz) files")
    cl.add_argument("--read-ids", nargs="+", help="sample identifiers matching Group A reads")
    cl.add_argument("--single-read-ids", nargs="+", help="sample identifiers matching --reads when combined with --reads-r1/--reads-r2")
    cl.add_argument("--group-a-label", default="treated", help="condition label for Group A collection")
    cl.add_argument("--group-b-reads", nargs="+", help="optional Group B single-end FASTQ(.gz) files")
    cl.add_argument("--group-b-r1", nargs="+", help="optional Group B paired-end forward R1 FASTQ(.gz) files")
    cl.add_argument("--group-b-r2", nargs="+", help="optional Group B paired-end reverse R2 FASTQ(.gz) files")
    cl.add_argument("--group-b-ids", nargs="+", help="sample identifiers matching Group B reads")
    cl.add_argument("--group-b-label", default="control", help="condition label for Group B collection")
    cl.add_argument("--control-reads", nargs="+", help="optional Input/IgG background single-end FASTQ(.gz) files")
    cl.add_argument("--control-r1", nargs="+", help="optional Input/IgG background R1 FASTQ(.gz) files")
    cl.add_argument("--control-r2", nargs="+", help="optional Input/IgG background R2 FASTQ(.gz) files")
    cl.add_argument("--control-ids", nargs="+", help="sample identifiers matching Input/IgG background files")
    cl.add_argument("--bams", nargs="+", help="optional pre-aligned BAM files for consensus peak and matrix mode")
    cl.add_argument("--bam-ids", nargs="+", help="sample identifiers matching --bams")
    cl.add_argument("--input-peaks", nargs="+", help="optional existing peak BED files to merge and quantify across samples")
    cl.add_argument("--bigwigs", nargs="+", help="optional replicate BigWig files to average by group prefix")
    cl.add_argument("--bigwig-ids", nargs="+", help="identifiers matching --bigwigs")
    cl.add_argument("--bigwig-bin-size", type=int, default=50, help="bin size in bp when averaging BigWig replicates")
    cl.add_argument("--pairs", nargs="+", help="optional precomputed 4DN .pairs or Juicer medium contact files")
    cl.add_argument("--contrast", default="", help="optional contrast auto, column:auto, column:groupA:groupB, or groupA:groupB")
    cl.add_argument("--design", default="~condition", help="statistical model formula (default: ~condition)")
    cl.add_argument("--covariates", default="", help="optional comma-separated sample sheet covariates to adjust for (for example batch or C(batch))")
    cl.add_argument("--min-mapq", type=int, default=30, help="minimum alignment MAPQ (default: 30)")
    cl.add_argument("--qval", type=float, default=0.05, help="Poisson peak FDR q-value threshold (default: 0.05)")
    cl.add_argument("--broad", action="store_true", help="call broad histone modification domains (broadPeak)")
    cl.add_argument("--effective-genome-size", type=float, default=0.0, help="effective mappable genome size in bp (0 = auto)")
    cl.add_argument("--extsize", type=int, default=200, help="fragment extension size for SE ChIP (0 = strand cross-correlation)")
    cl.add_argument("--tn5-window", type=int, default=200, help="smoothing window around +4/-5 bp Tn5 cutsites")
    cl.add_argument("--cutandrun-class", choices=("all", "tf_120", "nucleosome"), default="all", help="CUT&RUN paired fragment-size filter class")
    cl.add_argument("--min-rep-overlap", type=int, default=0, help="minimum replicates supporting a consensus peak (0 = auto)")
    cl.add_argument("--normalization", choices=("auto", "spmr", "cpm", "spikein", "raw"), default="auto")
    cl.add_argument("--hic-preset", choices=("auto", "arima_v2", "arima_v1", "dpnii_mboi", "hindiii", "mnase_dnase"), default="auto")
    cl.add_argument("--hic-bin-size", type=int, default=100_000, help="base contact matrix bin resolution in bp")
    cl.add_argument("--hic-cis-only", action="store_true", help="restrict ICE matrix balancing to intra-chromosomal (cis) contacts")
    cl.add_argument("--capture-bed", help="optional Capture Hi-C bait intervals BED")
    cl.add_argument("--max-byte-fraction", type=float, default=1.0, help="maximum fraction of each input stream to read")
    cl.add_argument("--delta-lfc-stop", type=float, default=0.05, help="median |delta log2FC| wave stopping threshold")
    cl.add_argument(
        "--adaptive-stop",
        action="store_true",
        dest="adaptive_stop",
        default=True,
        help="halt read waves early once locus fold-change estimates stabilize (default)",
    )
    cl.add_argument(
        "--no-adaptive-stop",
        action="store_false",
        dest="adaptive_stop",
        help="disable wave stopping and process full input budget",
    )
    cl.add_argument(
        "--enable-bio-holdout",
        action="store_true",
        dest="enable_bio_holdout",
        default=False,
        help="reserve independent biological replicates per arm for follow-up query confirmation when >=6 per arm exist",
    )
    cl.add_argument(
        "--no-bio-holdout",
        action="store_false",
        dest="enable_bio_holdout",
        help="retain 100 percent of biological replicates in primary discovery (default)",
    )
    cl.add_argument("--aligner", choices=("auto", "bowtie2", "strobealign", "bwa-mem2", "minimap2"), default="auto")
    cl.add_argument("--threads", type=int, default=_default_threads())
    cl.add_argument("--state-dir", required=True, help="working state directory")
    cl.add_argument("--state-archive", help="output .focaloop.tar.zst warm state bundle")
    cl.add_argument("--out-peaks", help="output consensus narrowPeak or broadPeak BED")
    cl.add_argument("--out-counts", help="output sample x consensus-peak count matrix TSV")
    cl.add_argument("--out-de", help="output PyDESeq2 differential accessibility or binding TSV")
    cl.add_argument("--out-bigwigs-dir", help="directory for per-sample and group-mean normalized BigWig files")
    cl.add_argument("--out-cool", help="output ICE-balanced .cool file (3D Hi-C mode)")
    cl.add_argument("--out-mcool", help="output multi-resolution ICE-balanced .mcool file (3D Hi-C mode)")
    cl.add_argument("--out-pairs", help="output deduplicated valid pairs .pairs.gz (3D Hi-C mode)")
    cl.add_argument("--out-pretext", help="optional Pretext contact map output (3D Hi-C mode)")
    cl.add_argument("--out-report", required=True, help="output self-contained HTML report")
    cl.set_defaults(func=cmd_chromatinloop)

    ml = sub.add_parser("metaloop", help="unified streaming amplicon, shotgun metagenomics, and MAG engine")
    ml.add_argument("--mode", choices=("auto", "amplicon", "shotgun", "mag"), default="auto")
    ml.add_argument("--reads", nargs="+", help="single-end or Casava FASTQ/FASTA files")
    ml.add_argument("--reads-r1", nargs="+", help="paired forward R1 FASTQ files")
    ml.add_argument("--reads-r2", nargs="+", help="paired reverse R2 FASTQ files")
    ml.add_argument("--read-ids", nargs="+", help="sample identifiers matching --reads or --reads-r1")
    ml.add_argument("--single-read-ids", nargs="+", help="sample identifiers matching --reads when combined with --reads-r1")
    ml.add_argument("--sra-accession-list", help="optional newline-delimited SRA or ENA run accession list")
    ml.add_argument("--long-reads", nargs="+", help="optional Nanopore or PacBio long-read FASTQ files")
    ml.add_argument("--long-read-ids", nargs="+", help="identifiers matching --long-reads")
    ml.add_argument("--manifest", help="optional TSV/CSV sample metadata or manifest")
    ml.add_argument("--disallow-local-manifest-paths", action="store_true", help="block local filesystem path resolution inside --manifest")
    ml.add_argument("--feature-table", help="precomputed .qza, .biom, .phyloseq RDS, or tabular feature matrix")
    ml.add_argument("--otu-tables", nargs="+", help="collection of per-sample MAPseq or MGnify OTU tables to merge")
    ml.add_argument("--otu-table-ids", nargs="+", help="sample identifiers matching --otu-tables")
    ml.add_argument("--rep-seqs", help="optional representative sequences FASTA or .qza")
    ml.add_argument("--tree-in", help="optional rooted phylogenetic tree Newick or .qza")
    ml.add_argument("--demux-qza", help="optional QIIME2 demultiplexed sequences .qza")
    ml.add_argument("--mux-r1", help="multiplexed EMP forward sequences FASTQ(.gz)")
    ml.add_argument("--mux-r2", help="optional multiplexed EMP reverse sequences FASTQ(.gz)")
    ml.add_argument("--barcodes", help="multiplexed EMP barcodes FASTQ(.gz)")
    ml.add_argument("--barcode-col", default="barcode-sequence")
    ml.add_argument("--revcomp-barcodes", choices=("auto", "true", "false"), default="auto")
    ml.add_argument("--max-barcode-mismatches", type=int, default=1)
    ml.add_argument("--include-empty-demux", action="store_true")
    ml.add_argument("--out-demux-qza", help="optional output QIIME2 demultiplexed .qza archive")
    ml.add_argument("--assemblies", nargs="+", help="optional custom metagenomic assembly or MAG FASTA files")
    ml.add_argument("--assembly-ids", nargs="+", help="identifiers matching --assemblies")
    ml.add_argument("--biobox", help="optional CAMI/AMBER gold-standard Biobox ground-truth file")
    ml.add_argument("--host-fasta", help="optional host or contaminant reference FASTA")
    ml.add_argument("--host-dbkey", default="", help="optional cached host genome dbkey")
    ml.add_argument("--host-ncbi-accession", help="optional NCBI assembly accession (GCF_.../GCA_...) for host removal")
    ml.add_argument("--taxonomy-db", help="optional explicit taxonomy reference FASTA/TSV/Sylph DB")
    ml.add_argument("--taxonomy-loc-key", default="", help="optional CVMFS .loc database key")
    ml.add_argument("--marker-type", default="ssu", help="amplicon marker family: ssu, lsu, its_unite, its_itsonedb, all, or comma-separated list")
    ml.add_argument("--amr-db", help="optional explicit AMR reference FASTA")
    ml.add_argument("--trim-left-f", type=int, default=0)
    ml.add_argument("--trim-left-r", type=int, default=0)
    ml.add_argument("--trunc-len-f", type=int, default=0)
    ml.add_argument("--trunc-len-r", type=int, default=0)
    ml.add_argument("--fwd-primer", default="")
    ml.add_argument("--rev-primer", default="")
    ml.add_argument("--sampling-depth", type=int, default=None)
    ml.add_argument("--neg-control-col", default="")
    ml.add_argument("--pos-control-col", default="")
    ml.add_argument("--decontam-threshold", type=float, default=0.1)
    ml.add_argument("--batch-col", default="")
    ml.add_argument("--covariates", default="", help="optional comma-separated sample metadata covariates to adjust for")
    ml.add_argument(
        "--subject-col",
        default="",
        help="optional subject/participant column for longitudinal blocked permutations",
    )
    ml.add_argument("--formula", default="")
    ml.add_argument("--reference-levels", default="")
    ml.add_argument("--contrast", default="")
    ml.add_argument("--agglom-rank", default="")
    ml.add_argument("--maaslin-normalization", choices=("TSS", "CLR", "NONE"), default="TSS")
    ml.add_argument("--maaslin-transform", choices=("LOG", "NONE"), default="LOG")
    ml.add_argument("--max-qval", type=float, default=0.25)
    ml.add_argument("--no-strain-sharing", action="store_true")
    ml.add_argument("--min-strain-overlap", type=int, default=200)
    ml.add_argument("--min-strain-similarity", type=float, default=0.999)
    ml.add_argument("--assembler", choices=("megahit", "metaspades", "custom"), default="megahit")
    ml.add_argument("--group-col", default="")
    ml.add_argument("--binning-strategy", choices=("single", "multi", "both"), default="single")
    ml.add_argument("--min-contig-len", type=int, default=200)
    ml.add_argument("--min-mag-completeness", type=float, default=40.0)
    ml.add_argument("--max-mag-contamination", type=float, default=10.0)
    ml.add_argument("--contamination-weight", type=float, default=2.0)
    ml.add_argument("--ani-threshold", type=float, default=0.95)
    ml.add_argument("--build-gene-catalog", action="store_true")
    ml.add_argument(
        "--logan-mode",
        choices=("auto", "logan_only", "off"),
        default="auto",
        help="stream pre-assembled Logan k=31 unitigs with abundance weighting for public SRA/ENA shotgun runs when available",
    )
    ml.add_argument(
        "--logan-min-ka",
        type=float,
        default=0.0,
        help="minimum k-mer abundance (ka) cutoff for MetaLoop Logan unitigs (default: 0.0)",
    )
    ml.add_argument("--max-byte-fraction", type=float, default=1.0, help="maximum fraction of each FASTQ stream to read (0.05 to 1.0)")
    ml.add_argument("--adaptive-stop", action="store_true", dest="adaptive_stop", default=True, help="halt read waves early once Good-Turing unseen singleton fraction and composition stabilize")
    ml.add_argument("--no-adaptive-stop", action="store_false", dest="adaptive_stop", help="disable wave stopping and process full input")
    ml.add_argument(
        "--enable-bio-holdout",
        action="store_true",
        dest="enable_bio_holdout",
        default=False,
        help="reserve independent biological replicates per arm for follow-up query confirmation when >=6 per arm exist",
    )
    ml.add_argument(
        "--no-bio-holdout",
        action="store_false",
        dest="enable_bio_holdout",
        help="retain 100 percent of biological replicates in primary discovery (default)",
    )
    ml.add_argument("--threads", type=int, default=_default_threads())
    ml.add_argument("--state-dir", required=True)
    ml.add_argument("--state-archive", help="output .focaloop.tar.zst state bundle")
    ml.add_argument("--out-abundance", help="output feature/clade/MAG abundance TSV")
    ml.add_argument("--out-taxonomy", help="output taxonomic lineage TSV")
    ml.add_argument("--out-assoc", help="output differential association or diversity TSV")
    ml.add_argument("--out-pathways", help="output marker-gene category abundance TSV (CPM)")
    ml.add_argument("--out-amr", help="output AMR/virulence or strain-sharing TSV")
    ml.add_argument("--out-mag-summary", help="output MAG quality/dereplication or QUAST TSV")
    ml.add_argument("--out-gene-catalog", help="output 95 percent non-redundant gene catalog FASTA")
    ml.add_argument("--out-host-depleted-dir", help="optional directory to export host-depleted FASTQ(.gz) files")
    ml.add_argument("--out-mags-dir", help="optional directory to export refined MAG bin FASTA files")
    ml.add_argument("--out-tree", help="output rooted phylogeny Newick")
    ml.add_argument("--out-report", required=True, help="output self-contained HTML report")
    ml.set_defaults(func=cmd_metaloop)

    bf = sub.add_parser("backfillloop", help="closed-loop verified RNA-seq Dark Exome backfilling via SQUINT")
    bf.add_argument("--assembly", required=True, help="target assembly ID (e.g. HLeleMax2)")
    bf.add_argument("--order", required=True, help="expected taxonomic order (e.g. Proboscidea)")
    bf.add_argument("--targets-fa", required=True, help="full proteome clade-guide target FASTA")
    bf.add_argument("--defective-fa", required=True, help="initial defective host CDS FASTA to patch")
    bf.add_argument("--self-anchor-fa", default=None, help="immutable native genomic self-anchor FASTA (defaults to --defective-fa)")
    bf.add_argument("--orig-meta-tsv", default=None, help="per-gene metadata TSV (defect_type, intact_in_order, order_med_len, etc.)")
    bf.add_argument("--clade-presence-tsv", default=None, help="Gate 2 clade presence TSV")
    bf.add_argument("--pan-sentinels-fa", default=None, help="Gate 1 pan-order sentinel panel FASTA")
    bf.add_argument("--target-sentinels-fa", default=None, help="Gate 1 intact target-assembly sentinel FASTA")
    bf.add_argument("--taxonomy-tsv", default=None, help="two-column assembly\\torder taxonomy TSV")
    bf.add_argument("--contam-fa", default=None, help="Gate 7 contaminant reference FASTA")
    bf.add_argument("--contam-idx-json", default=None, help="optional byte-offset JSON index for --contam-fa")
    bf.add_argument("--phylo-fa", default=None, help="Gate 6 pan-species phylogenetic placement FASTA")
    bf.add_argument("--phylo-idx-json", default=None, help="optional byte-offset JSON index for --phylo-fa")
    bf.add_argument("--fs-in-jsonl", default=None, help="optional frameshift locus adjudication input JSONL")
    bf.add_argument("--runs-json", default=None, help="seed JSON list (or dict with 'runs') of candidate Logan SRA runs")
    bf.add_argument(
        "--allow-local-manifest-paths",
        action="store_true",
        default=False,
        help="allow local filesystem paths (local_path) in --runs-json on CLI",
    )
    bf.add_argument("--scientific-name", default="", help="binomial scientific name for ENA tissue/sex discovery")
    bf.add_argument("--tax-id", default="", help="NCBI taxonomy ID fallback for ENA discovery")
    bf.add_argument("--no-ena", action="store_true", help="skip live ENA API discovery and use --runs-json verbatim")
    bf.add_argument("--max-candidates", type=int, default=24, help="maximum candidate runs retained in bandit pool")
    bf.add_argument("--squint-bin", default="squint", help="path to squint binary (v0.2.3+ recommended)")
    bf.add_argument("--seed-mode", choices=("nt", "aa6", "both"), default="nt")
    bf.add_argument("--murphy10", action="store_true", help="use Murphy-10 reduced AA alphabet when --seed-mode is both/aa6")
    bf.add_argument("--min-ka", type=float, default=5.0)
    bf.add_argument("--min-ka-unanchored", type=float, default=0.0, help="stricter min k-mer depth for unanchored rescued_guide_only additions (0 inherits --min-ka)")
    bf.add_argument("--min-len", type=int, default=120)
    bf.add_argument("--min-mdl", type=float, default=10.0)
    bf.add_argument("--min-margin", type=float, default=10.0)
    bf.add_argument("--relative-ka-frac", type=float, default=0.02)
    bf.add_argument("--polish-consensus", action="store_true", dest="polish_consensus", default=True, help="enable intra-wave & cross-wave ln(1+ka) codon consensus polishing (default: on)")
    bf.add_argument("--no-polish-consensus", action="store_false", dest="polish_consensus", help="disable codon consensus polishing")
    bf.add_argument("--clade-presence-min", type=int, default=1)
    bf.add_argument("--contam-min-hits", type=int, default=10)
    bf.add_argument("--contam-max-frac", type=float, default=0.02)
    bf.add_argument("--min-pass-waves", type=int, default=3)
    bf.add_argument("--max-pass-waves", type=int, default=8)
    bf.add_argument("--max-probe-runs", type=int, default=16)
    bf.add_argument("--gt-ucb-floor", type=float, default=0.05)
    bf.add_argument("--novel-genes-per-10mb-floor", type=float, default=1.5)
    bf.add_argument("--rel-nt-gain-floor", type=float, default=0.01)
    bf.add_argument("--patience", type=int, default=2)
    bf.add_argument("--adaptive-stop", action="store_true", dest="adaptive_stop", default=True)
    bf.add_argument("--no-adaptive-stop", action="store_false", dest="adaptive_stop")
    bf.add_argument("--threads", type=int, default=_default_threads())
    bf.add_argument("--state-dir", required=True)
    bf.add_argument("--state-archive", help="output .focaloop.tar.zst state bundle")
    bf.add_argument("--out-patched-fa", help="output accepted patched CDS FASTA(.zst)")
    bf.add_argument("--out-provenance-tsv", help="output accepted provenance TSV(.zst)")
    bf.add_argument("--out-frameshifts-tsv", help="output frameshift consensus TSV(.zst)")
    bf.add_argument("--out-sra-runs-tsv", help="output per-run QC & trust-tier TSV")
    bf.add_argument("--out-contam-hits-tsv", help="output Stage-2 contam_rejected / phylo_rejected TSV")
    bf.add_argument("--out-summary-json", help="output summary JSON")
    bf.add_argument("--out-report", help="output self-contained HTML report")
    bf.set_defaults(func=cmd_backfillloop)

    q = sub.add_parser("query", help="instant follow-up comparison or curation on a saved Focaloop state bundle")
    q.add_argument("--state", "--state-dir", dest="state_dir", required=True, help="saved Focaloop state directory or .focaloop.tar.zst archive")
    q.add_argument("--args-json", help="optional JSON configfile containing contrast/actor/hypothesis/design")
    q.add_argument("--contrast", help="groupA:groupB, factor:groupA:groupB, field=groupA:groupB, or agp:break:<scaf>:<part>")
    q.add_argument("--actor", default="human", help="audit tag recorded in the statistical test ledger (default: human)")
    q.add_argument("--hypothesis", help="specific gene ID, peak ID, taxon ID, or chromosome/region to test")
    q.add_argument("--design", help="optional statistical model formula override")
    q.add_argument("--covariates", default="", help="optional comma-separated sample metadata covariates to adjust for")
    q.add_argument("--subset", help="optional space-separated sample filter clauses like 'plate_id=P1 timepoint=60m'")
    q.add_argument("--subject-col", default="", help="optional subject/participant column for repeated-measures blocked PERMANOVA")
    q.add_argument(
        "--mode",
        choices=("auto", "contrast", "fst", "meta_assoc", "diversity", "strain_sharing", "curate", "decon", "gaps", "backfill"),
        default="auto",
    )
    q.add_argument("--alpha-budget", type=float, default=0.05)
    q.add_argument("--n-perm", type=int, default=199)
    q.add_argument("--out-table", required=True)
    q.add_argument("--out-verdict", required=True)
    q.add_argument("--out-report", help="optional self-contained HTML query report")
    q.add_argument("--out-state-archive", help="write the updated state archive (.focaloop.tar.zst)")
    q.add_argument("--out-fasta", help="optional output curated primary assembly FASTA (AssemblyLoop curate or decon mode)")
    q.set_defaults(func=cmd_query)

    b = sub.add_parser("bait", help="Stage-0 canonical 31-mer pan-repository screen")
    b.add_argument("--query-fasta", required=True)
    b.add_argument("--inputs", nargs="+", required=True, help="FASTQ(.gz) paths, URLs or run accessions")
    b.add_argument("--run-ids", nargs="+", help="run ids matching --inputs (default: file stem)")
    b.add_argument("--state-dir", required=True)
    b.add_argument("--out-tsv", required=True)
    b.add_argument("--probe-bytes", type=int, default=1 << 20)
    b.add_argument("--min-kmer-hits", type=int, default=2)
    b.add_argument("--min-hit-reads", type=int, default=2)
    b.set_defaults(func=cmd_bait)

    s = sub.add_parser("steer", help="export ONT ReadUntil enrich/deplete BED and halt telemetry")
    s.add_argument("--state-dir", required=True, help="state directory or .tar.zst archive")
    s.add_argument("--coords-bed", required=True)
    s.add_argument("--out-bed", required=True)
    s.add_argument("--out-telemetry")
    s.add_argument("--min-precision", type=float)
    s.add_argument("--out-state-archive")
    s.set_defaults(func=cmd_steer)

    fd = sub.add_parser("fetch-data", help="download and SHA-256 verify optional Focaloop reference data assets")
    fd.add_argument("--dest-dir", default=None, help="destination directory (default: FOCALOOP_DATA_DIR or XDG data cache)")
    fd.add_argument("--group", choices=("all", "metaloop", "assemblyloop"), default="all", help="asset group to install (default: all)")
    fd.add_argument("--archive", default=None, help="install from a local focaloop-data-v*.tar.zst archive without network access")
    fd.add_argument("--url", default=None, help="override download URL for focaloop-data-v*.tar.zst")
    fd.add_argument("--force", action="store_true", help="re-download and overwrite cached assets")
    fd.add_argument("--status", action="store_true", help="list local availability of all registered external reference assets")
    fd.add_argument("--verify", action="store_true", help="verify SHA-256 checksums when used with --status")
    fd.set_defaults(func=cmd_fetch_data)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
