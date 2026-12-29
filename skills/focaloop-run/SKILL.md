---
name: focaloop-run
description: Use when running a Focaloop 0.5.6 domain engine on the CLI or Galaxy (`expressionloop`, `variationloop`, `geneloop`, `assemblyloop`, `chrom-align`, `chromatinloop`, `metaloop`, `backfillloop`), or when exercising a legacy `.focaloop.yml` prototype via `focaloop run`.
version: 0.5.6
---

# Running Focaloop 0.5.6 Domain Loops

Focaloop `0.5.6` provides seven production domain engines plus standalone chromosome alignability (`chrom-align`) and warm-state interrogation (`query`). Every engine runs in `ghcr.io/nekrut/focaloop:0.5.6` and writes a self-contained `.focaloop.tar.zst` state archive for follow-up analysis in `focaloop query`.

## Production Galaxy Tool IDs (`tools/focaloop/*.xml`) and CLI Engines

| Galaxy Tool ID | CLI Subcommand | Purpose |
|---|---|---|
| `focaloop_expressionloop` | `focaloop expressionloop` | Bulk short-read RNA-seq differential expression across single or multi-strain references |
| `focaloop_variationloop` | `focaloop variationloop` | Short-read haploid, mixed-clone (`WSAF`), and diploid SNV/indel calling |
| `focaloop_geneloop` | `focaloop geneloop` | Eukaryotic structural genome annotation with homology, `Tiberius`, and RNA-seq evidence |
| `focaloop_assemblyloop` | `focaloop assemblyloop` | PacBio HiFi / ONT genome assembly, Hi-C scaffolding, Trio phasing, and decontamination |
| `focaloop_chrom_align` | `focaloop chrom-align` | Chromosome-to-chromosome reference alignability (`FastGA` / `minimap2`) and synteny dotplot |
| `focaloop_chromatinloop` | `focaloop chromatinloop` | 1D ATAC/ChIP/CUT&RUN peak calling, BigWig tracks, differential peaks, and 3D Hi-C Cooler maps |
| `focaloop_metaloop` | `focaloop metaloop` | 16S/18S/ITS amplicon denoising, host-depleted shotgun profiling, and MAG binning |
| CLI-only | `focaloop backfillloop` | Closed-loop verified RNA-seq Dark Exome backfilling via `SQUINT` |
| `focaloop_query` | `focaloop query` | Zero-download follow-up contrasts, Hudson `F_ST`, microbiome association, AGP curation, and BackfillLoop inspection |

## CLI Quick Reference

```bash
focaloop expressionloop --manifest manifest.tsv --ref-fasta ref.fa --ref-gtf ref.gtf \
  --contrast condition:treated:control --state-dir state_dir \
  --state-archive expr.focaloop.tar.zst --out-de de.tsv --out-report report.html
```

## Legacy Declarative Blueprint Prototype (`blueprints/`)

The declarative `.focaloop.yml` files and `GalaxyUserTool` prototypes under `blueprints/` (`panexpr`, `malariavar`, `geneloop`, `focaloop_query`, `focaloop_bait`) are frozen legacy prototypes retained for reference and unit tests rather than production runs:

1. Validate a legacy blueprint with `focaloop validate <blueprint>`.
2. Run a legacy k-mer prototype with `focaloop run --blueprint panexpr --spec spec.yml --state-dir state --state-archive state.tar.zst --out-table de.tsv --out-telemetry telemetry.json`.
3. Target FASTA headers in legacy blueprints carry `group=`, `assembly=`, `kind=` (`host_decoy` filters host reads), and `kingdom=`.
4. Legacy telemetry reports `status` (`ok`, `ok_with_warnings`, or `trap`), `trap_codes` (`LOW_MAP_RATE`, `TIE_SYMMETRY_FAIL`, `BYTE_CAP_UNCONVERGED`, `CONFOUNDED_DESIGN`), `tournament.board`, and `stop_reason`.
