---
name: focaloop-distill
description: Use when mapping an existing IWC Galaxy workflow (`.ga` / `.gxwf.yml`) or nf-core pipeline onto the maintained Focaloop `0.5.6` tool suite (`tools/focaloop/*.xml`) or authoring a legacy `.focaloop.yml` reference prototype.
version: 0.5.6
---

# Distilling a Workflow into Focaloop `0.5.6`

Focaloop `0.5.6` ships eight maintained Galaxy XML wrappers in `tools/focaloop/` backed by `ghcr.io/nekrut/focaloop:0.5.6`, alongside frozen legacy `.focaloop.yml` prototypes in `blueprints/`.

## Target Selection

1. **Prefer the maintained `0.5.6` engines first.** Map RNA-seq DE workflows to `focaloop_expressionloop`, short-read variant workflows to `focaloop_variationloop`, eukaryotic annotation workflows to `focaloop_geneloop`, genome assembly and VGP scaffolding workflows to `focaloop_assemblyloop` and `focaloop_chrom_align`, ATAC/ChIP/CUT&RUN/Hi-C workflows to `focaloop_chromatinloop`, and amplicon/shotgun/MAG workflows to `focaloop_metaloop`, with follow-up contrasts routed to `focaloop_query`.
2. **Distinguish directly reproducible IWC workflows (`67`) from partial or extension workflows (`23`).** Across the mapped IWC workflow catalog, `67` workflows are directly covered by shipped Focaloop `0.5.6` tool options, whereas `23` partial/extension workflows require unimplemented downstream or specialized steps (such as viral amplicon primer-scheme consensus FASTA generation, `SnpEff` functional variant annotation, bacterial `eggNOG` functional annotation, `RepeatMasker`, or `cgMLST` typing) that should remain paired with dedicated Galaxy tools rather than claimed as standalone single-tool replacements.
3. **Use `blueprints/` only for legacy declarative prototypes.** Note that `focaloop/engine.py` evaluates only prototype k-mer/alignment equivalence loops and does not drive the seven production `0.5.6` domain runners.

## Packaging Checklist

1. **Summarize the upstream workflow.** Read the IWC `.ga` / `.gxwf.yml` or nf-core `main.nf` and record input collection shapes, reference requirements, and primary biological outputs.
2. **Pin container and tool versions cleanly.** Reference `ghcr.io/nekrut/focaloop:0.5.6` without a `docker://` prefix on `GalaxyUserTool` `container:` fields and keep `@TOOL_VERSION@` synchronized with `pyproject.toml`.
3. **Follow Galaxy XML and UDT hygiene.**
   - In `tools/focaloop/*.xml`: validate against Galaxy's XSD schema and `galaxy.tool_util.lint` with zero errors, anchor all `<validator type="regex">` patterns with `^...$`, and keep user-facing labels and help prose free of internal jargon.
   - In `GalaxyUserTool` YAML (`galaxy_udt.yml`): set `class: GalaxyUserTool`, quote text `$(inputs.x)` interpolations, avoid bash `$(cmd)` command substitutions (parsed as CWL JS expressions), claim every output via `from_work_dir` or `discover_datasets`, and pass `--run-ids` / `--read-ids` so dataset element names are preserved.
4. **Verify equivalence on seeded fixtures.** Compare effect signs, correlations, and call sets between full-depth reference runs and Focaloop outputs in `pytest`.
