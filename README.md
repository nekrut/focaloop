# focaloop

Standard sequencing workflows execute every public dataset as a static, stateless batch job, downloading complete raw archives over the network, writing large intermediate alignment files, and discarding statistical state as soon as a summary table is emitted. `focaloop` pairs streaming sequence ingestion with persistent, queryable state bundles. Across supported modalities it ingests pre-assembled Logan unitigs when available or streams raw reads via AWS Open Data (`xsra`), HTTP `Range` (`206`) slices, and indexed CRAM windows, applying empirical variance-ratio or coverage stopping gates in multi-wave loops where library depth permits while running bounded-RAM single-pass streaming in fixed-pass engines. Every run emits a self-contained `.focaloop.tar.zst` state archive so researchers and automated agents can run follow-up contrasts, sub-cohort population-genetic comparisons, microbiome association tests, and assembly scaffold edits in **Focaloop Query** with zero additional network downloads.

Version `0.5.6` provides seven domain engines — `expressionloop` for bulk short-read RNA-seq differential expression across single or multi-strain references, `variationloop` for short-read haploid, mixed-clone (`WSAF`), and diploid SNV/indel calling, `geneloop` for eukaryotic structural gene annotation, `assemblyloop` for PacBio HiFi and ONT R10.4 genome assembly with Hi-C scaffolding and reference alignability (`chrom-align`), `chromatinloop` for 1D ATAC/ChIP/CUT&RUN peak calling and 3D Hi-C contact maps, `metaloop` for 16S/18S/ITS amplicon denoising, host-depleted shotgun profiling, and MAG binning, and `backfillloop` for closed-loop verified RNA-seq Dark Exome backfilling via `SQUINT` — unified with `query` for post-hoc analysis of saved `.focaloop.tar.zst` state bundles. Reference-based loops accept built-in Galaxy CVMFS genomes, local History FASTA and annotation files, or on-demand NCBI RefSeq and GenBank retrieval.

## Installation and containers

Build and install inside a conda/mamba environment or Python virtual environment (avoiding system-wide PEP 668 `pip` conflicts) to compile all 23 portable C99/OpenMP binaries and shared libraries (from the 27 C99 source files) into `$CONDA_PREFIX/bin` and `$CONDA_PREFIX/share/focaloop/native_cache` (`FOCALOOP_PORTABLE_ISA=1`).

```bash
mamba env create -f container/environment.yml
mamba activate focaloop
make install-native PREFIX="$CONDA_PREFIX" PYTHON=python
python -m pip install --no-build-isolation ".[engines,test]"
pytest -q
```

A Bioconda `0.5.6` recipe declaring conda-packaged runtime binary dependencies is provided in `packaging/bioconda/` (pending upstream Bioconda merge). Note that `xsra` (`0.2.29`, crates.io), `squint` (`v0.2.5`, commit `8b79304b0b881c364ab3d8388a1a8701aed39289`), and standalone `kallisto` (`v0.51.1`) are bundled in the standalone container image and are optional under conda environments (`expressionloop` uses `piscem` and `salmon` by default so Bioconda's older `kallisto`/`hdf5` build does not conflict with `h5py>=3.16.0`, and public archive streaming falls back automatically to ENA HTTPS `206` byte-range slices). Once published to Bioconda, install directly with:

```bash
mamba install -c conda-forge -c bioconda focaloop=0.5.6
```

For full offline reproducibility — including `xsra`, `squint` (`v0.2.5`, pinned commit `8b79304b0b881c364ab3d8388a1a8701aed39289`), standalone `kallisto`, single-pass streaming `hifiasm` (pinned commit `a8b131bd6e950db384658ea09076d31291b821dc`), `FastGA`, `kraken2`, `themisto`, CPU `Tiberius`, and all eight clade weight packs — build or pull the standalone container image `ghcr.io/nekrut/focaloop:0.5.6`:

```bash
docker build -f container/Dockerfile -t ghcr.io/nekrut/focaloop:0.5.6 .
apptainer build focaloop_0.5.6.sif docker-daemon://ghcr.io/nekrut/focaloop:0.5.6
# or once v0.5.6 is published on GHCR:
apptainer build focaloop_0.5.6.sif docker://ghcr.io/nekrut/focaloop:0.5.6
```

## Command line

| Command | Purpose |
|---|---|
| `focaloop expressionloop --manifest M --contrast A:B ...` | Five-stage bulk RNA-seq differential expression loop: empirical mapper tournament, Logan unitig or inverse-depth `xsra`/HTTP `206` streaming, C99 CSR expectation-maximization with multi-strain orthology bridging, `PyDESeq2` variance-ratio stopping rule where depth permits, and 31-mer borderline zoom |
| `focaloop variationloop --ploidy diploid\|haploid ...` | Cohort and single-sample SNV/indel calling from `list:paired` FASTQ, BAM, indexed CRAM ranges, or public SRA/Logan unitigs, using a paged C pileup accumulator, local haplotype reassembly, continuous `FORMAT/WSAF` or diploid genotyping, and parallel `bcftools` merging |
| `focaloop geneloop --clade C --protein-source ncbi\|orthodb\|history\|none ...` | Five-stage eukaryotic structural genome annotation loop: NCBI RefSeq or OrthoDB v12 homology retrieval, `Tiberius` deep-learning seed (`auto` fallback to `fast_evidence`), OpenMP open-syncmer transcript filtering, Good-Turing UCB RNA-seq streaming, micro-exon rescue, and structural ncRNA calls |
| `focaloop assemblyloop --long-reads ... [--ref-fasta R] ...` | Bounded-RAM (`<=220 GiB`) genome assembly from PacBio HiFi or ONT R10.4 with streaming `hifiasm`, wave-stopped `YaHS` Hi-C scaffolding, Logan Trio phasing, host-safe organelle and cobiont decontamination, UL-ONT gap closing, and optional `FastGA`/`minimap2` chromosome-to-chromosome reference alignability |
| `focaloop chrom-align --asm-fasta A --ref-fasta R --out-tsv T` | Standalone chromosome-to-chromosome reference alignability, gap-compressed identity, empirical alignment QV, NGA50/LGA50, Spearman syntenic collinearity, inversion/chimera detection, and vector Oxford synteny dotplot |
| `focaloop chromatinloop --assay atac\|chip\|cutandrun\|hic ...` | Zero-BAM 1D chromatin fragment streaming, peak calling, BigWig v4 track generation, `PyDESeq2` differential accessibility/binding, and 3D ICE-balanced Cooler/Pretext contact maps |
| `focaloop metaloop --mode auto\|amplicon\|shotgun\|mag ...` | Streaming 16S/18S/ITS amplicon denoising, host-depleted shotgun taxonomic/functional/AMR/strain profiling (`sylph`, `kraken2`, or bundled compact markers), and genome-resolved MAG binning and dereplication |
| `focaloop backfillloop --assembly ASM --order ORD --targets-fa T --defective-fa D ...` | Closed-loop verified RNA-seq Dark Exome backfilling via `SQUINT`: ENA BioProject/tissue/sex bandit scheduling, sentinel fingerprinting with 3-tier SRA quarantine, run-aware `ln(1 + ka)` codon-triplet consensus polishing preserving immutable native host DNA, and Good-Turing UCB stopping |
| `focaloop query --state S.focaloop.tar.zst --contrast A:B ...` | Zero-download warm-state follow-up differential contrasts, sub-cohort Hudson $F_{ST}$, microbiome PERMANOVA/two-part association, scaffold AGP curation, or BackfillLoop `backfill` patch/SRA-trust/frameshift contrasts |

## Repository layout

| Path | Contents |
|---|---|
| `Makefile`, `scripts/build_native.py` | Pure-stdlib portable C99/OpenMP build system (`make install-native`) compiling 27 C99 sources into 23 native binaries and shared libraries |
| `focaloop/_native_cache.py` | Audited native artifact cache and ownership/permission/stamp verifier across user `0700` and read-only container caches |
| `focaloop/panexpr/`, `runners_expression.py` | Bulk RNA-seq engine, C99 CSR EM solver, multi-reference orthology catalog, and Logan unitig expression quantifier |
| `focaloop/malariavar/`, `runners_variation.py` | Paged C pileup accumulator (`varloop_core.c`), local reassembly, Logan unitig variant caller, CRAM `.crai` range fetcher, and `WSAF`/diploid cohort caller |
| `focaloop/geneloop/`, `runners_geneloop.py` | `glcore.c` OpenMP syncmer engine, `orf_scout.c`, `homology_fetch.py` (NCBI RefSeq and OrthoDB v12), `Tiberius` integration, and splice/micro-exon refinement |
| `focaloop/assemblyloop/`, `runners_assemblyloop.py` | Streaming `asm_trim_core`, `asm_logan_yak_core`, unified `asm_hic_core`, `asm_decon_core`, wave `YaHS` controller, UL-ONT gap closer, and `chrom_align.py` synteny engine |
| `focaloop/chromatinloop/` | `chrom_core.c` 1D fragment engine, `asm_hic_core.c` 3D Hi-C kernel, BigWig v4 / Cooler v3 writers, and `PyDESeq2` differential peak solver |
| `focaloop/metaloop/` | `libmeta_core` C99/OpenMP amplicon/host/AMR/strain library, `meta_depth_stream`, compact `<50 MiB` reference bundle, and MAG pipeline |
| `focaloop/backfillloop/` | BackfillLoop closed-loop Dark Exome runner, ENA BioProject/tissue/sex bandit scheduler, run-aware codon consensus polisher, Good-Turing UCB judge, and warm-state `query` operations |
| `tools/focaloop/` | Eight maintained Galaxy XML wrappers (`0.5.6+galaxy0`, profile `25.0`): `expressionloop.xml`, `variationloop.xml`, `geneloop.xml`, `assemblyloop.xml`, `chrom_align.xml`, `chromatinloop.xml`, `metaloop.xml`, `focaloop_query.xml`, `macros.xml`, `.shed.yml`, and `test-data/` |
| `galaxy/` | Standalone Galaxy `25.0+` configuration (`galaxy_25_focaloop.yml`, `focaloop_tool_conf.xml`, `setup_galaxy25.sh`) |
| `container/`, `packaging/bioconda/` | Pinned `Dockerfile`, `Apptainer.def`, `environment.yml`, and Bioconda `0.5.6` recipe |
| `blueprints/` | Frozen legacy `0.1`–`0.3` declarative `.focaloop.yml` and `GalaxyUserTool` prototypes retained for backward-compatible reference |

## Galaxy deployment (`0.5.6+galaxy0`)

The eight Galaxy wrappers in `tools/focaloop/` (`suite_focaloop` `0.5.6+galaxy0`) accept Galaxy History collections, public SRA/ENA Logan and raw-read streams, and CVMFS or NCBI reference selection, creating a job-local writable `$TMPDIR` (`wrk`) for `--contain --cleanenv --no-mount tmp` Apptainer execution on Slurm compute nodes. See [`galaxy/README_galaxy25_deploy.md`](galaxy/README_galaxy25_deploy.md) for standalone Galaxy `25.0+` server deployment.

## License

Focaloop source code is licensed under the **MIT License** (`LICENSE`). Bundled reference panels in Python source and wheel distributions (`LicenseRef-Mixed-MIT-CCBY-NC`) and neural-network weights plus third-party tools included in `ghcr.io/nekrut/focaloop:0.5.6` (`LicenseRef-Mixed-MIT-GPL-CCBY-NC`) carry their respective upstream open-source, Creative Commons ShareAlike, and academic/non-commercial licenses documented in [`DATA_LICENSES.md`](DATA_LICENSES.md).
