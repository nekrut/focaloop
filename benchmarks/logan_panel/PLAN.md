# Logan versus reads: test plan

This plan follows the December 2026 review (`dec12review.md` at the repo root).
The job list for the agent on Jetstream2 is `panel.yaml`; `panel_tools.py` checks it against ENA and Logan.

## Decisions taken with the project owner

| Question | Decision |
|---|---|
| Purpose | Fix first, then run the broad panel on the fixed version for the paper |
| Who fixes Focaloop | The implementation agent, from `dec12review.md`. This plan only tests and reports. |
| Where the panel runs | Jetstream2, m3.xl / m3.2xl (32–64 cores), driven by an agent from `panel.yaml` |
| Engines | Expression, variants, metagenomics |
| Organisms | Bacteria and pathogens, human and mouse, yeast and model eukaryotes, parasites and viruses |
| Panel size | About 30 cohorts |
| Reference without ground truth | An independent standard pipeline, not only Focaloop on reads |
| What is kept | Result JSON files in the repo; raw outputs are discarded |
| Bar for "fixed" | Set from data; see "Fix gate" below |

## What the small runs already show

These ran on 8 December 2026 outside the pinned container. Scripts and results are under `benchmarks/simulation/`.

### 1. Count compression is explained by k-mer coverage per accession

Logan keeps a k-mer only if it occurs at least twice within one accession. With Poisson k-mer
coverage `lam` along a gene, the Logan/raw count ratio should be

    ratio = plateau × (1 − exp(−lam))
    lam   = reads per accession × mates × (read length − 30) / gene length

On the yeast cohort (51 bp single-end, two accessions per sample) this curve fits the observed
ratio to within 0.03 in every coverage bin (`results/logan_kmer_coverage_model.json`):

| k-mer coverage `lam` | Observed ratio | Predicted |
|---|---|---|
| 0.07 | 0.05 | 0.06 |
| 0.30 | 0.25 | 0.22 |
| 0.59 | 0.40 | 0.38 |
| 1.1 | 0.57 | 0.56 |
| 2.1 | 0.72 | 0.74 |
| 4.1 | 0.82 | 0.83 |
| above 6 | 0.84 | 0.84 |

- **Coverage, not count, is the driver.** At a fixed 50–100 reads, the ratio falls from 0.67 for genes of
  200–600 bp to 0.26 for genes above 2,500 bp. Coverage ranks the ratio better than count does
  (Spearman 0.91 versus 0.81).
- **Lane splitting matters.** The filter acts per accession, so a sample spread over several runs
  loses more than the same reads in one run.
- **The plateau (0.84 here) is the error loss**, and it is uniform, so it cancels in DE.
- **This is the proposed correction** for todo 5 of the review: estimate `lam` per gene and accession
  from the observed unitig abundance, divide by `1 − exp(−lam)`, and treat genes below a coverage
  cut-off as not quantifiable. The fit was made on one cohort; the panel must confirm it.

### 2. Read length and error rate act separately

Synthetic E. coli cohorts, 3 vs 3, 1M pairs per sample (`results/logan_readlen_sweep.json`):

| Read length | Error rate | Ratio at 20–50 reads | Plateau | Fold-change slope (raw is 0.98–1.01) |
|---|---|---|---|---|
| 50 | 0.3% | 0.71 | 0.91 | 1.25 |
| 75 | 0.3% | 0.87 | 0.92 | 1.13 |
| 100 | 0.3% | 0.89 | 0.92 | 1.10 |
| 150 | 0.3% | 0.91 | 0.92 | 1.07 |
| 100 | 0.1% | 0.96 | 0.97 | 1.11 |
| 100 | 1% | 0.71 | 0.78 | 1.15 |
| 50 | 1% | 0.51 | 0.75 | 1.27 |

- Shorter reads deepen the low-count loss and inflate fold changes; the error rate sets the plateau.
- Power and false discovery stayed close to the raw route in every cell (power 0.53–0.58 versus 0.56–0.60).
- Read pairs were held constant, so longer reads also mean more bases.

### 3. Missed TB variants are a mapping problem, not data loss

For 178 isolated fixed SNVs that both read-based routes called and Logan missed
(`results/logan_tb_miss_diagnosis.json`):

| Finding | Count |
|---|---|
| Allele k-mers absent from the Logan unitigs | 0 |
| Allele present, unitig not aligned over the site | 56 |
| Allele aligned only with low mapping quality | 86 |
| Allele aligned confidently, still not called | 36 |

- The missed alleles sit on very short unitigs (median 35–40 bp, against 49–61 bp for called
  sites) with above-average abundance, which points to repeats or branch points in the graph.
- About 80% of the loss is alignment of short unitigs; about 20% reaches the caller and is dropped there.
- Logan itself keeps the information, so this is fixable inside Focaloop.

### 4. Metagenomics has no Logan route

`metaloop` in v0.5.4 accepts reads, assemblies and tables only. A Focaloop Logan-versus-reads
comparison is therefore not possible for metagenomics. The panel treats it as a prototype:
profile the unitigs with abundance weighting and compare with read-based profiles, to decide
whether a Logan route is worth building.

## Phases

### Phase 0: small runs (done)

The four results above.

### Phase 1: fix gate (implementation agent fixes, this plan retests)

Small set, cheap to rerun on every candidate fix:

| Cohort | Why it is in the gate |
|---|---|
| `E01_yeast_snf2` | 51 bp, two accessions per sample; has a 48-replicate null |
| `E02_ecoli_cip_32bp` | Worst case: about two k-mers per read |
| `E08_human_airway` | Human, spliced, 63 bp paired |
| `E09_mouse_bottomly` | Mouse, 76 bp, with a within-strain null |
| `V01_tb_isolates` (the three already run) | Short-unitig mapping loss |
| `V07_minority_mixtures` | Minority-variant sensitivity |

**Fix gate (confirmed by Anton on 2026-12-08).** The panel starts when a single Focaloop commit meets all of these:

| Measure | Bar | Baseline (`cf7599d`) |
|---|---|---|
| Logan fold-change slope against full-depth reads (yeast, airway, Bottomly) | 0.9–1.1 | 1.40 on yeast |
| Logan/raw count ratio for genes with k-mer coverage above 0.5, after correction | within 15% of 1 | 0.40–0.84 |
| Genes below the coverage cut-off | flagged as not quantifiable, excluded from DE | silently attenuated |
| Null p-values below 0.05 in wild-type / within-strain splits (on shared quantifiable genes with k-mer coverage > 0.5, plus mean BH false calls <= reads) | no more than 1 point above the reads route and BH false calls <= reads | 5.9% versus 5.7% |
| Isolated fixed SNV recall against the baseline (TB) | two-tier: at least 0.98 on Marin-callable (non-PE/PPE/IS6110) H37Rv, at least 0.96 unmasked whole-genome, precision at least 0.97 | 0.93–0.95 |
| Mixed Logan and reads samples in one cohort | refused | allowed |

The 32-bp cohort is not expected to pass the slope bar. Its role is to show where the documented
lower limit on read length should sit.

### Phase 2: panel on Jetstream2

All 30 cohorts in `panel.yaml`, each through three arms: Focaloop on Logan, Focaloop on all
reads, and an independent standard pipeline.

| Engine | Cohorts | Read lengths | Truth-anchored |
|---|---|---|---|
| Expression | 14 | 32 to 150 bp | SEQC (spike-ins and qPCR) |
| Variants | 7 | 100 to 297 bp | Zymo isolates, GIAB HG002, synthetic mixtures |
| Metagenomics (prototype) | 9 | 75 to 151 bp | Zymo even and log, HMP mocks, MBARC-26 |

Of the 30, 11 are ready to run, 5 need a sample-to-condition table, 8 need runs selected by a stated rule,
and 6 are metagenomics prototypes. One representative run per ENA-sourced study was confirmed present in Logan.

### Phase 3: analysis

- **Operating range.** Fold-change slope, DE overlap and recall as functions of k-mer coverage
  and read length, pooled over cohorts.
- **Model validation.** Fit the coverage curve on half the expression cohorts, predict the other half.
- **Calibration.** Mock-group nulls on yeast (48 wild-type replicates) and Bottomly.
- **Footprint.** Bytes and wall time per arm, measured on one machine type.

## Work the agent must do before Phase 2

| Id | Task |
|---|---|
| T1 | Generalise `benchmarks/simulation/logan_layer2_3_yeast.py` to any cohort: the contrast, the null group and the gene used as a sanity check are yeast-specific now. Add the independent arm (salmon + DESeq2) as a third route. |
| T2 | Curate the condition tables for the `needs_conditions` cohorts and the run lists for the `needs_selection` cohorts; commit them next to `panel.yaml`. Build manifests with `panel_tools.py manifest`, which adds the ENA columns the Logan route needs. |
| T3 | Write the metagenomics prototype scorer: taxon-level precision and recall against mock truth, abundance error, and the lowest abundance detected. |
| T4 | Confirm whether `variationloop --analysis-mode logan_unitigs` supports diploid genomes. If not, record `V04_human_giab` as a gap, not a failure. |
| T5 | Record the container digest, Focaloop commit and VM flavor in every result file. |
| T6 | Run the reads arm with `--max-byte-fraction 1.0`; the 12% default stops it early. |

## Known limits of this plan

- **Minority variants on real data.** Logan unitigs cannot be mixed after the fact, so truth for
  low allele fractions stays synthetic. SARS-CoV-2 amplicon data gives real minority variants but no truth.
- **Dates.** Logan covers runs deposited up to December 2023. Later studies in the repo
  (for example PRJNA1237251) cannot be used.
- **Several cohorts are not fully specified.** Conditions for five and run lists for eight still
  need curation; `panel.yaml` says which and from what source.
- **Reference accessions and the 32-bp read length** in `panel.yaml` were written from memory or
  from cohort names and were not checked; confirm each before use.
- **Compute was not estimated per cohort.** The yeast reads arm took 42–65 minutes for 3.9 GB on
  4 cores here; the deep human cohorts are 50–1,200 GB.
