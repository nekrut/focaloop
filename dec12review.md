# Focaloop v0.5.4 review: todos for the implementation agent

This is the outcome of a test session on adaptive stopping and the Logan route.
Each todo gives the evidence, where to look in the code, and how to tell it is done.

Everything was run outside the pinned container (see "Test conditions" at the end), so
confirm any number you rely on before changing behaviour.

## Summary of findings

- **Logan footprint claim holds.** Input shrinks 20–40× and wall time 10–25× on every test.
- **Logan adds no false positives** beyond the raw route (null calibration and variant precision match).
- **Logan is not yet equivalent to raw reads.** It compresses low and mid counts, inflates fold
  changes by about 40% on real 51-bp data, and misses about 5% of clean SNVs and a quarter of indels.
- **The 12% default byte cap is too low.** On the yeast cohort it loses half the DE genes.
- **The depth floor, not the convergence checks, decides when the expression loop stops.**
- **Adaptive stopping is safe** but did no better than a plain subsample at the same read count.

Key numbers (yeast snf2 vs wild type, 16 + 6 replicates, ENA PRJEB5348):

| Route | Archive read | Wall time | DE genes | Shared with full depth | Fold-change slope vs full |
|---|---|---|---|---|---|
| Raw, default (12% cap) | 12% | 16 min | 1,697 | 1,650 | 0.82 |
| Raw, cap 100% | 99.7% | 42 min | 3,255 | 3,255 | 1.00 |
| Raw, cap 100%, floor 1.5M | 87% | 34 min | 3,147 | 3,093 | 0.99 |
| Raw, full depth (reference) | 99.6% | 65 min | 3,256 | — | — |
| Logan | unitigs only | 2.5 min | 3,011 | 2,707 | 1.40 |

Wall times are indicative only: the reference ran on 2 threads beside other jobs, the rest on 4.

## P0: defaults and correctness

### 1. Raise the `expressionloop` default byte cap

- **Evidence:** with `--max-byte-fraction 0.12` the yeast run stopped on `budget_cap_reached`
  with 1,697 DE genes versus 3,256 at full depth, and fold changes shrunk (slope 0.82).
  With the cap at 1.0 the result matched full depth exactly.
- **Where:** `focaloop/cli.py:994` (`expressionloop`) and `focaloop/cli.py:919` (legacy `panexpr`).
- **Do:** change the default to 1.0, or make the cap depend on archive depth. Keep the flag for
  users who want a fixed byte budget.
- **Caveat:** very deep archives lose their hard ceiling on bytes read. Decide whether to keep a
  ceiling expressed in reads per sample instead of a fraction.
- **Done when:** a default run on the yeast manifest reproduces the full-depth DE set, and the
  stop reason is never `budget_cap_reached` unless the user set a cap.

### 2. Make `--no-adaptive-stop` mean full depth

- **Evidence:** `--no-adaptive-stop` alone still read only 12%, because the byte cap applies
  independently. The help text says "stream the full budget", which hides this.
- **Where:** `focaloop/cli.py:998` and the cap handling in `focaloop/panexpr/loop.py`.
- **Do:** either lift the cap when adaptive stopping is off, or state the interaction in the help
  text and in the run log.
- **Done when:** `--no-adaptive-stop` with no other flags reads the whole archive, or the log
  says plainly that the byte cap ended the run.

### 3. Revisit the depth floor

- **Evidence:** the floor is `min(15M, max(1.5M, 750 × n_groups))` mapped reads per sample.
  For yeast that is about 4.9M, while the libraries hold 2.0–4.6M, so `floors_met` stayed False
  to the end of the archive and the stop rule could never fire. With
  `--min-mapped-per-sample 1500000` the loop stopped by itself at 83% (87% with zoom) on
  `converged_tech_var_below_bio_var`, keeping 3,093 of 3,256 calls with unchanged fold changes
  and matching null calibration (5.5% versus 5.7% of null p-values below 0.05).
  In simulation all 336 cohorts stopped at the same wave because the floor was the binding condition.
- **Where:** `_effective_min_mapped_per_sample` in `focaloop/panexpr/loop.py` (about line 191).
- **Do:** justify or lower the 750-per-group constant, and report in the log which condition
  blocked or triggered the stop.
- **Done when:** on a cohort deeper than the floor, the stop point varies with the data and is
  not fixed by the floor alone; the report names the binding condition.

### 4. Forbid mixing Logan and raw counts in one cohort

- **Evidence:** a paired test on the same 22 yeast libraries found 5,153 of 5,949 genes differ
  by route, 834 of them by more than 2×.
- **Where:** `focaloop/panexpr/logan_expr.py` and `focaloop/runners_expression.py`, wherever
  `--logan-mode auto` can fall back per run.
- **Do:** fail, or fall back for the whole cohort, when some runs have Logan unitigs and
  others do not. Record the route per sample in the state archive.
- **Done when:** a manifest with partial Logan coverage cannot produce a mixed-route DE table.

## P1: Logan expression accuracy

### 5. Correct the abundance-dependent count compression

- **Evidence (real, 51-bp reads):** Logan/raw count ratio is 0.29 at 20–50 raw reads, 0.52 at
  50–200, 0.78 at 200–1,000 and 0.85 above 1,000. Fold changes are inflated (slope 1.40; the
  deleted gene SNF2 reads −11.1 versus −8.7 log2).
- **Evidence (synthetic, 100-bp reads):** a uniform 0.91 above 20 reads, then 0.83 at 10–20,
  0.64 at 5–10, 0.33 at 2–5, zero at 1–2. Fold-change slope 1.09–1.19.
- **Where:** the count model in `focaloop/panexpr/logan_expr.py` (`tot_c = mid_bp / kpf`, about line 869).
- **Do:** model the loss from the abundance threshold and from error-containing k-mers as a
  function of abundance and read length, then correct counts or shrink fold changes.
- **Done when:** on the yeast cohort the Logan fold-change slope against full-depth raw is
  within 1.0 ± 0.1, without raising the false-call rate in the wild-type null splits.

### 6. Establish the read-length dependence

- **Evidence:** the gap between the 100-bp synthetic result and the 51-bp real result suggests
  short reads suffer more (a 51-bp read has only 21 k-mers). This was not confirmed.
- **Do:** repeat `logan_layer2_3_yeast.py` on a public cohort with 100–150 bp reads, and rerun
  `logan_layer1_expression.py` at 50 bp.
- **Done when:** the compression curve is reported for at least two read lengths on real data.

### 7. Harden the k-mers-per-fragment fallback

- **Evidence:** when `base_count` is missing, read length is assumed to be 100 bp
  (`mates × 70`). For 51-bp reads that deflates counts 3.3× and cost about 250 DE calls
  (2,758 versus 3,011); calibration was not broken.
- **Where:** `focaloop/panexpr/logan_expr.py:685-703`.
- **Do:** estimate read length from the data or from the unitig statistics instead of assuming
  100 bp, and make the existing warning prominent in the report.
- **Done when:** a manifest without `base_count` yields the same counts as one with it.

### 8. Handle antisense-overlapping genes

- **Evidence:** on synthetic data only 71% of antisense-overlapping genes were within 25% of
  truth through Logan, versus 87% through raw reads. Unitigs carry no strand.
- **Do:** flag these genes in Logan output, or exclude them from Logan DE by default.
- **Done when:** the Logan DE table marks genes whose counts cannot be assigned by strand.

## P1: Logan and raw variant calling

### 9. Find why Logan misses isolated SNVs on real data

- **Evidence:** on three TB isolates (DRR130072, DRR130087, DRR130099) against a bwa-mem2 +
  bcftools baseline, Logan recall of isolated fixed SNVs was 0.93–0.95 versus 0.99–1.00 for raw.
  Precision was 0.97–0.99. The missed sites mostly have normal read depth. The synthetic test
  showed no such gap (0.98 for both routes), so something about real unitigs is involved.
- **Where:** `variationloop --analysis-mode logan_unitigs`; check the `--logan-min-ka adapt`
  filter and how short or low-MAPQ unitig alignments are treated.
- **Done when:** the cause is named and isolated-SNV recall on these isolates is at least 0.98.

### 10. Improve Logan indel and clustered-site recall

- **Evidence:** Logan indel recall was 0.70–0.76 (precision 0.96–0.98). For SNVs with another
  call within 31 bp, recall was 0.33–0.38.
- **Do:** investigate whether variants closer than one k-mer are lost at unitig alignment or at calling.
- **Done when:** recall for both strata is reported and improved, or the limitation is documented in the output.

### 11. Fix raw-route indel over-calling

- **Evidence:** the raw `wgs_stream` route called about twice as many fixed indels as the
  baseline (107–183 extra per isolate; precision 0.43–0.47). This is unrelated to Logan.
- **Done when:** raw-route indel precision against the baseline on these isolates exceeds 0.9.

### 12. Reconsider the default `--min-wsaf`

- **Evidence:** the default of 0.25 hides every variant below about 20% allele fraction in both
  routes. With 0.01, at 50× Logan recall was 0.53 versus 0.70 for raw at 10% and 0.16 versus
  0.30 at 5%; at 200× the routes were equal.
- **Where:** `focaloop/cli.py:1037`.
- **Do:** document the sensitivity floor per depth, and state that Logan needs more depth than
  raw reads for minority variants. Consider a lower default for mixed-clone use.
- **Done when:** the help text and report state the lowest detectable allele fraction for the run's depth.

## P2: adaptive stopping

### 13. Show that the stop rule beats a fixed subsample, or simplify it

- **Evidence (count-level simulation, 336 cohorts):** early stopping and zoom added no false
  discoveries (for example 4.4% versus 6.0% false discovery rate at full depth). Power cost was
  2–5 points at 33–38% of reads (44–51% including zoom). A naive subsample at the same read
  count gave the same power and false discovery rate. Zoom added about 1 point of power for
  about a quarter of the reads.
- **Do:** test on a deep real cohort where the floor is met well before the archive ends. If the
  rule still matches a fixed subsample, replace it with a depth target.
- **Done when:** there is a real cohort where the adaptive arm is measurably better than a
  matched subsample, or the rule is simplified.

### 14. Note the baseline DE calibration

- **Evidence:** PyDESeq2 alone gave a false discovery rate of 6–9% in simulation and false calls
  in 25–58% of null cohorts. In the yeast wild-type splits, 17.5% of 8 vs 8 splits had a false
  call at full depth, with a worst case of 261 genes. This is a property of the replicates and
  the DE model, not of streaming or Logan.
- **Do:** decide whether Focaloop should report this risk, for example by running a mock-group
  null when enough replicates exist.

## P2: test infrastructure

### 15. Add reduced Logan tests to the test suite

- **State:** `tests/test_adaptive_sampling_calibration.py` exists (5 tests, about 41 s).
  The Logan layers have no pytest.
- **Do:** add a small synthetic Logan-versus-raw test (one expression cohort, one variant cell)
  that asserts the count ratio and recall stay within the ranges above.

### 16. Rerun everything in the pinned container

- **Reason:** see "Test conditions". Only bwa-mem2 was usable, so the other mappers were never exercised.

### 17. Replace the vacuous Logan concordance benchmark

- **Evidence:** the existing `logan_vs_raw_ec_cip_concordance` benchmark reports F1 = 1.0 with
  zero DE genes in both arms and fold-change correlation of 0.01–0.39.
- **Do:** replace it with, or add, the yeast comparison, which has a real signal.

## Scripts and results from this session

All under `benchmarks/simulation/`:

| File | Purpose |
|---|---|
| `sim_adaptive_sampling.py` | Count-level emulator of the expression loop and its stopping rule |
| `logan_synth.py` | Read simulator and Logan-style unitig builder (bcalm, k=31, abundance ≥ 2) |
| `logan_layer1_expression.py` | Synthetic expression cohorts through both routes, scored against truth |
| `logan_layer1_variation.py` | Synthetic variant grid (allele fraction × depth) through both routes |
| `logan_layer2_3_yeast.py` | Real yeast cohort: route agreement, paired route effect, wild-type null splits |
| `logan_layer2_tb_variants.py` | Real TB isolates: Logan versus raw versus bwa-mem2 + bcftools |
| `results/*.json` | Results for each script above |

## Test conditions

- **Not the pinned container.** Salmon 2.x failed the mapper tournament, and kallisto and piscem
  were absent, so bwa-mem2 won every tournament.
- **Synthetic unitigs** were built with bcalm to mimic Logan; they are not Logan's own output.
- **The synthetic raw arm is optimistic**, since reads were simulated from the catalog it maps to.
- **The adaptive-stopping test is a count-level simulation**, not real reads, and covers expression only.
- **Small samples:** 7 synthetic expression cohorts, 3 TB isolates, 1 real expression cohort, 40 null splits.
- **Not tested:** geneloop, assemblyloop, chromatinloop, metaloop, and any deep real expression cohort.
