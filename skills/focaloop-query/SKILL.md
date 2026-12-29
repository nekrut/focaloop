---
name: focaloop-query
description: Use when running zero-download follow-up queries against a saved `.focaloop.tar.zst` state archive via `focaloop query` or the Galaxy `focaloop_query` tool (`0.5.6+galaxy0`).
version: 0.5.6
---

# Zero-Download Warm-State Queries (`focaloop query`)

A Focaloop `0.5.6` state bundle (`.focaloop.tar.zst` or state directory) stores sufficient per-sample count matrices, variant allele counts, microbiome profiles, scaffold AGP graphs, or BackfillLoop patch tables so `focaloop query` (`focaloop_query` in Galaxy, container `ghcr.io/nekrut/focaloop:0.5.6`) executes follow-up questions with `new_bytes: 0`.

## Supported `0.5.6` Query Modes

- `contrast`: Pairwise or multi-factor differential contrast on saved `expressionloop` or `chromatinloop` state bundles.
- `fst`: Sub-cohort Hudson `F_ST` and variant prevalence comparisons on saved `variationloop` state bundles.
- `meta_assoc`: Microbiome PERMANOVA and two-part feature association tests on saved `metaloop` state bundles.
- `curate`, `decon`, `gaps`: Zero-reassembly scaffold AGP curation, cobiont partition adjustment, and gap inspection on saved `assemblyloop` state bundles.
- `backfill`: Zero-download patch, SRA-trust, frameshift, and Good-Turing wave telemetry queries on saved `backfillloop` state bundles (`patches:summary`, `patches:accepted`, `patches:polished`, `patches:corroborated`, `patches:low_support`, `sra:contaminated`, `sra:all`, `sra:contam_hits`, `frameshifts:summary`, `frameshifts:artifact`, `waves:telemetry`).

## Command

```bash
focaloop query --state-dir state.focaloop.tar.zst --contrast condition:treated:control --actor agent:<name> \
  [--mode auto|contrast|fst|meta_assoc|diversity|strain_sharing|curate|decon|gaps|backfill] \
  [--subject-col subject_id] \
  --out-table query_table.tsv --out-verdict verdict.json \
  --out-report query_report.html --out-state-archive state_next.focaloop.tar.zst
```

## Protocol for Agents

1. **Always chain state archives.** Pass `--out-state-archive` and feed the updated archive into subsequent queries so the recorded query audit trail and `HypothesisLedger` state remain intact.
2. **Identify the caller.** Pass `--actor agent:<name>` for automated runs or `human` for interactive runs.
3. **Inspect both table and verdict.** Check `verdict.json` alongside `query_table.tsv` and report `alpha_wealth_after` and effect estimates honestly.
4. **Use the maintained Galaxy wrapper.** On Galaxy `25.0+`, invoke `focaloop_query` (`tools/focaloop/focaloop_query.xml`) rather than legacy `blueprints/focaloop_query/` prototypes.
