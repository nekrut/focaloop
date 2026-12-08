"""Reduced synthetic Logan-versus-raw regression tests for ExpressionLoop and VariationLoop (Todo 15)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = REPO_ROOT / "benchmarks" / "simulation"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import logan_synth as LS  # noqa: E402
from focaloop.runners_expression import run_expressionloop_galaxy  # noqa: E402
from focaloop.runners_variation import run_variationloop_galaxy  # noqa: E402


def test_reduced_synthetic_expression_logan_vs_raw(tmp_path: Path) -> None:
    """Assert 51-bp short-read count ratio (0.85-1.15), LFC slope (0.9-1.1), low-cov exclusion, and base_count independence."""
    rng = np.random.default_rng(20261208)
    n_genes = 60
    read_len = 51

    # Build a 1-contig synthetic genome with 60 well-separated single-exon genes (lengths 700..1300 bp)
    spacer = "".join("ACGT"[int(x)] for x in rng.integers(0, 4, size=300))
    gene_seqs: list[str] = []
    gene_lens: list[int] = []
    gene_ids: list[str] = []
    gtf_lines: list[str] = []
    genome_parts: list[str] = [spacer]
    cur_pos = len(spacer)

    for g_i in range(n_genes):
        gid = f"GENE_{g_i:03d}"
        glen = int(rng.integers(750, 1350))
        gseq = "".join("ACGT"[int(x)] for x in rng.integers(0, 4, size=glen))
        start1 = cur_pos + 1
        end1 = cur_pos + glen
        strand = "+" if (g_i % 2 == 0) else "-"
        gtf_lines.append(
            f'chrSynth\tsynth\texon\t{start1}\t{end1}\t.\t{strand}\t.\tgene_id "{gid}"; transcript_id "{gid}.t1";\n'
        )
        # Transcript sequence on its transcribed strand for read simulation
        if strand == "+":
            tx_seq = gseq
        else:
            rc_map = str.maketrans("ACGT", "TGCA")
            tx_seq = gseq.translate(rc_map)[::-1]
        gene_ids.append(gid)
        gene_seqs.append(tx_seq)
        gene_lens.append(glen)
        genome_parts.append(gseq)
        genome_parts.append(spacer)
        cur_pos += glen + len(spacer)

    ref_fa = tmp_path / "synth_genome.fa"
    ref_gtf = tmp_path / "synth_genes.gtf"
    ref_fa.write_text(">chrSynth\n" + "".join(genome_parts) + "\n", encoding="utf-8")
    ref_gtf.write_text("".join(gtf_lines), encoding="utf-8")

    # Assign baseline counts across low/mid/high k-mer coverage + 10 ultra-low genes (cov <= 0.3) + 20 true DE genes
    base_means = np.empty(n_genes, dtype=np.float64)
    true_lfc = np.zeros(n_genes, dtype=np.float64)
    for g_i in range(n_genes):
        if g_i < 10:
            # Ultra-low coverage: ~2..5 fragments on ~1000 bp gene -> k-mer coverage ~0.08..0.21 (< 0.5 cutoff)
            base_means[g_i] = 3.0
        elif g_i < 30:
            # Moderate coverage (k-mer cov ~0.8..3.0, steepest Poisson k>=2 compression zone on 51-bp reads!)
            base_means[g_i] = float(rng.uniform(25.0, 90.0))
        else:
            # High coverage (k-mer cov ~4..25)
            base_means[g_i] = float(rng.uniform(120.0, 650.0))

    # Implant 20 true DE genes across moderate and high strata
    de_indices = list(range(15, 25)) + list(range(35, 45))
    for idx_k, g_i in enumerate(de_indices):
        mag = float(rng.uniform(1.1, 2.4))
        true_lfc[g_i] = mag if (idx_k % 2 == 0) else -mag

    encoded_txs = [LS.encode(s, rng) for s in gene_seqs]
    concat = np.concatenate(encoded_txs)
    lengths = np.array([len(a) for a in encoded_txs], dtype=np.int64)
    offsets = np.zeros(n_genes, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths[:-1])

    samples = [
        ("ctrl_1", "ctrl"),
        ("ctrl_2", "ctrl"),
        ("ctrl_3", "ctrl"),
        ("treat_1", "treat"),
        ("treat_2", "treat"),
        ("treat_3", "treat"),
    ]
    fq_dir = tmp_path / "fq"
    fq_dir.mkdir()
    raw_rows: list[str] = ["sample_id\tcondition\tfastq_1\tfastq_2"]
    logan_rows_with_bc: list[str] = ["sample_id\tcondition\trun_or_url\tread_count\tbase_count\tlibrary_layout"]
    logan_rows_no_bc: list[str] = ["sample_id\tcondition\trun_or_url\tread_count\tlibrary_layout"]

    for sid, cond in samples:
        mult = np.power(2.0, true_lfc) if cond == "treat" else np.ones(n_genes)
        lib_factor = float(rng.uniform(0.92, 1.08))
        mu_vec = base_means * mult * lib_factor
        # Mild biological dispersion
        gamma_rates = rng.gamma(shape=25.0, scale=mu_vec / 25.0)
        frag_counts = rng.poisson(gamma_rates)
        tidx = np.repeat(np.arange(n_genes, dtype=np.int64), frag_counts)
        rng.shuffle(tidx)

        r1 = fq_dir / f"{sid}_1.fastq"
        r2 = fq_dir / f"{sid}_2.fastq"
        w = LS.ReadWriter(r1, r2)
        LS.simulate_pairs(
            rng, concat, offsets, lengths, tidx, w,
            read_len=read_len, frag_mean=140.0, frag_sd=15.0, err=0.003,
        )
        w.close()
        ufa = fq_dir / f"{sid}.unitigs.fa"
        LS.build_logan_unitigs([r1, r2], ufa, sid, abundance_min=2)

        n_frags = int(len(tidx))
        n_bases = n_frags * 2 * read_len
        raw_rows.append(f"{sid}\t{cond}\t{r1}\t{r2}")
        logan_rows_with_bc.append(f"{sid}\t{cond}\t{ufa}\t{n_frags}\t{n_bases}\tPAIRED")
        logan_rows_no_bc.append(f"{sid}\t{cond}\t{ufa}\t{n_frags}\tPAIRED")

    raw_manifest = tmp_path / "raw_manifest.tsv"
    lg_manifest_bc = tmp_path / "logan_bc.tsv"
    lg_manifest_nobc = tmp_path / "logan_nobc.tsv"
    raw_manifest.write_text("\n".join(raw_rows) + "\n", encoding="utf-8")
    lg_manifest_bc.write_text("\n".join(logan_rows_with_bc) + "\n", encoding="utf-8")
    lg_manifest_nobc.write_text("\n".join(logan_rows_no_bc) + "\n", encoding="utf-8")

    raw_out = tmp_path / "raw_run"
    run_expressionloop_galaxy(
        manifest_path=raw_manifest,
        ref_fasta=ref_fa,
        ref_gtf=ref_gtf,
        contrast="condition:treat:ctrl",
        logan_mode="off",
        adaptive_stop=False,
        enable_zoom=False,
        max_byte_fraction=1.0,
        allow_local_manifest_paths=True,
        threads=2,
        state_dir=raw_out / "state",
        out_de=raw_out / "de.tsv",
        out_report=raw_out / "report.html",
    )

    lg_out = tmp_path / "logan_run"
    run_expressionloop_galaxy(
        manifest_path=lg_manifest_bc,
        ref_fasta=ref_fa,
        ref_gtf=ref_gtf,
        contrast="condition:treat:ctrl",
        logan_mode="logan_only",
        allow_local_manifest_paths=True,
        threads=2,
        state_dir=lg_out / "state",
        out_de=lg_out / "de.tsv",
        out_report=lg_out / "report.html",
    )

    lg_nobc_out = tmp_path / "logan_nobc_run"
    run_expressionloop_galaxy(
        manifest_path=lg_manifest_nobc,
        ref_fasta=ref_fa,
        ref_gtf=ref_gtf,
        contrast="condition:treat:ctrl",
        logan_mode="logan_only",
        allow_local_manifest_paths=True,
        threads=2,
        state_dir=lg_nobc_out / "state",
        out_de=lg_nobc_out / "de.tsv",
        out_report=lg_nobc_out / "report.html",
    )

    # 1. Todo 7: manifest without base_count matches manifest with base_count
    tc_bc = (
        pd.read_parquet(next((lg_out / "state").rglob("target_counts.parquet")))
        .groupby(["sample", "group_id"], as_index=False)["effective_count"]
        .sum()
        .sort_values(["sample", "group_id"])
    )
    tc_nb = (
        pd.read_parquet(next((lg_nobc_out / "state").rglob("target_counts.parquet")))
        .groupby(["sample", "group_id"], as_index=False)["effective_count"]
        .sum()
        .sort_values(["sample", "group_id"])
    )
    rel_diff = np.abs(tc_bc["effective_count"].to_numpy() - tc_nb["effective_count"].to_numpy()) / np.maximum(
        1.0, tc_bc["effective_count"].to_numpy()
    )
    assert float(rel_diff.max()) < 1e-6

    # 2. Fix Gate Row 2: Logan/raw count ratio for genes with k-mer coverage > 0.5 is within 0.85..1.15
    tc_raw = (
        pd.read_parquet(next((raw_out / "state").rglob("target_counts.parquet")))
        .groupby(["sample", "group_id"], as_index=False)["effective_count"]
        .sum()
    )
    cov_df = pd.read_parquet(next((lg_out / "state").rglob("logan_gene_coverage.parquet")))
    m_counts = (
        tc_bc[["sample", "group_id", "effective_count"]]
        .rename(columns={"effective_count": "logan_c"})
        .merge(
            tc_raw[["sample", "group_id", "effective_count"]].rename(columns={"effective_count": "raw_c"}),
            on=["sample", "group_id"],
        )
        .merge(cov_df[["sample", "group_id", "kmer_coverage"]], on=["sample", "group_id"])
    )
    quant_cells = m_counts[(m_counts["kmer_coverage"] > 0.5) & (m_counts["raw_c"] >= 10.0)]
    assert len(quant_cells) >= 150
    med_ratio = float(np.median(quant_cells["logan_c"] / quant_cells["raw_c"]))
    assert 0.85 <= med_ratio <= 1.15, f"Expected corrected count ratio in [0.85, 1.15], got {med_ratio:.4f}"

    # 3. Fix Gate Row 1: LFC slope vs full-depth reads is within 0.9..1.1
    raw_df = pd.read_csv(raw_out / "de.tsv", sep="\t")
    lg_df = pd.read_csv(lg_out / "de.tsv", sep="\t")
    id_col_r = "group_id" if "group_id" in raw_df.columns else raw_df.columns[0]
    id_col_l = "group_id" if "group_id" in lg_df.columns else lg_df.columns[0]
    de_raw = raw_df.set_index(id_col_r)
    de_lg = lg_df.set_index(id_col_l)
    sig_ids = de_raw.index[(de_raw["padj"] < 0.05) & de_lg.reindex(de_raw.index)["logan_quantifiable"].fillna(False)]
    assert len(sig_ids) >= 10
    x = de_raw.loc[sig_ids, "log2FoldChange"].to_numpy(dtype=np.float64)
    y = de_lg.loc[sig_ids, "log2FoldChange"].to_numpy(dtype=np.float64)
    slope = float(np.polyfit(x, y, 1)[0])
    assert 0.90 <= slope <= 1.10, f"Expected LFC slope in [0.90, 1.10], got {slope:.4f}"

    # 4. Fix Gate Row 3: Ultra-low coverage genes flagged not quantifiable and excluded from DE
    low_rows = de_lg[de_lg["logan_quantifiable"] == False]  # noqa: E712
    assert len(low_rows) >= 5
    assert (low_rows["status"] == "not_quantifiable_low_kmer_coverage").all()
    assert low_rows["padj"].isna().all()


def test_reduced_synthetic_variation_logan_vs_raw(tmp_path: Path) -> None:
    """Assert >= 0.98 isolated SNV recall and >= 0.97 precision under error-tip graph shattering."""
    rng = np.random.default_rng(20261209)
    genome_len = 60_000
    # GC-biased synthetic microbial contig (~62% GC)
    probs = [0.19, 0.31, 0.31, 0.19]
    ref_arr = rng.choice(list("ACGT"), size=genome_len, p=probs)
    ref_seq = "".join(ref_arr)
    ref_fa = tmp_path / "microbe_ref.fa"
    ref_fa.write_text(f">ctg1\n{ref_seq}\n", encoding="utf-8")

    # Implant 40 isolated SNVs (>= 900 bp apart) and 8 short indels
    truth_iso_snvs: set[tuple[str, int, str, str]] = set()
    edits: list[tuple[int, str, str]] = []
    for i in range(40):
        p0 = 1500 + i * 1100
        rb = ref_seq[p0]
        ab = next(b for b in "ACGT" if b != rb)
        truth_iso_snvs.add(("ctg1", p0 + 1, rb, ab))
        edits.append((p0, rb, ab))

    for j in range(8):
        p0 = 2050 + j * 5500
        # Avoid homopolymers for unambiguous representation
        while any(ref_seq[p0 + t] == ref_seq[p0 + t + 1] for t in range(-2, 5)):
            p0 += 7
        if j % 2 == 0:
            rb = ref_seq[p0 : p0 + 3]
            ab = ref_seq[p0]
        else:
            rb = ref_seq[p0]
            ins = "".join(b for b in "ACGT" if b != ref_seq[p0] and b != ref_seq[p0 + 1])[:2]
            ab = rb + ins
        edits.append((p0, rb, ab))

    edits.sort(key=lambda e: e[0])
    mut_parts: list[str] = []
    cur = 0
    for p0, rb, ab in edits:
        mut_parts.append(ref_seq[cur:p0])
        mut_parts.append(ab)
        cur = p0 + len(rb)
    mut_parts.append(ref_seq[cur:])
    mut_seq = "".join(mut_parts)

    # Simulate 70x 150-bp paired reads with 0.45% error rate (creates dead-end error tips & bubbles)
    mut_codes = LS.encode(mut_seq, rng)
    n_pairs = int((70.0 * len(mut_codes)) / 300.0)
    r1 = tmp_path / "iso_1.fastq"
    r2 = tmp_path / "iso_2.fastq"
    w = LS.ReadWriter(r1, r2)
    LS.simulate_pairs(
        rng,
        mut_codes,
        np.array([0], dtype=np.int64),
        np.array([len(mut_codes)], dtype=np.int64),
        np.zeros(n_pairs, dtype=np.int64),
        w,
        read_len=150,
        frag_mean=340.0,
        frag_sd=35.0,
        err=0.0045,
    )
    w.close()
    ufa = tmp_path / "iso.unitigs.fa"
    LS.build_logan_unitigs([r1, r2], ufa, "iso1", abundance_min=2)

    lg_dir = tmp_path / "var_logan"
    meta_lg = run_variationloop_galaxy(
        analysis_mode="logan_unitigs",
        ploidy="haploid",
        ref_fasta=ref_fa,
        reads=[str(ufa)],
        read_ids=["iso1"],
        sample_name="iso1",
        threads=2,
        state_dir=lg_dir / "state",
        out_variants=lg_dir / "variants.tsv",
        out_vcf=lg_dir / "calls.vcf",
        out_report=lg_dir / "report.html",
    )

    rw_dir = tmp_path / "var_raw"
    meta_rw = run_variationloop_galaxy(
        analysis_mode="wgs_stream",
        logan_mode="off",
        ploidy="haploid",
        adaptive_stop=False,
        max_byte_fraction=1.0,
        ref_fasta=ref_fa,
        reads_r1=[str(r1)],
        reads_r2=[str(r2)],
        read_ids=["iso1"],
        sample_name="iso1",
        threads=2,
        state_dir=rw_dir / "state",
        out_variants=rw_dir / "variants.tsv",
        out_vcf=rw_dir / "calls.vcf",
        out_report=rw_dir / "report.html",
    )

    for label, ddir, meta in (("logan", lg_dir, meta_lg), ("raw", rw_dir, meta_rw)):
        vdf = pd.read_csv(ddir / "variants.tsv", sep="\t")
        snv_calls = {
            (str(r.chrom), int(r.pos), str(r.ref), str(r.alt))
            for r in vdf.itertuples()
            if len(str(r.ref)) == 1 and len(str(r.alt)) == 1
        }
        tp = len(snv_calls & truth_iso_snvs)
        recall = tp / len(truth_iso_snvs)
        precision = tp / max(1, len(snv_calls))
        assert recall >= 0.98, f"{label} isolated SNV recall {recall:.4f} < 0.98"
        assert precision >= 0.97, f"{label} isolated SNV precision {precision:.4f} < 0.97"
        assert "min_detectable_af" in meta["summary"]
        rep_txt = (ddir / "report.html").read_text(encoding="utf-8")
        assert "Lowest Detectable AF" in rep_txt
        state_j = json.loads((ddir / "state/focaloop_state.json").read_text(encoding="utf-8"))
        assert state_j["quantification_route"] == ("logan_unitigs" if label == "logan" else "raw_reads")
