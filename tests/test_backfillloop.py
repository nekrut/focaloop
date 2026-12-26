"""Unit and end-to-end tests for Focaloop BackfillLoop and zero-download warm queries."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from focaloop.archive import pack_state
from focaloop.backfillloop import (
    CodonConsensusAccumulator,
    GoodTuringBackfillJudge,
    TissueBioProjectBandit,
    classify_sex,
    classify_tissue_bucket,
    parse_support_rle,
    run_backfillloop,
)
from focaloop.ops import run_query

def _resolve_squint_bin() -> str | None:
    env_bin = os.environ.get("SQUINT_BIN", "").strip()
    if env_bin and (Path(env_bin).is_file() or shutil.which(env_bin)):
        return env_bin
    on_path = shutil.which("squint")
    if on_path:
        return on_path
    home_cand = Path.home() / "Projects" / "alignments" / "target" / "release" / "squint"
    if home_cand.is_file():
        return str(home_cand)
    return None


def test_tissue_and_sex_classification():
    assert classify_tissue_bucket("Testis", "Adult male gonad") == "gonad_reproductive"
    assert classify_sex("", "Adult testis RNA-seq") == "male"
    assert classify_tissue_bucket("", "Placenta trophoblast day 14") == "placenta_embryo"
    assert classify_sex("", "Placenta RNA-seq") == "female"
    assert classify_tissue_bucket("WBC", "Elephas maximus indicus WBC RNAseq") == "immune_blood"
    assert classify_sex("male", "") == "male"
    assert classify_tissue_bucket("", "Liver biopsy") == "viscera_metabolic"
    assert classify_tissue_bucket("", "Cerebral cortex") == "neural_brain"
    assert classify_tissue_bucket("", "Dermal fibroblast") == "structural_cell"
    assert classify_tissue_bucket("", "unknown sample") == "unspecified"


def test_bandit_penalizes_quarantined_bioproject_and_prefers_diverse_tissue_and_male():
    runs = [
        {"acc": "SRR1", "study_accession": "PRJ1", "tissue_bucket": "immune_blood", "sex": "female", "logan_bytes": 50_000_000, "is_seed": True},
        {"acc": "SRR2", "study_accession": "PRJ1", "tissue_bucket": "neural_brain", "sex": "female", "logan_bytes": 50_000_000, "is_seed": False},
        {"acc": "SRR3", "study_accession": "PRJ2", "tissue_bucket": "gonad_reproductive", "sex": "male", "logan_bytes": 50_000_000, "is_seed": False},
        {"acc": "SRR4", "study_accession": "PRJ3", "tissue_bucket": "immune_blood", "sex": "female", "logan_bytes": 50_000_000, "is_seed": False},
    ]
    b = TissueBioProjectBandit(runs)
    first = b.select_next_run()
    assert first is not None and first["acc"] == "SRR3"  # new PRJ + tissue + male bonus
    b.record_outcome(runs[0], "QUARANTINE_CONTAMINATED")  # penalize PRJ1
    nxt = b.select_next_run()
    assert nxt is not None and nxt["acc"] == "SRR3"
    b.record_outcome(nxt, "PASS")
    after = b.select_next_run()
    assert after is not None and after["acc"] == "SRR4"  # avoids quarantined PRJ1


def test_good_turing_judge_early_stop_and_expansion():
    # Early stop after patience=2 saturated waves once min_pass_waves=3 reached
    j = GoodTuringBackfillJudge(min_pass_waves=3, max_pass_waves=8, patience=2, adaptive_stop=True)
    ev0 = j.record_non_pass(remaining_candidates=5)
    assert not ev0.stop and j.pass_waves == 0

    ev1 = j.record_pass_wave({"G1", "G2", "G3"}, delta_new_genes=3, delta_net_gain_nt=900, wave_compressed_bytes=20_000_000, remaining_candidates=5)
    assert not ev1.stop
    ev2 = j.record_pass_wave({"G1", "G2", "G3", "G4"}, delta_new_genes=1, delta_net_gain_nt=300, wave_compressed_bytes=20_000_000, remaining_candidates=4)
    assert not ev2.stop
    ev3 = j.record_pass_wave({"G1", "G2", "G3", "G4"}, delta_new_genes=0, delta_net_gain_nt=0, wave_compressed_bytes=20_000_000, remaining_candidates=3)
    assert not ev3.stop and ev3.low_yield_streak == 1
    ev4 = j.record_pass_wave({"G1", "G2", "G3", "G4"}, delta_new_genes=0, delta_net_gain_nt=0, wave_compressed_bytes=20_000_000, remaining_candidates=2)
    assert ev4.stop and ev4.reason == "converged_good_turing"

    # Expansion when novel genes keep arriving
    j2 = GoodTuringBackfillJudge(min_pass_waves=3, max_pass_waves=6, patience=2, adaptive_stop=True)
    for w in range(5):
        ev = j2.record_pass_wave({f"G{w}_{i}" for i in range(10)}, delta_new_genes=10, delta_net_gain_nt=3000, wave_compressed_bytes=20_000_000, remaining_candidates=10)
        assert not ev.stop
    ev6 = j2.record_pass_wave({"G5_0"}, delta_new_genes=10, delta_net_gain_nt=3000, wave_compressed_bytes=20_000_000, remaining_candidates=10)
    assert ev6.stop and ev6.reason == "max_pass_waves"


def test_warm_query_archive_roundtrip(tmp_path: Path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    pd.DataFrame([
        {
            "assembly": "HLeleMax2", "order": "Proboscidea", "gene_id": "ENST1#BRCA1",
            "defect_type": "HAS_N_GAPS", "intact_in_order": 5, "guide_asm": "HLloxAfr5A",
            "orig_len_nt": 300, "after_len_nt": 300, "orig_non_n": 240, "after_non_n": 300,
            "net_gain_nt": 60, "tier": "rescued_anchored", "filter_status": "ACCEPTED",
            "ortho_q": 60, "mdl_gain_nats": 250.0, "est_t_primary": 0.01, "ka": 20.0,
            "self_compared_nt": 240, "self_identity": 1.0, "self_n_filled": 60,
            "source_query_id": "SRR1_1", "source_run": "SRR1", "supporting_runs": "SRR1",
            "n_supporting_waves": 1,
        }
    ]).to_parquet(state_dir / "provenance.parquet", index=False)
    pd.DataFrame([
        {"assembly": "HLeleMax2", "order": "Proboscidea", "wave_idx": 1, "acc": "SRR_BAD", "sra_trust_tier": "TIER1_MISLABELED_SWAP", "gate1_verdict": "QUARANTINE_MISLABELED", "contamination_ratio": 0.86},
        {"assembly": "HLeleMax2", "order": "Proboscidea", "wave_idx": 2, "acc": "SRR_OK", "sra_trust_tier": "CLEAN_PASS", "gate1_verdict": "PASS", "contamination_ratio": 0.005},
    ]).to_parquet(state_dir / "sra_runs.parquet", index=False)
    pd.DataFrame([
        {"assembly": "HLeleMax2", "order": "Proboscidea", "wave_idx": 1, "acc": "SRR_BAD", "target_id": "ENST1#BRCA1", "tier": "contam_rejected", "contam_id": "hg38", "contam_mdl_nats": 500.0, "contam_est_t_primary": 0.002},
    ]).to_parquet(state_dir / "sra_contam_hits.parquet", index=False)
    pd.DataFrame([
        {"assembly": "HLeleMax2", "order": "Proboscidea", "gene_id": "ENST1#BRCA1", "locus_nt_pos": 90, "n_contigs": 2, "verdict": "ASSEMBLY_OR_TOGA_ARTIFACT", "n_intact": 0, "n_confirmed": 0, "n_artifact": 2, "n_uncovered": 0},
    ]).to_parquet(state_dir / "frameshifts.parquet", index=False)
    pd.DataFrame([
        {"assembly": "HLeleMax2", "pass_wave": 1, "acc": "SRR_OK", "cumulative_patched_genes": 1, "cumulative_net_gain_nt": 60, "good_turing_ucb": 0.2, "novel_genes_per_10mb": 1.0, "stop_reason": "pool_exhausted"},
    ]).to_parquet(state_dir / "wave_telemetry.parquet", index=False)
    (state_dir / "focaloop_state.json").write_text(json.dumps({"engine": "backfillloop", "assembly": "HLeleMax2"}), encoding="utf-8")

    # Pack patched_accepted.fa.zst
    import subprocess
    zst_path = state_dir / "patched_accepted.fa.zst"
    p = subprocess.Popen(["zstd", "-1", "-q", "-f", "-o", str(zst_path)], stdin=subprocess.PIPE, text=True)
    p.communicate(">ENST1#BRCA1\n" + "ATG" * 100 + "\n")
    assert p.returncode == 0

    arc = tmp_path / "HLeleMax2.backfill.focaloop.tar.zst"
    pack_state(state_dir, arc)

    out_tbl = tmp_path / "contam.tsv"
    out_verd = tmp_path / "verdict.json"
    out_next = tmp_path / "HLeleMax2_next.focaloop.tar.zst"
    res = run_query(
        state_ref=arc,
        contrast="sra:contaminated",
        actor="agent:test",
        out_table=out_tbl,
        out_verdict=out_verd,
        out_state_archive=out_next,
    )
    assert res["new_bytes"] == 0
    assert res["n_rows"] == 1
    df = pd.read_csv(out_tbl, sep="\t")
    assert df["acc"].tolist() == ["SRR_BAD"]
    assert out_next.is_file()

    # Chain second query for accepted patches + FASTA re-export
    out_tbl2 = tmp_path / "patches.tsv"
    out_verd2 = tmp_path / "verdict2.json"
    out_fa = tmp_path / "brca1.fa"
    out_rep = tmp_path / "patches_report.html"
    res2 = run_query(
        state_ref=out_next,
        contrast="patches:accepted",
        hypothesis="BRCA1",
        actor="agent:test",
        out_table=out_tbl2,
        out_verdict=out_verd2,
        out_fasta=out_fa,
        out_report=out_rep,
    )
    assert res2["new_bytes"] == 0
    assert res2["n_fasta_written"] == 1
    assert ">ENST1#BRCA1" in out_fa.read_text(encoding="utf-8")
    assert "<style>\n<style>" not in out_rep.read_text(encoding="utf-8")


@pytest.mark.skipif(_resolve_squint_bin() is None, reason="squint binary unavailable")
def test_end_to_end_backfillloop_with_squint(tmp_path: Path):
    squint_bin = _resolve_squint_bin()
    assert squint_bin is not None
    # Synthetic clean in-frame CDS (360 nt = 120 sense codons, no stops)
    codons = ["ATG", "GCT", "AAG", "CTC", "TTC", "GAG", "GTG", "ACC", "GAC", "CCG"]
    cds_full = "".join(codons[i % len(codons)] for i in range(119)) + "TAA"
    # Mask internal 60 nt gap (20 codons) in defective target
    cds_def = cds_full[:120] + ("N" * 60) + cds_full[180:]

    targets_fa = tmp_path / "targets.fa"
    def_fa = tmp_path / "defective.fa"
    q_fa = tmp_path / "wave1.fa"
    targets_fa.write_text(f">G1\n{cds_full}\n", encoding="utf-8")
    def_fa.write_text(f">G1\n{cds_def}\n", encoding="utf-8")
    q_fa.write_text(f">SRR999_1 ka:f:25.0\n{cds_full}\n", encoding="utf-8")

    runs_json = tmp_path / "runs.json"
    runs_json.write_text(json.dumps([{"acc": "SRR999", "local_path": str(q_fa), "study_accession": "PRJ999"}]), encoding="utf-8")

    arc = tmp_path / "syn.backfill.focaloop.tar.zst"
    sm = run_backfillloop(
        assembly="SYN1",
        order="Primates",
        targets_fa=targets_fa,
        defective_fa=def_fa,
        self_anchor_fa=def_fa,
        runs_json=runs_json,
        enable_ena=False,
        squint_bin=squint_bin,
        state_dir=tmp_path / "state",
        state_archive=arc,
        out_report=tmp_path / "report.html",
        threads=2,
    )
    assert sm["n_accepted_patches"] == 1
    assert sm["total_net_gain_nt"] == 60
    assert arc.is_file()
    report_path = tmp_path / "report.html"
    assert report_path.is_file()
    assert "<style>\n<style>" not in report_path.read_text(encoding="utf-8")


def _make_clean_cds(n_codons: int = 120) -> str:
    codons = ["ATG", "GCT", "AAG", "CTC", "TTC", "GAG", "GTG", "ACC", "GAC", "CCG"]
    return "".join(codons[i % len(codons)] for i in range(n_codons - 1)) + "TAA"


def _mk_hit(query_id: str, ka: float, seq: str, tier: str = "rescued_anchored") -> dict:
    return {
        "query_id": query_id,
        "ka": ka,
        "tier": tier,
        "mdl_margin_nats": 50.0,
        "orf": {"seq_nt": seq, "internal_stops": 0, "len_nt": len(seq)},
    }


def test_cross_wave_consensus_and_unitig_multiplicity_resistance():
    true_cds = _make_clean_cds(120)  # codon 50 (nt 150..153) is "ATG"
    assert true_cds[150:153] == "ATG"
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]  # codons 40..59 masked

    # Wave 1 low-depth bridge introduces a 1-nt error at nt 152 (ATG -> ATC)
    err_cds = true_cds[:152] + "C" + true_cds[153:]
    acc = CodonConsensusAccumulator(orig_def)
    acc.update_scaffold(err_cds)
    # 5 redundant unitigs from the same bad run should count as only 1 run vote
    acc.ingest_hits([_mk_hit(f"SRR_BAD_{i}", 5.5, err_cds) for i in range(5)])
    # 2 independent runs carry the true codon ATG at ka=20 and ka=25
    acc.ingest_hits([_mk_hit("SRR_A_1", 20.0, true_cds)])
    acc.ingest_hits([_mk_hit("SRR_B_1", 25.0, true_cds)])

    res = acc.polish_and_summarize(polish_enabled=True)
    assert res.polished_seq == true_cds
    assert res.n_polished_nt == 1
    assert res.n_corroborating_runs == 3
    assert res.multi_run_frac == 1.0
    assert res.support_rle == "N40M20N60"


def test_intra_run_high_ka_partial_polishes_and_native_dna_immutable():
    true_cds = _make_clean_cds(120)
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]
    # Native exon nt 30 is 'A' in true_cds; simulate A->G RNA edit across 4 high-ka runs
    assert true_cds[30] == "A"
    err_bridge = true_cds[:152] + "C" + true_cds[153:]  # error inside gap
    high_ka_partial = true_cds[90:210]  # covers gap codon 50 with true base, shorter than full CDS
    edited_cds = true_cds[:30] + "G" + true_cds[31:]

    acc = CodonConsensusAccumulator(orig_def)
    acc.update_scaffold(err_bridge)
    acc.ingest_hits([
        _mk_hit("SRR1_bridge", 6.0, err_bridge),
        _mk_hit("SRR1_deep", 60.0, high_ka_partial),
        _mk_hit("SRR2_edit", 80.0, edited_cds),
        _mk_hit("SRR3_edit", 80.0, edited_cds),
        _mk_hit("SRR4_edit", 80.0, edited_cds),
        _mk_hit("SRR5_edit", 80.0, edited_cds),
    ])

    res = acc.polish_and_summarize(polish_enabled=True)
    assert res.polished_seq[150:153] == "ATG"  # polished inside gap
    assert res.polished_seq[30] == "A"          # native genomic exon NEVER overwritten
    assert res.n_polished_nt == 1
    assert res.support_rle.startswith("N40")


def test_codon_triplet_voting_never_synthesizes_tag_stop():
    true_cds = _make_clean_cds(120)
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]
    # Competing sense codons at internal codon 50: TAC (Tyr) vs AAG (Lys)
    tac_cds = true_cds[:150] + "TAC" + true_cds[153:]
    aag_cds = true_cds[:150] + "AAG" + true_cds[153:]

    acc = CodonConsensusAccumulator(orig_def)
    acc.update_scaffold(tac_cds)
    acc.ingest_hits([
        _mk_hit("SRR1_1", 20.0, tac_cds),
        _mk_hit("SRR2_1", 20.0, tac_cds),
        _mk_hit("SRR3_1", 22.0, aag_cds),
        _mk_hit("SRR4_1", 22.0, aag_cds),
    ])
    res = acc.polish_and_summarize(polish_enabled=True)
    assert res.polished_seq[150:153] in ("TAC", "AAG")
    assert res.polished_seq[150:153] != "TAG"


def test_min_ka_unanchored_and_warm_query_support_contrasts(tmp_path: Path):
    # Verify consensus warm query contrasts on new-schema state archive
    state_dir = tmp_path / "state_new"
    state_dir.mkdir()
    pd.DataFrame([
        {
            "assembly": "SYN1", "order": "Primates", "gene_id": "G_POL", "tier": "rescued_anchored",
            "net_gain_nt": 60, "ka": 20.0, "mdl_gain_nats": 100.0, "n_supporting_waves": 3,
            "n_corroborating_runs": 3, "n_corroborating_contigs": 4, "multi_run_covered_nt": 60,
            "multi_run_frac": 1.0, "n_polished_nt": 1, "mean_rescued_ka": 22.0, "support_rle": "N40M20N60",
        },
        {
            "assembly": "SYN1", "order": "Primates", "gene_id": "G_LOW", "tier": "rescued_anchored",
            "net_gain_nt": 30, "ka": 6.5, "mdl_gain_nats": 80.0, "n_supporting_waves": 1,
            "n_corroborating_runs": 1, "n_corroborating_contigs": 1, "multi_run_covered_nt": 0,
            "multi_run_frac": 0.0, "n_polished_nt": 0, "mean_rescued_ka": 6.5, "support_rle": "N40L10N60",
        },
    ]).to_parquet(state_dir / "provenance.parquet", index=False)
    for fn in ("sra_runs.parquet", "sra_contam_hits.parquet", "frameshifts.parquet", "wave_telemetry.parquet"):
        pd.DataFrame().to_parquet(state_dir / fn, index=False)
    (state_dir / "focaloop_state.json").write_text(json.dumps({"engine": "backfillloop", "assembly": "SYN1"}), encoding="utf-8")
    arc = tmp_path / "syn_new.backfill.focaloop.tar.zst"
    pack_state(state_dir, arc)

    for contrast, expected_gids in [
        ("patches:polished", ["G_POL"]),
        ("patches:corroborated", ["G_POL"]),
        ("patches:low_support", ["G_LOW"]),
    ]:
        out_t = tmp_path / f"{contrast.replace(':', '_')}.tsv"
        out_v = tmp_path / f"{contrast.replace(':', '_')}.json"
        res = run_query(state_ref=arc, contrast=contrast, actor="agent:test", out_table=out_t, out_verdict=out_v)
        assert res["new_bytes"] == 0
        assert pd.read_csv(out_t, sep="\t")["gene_id"].tolist() == expected_gids

    # Also verify legacy-schema bundle without n_polished_nt handles patches:polished gracefully
    leg_dir = tmp_path / "state_leg"
    leg_dir.mkdir()
    pd.DataFrame([
        {"assembly": "SYN1", "order": "Primates", "gene_id": "G_OLD", "tier": "rescued_anchored", "net_gain_nt": 30, "ka": 7.0, "n_supporting_waves": 2},
    ]).to_parquet(leg_dir / "provenance.parquet", index=False)
    for fn in ("sra_runs.parquet", "sra_contam_hits.parquet", "frameshifts.parquet", "wave_telemetry.parquet"):
        pd.DataFrame().to_parquet(leg_dir / fn, index=False)
    (leg_dir / "focaloop_state.json").write_text(json.dumps({"engine": "backfillloop", "assembly": "SYN1"}), encoding="utf-8")
    leg_arc = tmp_path / "syn_leg.backfill.focaloop.tar.zst"
    pack_state(leg_dir, leg_arc)
    r_leg = run_query(state_ref=leg_arc, contrast="patches:polished", actor="agent:test", out_table=tmp_path / "lp.tsv", out_verdict=tmp_path / "lp.json")
    assert r_leg["new_bytes"] == 0 and r_leg["n_rows"] == 0


def test_ingest_hits_enforces_min_ka_unanchored():
    true_cds = _make_clean_cds(120)
    acc = CodonConsensusAccumulator("")
    acc.update_scaffold(true_cds)
    added = acc.ingest_hits(
        [
            _mk_hit("SRR1_1", 7.0, true_cds, tier="rescued_guide_only"),
            _mk_hit("SRR2_1", 7.0, true_cds, tier="rescued_anchored"),
            _mk_hit("SRR3_1", 12.0, true_cds, tier="rescued_guide_only"),
        ],
        min_ka_unanchored=10.0,
    )
    assert added == 2
    res = acc.polish_and_summarize(polish_enabled=True)
    assert res.n_corroborating_runs == 2


def test_parse_support_rle_lossless_five_letter_nulsm():
    rle = "N40M15S5L3U2N10"
    parsed = parse_support_rle(rle)
    assert parsed == [("N", 40), ("M", 15), ("S", 5), ("L", 3), ("U", 2), ("N", 10)]
    assert sum(c for _, c in parsed) == 75
    # Verify legacy digit codes and unknown letters are rejected
    with pytest.raises(ValueError):
        parse_support_rle("110")
    with pytest.raises(ValueError):
        parse_support_rle("N40X5")
    # Demonstrate why the old format was ambiguous vs the new 5-letter format:
    # "N30M1515N30" parses as M=1515 (losing M=15, L=5), whereas "N30M15L5N30" is exact.
    assert parse_support_rle("N30M15L5N30") == [("N", 30), ("M", 15), ("L", 5), ("N", 30)]


def test_multiwave_kif5c_paralog_upgrade_never_retains_wave1_rna():
    # True ortholog (120 codons = 360 nt); native genomic host has only 48 nt (16 codons) at 5' end
    true_cds = _make_clean_cds(120)
    orig_def = true_cds[:48] + ("N" * (len(true_cds) - 48))

    # Build a 75%-identity paralog across [48..360) by mutating every 3rd base (keeping frame intact)
    alt_map = {"A": "G", "G": "A", "C": "T", "T": "C"}
    wave1_paralog = list(true_cds)
    for i in range(48, len(true_cds) - 3):
        if i % 3 == 2:
            wave1_paralog[i] = alt_map[wave1_paralog[i]]
    wave1_seq = "".join(wave1_paralog)

    acc = CodonConsensusAccumulator(orig_def)
    # Wave 1 filled with paralog
    acc.update_scaffold(wave1_seq)
    acc.ingest_hits([_mk_hit("SRR_W1_1", 20.0, wave1_seq, tier="rescued_guide_only")])
    # Wave 2 upgraded scaffold to true full-length ortholog -> 0 paralog bases may survive
    acc.update_scaffold(true_cds)
    acc.ingest_hits([_mk_hit("SRR_W2_1", 120.0, true_cds, tier="rescued_guide_only")])

    res = acc.polish_and_summarize(polish_enabled=True, fallback_run_acc="SRR_W2")
    assert res.polished_seq == true_cds
    assert res.support_rle.startswith("N16")
    assert parse_support_rle(res.support_rle)[0] == ("N", 16)
    assert sum(c for _, c in parse_support_rle(res.support_rle)) == 120


def test_native_block_projection_rejects_frameshift_tail_and_repeat_duplication():
    from focaloop.backfillloop.consensus import _restore_and_mask_native_dna

    true_cds = _make_clean_cds(120)
    # Case A (NKX6-1 / KCNQ1): -2 bp frameshift deletion at nt 120 shifts tail onto d=+2 (d % 3 != 0)
    fs_def = true_cds[:120] + "NNNN" + true_cds[122:]  # length 362, tail shifted +2
    restored_a, mask_a = _restore_and_mask_native_dna(fs_def, true_cds, restore_bases=True)
    assert restored_a == true_cds
    assert all(mask_a[:120])
    assert not any(mask_a[120:])  # ZERO extrapolation across frameshift scar!

    # Case B (DEAF1 / ZNF622): 18-bp repeat deletion inside orig_def -> distinct diagonals d=0 and d=+18
    rep_def = true_cds[:120] + true_cds[138:]
    # Mutate 1 native base at nt 30 in scaffold to prove genuine colinear host base IS restored
    scaf_b = true_cds[:30] + "G" + true_cds[31:]
    restored_b, mask_b = _restore_and_mask_native_dna(rep_def, scaf_b, restore_bases=True)
    assert len(restored_b) == len(true_cds)
    assert restored_b[30] == true_cds[30]   # host DNA restored inside colinear d=0 block
    assert restored_b[120:] == true_cds[120:]  # zero tandem duplication or shift
    assert all(mask_b[:120])
    assert not any(mask_b[120:138])         # deleted span stays unlocked
    assert all(mask_b[138:])                # colinear mod-3 downstream block stays locked

