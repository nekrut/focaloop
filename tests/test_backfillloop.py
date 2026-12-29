"""Unit, adversarial security, and mock-SQUINT end-to-end tests for Focaloop BackfillLoop."""

from __future__ import annotations

import json
import os
import random
import shutil
import stat
import sys
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from focaloop.archive import pack_state
from focaloop.backfillloop import (
    CodonConsensusAccumulator,
    GoodTuringBackfillJudge,
    TissueBioProjectBandit,
    classify_sex,
    classify_tissue_bucket,
    discover_species_logan_pool,
    parse_support_rle,
    run_backfillloop,
)
from focaloop.backfillloop.consensus import _restore_and_mask_native_dna, extract_run_accession
from focaloop.backfillloop.runner import (
    _download_run_to_tmp,
    _is_target_unsettled,
    _resolve_tmp_base,
    _sanitize_assembly_prefix,
    write_indexed_subset,
    write_zst_text,
)
from focaloop.backfillloop.scheduler import _fetch_ena_rows, _sanitize_ena_binomial, _select_diverse_pool
from focaloop.backfillloop.state_ops import _read_patched_fa_zst
from focaloop.cli import main as cli_main
from focaloop.ops import run_query
from focaloop.state import FocaloopStateStore


def _resolve_squint_bin() -> str | None:
    env_bin = os.environ.get("SQUINT_BIN", "").strip()
    if env_bin and (Path(env_bin).is_file() or shutil.which(env_bin)):
        return env_bin
    on_path = shutil.which("squint")
    if on_path:
        return on_path
    return None


def _make_clean_cds(n_codons: int = 120) -> str:
    codons = ["ATG", "GCT", "AAG", "CTC", "TTC", "GAG", "GTG", "ACC", "GAC", "CCG"]
    return "".join(codons[i % len(codons)] for i in range(n_codons - 1)) + "TAA"


def _make_nonperiodic_cds(n_codons: int = 120, seed: int = 42) -> str:
    """Build a realistic non-periodic sense CDS with unique 15-mers and zero internal stops."""
    sense = [
        a + b + c
        for a in "ACGT"
        for b in "ACGT"
        for c in "ACGT"
        if (a + b + c) not in {"TAA", "TAG", "TGA"}
    ]
    rng = random.Random(seed)
    return "ATG" + "".join(rng.choice(sense) for _ in range(n_codons - 2)) + "TAA"


def _mk_hit(query_id: str, ka: float, seq: str, tier: str = "rescued_anchored") -> dict:
    return {
        "query_id": query_id,
        "ka": ka,
        "tier": tier,
        "mdl_margin_nats": 50.0,
        "orf": {"seq_nt": seq, "internal_stops": 0, "len_nt": len(seq)},
    }


def _make_mock_squint(tmp_path: Path, *, mode: str = "normal") -> Path:
    """Create an executable Python mock `squint` v0.2.5 script for CI-safe E2E testing."""
    script = tmp_path / f"mock_squint_{mode}.py"
    body = f"""#!{sys.executable}
import json
import sys
from pathlib import Path

MODE = {mode!r}

def read_fa(p):
    seqs = {{}}
    hdr = None
    buf = []
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        if ln.startswith(">"):
            if hdr is not None:
                seqs[hdr] = "".join(buf).upper()
            hdr = ln[1:].strip()
            buf = []
        else:
            buf.append(ln.strip())
    if hdr is not None:
        seqs[hdr] = "".join(buf).upper()
    return seqs

args = sys.argv[1:]
if not args or args[0] == "-V":
    print("squint 0.2.5-mock")
    sys.exit(0)

sub = args[0]
if sub == "search" and "--help" in args:
    print("Usage: squint search --native-targets --polish-consensus --min-ka-unanchored")
    sys.exit(0)

if sub == "index":
    if MODE == "index_fail":
        sys.stderr.write("mock index failure: bad fasta header\\n")
        sys.exit(2)
    out = args[args.index("-o") + 1]
    Path(out).write_text("MOCK_SQI\\n", encoding="utf-8")
    sys.exit(0)

if sub == "fingerprint":
    out = args[args.index("-o") + 1]
    qpath = args[args.index("--query") + 1]
    txt = Path(qpath).read_text(encoding="utf-8")
    if "MISLABELED" in txt:
        qc = {{"verdict": "QUARANTINE_MISLABELED", "contamination_ratio": 0.91}}
    else:
        qc = {{"verdict": "PASS", "contamination_ratio": 0.001, "target_tight_hits": 25}}
    Path(out).write_text(json.dumps(qc), encoding="utf-8")
    sys.exit(0)

if sub == "search":
    qpath = Path(args[2])
    splice_fa = Path(args[args.index("--splice-targets") + 1])
    out_patched = Path(args[args.index("--out-patched") + 1])
    out_tsv = Path(args[args.index("-o") + 1])
    out_jsonl = Path(args[args.index("-j") + 1])
    out_fs = Path(args[args.index("--out-frameshifts") + 1]) if "--out-frameshifts" in args else None

    qtext = qpath.read_text(encoding="utf-8")
    if "TRIGGER_SEARCH_ERROR" in qtext:
        sys.stderr.write("corrupt zstd frame in mock wave\\n")
        sys.exit(3)

    cur_seqs = {{k.split()[0]: v for k, v in read_fa(splice_fa).items()}}
    q_recs = read_fa(qpath)
    patched = dict(cur_seqs)
    hits = []
    fs_recs = []

    for full_hdr, seq in q_recs.items():
        parts = full_hdr.split()
        qid = parts[0]
        kv = dict(tok.split("=", 1) for tok in parts[1:] if "=" in tok)
        gid = kv.get("gene", "G1")
        ka = float(kv.get("ka", "20.0"))
        mdl = float(kv.get("mdl", "250.0"))
        tier = kv.get("tier", "rescued_anchored")
        if kv.get("fs_verdict"):
            fs_recs.append({{
                "gene_id": gid,
                "locus_nt_pos": int(kv.get("fs_pos", "60")),
                "verdict": kv["fs_verdict"],
            }})
            continue
        if kv.get("emit_patched", "1") == "1":
            patched[gid] = seq
        hits.append({{
            "query_id": qid,
            "target_id": gid,
            "tier": tier,
            "mdl_gain_nats": mdl,
            "mdl_margin_nats": 50.0,
            "est_t_primary": 0.01,
            "ka": ka,
            "ortho_q": 60,
            "self_anchor": {{"compared_nt": 240, "identity": 1.0, "n_bases_filled": 60}},
            "orf": {{"seq_nt": seq, "internal_stops": 0, "len_nt": len(seq)}},
        }})

    with open(out_patched, "w", encoding="utf-8") as fh:
        for gid in sorted(patched):
            fh.write(f">{{gid}}\\n{{patched[gid]}}\\n")
    out_tsv.write_text("query_id\\ttarget_id\\n", encoding="utf-8")
    # Include a blank line to exercise blank-line JSONL guard (M6)
    with open(out_jsonl, "w", encoding="utf-8") as fh:
        fh.write("\\n")
        for h in hits:
            fh.write(json.dumps(h) + "\\n")
        fh.write("   \\n")
    if out_fs is not None:
        with open(out_fs, "w", encoding="utf-8") as fh:
            fh.write("\\n")
            for fr in fs_recs:
                fh.write(json.dumps(fr) + "\\n")
    sys.exit(0)

sys.exit(1)
"""
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


# ---------------------------------------------------------------------------
# M2: Tissue & sex classification + deterministic scheduling
# ---------------------------------------------------------------------------

def test_tissue_and_sex_classification():
    assert classify_tissue_bucket("Testis", "Adult male gonad") == "gonad_reproductive"
    assert classify_sex("", "Adult testis RNA-seq") == "male"
    assert classify_sex("", "epididymis RNA-seq") == "male"
    assert classify_tissue_bucket("", "Placenta trophoblast day 14") == "placenta_embryo"
    # Fetal placental tissue can be XY -> must NOT be forced to "female"
    assert classify_sex("", "Placenta RNA-seq") == "unknown"
    assert classify_tissue_bucket("WBC", "Elephas maximus indicus WBC RNAseq") == "immune_blood"
    assert classify_sex("male", "") == "male"
    assert classify_tissue_bucket("", "Liver biopsy") == "viscera_metabolic"
    assert classify_tissue_bucket("", "Cerebral cortex") == "neural_brain"
    assert classify_tissue_bucket("", "Dermal fibroblast") == "structural_cell"
    assert classify_tissue_bucket("", "unknown sample") == "unspecified"

    # All 18 previously broken truncated-stem tissue terms must classify accurately
    expected_18 = {
        "cerebellum": "neural_brain",
        "hippocampus": "neural_brain",
        "hypothalamus": "neural_brain",
        "amygdala": "neural_brain",
        "olfactory": "neural_brain",
        "hepatocyte": "viscera_metabolic",
        "pancreas": "viscera_metabolic",
        "pulmonary": "viscera_metabolic",
        "ventricle": "viscera_metabolic",
        "intestinal": "viscera_metabolic",
        "epididymis": "gonad_reproductive",
        "endometrium": "gonad_reproductive",
        "neonatal": "placenta_embryo",
        "leukocyte": "immune_blood",
        "lymphocyte": "immune_blood",
        "macrophage": "immune_blood",
        "epidermis": "structural_cell",
        "chondrocyte": "structural_cell",
    }
    for term, bucket in expected_18.items():
        assert classify_tissue_bucket("", f"Adult {term} RNA-seq") == bucket, term

    # Short tokens must NOT false-match unrelated words
    for non_match in ("early stage", "fatal condition", "colony sample", "final run", "detail check", "lipidomics", "temporal"):
        assert classify_tissue_bucket("", non_match) == "unspecified", non_match


def test_bandit_penalizes_quarantined_bioproject_and_deterministic_ties():
    runs = [
        {"acc": "SRR1", "study_accession": "PRJ1", "tissue_bucket": "immune_blood", "sex": "female", "logan_bytes": 50_000_000, "is_seed": True},
        {"acc": "SRR2", "study_accession": "PRJ1", "tissue_bucket": "neural_brain", "sex": "female", "logan_bytes": 50_000_000, "is_seed": False},
        {"acc": "SRR3", "study_accession": "PRJ2", "tissue_bucket": "gonad_reproductive", "sex": "male", "logan_bytes": 50_000_000, "is_seed": False},
        {"acc": "SRR4", "study_accession": "PRJ3", "tissue_bucket": "immune_blood", "sex": "female", "logan_bytes": 50_000_000, "is_seed": False},
    ]
    b = TissueBioProjectBandit(runs)
    first = b.select_next_run()
    assert first is not None and first["acc"] == "SRR3"
    b.record_outcome(runs[0], "QUARANTINE_CONTAMINATED")
    nxt = b.select_next_run()
    assert nxt is not None and nxt["acc"] == "SRR3"
    b.record_outcome(nxt, "PASS")
    after = b.select_next_run()
    assert after is not None and after["acc"] == "SRR4"

    # Deterministic tie-breaking independent of input ordering
    tied = [
        {"acc": f"SRR00{i}", "study_accession": "", "tissue_bucket": "unspecified", "sex": "unknown", "logan_bytes": 50_000_000, "is_seed": False}
        for i in (3, 1, 2)
    ]
    b_a = TissueBioProjectBandit(tied)
    b_b = TissueBioProjectBandit(list(reversed(tied)))
    assert b_a.select_next_run()["acc"] == b_b.select_next_run()["acc"] == "SRR001"
    pool_a = [r["acc"] for r in _select_diverse_pool(tied, max_candidates=2)]
    pool_b = [r["acc"] for r in _select_diverse_pool(list(reversed(tied)), max_candidates=2)]
    assert pool_a == pool_b


# ---------------------------------------------------------------------------
# M1: Good-Turing judge stopping guards, UCB clamp, non-N targets
# ---------------------------------------------------------------------------

def test_good_turing_judge_early_stop_expansion_and_guards():
    j = GoodTuringBackfillJudge(min_pass_waves=3, max_pass_waves=8, patience=2, adaptive_stop=True)
    ev0 = j.record_non_pass(remaining_candidates=5)
    assert not ev0.stop and j.pass_waves == 0
    assert 0.0 <= ev0.good_turing_ucb <= 1.0

    ev1 = j.record_pass_wave({"G1", "G2", "G3"}, delta_new_genes=3, delta_net_gain_nt=900, wave_compressed_bytes=20_000_000, remaining_candidates=5)
    assert not ev1.stop and 0.0 <= ev1.good_turing_ucb <= 1.0
    ev2 = j.record_pass_wave({"G1", "G2", "G3", "G4"}, delta_new_genes=1, delta_net_gain_nt=300, wave_compressed_bytes=20_000_000, remaining_candidates=4)
    assert not ev2.stop and 0.0 <= ev2.good_turing_ucb <= 1.0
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

    # M1a: min_pass_waves MUST be respected even when unsettled_targets == 0 on Wave 1
    j3 = GoodTuringBackfillJudge(min_pass_waves=3, max_pass_waves=6, patience=2, adaptive_stop=True)
    e_w1 = j3.record_pass_wave({"G1"}, delta_new_genes=1, delta_net_gain_nt=60, wave_compressed_bytes=10_000_000, remaining_candidates=5, unsettled_targets=0)
    assert not e_w1.stop
    e_w2 = j3.record_pass_wave({"G1"}, delta_new_genes=0, delta_net_gain_nt=0, wave_compressed_bytes=10_000_000, remaining_candidates=4, unsettled_targets=0)
    assert not e_w2.stop
    e_w3 = j3.record_pass_wave({"G1"}, delta_new_genes=0, delta_net_gain_nt=0, wave_compressed_bytes=10_000_000, remaining_candidates=3, unsettled_targets=0)
    assert e_w3.stop and e_w3.reason == "all_targets_settled"

    # M1b: adaptive_stop=False MUST NOT stop early on all_targets_settled or plateau
    j4 = GoodTuringBackfillJudge(min_pass_waves=2, max_pass_waves=4, patience=1, adaptive_stop=False)
    for w in range(3):
        ev = j4.record_pass_wave({"G1"}, delta_new_genes=0, delta_net_gain_nt=0, wave_compressed_bytes=10_000_000, remaining_candidates=5, unsettled_targets=0)
        assert not ev.stop
    ev_last = j4.record_pass_wave({"G1"}, delta_new_genes=0, delta_net_gain_nt=0, wave_compressed_bytes=10_000_000, remaining_candidates=5, unsettled_targets=0)
    assert ev_last.stop and ev_last.reason == "max_pass_waves"

    # M1c: 0 patched genes plateau reports "no_patches_plateau", never "converged_good_turing"
    j5 = GoodTuringBackfillJudge(min_pass_waves=2, max_pass_waves=8, patience=2, adaptive_stop=True)
    for _ in range(2):
        assert not j5.record_pass_wave(set(), 0, 0, 10_000_000, remaining_candidates=5, unsettled_targets=2).stop
    ev_np = j5.record_pass_wave(set(), 0, 0, 10_000_000, remaining_candidates=5, unsettled_targets=2)
    assert ev_np.stop and ev_np.reason == "no_patches_plateau"

    # M1d: Non-N defects (TRUNCATED, MISSING_EXON, FRAMESHIFT, INTERNAL_STOP) count as unsettled until patched
    clean = _make_clean_cds(60)
    for dtype in ("TRUNCATED", "MISSING_EXON", "FRAMESHIFT", "INTERNAL_STOP"):
        assert _is_target_unsettled("G1", {"defect_type": dtype}, clean, set()) is True
        assert _is_target_unsettled("G1", {"defect_type": dtype}, clean, {"G1"}) is False
    assert _is_target_unsettled("G1", {"defect_type": "INTACT"}, clean, set()) is False


# ---------------------------------------------------------------------------
# B4: Real Logan integer contig IDs (>0, >1, >2) & authoritative run_acc
# ---------------------------------------------------------------------------

def test_extract_run_accession_and_real_logan_integer_contig_ids():
    assert extract_run_accession("SRR123456_0", fallback="ERR999") == "SRR123456"
    assert extract_run_accession("ERR999_contig_1", fallback="SRR111") == "ERR999"
    assert extract_run_accession("DRR00042.3", fallback="SRR111") == "DRR00042"
    # Plain integer Logan contig IDs and non-INSDC IDs MUST return fallback
    assert extract_run_accession("0", fallback="SRR123456") == "SRR123456"
    assert extract_run_accession("1", fallback="SRR123456") == "SRR123456"
    assert extract_run_accession("2", fallback="SRR123456") == "SRR123456"
    assert extract_run_accession("contig_42", fallback="ERR777") == "ERR777"
    assert extract_run_accession("0", fallback="") == "UNKNOWN"

    true_cds = _make_nonperiodic_cds(120, seed=11)
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]

    # 3 integer contigs (>0, >1, >2) from ONE run MUST count as 1 run (zero M codes!)
    acc = CodonConsensusAccumulator(orig_def)
    acc.update_scaffold(true_cds)
    acc.ingest_hits(
        [_mk_hit("0", 12.0, true_cds), _mk_hit("1", 15.0, true_cds), _mk_hit("2", 18.0, true_cds)],
        run_acc="SRR100001",
    )
    r1 = acc.polish_and_summarize(polish_enabled=True)
    assert r1.n_corroborating_runs == 1
    assert r1.n_corroborating_contigs == 3
    assert r1.multi_run_covered_nt == 0
    assert "M" not in r1.support_rle

    # Second run ALSO having integer contigs (>0, >1, >2) MUST NOT collide on (run_acc, query_id)
    acc.ingest_hits(
        [_mk_hit("0", 22.0, true_cds), _mk_hit("1", 25.0, true_cds), _mk_hit("2", 30.0, true_cds)],
        run_acc="SRR100002",
    )
    r2 = acc.polish_and_summarize(polish_enabled=True)
    assert r2.n_corroborating_runs == 2
    assert r2.n_corroborating_contigs == 6
    assert r2.multi_run_frac == 1.0
    assert r2.support_rle == "N40M20N60"


# ---------------------------------------------------------------------------
# M3: Consensus native edge locking (<15 bp), strict 96%, gap flanks, stops, Case B
# ---------------------------------------------------------------------------

def test_native_edge_locking_strict_96_gap_flanks_and_stop_baseline():
    # Non-periodic CDS with SNPs within <15 bp of CDS start, N-gap boundaries, and CDS end
    true_cds = _make_nonperiodic_cds(120, seed=7)
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]

    mut = list(true_cds)
    flip = {"A": "C", "C": "A", "G": "T", "T": "G"}
    # Mutate bases at pos 3 (near CDS start), pos 117 (near left N-gap edge),
    # pos 183 (near right N-gap edge), pos 354 (near CDS end)
    for pos in (3, 117, 183, 354):
        mut[pos] = flip[mut[pos]]
    scaf = "".join(mut)

    # Also test lowercase defensive handling
    restored, mask = _restore_and_mask_native_dna(orig_def.lower(), scaf.lower(), restore_bases=True)
    assert restored == true_cds
    assert all(mask[:120])
    assert not any(mask[120:180])
    assert all(mask[180:])

    # Strict >= 96% identity: 18-bp block with 1 mismatch (17/18 = 94.4% < 96%) MUST be rejected
    short_orig = true_cds[:18]
    short_scaf = true_cds[:17] + flip[true_cds[17]]
    _, short_mask = _restore_and_mask_native_dna(short_orig, short_scaf, restore_bases=True, kmer_size=15, min_block_nt=18)
    assert not any(short_mask)

    # Flanking native blocks around a scaffold N or dense mismatch cluster MUST BOTH be preserved
    scaf_n = true_cds[:90] + ("N" * 9) + true_cds[99:]
    _, mask_n = _restore_and_mask_native_dna(true_cds, scaf_n, restore_bases=True)
    assert all(mask_n[:90])
    assert not any(mask_n[90:99])
    assert all(mask_n[99:])

    scaf_mm = list(true_cds)
    for p in range(90, 102):
        scaf_mm[p] = flip[scaf_mm[p]]
    _, mask_mm = _restore_and_mask_native_dna(true_cds, "".join(scaf_mm), restore_bases=True)
    assert all(mask_mm[:90])
    assert all(mask_mm[102:])

    # Stop-codon baseline updates after block 1 reduces stops so block 2 cannot re-introduce a stop
    # Construct two native segments separated by N*30:
    #   seg1 [0..120): scaffold has TAA at codon 10, orig has sense -> restoring seg1 lowers stops 1 -> 0
    #   seg2 [150..270): orig has TAA at codon 60, scaffold has sense -> MUST be rolled back since 1 > cur_stops(0)!
    base_cds = _make_nonperiodic_cds(90, seed=19)
    seg1_orig = base_cds[:120]
    seg2_orig = base_cds[150:180] + "TAA" + base_cds[183:270]
    orig_two = seg1_orig + ("N" * 30) + seg2_orig
    scaf_two = base_cds[:30] + "TAA" + base_cds[33:270]
    # Make seg1 slightly longer so it is applied first (120 > 117)
    orig_two = base_cds[:123] + ("N" * 30) + base_cds[153:180] + "TAA" + base_cds[183:270]
    rest_two, _ = _restore_and_mask_native_dna(orig_two, scaf_two, restore_bases=True)
    assert rest_two[30:33] == base_cds[30:33]  # seg1 restored (stops 1 -> 0)
    assert rest_two[180:183] != "TAA"          # seg2 rolled back (would increase stops 0 -> 1)


def test_case_b_single_deep_contig_when_cur_cod_absent():
    true_cds = _make_nonperiodic_cds(120, seed=29)
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]
    # Introduce 1-nt error at codon 50 (nt 150..153) on scaffold, and supply ONLY a single deep contig (ka=40)
    alt = {"A": "C", "C": "A", "G": "T", "T": "G"}
    err_scaf = true_cds[:152] + alt[true_cds[152]] + true_cds[153:]
    acc = CodonConsensusAccumulator(orig_def)
    acc.update_scaffold(err_scaf)
    acc.ingest_hits([_mk_hit("0", 40.0, true_cds)], run_acc="SRR700001")
    res = acc.polish_and_summarize(polish_enabled=True)
    assert res.polished_seq == true_cds
    assert res.n_polished_nt == 1


def test_k15_repeated_positions_and_case_a_deterministic_tie_break():
    # Build CDS where codons 5..14 (30 nt) repeat identically at codons 65..74 (nt 195..225)
    base = _make_nonperiodic_cds(120, seed=55)
    rep_block = base[15:45]
    cds = base[:195] + rep_block + base[225:]
    orig_def = cds[:180] + ("N" * 60) + cds[240:]  # gap spans codons 60..79 (contains 2nd copy!)
    # Partial contig covers codons 50..85 (overlapping 2nd copy + unique flanking codons)
    partial = cds[150:255]
    # Introduce 1-nt error inside gap at nt 228 (codon 76, just after repeat)
    alt = {"A": "C", "C": "A", "G": "T", "T": "G"}
    err_scaf = cds[:228] + alt[cds[228]] + cds[229:]

    acc = CodonConsensusAccumulator(orig_def)
    acc.update_scaffold(err_scaf)
    acc.ingest_hits([_mk_hit("0", 20.0, partial)], run_acc="SRR810001")
    acc.ingest_hits([_mk_hit("0", 25.0, partial)], run_acc="SRR810002")
    res = acc.polish_and_summarize(polish_enabled=True)
    assert res.polished_seq == cds
    assert res.n_corroborating_runs == 2
    assert res.n_polished_nt == 1

    # Case A deterministic tie-break when two non-scaffold codons tie at identical weight
    true2 = _make_nonperiodic_cds(120, seed=77)
    orig2 = true2[:120] + ("N" * 60) + true2[180:]
    # Scaffold has AAA, run 1 votes CCC (ka=20), run 2 votes GGG (ka=20) -> deterministic choice regardless of order
    scaf_tie = true2[:150] + "AAA" + true2[153:]
    c_seq = true2[:150] + "CCC" + true2[153:]
    g_seq = true2[:150] + "GGG" + true2[153:]
    a1 = CodonConsensusAccumulator(orig2)
    a1.update_scaffold(scaf_tie)
    a1.ingest_hits([_mk_hit("0", 20.0, c_seq)], run_acc="SRR1")
    a1.ingest_hits([_mk_hit("0", 20.0, g_seq)], run_acc="SRR2")
    a2 = CodonConsensusAccumulator(orig2)
    a2.update_scaffold(scaf_tie)
    a2.ingest_hits([_mk_hit("0", 20.0, g_seq)], run_acc="SRR2")
    a2.ingest_hits([_mk_hit("0", 20.0, c_seq)], run_acc="SRR1")
    assert a1.polish_and_summarize(True).polished_seq == a2.polish_and_summarize(True).polished_seq


def test_b2_download_http_streaming_retry_stub_and_cli_local_path_flag(tmp_path: Path):
    dest = tmp_path / "run.contigs.fa.zst"
    url = "https://s3.amazonaws.com/logan-pub/c/SRR123456/SRR123456.contigs.fa.zst"

    class _StreamResp:
        def __init__(self, code: int, chunks: list[bytes]):
            self.status_code = code
            self._chunks = chunks
            self.headers = {}

        def iter_content(self, chunk_size: int = 1 << 20):
            yield from self._chunks

        def close(self):
            pass

    # 503 followed by 200 streaming chunks succeeds cleanly
    seq_resps = [_StreamResp(503, []), _StreamResp(200, [b"A" * 80, b"B" * 80])]

    class _MockSess:
        def get(self, u, **kw):
            return seq_resps.pop(0)

    with (
        mock.patch("focaloop.backfillloop.runner._ipv4_session", return_value=_MockSess()),
        mock.patch("focaloop.backfillloop.runner.time.sleep") as m_sleep,
    ):
        ok, nbytes, err = _download_run_to_tmp({"acc": "SRR123456", "logan_url": url}, dest)
    assert ok and nbytes == 160 and err == ""
    assert m_sleep.call_count == 1

    # Stub .zst archive (<=100 bytes) is rejected cleanly
    stub_resps = [_StreamResp(200, [b"\x28\xb5\x2f\xfd" + b"0" * 40])]

    class _StubSess:
        def get(self, u, **kw):
            return stub_resps.pop(0)

    dest_stub = tmp_path / "stub.contigs.fa.zst"
    with mock.patch("focaloop.backfillloop.runner._ipv4_session", return_value=_StubSess()):
        ok2, nbytes2, err2 = _download_run_to_tmp({"acc": "SRR123456", "logan_url": url}, dest_stub)
    assert not ok2 and nbytes2 == 0 and "stub" in err2 and not dest_stub.exists()

    # CLI `focaloop backfillloop` rejects local_path unless --allow-local-manifest-paths is passed
    mock_sq = _make_mock_squint(tmp_path)
    cds = _make_nonperiodic_cds(120, seed=88)
    tgt = tmp_path / "cli_t.fa"
    dfn = tmp_path / "cli_d.fa"
    qfa = tmp_path / "cli_q.fa"
    rjson = tmp_path / "cli_runs.json"
    tgt.write_text(f">G1\n{cds}\n", encoding="utf-8")
    dfn.write_text(f">G1\n{cds[:120] + 'N' * 60 + cds[180:]}\n", encoding="utf-8")
    qfa.write_text(f">0 gene=G1 ka=20 mdl=250\n{cds}\n", encoding="utf-8")
    rjson.write_text(json.dumps([{"acc": "SRR555001", "local_path": str(qfa)}]), encoding="utf-8")

    rc_deny = cli_main([
        "backfillloop",
        "--assembly", "CLI1",
        "--order", "Primates",
        "--targets-fa", str(tgt),
        "--defective-fa", str(dfn),
        "--runs-json", str(rjson),
        "--no-ena",
        "--squint-bin", str(mock_sq),
        "--state-dir", str(tmp_path / "st_deny"),
    ])
    assert rc_deny != 0

    rc_allow = cli_main([
        "backfillloop",
        "--assembly", "CLI1",
        "--order", "Primates",
        "--targets-fa", str(tgt),
        "--defective-fa", str(dfn),
        "--runs-json", str(rjson),
        "--allow-local-manifest-paths",
        "--no-ena",
        "--squint-bin", str(mock_sq),
        "--state-dir", str(tmp_path / "st_allow"),
    ])
    assert rc_allow == 0


# ---------------------------------------------------------------------------
# Existing consensus invariant tests (updated with realistic INSDC run IDs)
# ---------------------------------------------------------------------------

def test_cross_wave_consensus_and_unitig_multiplicity_resistance():
    true_cds = _make_clean_cds(120)
    assert true_cds[150:153] == "ATG"
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]

    err_cds = true_cds[:152] + "C" + true_cds[153:]
    acc = CodonConsensusAccumulator(orig_def)
    acc.update_scaffold(err_cds)
    acc.ingest_hits([_mk_hit(f"SRR900001_{i}", 5.5, err_cds) for i in range(5)])
    acc.ingest_hits([_mk_hit("SRR900002_1", 20.0, true_cds)])
    acc.ingest_hits([_mk_hit("SRR900003_1", 25.0, true_cds)])

    res = acc.polish_and_summarize(polish_enabled=True)
    assert res.polished_seq == true_cds
    assert res.n_polished_nt == 1
    assert res.n_corroborating_runs == 3
    assert res.multi_run_frac == 1.0
    assert res.support_rle == "N40M20N60"


def test_intra_run_high_ka_partial_polishes_and_native_dna_immutable():
    true_cds = _make_clean_cds(120)
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]
    assert true_cds[30] == "A"
    err_bridge = true_cds[:152] + "C" + true_cds[153:]
    high_ka_partial = true_cds[90:210]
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
    assert res.polished_seq[150:153] == "ATG"
    assert res.polished_seq[30] == "A"
    assert res.n_polished_nt == 1
    assert res.support_rle.startswith("N40")


def test_codon_triplet_voting_never_synthesizes_tag_stop():
    true_cds = _make_clean_cds(120)
    orig_def = true_cds[:120] + ("N" * 60) + true_cds[180:]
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
    with pytest.raises(ValueError):
        parse_support_rle("110")
    with pytest.raises(ValueError):
        parse_support_rle("N40X5")
    assert parse_support_rle("N30M15L5N30") == [("N", 30), ("M", 15), ("L", 5), ("N", 30)]


def test_multiwave_kif5c_paralog_upgrade_never_retains_wave1_rna():
    true_cds = _make_clean_cds(120)
    orig_def = true_cds[:48] + ("N" * (len(true_cds) - 48))

    alt_map = {"A": "G", "G": "A", "C": "T", "T": "C"}
    wave1_paralog = list(true_cds)
    for i in range(48, len(true_cds) - 3):
        if i % 3 == 2:
            wave1_paralog[i] = alt_map[wave1_paralog[i]]
    wave1_seq = "".join(wave1_paralog)

    acc = CodonConsensusAccumulator(orig_def)
    acc.update_scaffold(wave1_seq)
    acc.ingest_hits([_mk_hit("SRR1_1", 20.0, wave1_seq, tier="rescued_guide_only")])
    acc.update_scaffold(true_cds)
    acc.ingest_hits([_mk_hit("SRR2_1", 120.0, true_cds, tier="rescued_guide_only")])

    res = acc.polish_and_summarize(polish_enabled=True, fallback_run_acc="SRR2")
    assert res.polished_seq == true_cds
    assert res.support_rle.startswith("N16")
    assert parse_support_rle(res.support_rle)[0] == ("N", 16)
    assert sum(c for _, c in parse_support_rle(res.support_rle)) == 120


def test_native_block_projection_rejects_frameshift_tail_and_repeat_duplication():
    true_cds = _make_clean_cds(120)
    fs_def = true_cds[:120] + "NNNN" + true_cds[122:]
    restored_a, mask_a = _restore_and_mask_native_dna(fs_def, true_cds, restore_bases=True)
    assert restored_a == true_cds
    assert all(mask_a[:120])
    assert not any(mask_a[120:])

    rep_def = true_cds[:120] + true_cds[138:]
    scaf_b = true_cds[:30] + "G" + true_cds[31:]
    restored_b, mask_b = _restore_and_mask_native_dna(rep_def, scaf_b, restore_bases=True)
    assert len(restored_b) == len(true_cds)
    assert restored_b[30] == true_cds[30]
    assert restored_b[120:] == true_cds[120:]
    assert all(mask_b[:120])
    assert not any(mask_b[120:138])
    assert all(mask_b[138:])


# ---------------------------------------------------------------------------
# B1, B2, B3: Fail-fast missing squint, SSRF / file:// / sensitive local paths, traversal
# ---------------------------------------------------------------------------

def test_b1_fail_fast_missing_squint_before_network(tmp_path: Path):
    tgt = tmp_path / "targets.fa"
    dfn = tmp_path / "def.fa"
    tgt.write_text(">G1\n" + _make_clean_cds(60) + "\n", encoding="utf-8")
    dfn.write_text(">G1\n" + _make_clean_cds(60) + "\n", encoding="utf-8")

    with mock.patch("focaloop.backfillloop.runner.discover_species_logan_pool") as mock_disc:
        with pytest.raises(RuntimeError, match="squint"):
            run_backfillloop(
                assembly="SYN1",
                order="Primates",
                targets_fa=tgt,
                defective_fa=dfn,
                state_dir=tmp_path / "state",
                scientific_name="Homo sapiens",
                enable_ena=True,
                squint_bin="/nonexistent/path/to/squint_missing",
            )
        mock_disc.assert_not_called()


def test_b2_ssrf_file_uri_curl_flag_and_local_path_gating(tmp_path: Path):
    dest = tmp_path / "out.fa"
    sample_fa = tmp_path / "ok.fa"
    sample_fa.write_text(">0\n" + ("ATG" * 40) + "\n", encoding="utf-8")

    # Local path MUST be rejected when allow_local_manifest_paths=False
    with pytest.raises(ValueError, match="local_path"):
        _download_run_to_tmp({"acc": "SRR123456", "local_path": str(sample_fa)}, dest, allow_local_manifest_paths=False)

    # Sensitive paths MUST be rejected even when allow_local_manifest_paths=True (including symlinks)
    sym_etc = tmp_path / "innocent_link.fa"
    sym_etc.symlink_to("/etc/passwd")
    for bad_local in ("/etc/passwd", "/proc/self/environ", "/sys/kernel/hostname", "/root/.bashrc", "~/.ssh/id_rsa", "file:///etc/passwd", str(sym_etc)):
        with pytest.raises(ValueError):
            _download_run_to_tmp({"acc": "SRR123456", "local_path": bad_local}, dest, allow_local_manifest_paths=True)

    # SSRF / file:// / metadata / loopback / private / non-allowlisted / option-injection URLs blocked
    for bad_url in (
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://127.0.0.1:8080/secret.fa",
        "http://10.0.0.1/internal.fa",
        "https://evil-exfil.example.org/run.fa.zst",
        "--config=/etc/passwd",
        "ftp://ftp.sra.ebi.ac.uk/vol1/run.fa.zst",
    ):
        with pytest.raises(ValueError):
            _download_run_to_tmp({"acc": "SRR123456", "logan_url": bad_url}, dest, allow_local_manifest_paths=False)

    # Redirect from public archive domain to cloud metadata IP MUST be blocked
    class _FakeRedirResp:
        status_code = 302
        headers = {"Location": "http://169.254.169.254/latest/meta-data/"}
        def close(self):
            pass

    class _FakeSess:
        def get(self, url, **kwargs):
            return _FakeRedirResp()

    with mock.patch("focaloop.backfillloop.runner._ipv4_session", return_value=_FakeSess()):
        with pytest.raises(ValueError):
            _download_run_to_tmp(
                {"acc": "SRR123456", "logan_url": "https://s3.amazonaws.com/logan-pub/c/SRR123456/SRR123456.contigs.fa.zst"},
                dest,
                allow_local_manifest_paths=False,
            )


def test_b3_path_traversal_assembly_sanitization_and_slurm_tmpdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_sq = _make_mock_squint(tmp_path)
    cds = _make_clean_cds(60)
    tgt = tmp_path / "targets.fa"
    dfn = tmp_path / "def.fa"
    q_fa = tmp_path / "q.fa"
    victim = tmp_path / "victim.fa"
    tgt.write_text(f">G1\n{cds}\n", encoding="utf-8")
    dfn.write_text(f">G1\n{cds[:60] + 'N' * 60 + cds[120:]}\n", encoding="utf-8")
    q_fa.write_text(f">0 gene=G1 ka=20\n{cds}\n", encoding="utf-8")
    victim.write_text("DO_NOT_DELETE\n", encoding="utf-8")

    # Path traversal in acc MUST raise ValueError and NEVER unlink victim
    for bad_acc in ("../victim", "../../etc/passwd", "a/b", "..", "bad\\acc"):
        with pytest.raises(ValueError, match="Invalid run accession"):
            run_backfillloop(
                assembly="SYN1",
                order="Primates",
                targets_fa=tgt,
                defective_fa=dfn,
                state_dir=tmp_path / "st_bad",
                runs=[{"acc": bad_acc, "local_path": str(q_fa)}],
                allow_local_manifest_paths=True,
                enable_ena=False,
                squint_bin=str(mock_sq),
            )
    assert victim.is_file() and victim.read_text(encoding="utf-8") == "DO_NOT_DELETE\n"

    # Assembly prefix sanitization and unmounted SLURM_TMPDIR fallback
    assert "/" not in _sanitize_assembly_prefix("../../evil/asm;name")
    assert ".." not in _sanitize_assembly_prefix("../../../etc")
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path / "does_not_exist_under_contain"))
    resolved_tmp = _resolve_tmp_base(None)
    assert Path(resolved_tmp).is_dir()


# ---------------------------------------------------------------------------
# B4, B5, B6, M1, M4, M5, M6: Full Mock-SQUINT Multi-Wave E2E + Warm Query
# ---------------------------------------------------------------------------

def test_mock_squint_e2e_multiwave_polish_good_turing_resilience_and_cli_query(tmp_path: Path):
    """Unconditional CI E2E test covering B4, B5, B6, M1, M4, M5, M6 without live squint binary."""
    mock_sq = _make_mock_squint(tmp_path, mode="normal")

    # G1: internal 60-nt N-gap; Wave 1 introduces 1-nt bridge error (ka=6),
    # Wave 2 fixes it via 1-nt polish (ka=30, same non-N length -> B5!),
    # Wave 3 corroborates with integer contig ID >0 (B4 + B6!)
    g1_true = _make_nonperiodic_cds(120, seed=101)
    g1_def = g1_true[:120] + ("N" * 60) + g1_true[180:]
    flip = {"A": "C", "C": "A", "G": "T", "T": "G"}
    g1_err = g1_true[:152] + flip[g1_true[152]] + g1_true[153:]

    # G2: 5' native anchor (48 nt) + N gap; Wave 1 fills with 75%-id paralog (guide_only, mdl=120),
    # Wave 2 upgrades same-length scaffold to true ortholog (rescued_anchored, mdl=450 -> B5!)
    g2_true = _make_nonperiodic_cds(120, seed=202)
    g2_def = g2_true[:48] + ("N" * (len(g2_true) - 48))
    g2_para = list(g2_true)
    for i in range(48, len(g2_true) - 3):
        if i % 3 == 2:
            g2_para[i] = flip[g2_para[i]]
    g2_paralog = "".join(g2_para)

    targets_fa = tmp_path / "targets.fa"
    def_fa = tmp_path / "defective.fa"
    targets_fa.write_text(f">G1\n{g1_true}\n>G2\n{g2_true}\n", encoding="utf-8")
    def_fa.write_text(f">G1\n{g1_def}\n>G2\n{g2_def}\n", encoding="utf-8")

    fs_in = tmp_path / "fs_in.jsonl"
    fs_in.write_text(json.dumps({"gene_id": "G1", "nt_pos": 60}) + "\n", encoding="utf-8")

    # Wave files using REAL Logan integer contig IDs (>0, >1, >2)
    w1_fa = tmp_path / "w1.fa"
    w1_fa.write_text(
        f">0 gene=G1 ka=6.0 mdl=200.0 tier=rescued_anchored\n{g1_err}\n"
        f">1 gene=G2 ka=15.0 mdl=120.0 tier=rescued_guide_only\n{g2_paralog}\n"
        f">2 gene=G1 fs_verdict=INTERNAL_STOP fs_pos=60\nATG\n",
        encoding="utf-8",
    )
    w_corrupt = tmp_path / "w_corrupt.fa"
    w_corrupt.write_text(">0 TRIGGER_SEARCH_ERROR\nATG\n", encoding="utf-8")
    w2_fa = tmp_path / "w2.fa"
    w2_fa.write_text(
        f">0 gene=G1 ka=30.0 mdl=260.0 tier=rescued_anchored\n{g1_true}\n"
        f">1 gene=G2 ka=45.0 mdl=450.0 tier=rescued_anchored\n{g2_true}\n",
        encoding="utf-8",
    )
    w3_fa = tmp_path / "w3.fa"
    w3_fa.write_text(
        f">0 gene=G1 ka=28.0 mdl=260.0 tier=rescued_anchored emit_patched=0\n{g1_true}\n"
        f">1 gene=G2 ka=40.0 mdl=450.0 tier=rescued_anchored emit_patched=0\n{g2_true}\n",
        encoding="utf-8",
    )

    runs = [
        {"acc": "SRR100001", "local_path": str(w1_fa), "study_accession": "PRJ1", "tissue_bucket": "neural_brain", "sex": "male", "logan_bytes": 50_000_000, "is_seed": True},
        {"acc": "SRR100002", "local_path": str(w_corrupt), "study_accession": "PRJ2", "tissue_bucket": "viscera_metabolic", "sex": "female", "logan_bytes": 50_000_000, "is_seed": False},
        {"acc": "SRR100003", "local_path": str(w2_fa), "study_accession": "PRJ3", "tissue_bucket": "immune_blood", "sex": "female", "logan_bytes": 50_000_000, "is_seed": False},
        {"acc": "SRR100004", "local_path": str(w3_fa), "study_accession": "PRJ4", "tissue_bucket": "gonad_reproductive", "sex": "female", "logan_bytes": 50_000_000, "is_seed": False},
    ]

    state_dir = tmp_path / "state"
    arc = tmp_path / "syn.backfill.focaloop.tar.zst"
    rep = tmp_path / "report.html"
    patched_out = tmp_path / "patched.fa"

    sm = run_backfillloop(
        assembly="SYN_MOCK/1",
        order="Primates",
        targets_fa=targets_fa,
        defective_fa=def_fa,
        self_anchor_fa=def_fa,
        fs_in_jsonl=fs_in,
        runs=runs,
        allow_local_manifest_paths=True,
        enable_ena=False,
        squint_bin=str(mock_sq),
        min_pass_waves=3,
        max_pass_waves=4,
        state_dir=state_dir,
        state_archive=arc,
        out_patched_fa=patched_out,
        out_report=rep,
        threads=2,
    )

    # All 3 valid waves ran (M1: didn't stop prematurely on Wave 1) AND corrupt wave didn't abort (M6)
    assert sm["n_pass_runs"] == 3
    assert sm["n_probed_runs"] == 4
    assert sm["n_accepted_patches"] == 2
    assert arc.is_file()

    # Check patched sequences: G1 1-nt polished (B5), G2 upgraded from paralog to ortholog (B5)
    patched_seqs = _read_patched_fa_zst(state_dir / "patched_accepted.fa.zst")
    assert patched_seqs["G1"] == g1_true
    assert patched_seqs["G2"] == g2_true

    # Check provenance: G1 corroborated across 3 runs with n_polished_nt == 1 (B4 + B5)
    prov = pd.read_parquet(state_dir / "provenance.parquet").set_index("gene_id")
    assert int(prov.loc["G1", "n_corroborating_runs"]) == 3
    assert int(prov.loc["G1", "n_polished_nt"]) >= 1
    assert int(prov.loc["G2", "n_corroborating_runs"]) == 2
    assert str(prov.loc["G2", "tier"]) == "rescued_anchored"

    # Check Good-Turing p0 drops below 1.0 across waves (B6)
    waves = pd.read_parquet(state_dir / "wave_telemetry.parquet")
    assert len(waves) == 3
    assert float(waves.iloc[0]["good_turing_p0"]) == 1.0
    assert float(waves.iloc[-1]["good_turing_p0"]) < 1.0
    assert int(waves.iloc[-1]["singleton_genes"]) == 0
    assert all(0.0 <= float(u) <= 1.0 for u in waves["good_turing_ucb"])

    # Check SEARCH_ERROR logged in sra_runs.parquet (M6)
    sra_df = pd.read_parquet(state_dir / "sra_runs.parquet")
    assert "SEARCH_ERROR" in sra_df["gate1_verdict"].tolist()

    # Check n_internal_stop column in frameshifts.parquet (M6)
    fs_df = pd.read_parquet(state_dir / "frameshifts.parquet")
    assert "n_internal_stop" in fs_df.columns
    assert int(fs_df.iloc[0]["n_internal_stop"]) == 1

    # Check HTML report uses _BASE_CSS classes (M5)
    rep_html = rep.read_text(encoding="utf-8")
    for cls in ("class='wrap'", "class='hero'", "class='kpis'", "class='kpi'", "class='section'"):
        assert cls in rep_html

    # M4: CLI `focaloop query --mode backfill` without --contrast defaults to patches:summary
    q_tbl = tmp_path / "cli_q.tsv"
    q_verd = tmp_path / "cli_q.json"
    q_rep = tmp_path / "cli_q.html"
    q_fa = tmp_path / "cli_q.fa"
    q_arc_next = tmp_path / "syn_next.focaloop.tar.zst"
    rc = cli_main([
        "query",
        "--state", str(arc),
        "--mode", "backfill",
        "--subset", "gene_id=G1,G2",
        "--out-table", str(q_tbl),
        "--out-verdict", str(q_verd),
        "--out-report", str(q_rep),
        "--out-fasta", str(q_fa),
        "--out-state-archive", str(q_arc_next),
    ])
    assert rc == 0
    verd_doc = json.loads(q_verd.read_text(encoding="utf-8"))
    assert verd_doc["contrast"] == "patches:summary"
    assert verd_doc["new_bytes"] == 0
    assert verd_doc["n_fasta_written"] == 2
    assert verd_doc["parent_bundle_sha256"]
    assert verd_doc["verdict"]["parent_bundle_sha256"] == verd_doc["parent_bundle_sha256"]
    # Verify parent_bundle_sha256 persisted in hypothesis_ledger.parquet inside chained archive (M5)
    from focaloop.archive import unpack_state
    unpacked = unpack_state(q_arc_next, tmp_path / "unpacked_next")
    led_df = FocaloopStateStore(unpacked).read("hypothesis_ledger").to_pandas()
    assert led_df["parent_bundle_sha256"].iloc[-1] == verd_doc["parent_bundle_sha256"]
    # Query HTML report uses _BASE_CSS classes (M5)
    q_rep_html = q_rep.read_text(encoding="utf-8")
    for cls in ("class='wrap'", "class='hero'", "class='kpis'", "class='kpi'", "class='section'"):
        assert cls in q_rep_html

    # Subset filter applied to --out-fasta on patches:summary (M5)
    q_fa_sub = tmp_path / "cli_q_g1.fa"
    run_query(
        state_ref=arc,
        contrast="patches:summary",
        subset="gene_id=G1",
        actor="agent:test",
        out_table=tmp_path / "sub.tsv",
        out_verdict=tmp_path / "sub.json",
        out_fasta=q_fa_sub,
    )
    assert ">G1\n" in q_fa_sub.read_text(encoding="utf-8")
    assert ">G2\n" not in q_fa_sub.read_text(encoding="utf-8")


def test_m6_squint_index_captures_stderr_and_write_indexed_subset_bounds(tmp_path: Path):
    mock_fail = _make_mock_squint(tmp_path, mode="index_fail")
    tgt = tmp_path / "t.fa"
    dfn = tmp_path / "d.fa"
    cds = _make_clean_cds(60)
    tgt.write_text(f">G1\n{cds}\n", encoding="utf-8")
    dfn.write_text(f">G1\n{cds}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="bad fasta header"):
        run_backfillloop(
            assembly="SYN1",
            order="Primates",
            targets_fa=tgt,
            defective_fa=dfn,
            state_dir=tmp_path / "st",
            runs=[],
            enable_ena=False,
            squint_bin=str(mock_fail),
        )

    src = tmp_path / "all.fa"
    src.write_bytes(b">G1\nATG\n")
    with pytest.raises(ValueError, match="Invalid byte index"):
        write_indexed_subset(src, {"G1": [-1, 5]}, ["G1"], tmp_path / "out.fa")
    with pytest.raises(ValueError, match="Invalid byte index"):
        write_indexed_subset(src, {"G1": [0, -2]}, ["G1"], tmp_path / "out.fa")


# ---------------------------------------------------------------------------
# M4 & M5: Mode validation, regex=False, minimal patches:low_support, Python zstandard
# ---------------------------------------------------------------------------

def test_warm_query_archive_roundtrip_and_m4_m5_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    pd.DataFrame([
        {
            "assembly": "HLeleMax2", "order": "Proboscidea", "gene_id": "ENST1#BRCA1(iso1",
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
        {"assembly": "HLeleMax2", "order": "Proboscidea", "wave_idx": 1, "acc": "SRR_BAD", "target_id": "ENST1#BRCA1(iso1", "tier": "contam_rejected", "contam_id": "hg38", "contam_mdl_nats": 500.0, "contam_est_t_primary": 0.002},
    ]).to_parquet(state_dir / "sra_contam_hits.parquet", index=False)
    # Intentionally OMIT optional frameshifts.parquet to test M5 guard
    pd.DataFrame([
        {"assembly": "HLeleMax2", "pass_wave": 1, "acc": "SRR_OK", "cumulative_patched_genes": 1, "cumulative_net_gain_nt": 60, "good_turing_ucb": 0.2, "novel_genes_per_10mb": 1.0, "stop_reason": "pool_exhausted"},
    ]).to_parquet(state_dir / "wave_telemetry.parquet", index=False)
    (state_dir / "focaloop_state.json").write_text(json.dumps({"engine": "backfillloop", "assembly": "HLeleMax2"}), encoding="utf-8")

    # Python zstandard write & read works even with empty PATH (no external zstd binary)
    monkeypatch.setenv("PATH", "")
    write_zst_text(state_dir / "patched_accepted.fa.zst", ">ENST1#BRCA1(iso1\n" + "ATG" * 100 + "\n")
    arc = tmp_path / "HLeleMax2.backfill.focaloop.tar.zst"
    pack_state(state_dir, arc)

    # M4: mismatched mode on backfillloop bundle MUST raise ValueError
    with pytest.raises(ValueError, match="not valid for BackfillLoop"):
        run_query(state_ref=arc, contrast="patches:summary", mode="fst", out_table=tmp_path / "bad.tsv", out_verdict=tmp_path / "bad.json")

    # M4: --mode backfill on non-backfillloop bundle MUST raise ValueError
    other_dir = tmp_path / "other_state"
    other_dir.mkdir()
    (other_dir / "focaloop_state.json").write_text(json.dumps({"engine": "variationloop"}), encoding="utf-8")
    with pytest.raises(ValueError, match="only valid for BackfillLoop"):
        run_query(state_ref=other_dir, contrast="patches:summary", mode="backfill", out_table=tmp_path / "bad2.tsv", out_verdict=tmp_path / "bad2.json")

    # M5: invalid regex in hypothesis="BRCA1(iso1" MUST succeed with regex=False
    out_tbl2 = tmp_path / "patches.tsv"
    out_verd2 = tmp_path / "verdict2.json"
    out_fa = tmp_path / "brca1.fa"
    out_rep = tmp_path / "patches_report.html"
    res2 = run_query(
        state_ref=arc,
        contrast="patches:accepted",
        hypothesis="BRCA1(iso1",
        actor="agent:test",
        out_table=out_tbl2,
        out_verdict=out_verd2,
        out_fasta=out_fa,
        out_report=out_rep,
    )
    assert res2["new_bytes"] == 0
    assert res2["n_rows"] == 1
    assert res2["n_fasta_written"] == 1
    assert ">ENST1#BRCA1(iso1" in out_fa.read_text(encoding="utf-8")
    assert "<style>\n<style>" not in out_rep.read_text(encoding="utf-8")

    # Missing frameshifts.parquet returns NONE cleanly
    res_fs = run_query(
        state_ref=arc,
        contrast="frameshifts:summary",
        actor="agent:test",
        out_table=tmp_path / "fs.tsv",
        out_verdict=tmp_path / "fs.json",
    )
    assert res_fs["n_rows"] == 1

    # M5: minimal provenance schema without ka / n_corroborating_runs / n_supporting_waves must NOT raise KeyError: True
    min_dir = tmp_path / "state_minimal"
    min_dir.mkdir()
    pd.DataFrame([{"gene_id": "G_MIN", "tier": "rescued_anchored"}]).to_parquet(min_dir / "provenance.parquet", index=False)
    pd.DataFrame().to_parquet(min_dir / "sra_runs.parquet", index=False)
    pd.DataFrame().to_parquet(min_dir / "wave_telemetry.parquet", index=False)
    (min_dir / "focaloop_state.json").write_text(json.dumps({"engine": "backfillloop", "assembly": "MIN"}), encoding="utf-8")
    res_low = run_query(
        state_ref=min_dir,
        contrast="patches:low_support",
        actor="agent:test",
        out_table=tmp_path / "low.tsv",
        out_verdict=tmp_path / "low.json",
    )
    assert res_low["n_rows"] == 1


def test_min_ka_unanchored_and_warm_query_support_contrasts(tmp_path: Path):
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


# ---------------------------------------------------------------------------
# M7: ENA HTTP hygiene, empty-200 no-retry, quote escaping, seed local_path preservation
# ---------------------------------------------------------------------------

def test_m7_ena_http_hygiene_quote_escaping_and_local_path_preservation():
    # Quote escaping in scientific_name
    assert _sanitize_ena_binomial('Homo "sapiens" OR 1=1') == "Homo sapiens"

    # Empty HTTP 200 MUST NOT retry
    calls = {"n": 0}

    class _Resp:
        def __init__(self, code: int, text: str = "", headers: dict | None = None):
            self.status_code = code
            self.text = text
            self.headers = headers or {}

    def _fake_empty_200(*args, **kwargs):
        calls["n"] += 1
        return _Resp(200, "")

    with mock.patch("focaloop.backfillloop.scheduler._request_ssrf_safe", side_effect=_fake_empty_200):
        rows = _fetch_ena_rows('scientific_name="Homo sapiens*"', retries=3)
    assert rows == [] and calls["n"] == 1

    # HTTP 429 retries with backoff and succeeds on attempt 2
    seq = [
        _Resp(429, "", {"Retry-After": "0"}),
        _Resp(200, "run_accession\tstudy_accession\nSRR123456\tPRJ1\n"),
    ]
    with (
        mock.patch("focaloop.backfillloop.scheduler._request_ssrf_safe", side_effect=seq),
        mock.patch("focaloop.backfillloop.scheduler.time.sleep") as mock_sleep,
    ):
        rows2 = _fetch_ena_rows('scientific_name="Homo sapiens*"', retries=3)
    assert len(rows2) == 1 and rows2[0]["run_accession"] == "SRR123456"
    assert mock_sleep.call_count == 1

    # discover_species_logan_pool preserves local_path on seed_runs when enable_ena=True
    with (
        mock.patch("focaloop.backfillloop.scheduler._fetch_ena_rows", return_value=[]),
        mock.patch("focaloop.backfillloop.scheduler.probe_logan_runs") as mock_probe,
    ):
        pool = discover_species_logan_pool(
            scientific_name="Elephas maximus",
            seed_runs=[{"acc": "SRR999999", "local_path": "/tmp/seed.fa"}],
            enable_ena=True,
        )
    assert len(pool) == 1
    assert pool[0]["local_path"] == "/tmp/seed.fa"
    mock_probe.assert_not_called()


# ---------------------------------------------------------------------------
# Optional live-SQUINT smoke test (skipped cleanly when live binary absent)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(_resolve_squint_bin() is None, reason="live squint binary unavailable")
def test_end_to_end_backfillloop_with_live_squint(tmp_path: Path):
    squint_bin = _resolve_squint_bin()
    assert squint_bin is not None
    cds_full = _make_clean_cds(120)
    cds_def = cds_full[:120] + ("N" * 60) + cds_full[180:]

    targets_fa = tmp_path / "targets.fa"
    def_fa = tmp_path / "defective.fa"
    q_fa = tmp_path / "wave1.fa"
    targets_fa.write_text(f">G1\n{cds_full}\n", encoding="utf-8")
    def_fa.write_text(f">G1\n{cds_def}\n", encoding="utf-8")
    q_fa.write_text(f">0 ka:f:25.0\n{cds_full}\n", encoding="utf-8")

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
        allow_local_manifest_paths=True,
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
