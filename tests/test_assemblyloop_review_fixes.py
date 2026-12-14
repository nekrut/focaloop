"""Regression suite for all 21 Pre-Phase-3 hostile code review fixes (`#2`–`#22`).

Covers:
  - AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`)
    builds and boundary tests for `asm_decon_core`, `asm_trim_core`, and `asm_hic_core`
  - Magic-byte `1f8b` `.dat` gzip sniffing and fail-closed corrupt-stream errors
  - Multi-haplotype `--resume-state`, post-patch AGP updates, and `N`-run splice guard
  - Contig-to-scaffold coordinate lifting (`contacts`, `Compleasm`, `lowQ.bed`, `.pairs`)
  - Real Trio `yak` counting, strict per-accession Logan error checks, and `--sra-accessions`
  - Calibrated `>=3x` random-rate Hi-C restriction chemistry auto-detection
  - Stateful `agp:break|invert|join` and `decon:promote_cobiont|rescue_host` FASTA rebuilds
  - Shared multi-file long-read coverage cap and `hifiasm -f37` bloom default
  - Organelle syncmer + anti-microbial guard and 2x circular mitogenome concatemer trim
  - Fail-closed tool checks (`FOCALOOP_ALLOW_TOY_FALLBACK=1`) and haploid `bp.p_ctg` order
  - Linear-time `O(N)` `fasta.gz` streaming (`iter_fastx_records`)
  - Executable `TRIGGER_PURGE_DUPS` (`purge_redundant_haplotigs`) and `compleasm_lineage="auto"`
  - Galaxy XML hygiene (zero internal codenames, zero prose semicolons, `>scaffold_1` header)
"""

from __future__ import annotations

import csv
import gzip
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import pytest

from focaloop.archive import materialize_state, pack_state
from focaloop.assemblyloop.contig import (
    iter_fastx_records,
    purge_redundant_haplotigs,
    run_contig_assembly,
)
from focaloop.assemblyloop.decon import evaluate_hd01_gate, run_sensor_and_partition_fasta
from focaloop.assemblyloop.native import ensure_asm_native_bins
from focaloop.assemblyloop.scout import (
    build_yak_from_logan_unitigs,
    build_yak_from_reads,
    detect_hic_enzyme_preset,
    estimate_genome_from_kmer_hist,
    estimate_genome_size_from_reads,
    is_gzip_file,
    sample_fastq_sequences,
)
from focaloop.assemblyloop.state_ops import (
    lift_compleasm_table_to_scaffolds,
    lift_contig_bed_to_scaffolds,
    lift_contig_contacts_to_scaffolds,
    lift_contig_counts_to_scaffolds,
    parse_agp_rows,
    project_pairs_to_scaffolds,
    rebuild_fasta_from_agp,
    write_agp_rows,
)
from focaloop.assemblyloop.zoom import close_gaps_with_long_reads
from focaloop.cli import main as cli_main
from focaloop.engine import STATE_META
from focaloop.runners_assemblyloop import _resolve_compleasm_lineage, _stage_sra_long_reads
from focaloop.streamer import read_fasta

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_c99_binaries_pass_asan_ubsan_stress_and_strict_io_checks(tmp_path: Path) -> None:
    """Items #6, #7, #8, #14, #18, #22: compile all 3 C99 binaries with ASan+UBSan and exercise edge cases."""
    san_cache = tmp_path / "asan_bins"
    bins = ensure_asm_native_bins(
        force=True,
        extra_cflags=["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g"],
        cache_dir=san_cache,
    )
    san_env = {
        **os.environ,
        "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:abort_on_error=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }

    # 1. asm_decon_core: lowercase folding, exact-buffer boundaries, 2x mitogenome dimer, and satellite rejection
    decon = bins["asm_decon_core"]
    rng = random.Random(101)
    mito_unit = "".join(rng.choices("acgt", k=16600))
    mito_dimer_2x = mito_unit + mito_unit  # 33,200 bp 2x tandem circular concatemer!
    lower_telo = ("ccctaa" * 10) + "".join(rng.choices("acgt", k=4096)) + ("ttaggg" * 10)
    exact_4096 = "".join(rng.choices("acgt", k=4000)) + "".join(rng.choices("acgt", k=96))
    sat = ("acgtacgtggccaattccggttaaggccaatt" * 150)

    hall_fa = tmp_path / "hall.fa"
    hall_fa.write_text(f">MITO|m1\n{mito_unit}\n")
    sk_bin = tmp_path / "hall.bin"
    subprocess.run([str(decon), "--build-sketch", str(hall_fa), str(sk_bin)], env=san_env, check=True)

    in_fa = tmp_path / "decon_in.fa"
    in_fa.write_text(
        f">mito_2x\n{mito_dimer_2x}\n"
        f">lower_telo\n{lower_telo}\n"
        f">exact_4096\n{exact_4096}\n"
        f">satellite\n{sat}\n"
    )
    out_tsv = tmp_path / "decon.tsv"
    subprocess.run([str(decon), "--sketch", str(sk_bin), "--out-tsv", str(out_tsv), str(in_fa)], env=san_env, check=True)
    rows = {r["contig"]: r for r in csv.DictReader(out_tsv.read_text().splitlines(), delimiter="\t")}
    assert int(rows["mito_2x"]["circular_overlap_bp"]) == 16600
    assert int(rows["mito_2x"]["sync_mito"]) > 0
    assert int(rows["lower_telo"]["telomere_ends"]) == 2
    assert int(rows["satellite"]["circular_overlap_bp"]) == 0

    # Bad output path exits non-zero
    bad_decon = subprocess.run([str(decon), "--out-tsv", str(tmp_path / "no_dir" / "x.tsv"), str(in_fa)], env=san_env, capture_output=True)
    assert bad_decon.returncode != 0

    # 2. asm_trim_core: multi-line wrapped FASTA + SMRTbell discard + truncated FASTQ non-zero exit
    trim = bins["asm_trim_core"]
    clean_seq = "".join(rng.choices("ACGT", k=1800))
    chim_seq = clean_seq[:800] + "atctctctcaacaacaacaacggaggaggaggaaaagagagagat" + clean_seq[800:]
    wrapped_fa = tmp_path / "wrapped.fasta"
    wrapped_lines = [clean_seq[i : i + 60] for i in range(0, len(clean_seq), 60)]
    chim_lines = [chim_seq[i : i + 60] for i in range(0, len(chim_seq), 60)]
    wrapped_fa.write_text(">fa_clean\n" + "\n".join(wrapped_lines) + "\n>fa_chim\n" + "\n".join(chim_lines) + "\n")

    trim_stats = tmp_path / "trim_stats.json"
    trim_out = tmp_path / "trim_out.fasta"
    with open(trim_out, "w") as fo:
        subprocess.run([str(trim), "--min-len", "500", "--out-stats", str(trim_stats), str(wrapped_fa)], stdout=fo, env=san_env, check=True)
    ts = json.loads(trim_stats.read_text())
    assert ts["raw_reads"] == 2 and ts["chimera_discarded"] == 1 and ts["kept_reads"] == 1
    parsed_fa = read_fasta(trim_out)
    assert len(parsed_fa) == 1 and parsed_fa[0][0] == "fa_clean" and parsed_fa[0][1] == clean_seq

    trunc_fq = tmp_path / "trunc.fastq"
    trunc_fq.write_text("@r1\n" + "A" * 600 + "\n+\n" + "I" * 600 + "\n@r2_truncated\nAAAA\n")
    res_trunc = subprocess.run([str(trim), str(trunc_fq)], env=san_env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert res_trunc.returncode != 0

    bad_trim = subprocess.run([str(trim), "--out-stats", str(tmp_path / "missing_dir" / "s.json"), str(wrapped_fa)], env=san_env, capture_output=True)
    assert bad_trim.returncode != 0

    # 3. asm_hic_core: IUPAC 'N' junction split + dynamic DedupTable rehashing (>70% load) + --lift-agp
    hic = bins["asm_hic_core"]
    fq_junc = tmp_path / "junc.fq"
    r_seq = ("ACGT" * 12) + "CTTATTAG" + ("TGCA" * 12)  # 48 + 8 + 48 = 104 bp; cut at 48 + 4 = 52 bp
    fq_junc.write_text(f"@j1\n{r_seq}\n+\n{'I' * len(r_seq)}\n")
    j_res = subprocess.run(
        [str(hic), "--trim-junctions-fq", "--clip5", "0", "--motifs", "CTNATNAG,GANTANTC", "--min-len", "28"],
        input=fq_junc.read_text(),
        text=True,
        capture_output=True,
        env=san_env,
        check=True,
    )
    j_lines = j_res.stdout.splitlines()
    assert len(j_lines[1]) == 52 and len(j_lines[3]) == 52

    # Truncated FASTQ on stdin fails non-zero
    j_bad = subprocess.run([str(hic), "--trim-junctions-fq"], input="@j1\nACGT\n", text=True, capture_output=True, env=san_env)
    assert j_bad.returncode != 0

    # Dynamic DedupTable grow: start at 2^14 = 16,384 slots, insert 14,000 unique pairs (>85% of initial size!) + 1,500 duplicates
    sam_lines = ["@HD\tVN:1.6\n", "@SQ\tSN:ctg1\tLN:50000000\n", "@SQ\tSN:ctg2\tLN:100000\n"]
    for i in range(1, 14001):
        p1 = i * 16
        p2 = i * 16 + 500
        sam_lines.append(f"pair{i}\t65\tctg1\t{p1}\t60\t100M\t=\t{p2}\t500\t*\t*\n")
        sam_lines.append(f"pair{i}\t129\tctg1\t{p2}\t60\t100M\t=\t{p1}\t-500\t*\t*\n")
    for i in range(1, 1501):
        p1 = i * 16
        p2 = i * 16 + 500
        sam_lines.append(f"dup{i}\t65\tctg1\t{p1}\t60\t100M\t=\t{p2}\t500\t*\t*\n")
        sam_lines.append(f"dup{i}\t129\tctg1\t{p2}\t60\t100M\t=\t{p1}\t-500\t*\t*\n")
    # Add trans pair between ctg2 (micro) and ctg1 (macro >= 5 Mb)
    sam_lines.append("trans1\t65\tctg2\t500\t60\t100M\tctg1\t1000\t0\t*\t*\n")
    sam_lines.append("trans1\t129\tctg1\t1000\t60\t100M\tctg2\t500\t0\t*\t*\n")

    hic_stats = tmp_path / "hic_stats.json"
    pairs_ctg = tmp_path / "ctg.pairs"
    subprocess.run(
        [str(hic), "--dedup-bits", "14", "--out-stats", str(hic_stats), "--out-pairs-mq10", str(pairs_ctg)],
        input="".join(sam_lines),
        text=True,
        env=san_env,
        check=True,
    )
    hs = json.loads(hic_stats.read_text())
    assert hs["dedup_nslots"] == 32768
    assert hs["dedup_used"] == 14001
    assert hs["dup_pairs"] == 1500
    assert hs["dedup_pa5_emitted"] == 14001

    # Test --lift-agp with '-' inverted orientation on ctg2!
    agp = tmp_path / "scaf.agp"
    write_agp_rows(
        [
            {"object": "scaffold_1", "object_beg": 1, "object_end": 50000000, "part_number": 1, "part_type": "W", "component_id": "ctg1", "component_beg": 1, "component_end": 50000000, "orientation": "+"},
            {"object": "scaffold_2", "object_beg": 1, "object_end": 100000, "part_number": 1, "part_type": "W", "component_id": "ctg2", "component_beg": 1, "component_end": 100000, "orientation": "-"},
        ],
        agp,
    )
    scaf_pairs = tmp_path / "scaf.pairs"
    scaf_contacts = tmp_path / "scaf_contacts.tsv"
    subprocess.run(
        [str(hic), "--lift-agp", str(agp), "--in-pairs", str(pairs_ctg), "--out-pairs", str(scaf_pairs), "--out-contacts", str(scaf_contacts)],
        env=san_env,
        check=True,
    )
    pairs_txt = scaf_pairs.read_text()
    assert "#chromsize: scaffold_1 50000000" in pairs_txt
    assert "#chromsize: scaffold_2 100000" in pairs_txt
    # ctg2 pos 500 inverted on 1..100000 -> 100000 - (500 - 1) = 99501
    assert "trans1\tscaffold_1\t1000\tscaffold_2\t99501\t+\t-" in pairs_txt


def test_magic_byte_dat_gzip_sniffing_and_corrupt_archive_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item #2: sniff 1f8b magic bytes on extensionless `.dat` files and fail closed on corrupt gzip."""
    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    rng = random.Random(202)
    seq = "".join(rng.choices("ACGT", k=4000))
    fq_payload = f"@r1\n{seq[:2500]}\n+\n{'I'*2500}\n@r2\n{seq[1500:]}\n+\n{'I'*2500}\n".encode("ascii")

    dat_gz = tmp_path / "dataset_999.dat"
    with gzip.open(dat_gz, "wb") as gz:
        gz.write(fq_payload)

    assert is_gzip_file(dat_gz) is True
    assert len(sample_fastq_sequences(dat_gz)) == 2
    assert len(list(iter_fastx_records(dat_gz))) == 2

    rc = cli_main([
        "assemblyloop",
        "--sample-name", "dat_ok",
        "--tech", "ont",
        "--mode", "haploid",
        "--long-reads", str(dat_gz),
        "--state-dir", str(tmp_path / "s_ok"),
        "--out-primary", str(tmp_path / "prim.fa"),
        "--out-haplotypes-dir", str(tmp_path / "haps"),
        "--out-organelle", str(tmp_path / "org.fa"),
        "--out-pretext-dir", str(tmp_path / "pre"),
        "--out-summary", str(tmp_path / "sum.tsv"),
        "--out-report", str(tmp_path / "rep.html"),
    ])
    assert rc == 0
    assert ">scaffold_1" in (tmp_path / "prim.fa").read_text()

    # Corrupt gzip `.dat` MUST fail non-zero (no `|| true` masking!)
    corrupt_dat = tmp_path / "dataset_corrupt.dat"
    corrupt_dat.write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03truncated_garbage_payload")
    rc_bad = cli_main([
        "assemblyloop",
        "--sample-name", "dat_bad",
        "--tech", "ont",
        "--mode", "haploid",
        "--long-reads", str(corrupt_dat),
        "--state-dir", str(tmp_path / "s_bad"),
        "--out-primary", str(tmp_path / "prim_bad.fa"),
        "--out-haplotypes-dir", str(tmp_path / "haps_bad"),
        "--out-organelle", str(tmp_path / "org_bad.fa"),
        "--out-pretext-dir", str(tmp_path / "pre_bad"),
        "--out-summary", str(tmp_path / "sum_bad.tsv"),
        "--out-report", str(tmp_path / "rep_bad.html"),
    ])
    assert rc_bad != 0


def test_calibrated_hic_chemistry_autodetection() -> None:
    """Item #8: verify all 5 Hi-C presets classify accurately without false-positive arima_v2 on random/DpnII."""
    rng = random.Random(303)

    def _rand_reads(n: int = 4000, length: int = 150) -> list[str]:
        return ["".join(rng.choices("ACGT", k=length)) for _ in range(n)]

    # 1. Pure random / Omni-C / MNase
    omni = _rand_reads()
    assert detect_hic_enzyme_preset(omni)[0] == "mnase_dnase"

    # 2. Pure DpnII (GATCGATC in 12% of reads)
    dpnii = _rand_reads()
    for i in range(0, 480):
        dpnii[i] = dpnii[i][:70] + "GATCGATC" + dpnii[i][78:]
    assert detect_hic_enzyme_preset(dpnii)[0] == "dpnii_mboi"

    # 3. HindIII (AAGCTAGCTT in 8% of reads)
    hind = _rand_reads()
    for i in range(0, 320):
        hind[i] = hind[i][:70] + "AAGCTAGCTT" + hind[i][80:]
    assert detect_hic_enzyme_preset(hind)[0] == "hindiii"

    # 4. Arima v1 (GATC + HinfI fill-in GANTANTC)
    arima1 = list(dpnii)
    for i in range(500, 900):
        arima1[i] = arima1[i][:65] + "GAATACTC" + arima1[i][73:]
    assert detect_hic_enzyme_preset(arima1)[0] == "arima_v1"

    # 5. Arima v2 (GATC + HinfI GANTANTC + DdeI CTNATNAG)
    arima2 = list(arima1)
    for i in range(950, 1350):
        arima2[i] = arima2[i][:65] + "CTTATTAG" + arima2[i][73:]
    assert detect_hic_enzyme_preset(arima2)[0] == "arima_v2"


def test_contig_to_scaffold_coordinate_lifters(tmp_path: Path) -> None:
    """Items #4 and #16: verify contacts, Compleasm, and inverted lowQ.bed lift onto scaffold_N."""
    agp = tmp_path / "test.agp"
    write_agp_rows(
        [
            {"object": "scaffold_1", "object_beg": 1, "object_end": 6000000, "part_number": 1, "part_type": "W", "component_id": "ptg1", "component_beg": 1, "component_end": 6000000, "orientation": "+"},
            {"object": "scaffold_2", "object_beg": 1, "object_end": 10000, "part_number": 1, "part_type": "W", "component_id": "ptg2", "component_beg": 1, "component_end": 10000, "orientation": "-"},
        ],
        agp,
    )
    lifted_contacts = lift_contig_contacts_to_scaffolds({"ptg1": 0.02, "ptg2": 0.45}, agp)
    assert lifted_contacts["scaffold_2"] == pytest.approx(0.45, abs=1e-3)

    lifted_counts = lift_contig_counts_to_scaffolds({"ptg1": 120, "ptg2": 3}, agp)
    assert lifted_counts == {"scaffold_1": 120, "scaffold_2": 3}

    ft = tmp_path / "full_table.tsv"
    ft.write_text("Gene\tStatus\tSequence\tGene Start\tGene End\tStrand\nB1\tSingle\tptg2\t100\t900\t+\nB2\tDuplicated\tptg1\t500\t2000\t-\n")
    assert lift_compleasm_table_to_scaffolds(ft, agp) == {"scaffold_1": 1, "scaffold_2": 1}

    # BED interval [100, 300) (1-based 101..300) on 10,000-bp '-' inverted ptg2 -> 1-based 9701..9900 -> 0-based [9700, 9900)
    ctg_bed = tmp_path / "lowQ.bed"
    ctg_bed.write_text("ptg2\t100\t300\tlowq\n")
    scaf_bed = lift_contig_bed_to_scaffolds(ctg_bed, agp, tmp_path / "scaf_lowQ.bed")
    assert scaf_bed.read_text().strip() == "scaffold_2\t9700\t9900\tlowq"

    pairs_in = tmp_path / "in.pairs"
    pairs_in.write_text(
        "## pairs format v1.0.0\n#columns: readID chrom1 pos1 chrom2 pos2 strand1 strand2 pair_type mapq1 mapq2\n"
        "r1\tptg2\t200\tptg1\t1000\t+\t+\tUU\t60\t60\n"
    )
    pairs_out = tmp_path / "out.pairs"
    cmap = project_pairs_to_scaffolds(pairs_in, agp, pairs_out)
    assert cmap["scaffold_2"] > 0.0
    assert "scaffold_1\t1000\tscaffold_2\t9801" in pairs_out.read_text()


def test_diploid_resume_updates_both_haplotypes_post_patch_agp_and_protects_acgt(tmp_path: Path) -> None:
    """Item #3: diploid `--resume-state` closes gaps on BOTH hap1 & hap2, updates AGPs, and refuses to overwrite ACGT."""
    rng = random.Random(404)
    c1a = "".join(rng.choices("ACGT", k=1200))
    c1b = "".join(rng.choices("ACGT", k=1200))
    fill1 = "".join(rng.choices("ACGT", k=300))

    c2a = "".join(rng.choices("ACGT", k=1200))
    c2b = "".join(rng.choices("ACGT", k=1200))
    fill2 = "".join(rng.choices("ACGT", k=250))

    # Protect-real-ACGT unit check: stale AGP claiming 1200..1400 is an N-gap when sequence is pure ACGT!
    pure_acgt_fa = tmp_path / "pure.fa"
    pure_seq = c1a + fill1 + c1b
    pure_acgt_fa.write_text(f">scaffold_1\n{pure_seq}\n")
    stale_agp = tmp_path / "stale.agp"
    write_agp_rows(
        [
            {"object": "scaffold_1", "object_beg": 1, "object_end": 1200, "part_number": 1, "part_type": "W", "component_id": "x1", "component_beg": 1, "component_end": 1200, "orientation": "+"},
            {"object": "scaffold_1", "object_beg": 1201, "object_end": 1400, "part_number": 2, "part_type": "N", "gap_length": 200},
            {"object": "scaffold_1", "object_beg": 1401, "object_end": len(pure_seq), "part_number": 3, "part_type": "W", "component_id": "x2", "component_beg": 1, "component_end": len(pure_seq) - 1400, "orientation": "+"},
        ],
        stale_agp,
    )
    ul_reads = tmp_path / "ul.fa"
    ul_reads.write_text(
        "".join(
            f">b1_{k}\n{c1a[-(550 + k * 20):] + fill1 + c1b[:(550 + k * 20)]}\n"
            f">b2_{k}\n{c2a[-(550 + k * 20):] + fill2 + c2b[:(550 + k * 20)]}\n"
            for k in range(4)
        )
    )
    safe_out = tmp_path / "safe_out.fa"
    res_safe = close_gaps_with_long_reads(pure_acgt_fa, [ul_reads], safe_out, agp_path=stale_agp)
    assert res_safe["n_gaps_closed"] == 0
    assert read_fasta(safe_out)[0][1] == pure_seq

    # Now construct a real diploid warm state and verify `--resume-state` updates BOTH hap1 and hap2 + AGPs
    sdir = tmp_path / "dip_state"
    sdir.mkdir()
    (sdir / "hap1_contigs.fa").write_text(f">h1c1\n{c1a}\n>h1c2\n{c1b}\n")
    (sdir / "hap2_contigs.fa").write_text(f">h2c1\n{c2a}\n>h2c2\n{c2b}\n")
    for hk, ca, cb, pfx in [("hap1", c1a, c1b, "h1"), ("hap2", c2a, c2b, "h2")]:
        write_agp_rows(
            [
                {"object": "scaffold_1", "object_beg": 1, "object_end": len(ca), "part_number": 1, "part_type": "W", "component_id": f"{pfx}c1", "component_beg": 1, "component_end": len(ca), "orientation": "+"},
                {"object": "scaffold_1", "object_beg": len(ca) + 1, "object_end": len(ca) + 200, "part_number": 2, "part_type": "N", "gap_length": 200},
                {"object": "scaffold_1", "object_beg": len(ca) + 201, "object_end": len(ca) + 200 + len(cb), "part_number": 3, "part_type": "W", "component_id": f"{pfx}c2", "component_beg": 1, "component_end": len(cb), "orientation": "+"},
            ],
            sdir / f"{hk}.agp",
        )
        rebuild_fasta_from_agp(sdir / f"{hk}_contigs.fa", sdir / f"{hk}.agp", sdir / f"{hk}_nuclear.fa")
    (sdir / "organelle.fa").write_text("")
    (sdir / "decon_audit.tsv").write_text("contig\tverdict\treason\nscaffold_1\tHOST_NUCLEAR\tok\n")
    (sdir / STATE_META).write_text(json.dumps({
        "engine": "assemblyloop",
        "sample_name": "dip_sp",
        "tech": "hifi",
        "effective_mode": "hic_diploid",
        "is_diploid": True,
        "hic_preset": "arima_v2",
        "purge_gate": "SKIP",
        "genome_size_bp": 3000,
        "primary_agp": "hap1.agp",
        "primary_fasta_in_state": "hap1_nuclear.fa",
        "hap2_agp": "hap2.agp",
        "hap2_fasta_in_state": "hap2_nuclear.fa",
    }))
    dip_arc = tmp_path / "dip.focaloop.tar.zst"
    pack_state(sdir, dip_arc)

    out_haps = tmp_path / "resumed_haps"
    resumed_arc = tmp_path / "resumed.focaloop.tar.zst"
    rc = cli_main([
        "assemblyloop",
        "--sample-name", "dip_sp_v2",
        "--resume-state", str(dip_arc),
        "--tech", "ont",
        "--ul-reads", str(ul_reads),
        "--state-dir", str(tmp_path / "s_resumed"),
        "--state-archive", str(resumed_arc),
        "--out-primary", str(tmp_path / "res_prim.fa"),
        "--out-haplotypes-dir", str(out_haps),
        "--out-organelle", str(tmp_path / "res_org.fa"),
        "--out-pretext-dir", str(tmp_path / "res_pre"),
        "--out-summary", str(tmp_path / "res_sum.tsv"),
        "--out-report", str(tmp_path / "res_rep.html"),
    ])
    assert rc == 0
    h1_seq = read_fasta(out_haps / "hap1.fasta")[0][1]
    h2_seq = read_fasta(out_haps / "hap2.fasta")[0][1]
    assert "N" not in h1_seq and h1_seq == (c1a + fill1 + c1b)
    assert "N" not in h2_seq and h2_seq == (c2a + fill2 + c2b)

    # Verify post-patch AGPs have 0 N-gaps and rebuild identically from stored contigs!
    unpacked, utmp = materialize_state(resumed_arc)
    try:
        assert all(r["part_type"] == "W" for r in parse_agp_rows(unpacked / "hap1.agp"))
        assert all(r["part_type"] == "W" for r in parse_agp_rows(unpacked / "hap2.agp"))
        rebuilt1 = tmp_path / "rebuilt1.fa"
        rebuild_fasta_from_agp(unpacked / "hap1_contigs.fa", unpacked / "hap1.agp", rebuilt1)
        assert read_fasta(rebuilt1)[0][1] == h1_seq
    finally:
        if utmp:
            utmp.cleanup()


def test_stateful_query_rebuilds_nuclear_and_cobiont_fastas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Items #10 and #21: agp:invert and decon:promote_cobiont/rescue_host physically update FASTAs."""
    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    rng = random.Random(888)
    s1 = "".join(rng.choices("ACGT", k=2400))
    s2 = "".join(rng.choices("ACGT", k=1800))
    fq = tmp_path / "two_scafs.fq"
    fq.write_text(f"@r1\n{s1}\n+\n{'I'*len(s1)}\n@r2\n{s2}\n+\n{'I'*len(s2)}\n")

    arc1 = tmp_path / "s1.focaloop.tar.zst"
    assert cli_main([
        "assemblyloop", "--sample-name", "qsp", "--tech", "ont", "--mode", "haploid",
        "--long-reads", str(fq), "--state-dir", str(tmp_path / "sd1"), "--state-archive", str(arc1),
        "--out-primary", str(tmp_path / "p1.fa"), "--out-haplotypes-dir", str(tmp_path / "h1"),
        "--out-organelle", str(tmp_path / "o1.fa"), "--out-pretext-dir", str(tmp_path / "pr1"),
        "--out-summary", str(tmp_path / "su1.tsv"), "--out-report", str(tmp_path / "re1.html"),
    ]) == 0

    # 1. Invert scaffold_1 part 1 -> verify hap1_nuclear.fa sequence is reverse-complemented!
    arc2 = tmp_path / "s2.focaloop.tar.zst"
    assert cli_main([
        "query", "--state", str(arc1), "--mode", "curate", "--contrast", "agp:invert:scaffold_1:1",
        "--out-table", str(tmp_path / "qt1.tsv"), "--out-verdict", str(tmp_path / "qv1.json"),
        "--out-state-archive", str(arc2),
    ]) == 0
    d2, t2 = materialize_state(arc2)
    try:
        seqs_after_inv = dict((sid, seq) for sid, seq, _ in read_fasta(d2 / "hap1_nuclear.fa"))
        rev_s1 = s1.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        assert seqs_after_inv["scaffold_1"] == rev_s1
    finally:
        if t2:
            t2.cleanup()

    # 2. Promote scaffold_2 to cobiont -> removed from hap1_nuclear.fa and added to hap1_cobionts.fa!
    arc3 = tmp_path / "s3.focaloop.tar.zst"
    assert cli_main([
        "query", "--state", str(arc2), "--mode", "decon", "--contrast", "promote_cobiont:scaffold_2",
        "--out-table", str(tmp_path / "qt2.tsv"), "--out-verdict", str(tmp_path / "qv2.json"),
        "--out-state-archive", str(arc3),
    ]) == 0
    d3, t3 = materialize_state(arc3)
    try:
        nuc3 = {sid for sid, _, _ in read_fasta(d3 / "hap1_nuclear.fa")}
        cob3 = {sid for sid, _, _ in read_fasta(d3 / "hap1_cobionts.fa")}
        assert "scaffold_2" not in nuc3 and "scaffold_2" in cob3
    finally:
        if t3:
            t3.cleanup()

    # 3. Rescue scaffold_2 back to nuclear host + test `--mode gaps` without `--contrast`!
    arc4 = tmp_path / "s4.focaloop.tar.zst"
    assert cli_main([
        "query", "--state", str(arc3), "--mode", "decon", "--contrast", "decon:rescue_host:scaffold_2",
        "--out-table", str(tmp_path / "qt3.tsv"), "--out-verdict", str(tmp_path / "qv3.json"),
        "--out-state-archive", str(arc4),
    ]) == 0
    d4, t4 = materialize_state(arc4)
    try:
        nuc4 = {sid for sid, _, _ in read_fasta(d4 / "hap1_nuclear.fa")}
        assert "scaffold_2" in nuc4
    finally:
        if t4:
            t4.cleanup()

    assert cli_main([
        "query", "--state", str(arc4), "--mode", "gaps",
        "--out-table", str(tmp_path / "qt4.tsv"), "--out-verdict", str(tmp_path / "qv4.json"),
    ]) == 0


def test_shared_multifile_coverage_cap_and_hifiasm_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Items #11, #13, #19: shared 4x30x -> 45x coverage cap, fail-closed tool checks, -f37 default, haploid p_ctg."""
    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    rng = random.Random(505)
    genome = "".join(rng.choices("ACGT", k=10_000))
    cells: list[Path] = []
    # 4 SMRT cells x 30x = 120x total (300,000 bp per cell = 1,200,000 bp total vs 45x = 450,000 bp target)
    for c in range(4):
        p = tmp_path / f"cell_{c}.dat"
        lines = []
        for r in range(150):
            off = rng.randint(0, 8000)
            sub = genome[off : off + 2000]
            lines.append(f"@cell{c}_r{r}\n{sub}\n+\n{'I'*2000}\n")
        with gzip.open(p, "wt") as gz:
            gz.writelines(lines)
        cells.append(p)

    sdir = tmp_path / "cap_state"
    assert cli_main([
        "assemblyloop", "--sample-name", "cap4", "--tech", "hifi", "--mode", "haploid",
        "--genome-size-bp", "10000", "--budget", "auto", "--max-long-cov", "45.0",
        "--long-reads", *(str(c) for c in cells),
        "--state-dir", str(sdir),
        "--out-primary", str(tmp_path / "cap.fa"), "--out-haplotypes-dir", str(tmp_path / "chaps"),
        "--out-organelle", str(tmp_path / "corg.fa"), "--out-pretext-dir", str(tmp_path / "cpre"),
        "--out-summary", str(tmp_path / "csum.tsv"), "--out-report", str(tmp_path / "crep.html"),
    ]) == 0
    meta = json.loads((sdir / STATE_META).read_text())
    assert meta["keep_frac"] == pytest.approx(0.375, abs=0.02)
    assert 350_000 <= meta["kept_long_bp"] <= 550_000  # ~45x of 10 kb, NOT 1,200,000 bp (120x)!

    # Fail-closed check when FOCALOOP_ALLOW_TOY_FALLBACK is unset and hifiasm is absent
    monkeypatch.delenv("FOCALOOP_ALLOW_TOY_FALLBACK", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))
    with pytest.raises(RuntimeError, match="hifiasm"):
        run_contig_assembly([cells[0]], tmp_path / "fail_ctg", mode="haploid")

    # Mock hifiasm to inspect `-f` bloom flag and haploid `bp.p_ctg.gfa` priority
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    argv_log = tmp_path / "hifiasm_argv.json"
    fake_hifiasm = fake_bin / "hifiasm"
    fake_hifiasm.write_text(
        f"#!{sys.executable}\nimport json, pathlib, sys\n"
        f"pathlib.Path({str(argv_log)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        f"out = sys.argv[sys.argv.index('-o') + 1]\n"
        f"pathlib.Path(out + '.bp.p_ctg.gfa').write_text('S\\tfull_ctg\\t' + 'A'*5000 + '\\n')\n"
        f"pathlib.Path(out + '.bp.hap1.p_ctg.gfa').write_text('S\\tpartial_hap1\\t' + 'C'*1000 + '\\n')\n"
    )
    fake_hifiasm.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    out_c = run_contig_assembly([cells[0]], tmp_path / "mock_ctg0", prefix="sp0", mode="haploid", genome_size_bp=0)
    logged0 = json.loads(argv_log.read_text())
    assert logged0[logged0.index("-f") + 1] == "37"  # NEVER -f 0 when genome_size_bp == 0!
    assert read_fasta(out_c["hap1_fa"])[0][0] == "full_ctg"  # prefers bp.p_ctg ahead of bp.hap1!

    run_contig_assembly([cells[0]], tmp_path / "mock_ctg_big", prefix="spb", mode="haploid", genome_size_bp=2_800_000_000)
    logged_big = json.loads(argv_log.read_text())
    assert logged_big[logged_big.index("-f") + 1] == "38"


def test_trio_yak_fail_closed_logan_multi_accession_and_sra_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Items #5 and #20: fail hard if first Logan curl fails, run real yak count on parental reads, stage --sra-accessions."""
    import focaloop.assemblyloop.scout as scout_mod

    monkeypatch.setattr(scout_mod, "probe_logan_runs", lambda accs, kind="unitigs": {"logan_runs": list(accs)})

    fake_bin = tmp_path / "trio_bin"
    fake_bin.mkdir()
    # Mock curl that FAILS on SRR111111 (first accession!) and SUCCEEDS on SRR222222 (second accession!)
    (fake_bin / "curl").write_text(
        "#!/usr/bin/env python3\nimport sys\n"
        "url = sys.argv[-1]\n"
        "if 'SRR111111' in url: sys.exit(22)\n"
        "if '-o' in sys.argv:\n"
        "    dst = sys.argv[sys.argv.index('-o') + 1]\n"
        "    open(dst, 'w').write('@sra1\\n' + 'ACGT'*300 + '\\n+\\n' + 'I'*1200 + '\\n')\n"
        "    sys.exit(0)\n"
        "sys.stdout.buffer.write(b'mock_zst')\n"
    )
    (fake_bin / "zstd").write_text(
        "#!/usr/bin/env python3\nimport sys\n"
        "sys.stdin.buffer.read()\n"
        "sys.stderr.write('Z' * 131072 + '\\n'); sys.stderr.flush()\n"
        "for i in range(64):\n"
        "    sys.stdout.write(f'>u{i}\\n' + 'ACGT' * 4096 + '\\n')\n"
    )
    (fake_bin / "yak").write_text(
        "#!/usr/bin/env python3\nimport pathlib, sys\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "srcs = [a for a in sys.argv[2:] if not a.startswith('-') and a != out]\n"
        "tot = 0\n"
        "for s in srcs:\n"
        "    with open(s, 'rb') as fh:\n"
        "        while True:\n"
        "            buf = fh.read(16384)\n"
        "            if not buf: break\n"
        "            tot += len(buf)\n"
        "            sys.stderr.write('[M::worker_pipeline] ' + 'X' * 8192 + '\\n')\n"
        "            sys.stderr.flush()\n"
        "if tot == 0: sys.exit(2)\n"
        "pathlib.Path(out).write_bytes(b'Y' * 2048)\n"
    )
    for f in fake_bin.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    # First accession failing MUST NOT be masked by second accession succeeding!
    assert build_yak_from_logan_unitigs(["SRR111111", "SRR222222"], tmp_path / "pat.yak") is False
    assert build_yak_from_logan_unitigs(["SRR222222", "SRR333333"], tmp_path / "ok.yak") is True

    # Parental raw `.dat` gzip reads build real yak DB via 2-pass stream
    pat_dat = tmp_path / "pat.dat"
    with gzip.open(pat_dat, "wt") as gz:
        gz.write("@p1\n" + "ACGT" * 50 + "\n+\n" + "I" * 200 + "\n")
    built_yak = build_yak_from_reads([pat_dat], tmp_path / "raw_pat.yak", threads=2)
    assert built_yak.is_file() and built_yak.stat().st_size == 2048

    # Corrupt `.dat` parental read fails build_yak_from_reads with RuntimeError
    bad_pat = tmp_path / "bad_pat.dat"
    bad_pat.write_bytes(b"\x1f\x8b\x08\x00corrupt")
    with pytest.raises(RuntimeError):
        build_yak_from_reads([bad_pat], tmp_path / "bad.yak", threads=2)

    # --sra-accessions stages FASTQ cleanly
    staged = _stage_sra_long_reads("SRR777777", tmp_path / "sra_work")
    assert len(staged) == 1 and staged[0].is_file() and staged[0].stat().st_size > 0


def test_organelle_guard_linear_gz_reader_and_executable_purge_dups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Items #12, #15, #17: block circular plasmids from organelle.fa, O(N) fasta.gz, executable purge_dups."""
    # 1. Circular plasmid with 0 mito syncmers and positive prok syncmers -> CONFIRMED_COBIONT (never ORGANELLE_MITO!)
    decs = evaluate_hd01_gate([
        {
            "contig": "plasmid_1", "length_bp": 12000, "gc_frac": 0.50, "cpg_oe": 1.0,
            "circular_overlap_bp": 150, "telomere_ends": 0,
            "sync_total": 100, "sync_prok": 12, "sync_mito": 0, "sync_plastid": 0,
        },
        {
            "contig": "unknown_circ", "length_bp": 15000, "gc_frac": 0.42, "cpg_oe": 0.9,
            "circular_overlap_bp": 120, "telomere_ends": 0,
            "sync_total": 100, "sync_prok": 0, "sync_mito": 0, "sync_plastid": 0,
        },
    ])
    by_id = {d.contig: d.verdict for d in decs}
    assert by_id["plasmid_1"] == "CONFIRMED_COBIONT"
    assert by_id["unknown_circ"] != "ORGANELLE_MITO"

    # 2. Linear-time O(N) wrapped fasta.gz reader (2,000 records in well under 1 second, zero seek)
    gz_fa = tmp_path / "many_wrapped.dat"
    with gzip.open(gz_fa, "wt") as gz:
        for i in range(2000):
            gz.write(f">seq_{i}\n" + ("ACGTACGTACGTACGTACGT" * 3) + "\n" + ("TGCATGCATGCATGCATGCA" * 3) + "\n")
    t0 = time.perf_counter()
    recs = list(iter_fastx_records(gz_fa))
    elapsed = time.perf_counter() - t0
    assert len(recs) == 2000 and len(recs[0][1]) == 120 and elapsed < 2.0

    # 3. compleasm_lineage="auto" resolution + executable purge_redundant_haplotigs
    db_dir = tmp_path / "compleasm_db"
    (db_dir / "lineages" / "eukaryota_odb12").mkdir(parents=True)
    (db_dir / "lineages" / "fungi_odb12").mkdir(parents=True)
    assert _resolve_compleasm_lineage("auto", db_dir, 12_000_000) == "fungi_odb12"
    assert _resolve_compleasm_lineage("auto", db_dir, 1_100_000_000) == "eukaryota_odb12"

    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    rng = random.Random(606)
    primary_ctg = "".join(rng.choices("ACGT", k=8000))
    shadow_haplotig = primary_ctg[1000:4500]  # 100% contained redundant haplotig
    unique_ctg = "".join(rng.choices("ACGT", k=5000))
    dup_fa = tmp_path / "unpurged.fa"
    dup_fa.write_text(f">ctg_primary\n{primary_ctg}\n>ctg_haplotig\n{shadow_haplotig}\n>ctg_unique\n{unique_ctg}\n")
    purged_fa = tmp_path / "purged.fa"
    pres = purge_redundant_haplotigs(dup_fa, purged_fa, threads=2)
    assert pres["purged_contigs"] == 1
    kept_ids = [sid for sid, _, _ in read_fasta(purged_fa)]
    assert kept_ids == ["ctg_primary", "ctg_unique"]


def test_galaxy_xml_hygiene_zero_codenames_and_zero_prose_semicolons() -> None:
    """Item #9: zero internal codenames (`HD-01`, `VGP0`-`VGP9`, `Trap #1`) and zero prose semicolons in XMLs."""
    for xml_name in ("assemblyloop.xml", "chrom_align.xml", "focaloop_query.xml"):
        xml_path = REPO_ROOT / "tools" / "focaloop" / xml_name
        raw = xml_path.read_text(encoding="utf-8")
        for forbidden in ("HD-01", "VGP0", "VGP1", "VGP2", "VGP9", "Trap #1"):
            assert forbidden not in raw, f"{forbidden} leaked into {xml_name}"
        if xml_name in ("assemblyloop.xml", "chrom_align.xml"):
            assert "sieve" not in raw.lower(), f"sieve leaked into {xml_name}"
            assert "sieving" not in raw.lower(), f"sieving leaked into {xml_name}"

        root = ET.parse(xml_path).getroot()
        help_txt = (root.findtext("help") or "")
        assert ";" not in help_txt, f"Semicolon found in <help> of {xml_name}"
        for elem in root.iter():
            for attr in ("label", "help", "message", "title"):
                val = elem.get(attr) or ""
                assert ";" not in val, f"Semicolon found in {elem.tag}@{attr} of {xml_name}: {val!r}"
            if elem.tag in ("description", "option", "help") and elem.text:
                assert ";" not in elem.text, f"Semicolon found in <{elem.tag}> of {xml_name}"


def test_fracminhash_k21_sketch_and_fast_smrtbell_under_asan(tmp_path: Path) -> None:
    """Verify L1 SMRTbell bitmask + FracMinHash `--sketch-k21` under ASan/UBSan across multi-file + repeat-bearing reads."""
    bins = ensure_asm_native_bins(
        force=True,
        extra_cflags=["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g"],
        cache_dir=tmp_path / "asan_sketch_bins",
    )
    asan_trim = bins["asm_trim_core"]
    san_env = {
        **os.environ,
        "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:abort_on_error=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }
    rng = random.Random(2026)
    # 200 kb unique haploid genome + 4 kb 20x tandem satellite repeat (would fool a <1x prefix sampler!)
    unique_g = "".join(rng.choices("ACGT", k=200_000))
    sat_unit = "".join(rng.choices("ACGT", k=200))
    full_g = unique_g + (sat_unit * 20)

    f1 = tmp_path / "cell1.fa"
    f2 = tmp_path / "cell2.fa"
    adap_fwd = "ATCTCTCTCAACAACAACAACGGAGGAGGAGGAAAAGAGAGAGAT"
    adap_rev = "ATCTCTCTCTTTTCCTCCTCCTCCGTTGTTGTTGTTGAGAGAGAT"

    with open(f1, "w") as o1, open(f2, "w") as o2:
        rid = 0
        for cov_pass in range(24):
            for start in range(0, len(full_g) - 2000, 2000):
                frag = full_g[start : start + 2000]
                dst = o1 if (rid % 2 == 0) else o2
                dst.write(f">r_{cov_pass}_{rid}\n{frag}\n")
                rid += 1
        o1.write(f">chim1\n{unique_g[:900]}{adap_fwd.lower()}{unique_g[900:1800]}\n")
        o2.write(f">chim2\n{unique_g[2000:2900]}{adap_rev}{unique_g[2900:3800]}\n")

    stats_p = tmp_path / "sketch_stats.json"
    res = subprocess.run(
        [
            str(asan_trim),
            "--count-only",
            "--min-len", "500",
            "--sketch-k21",
            "--sketch-scale", "32",
            "--out-stats", str(stats_p),
            str(f1),
            str(f2),
        ],
        env=san_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    doc = json.loads(stats_p.read_text())
    assert doc["chimera_discarded"] == 2
    hist = [(int(p[0]), int(p[1])) for p in doc["kmer21_hist"]]
    g_hat, peak_hom, _, _ = estimate_genome_from_kmer_hist(hist, k=21)
    assert 18.0 <= peak_hom <= 30.0
    assert 170_000 <= g_hat <= 245_000

    # Also verify scout.estimate_genome_size_from_reads end-to-end
    ensure_asm_native_bins(force=True)
    g_auto = estimate_genome_size_from_reads([f1, f2], sketch_scale=32)
    assert 170_000 <= g_auto <= 245_000


def test_r3_diploid_low_het_extra_ref_competition_gfa_depth_and_yak_completeness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-3 audit fixes: 0.1%/0.5% het diploid extra_ref_fastas gap closing, GFA depth parsing, yak CT completeness, and resume kmer_qc."""
    import shutil
    from focaloop.assemblyloop.contig import parse_gfa_segment_depths, read_fasta
    from focaloop.assemblyloop.scout import compute_kmer_qv_and_completeness
    from focaloop.assemblyloop.zoom import close_gaps_with_long_reads
    from focaloop.runners_assemblyloop import STATE_META, run_assemblyloop_galaxy

    rng = random.Random(20261204)
    mut_map = {"A": "G", "G": "A", "C": "T", "T": "C"}

    # A. Long (16.6 kb) spanning reads on a 0.1%-heterozygosity (human-level!) and 0.5%-heterozygosity diploid locus
    #    where hap2 is 100% contiguous across hap1's 600 bp gap:
    #    - Prior bug: contiguous hap2 scored higher total AS than gapped hap1, making hap2 primary (`tp:A:P`) and
    #      rejecting 100% of hap1 reads (`0` gaps closed!).
    #    - Fixed: flank query identity distinguishes hap1 reads (100% match to hap1 flanks) from hap2 reads!
    flk_l_h1 = "".join(rng.choices("ACGT", k=10_000))
    flk_r_h1 = "".join(rng.choices("ACGT", k=10_000))
    fill_h1 = "".join(rng.choices("ACGT", k=600))

    for step_bp, label in ((1000, "het0p1"), (200, "het0p5")):
        flk_l_h2 = "".join(mut_map[b] if (i % step_bp == 50) else b for i, b in enumerate(flk_l_h1))
        flk_r_h2 = "".join(mut_map[b] if (i % step_bp == 50) else b for i, b in enumerate(flk_r_h1))
        fill_h2 = "".join(mut_map[b] if (i % 50 == 10) else b for i, b in enumerate(fill_h1))

        h1_fa = tmp_path / f"{label}_h1.fa"
        h2_fa = tmp_path / f"{label}_h2.fa"
        h1_fa.write_text(f">h1_chr\n{flk_l_h1}{'N' * 600}{flk_r_h1}\n", encoding="ascii")
        h2_fa.write_text(f">h2_chr\n{flk_l_h2}{fill_h2}{flk_r_h2}\n", encoding="ascii")

        # Pure hap2 reads MUST NOT falsely cross-fill hap1's gap with hap2 sequence!
        only_h2_reads = tmp_path / f"{label}_only_h2_reads.fa"
        only_h2_reads.write_text(
            "".join(
                f">h2only_{k}\n{flk_l_h2[-(8000 + k * 50):] + fill_h2 + flk_r_h2[:(8000 + k * 50)]}\n"
                for k in range(5)
            ),
            encoding="ascii",
        )
        out_h2only = tmp_path / f"{label}_out_h2only.fa"
        res_h2only = close_gaps_with_long_reads(
            h1_fa, [only_h2_reads], out_h2only, extra_ref_fastas=[h2_fa], read_preset="map-hifi", threads=2
        )
        assert res_h2only["n_gaps_closed"] == 0, f"hap2 reads cross-contaminated hap1 at {label}: {res_h2only}"

        # Mixed diploid library (hap2 + hap1 16.6 kb reads) MUST close hap1's gap with exact `fill_h1`!
        mixed_reads = tmp_path / f"{label}_mixed_reads.fa"
        mixed_reads.write_text(
            "".join(
                f">h2m_{k}\n{flk_l_h2[-(8000 + k * 50):] + fill_h2 + flk_r_h2[:(8000 + k * 50)]}\n"
                for k in range(5)
            )
            + "".join(
                f">h1m_{k}\n{flk_l_h1[-(8000 + k * 50):] + fill_h1 + flk_r_h1[:(8000 + k * 50)]}\n"
                for k in range(4)
            ),
            encoding="ascii",
        )
        out_closed = tmp_path / f"{label}_h1_closed.fa"
        res_closed = close_gaps_with_long_reads(
            h1_fa, [mixed_reads], out_closed, extra_ref_fastas=[h2_fa], read_preset="map-hifi", threads=2
        )
        assert res_closed["n_gaps_closed"] == 1, f"Contiguous hap2 blocked hap1 gap closing at {label}: {res_closed}"
        assert read_fasta(out_closed)[0][1] == (flk_l_h1 + fill_h1 + flk_r_h1)

    # B. GFA segment depth parser extracts both `dp:f:` and `rd:i:` tags
    gfa_p = tmp_path / "depths.gfa"
    gfa_p.write_text(
        "S\tptg000001l\tACGTACGT\tLN:i:8\trd:i:32\n"
        "S\tptg000002c\tTGCATGCA\tLN:i:8\tdp:f:415.5\n",
        encoding="ascii",
    )
    dmap = parse_gfa_segment_depths(gfa_p)
    assert dmap == {"ptg000001l": 32.0, "ptg000002c": 415.5}

    # C. Real `yak qv` solid k-mer completeness (`CT` histogram) + warm `kmer_qc` preserved on UL-ONT resume + summary gap rows
    if shutil.which("yak"):
        ref_yak_seq = "".join(rng.choices("ACGT", k=40_000))
        reads_yak = tmp_path / "yak_reads.fa"
        with open(reads_yak, "w", encoding="ascii") as fy:
            for cov_i in range(10):
                for s0 in range(0, len(ref_yak_seq) - 1000, 1000):
                    fy.write(f">yr_{cov_i}_{s0}\n{ref_yak_seq[s0:s0 + 1000]}\n")
        yak_db = build_yak_from_reads([reads_yak], tmp_path / "reads.yak", threads=2)
        assert yak_db is not None
        asm_80pct = tmp_path / "asm80.fa"
        asm_80pct.write_text(f">ctg80\n{ref_yak_seq[:32_000]}\n", encoding="ascii")
        qv_res = compute_kmer_qv_and_completeness(asm_80pct, [reads_yak], yak_db=yak_db, threads=2)
        assert qv_res is not None
        assert qv_res["kmer_completeness_pct"] is not None
        assert 75.0 <= float(qv_res["kmer_completeness_pct"]) <= 85.0

    # Verify UL-ONT resume preserves prior HiFi `kmer_qc` and writes `gaps_closed` into `summary.tsv`
    sdir_r3 = tmp_path / "ul_resume_st"
    sdir_r3.mkdir()
    c_l = flk_l_h1[:2500]
    c_r = flk_r_h1[:2500]
    c_fill = fill_h1[:200]
    (sdir_r3 / "hap1_contigs.fa").write_text(f">c1\n{c_l}\n>c2\n{c_r}\n", encoding="ascii")
    write_agp_rows(
        [
            {"object": "scaffold_1", "object_beg": 1, "object_end": 2500, "part_number": 1, "part_type": "W", "component_id": "c1", "component_beg": 1, "component_end": 2500, "orientation": "+"},
            {"object": "scaffold_1", "object_beg": 2501, "object_end": 2700, "part_number": 2, "part_type": "N", "gap_length": 200},
            {"object": "scaffold_1", "object_beg": 2701, "object_end": 5200, "part_number": 3, "part_type": "W", "component_id": "c2", "component_beg": 1, "component_end": 2500, "orientation": "+"},
        ],
        sdir_r3 / "hap1.agp",
    )
    rebuild_fasta_from_agp(sdir_r3 / "hap1_contigs.fa", sdir_r3 / "hap1.agp", sdir_r3 / "hap1_nuclear.fa")
    (sdir_r3 / "organelle.fa").write_text("", encoding="ascii")
    (sdir_r3 / "decon_audit.tsv").write_text("contig\tverdict\treason\nscaffold_1\tHOST_NUCLEAR\tok\n", encoding="ascii")
    prior_kmer_qc = {"kmer_qv": 62.4, "kmer_completeness_pct": 99.12}
    (sdir_r3 / STATE_META).write_text(
        json.dumps({
            "engine": "assemblyloop", "sample_name": "hifi_warm", "tech": "hifi",
            "effective_mode": "haploid", "is_diploid": False, "hic_preset": "arima_v2",
            "purge_gate": "SKIP", "genome_size_bp": 5200, "kmer_qc": prior_kmer_qc,
        }),
        encoding="utf-8",
    )
    arc_r3 = tmp_path / "hifi_warm.focaloop.tar.zst"
    pack_state(sdir_r3, arc_r3)

    ul_only_fa = tmp_path / "ul_bridge.fa"
    ul_only_fa.write_text(
        "".join(f">ulb_{i}\n{c_l[-1200:] + c_fill + c_r[:1200]}\n" for i in range(4)),
        encoding="ascii",
    )
    sum_r3 = tmp_path / "ul_res_sum.tsv"
    meta_r3 = run_assemblyloop_galaxy(
        out_primary=tmp_path / "ul_res_prim.fa",
        out_haplotypes_dir=tmp_path / "ul_res_haps",
        out_organelle=tmp_path / "ul_res_org.fa",
        out_pretext_dir=tmp_path / "ul_res_pre",
        out_summary=sum_r3,
        out_report=tmp_path / "ul_res_rep.html",
        state_dir=tmp_path / "ul_res_sdir",
        resume_state=arc_r3,
        ul_reads=[ul_only_fa],
        tech="ont",
    )
    assert meta_r3["kmer_qc"] == prior_kmer_qc, f"Warm HiFi kmer_qc wiped on UL-ONT resume: {meta_r3['kmer_qc']}"
    sum_txt = sum_r3.read_text(encoding="utf-8")
    assert "kmer_qv\t62.4" in sum_txt
    assert "kmer_completeness_pct\t99.12" in sum_txt
    assert "gaps_closed\t1" in sum_txt
    assert "gaps_filled_bp\t200" in sum_txt


def test_pump_paired_wave_fifos_no_deadlock_above_pipe_capacity(tmp_path: Path) -> None:
    """Two-thread paired FIFO pump must never deadlock even when R2 is fully drained before R1."""
    import io
    import os
    import threading
    from focaloop.runners_assemblyloop import _pump_paired_wave_fifos, _read_one_fastq_record_bytes

    def _make_fq(n: int, tag: str, seqlen: int = 150) -> bytes:
        seq = b"A" * seqlen
        qual = b"I" * seqlen
        return b"".join(f"@r{i}/{tag}\n".encode("ascii") + seq + b"\n+\n" + qual + b"\n" for i in range(n))

    r1_io = io.BytesIO(_make_fq(3000, "1"))
    r2_io = io.BytesIO(_make_fq(3000, "2"))
    f1 = tmp_path / "r1.fifo"
    f2 = tmp_path / "r2.fifo"
    os.mkfifo(f1)
    os.mkfifo(f2)

    for wave_max, expected in ((2000, 2000), (2000, 1000)):
        first1 = _read_one_fastq_record_bytes(r1_io, "R1")
        first2 = _read_one_fastq_record_bytes(r2_io, "R2")
        assert first1 is not None and first2 is not None
        box: dict[str, object] = {}
        thr = threading.Thread(
            target=_pump_paired_wave_fifos,
            args=(r1_io, r2_io, first1, first2, wave_max, f1, f2, box),
            daemon=True,
        )
        thr.start()
        with open(f1, "rb") as rd1, open(f2, "rb") as rd2:
            # Drain 100% of R2 (>600 KB, ~10x Linux pipe buffer) before reading a single byte of R1
            d2 = rd2.read()
            d1 = rd1.read()
        thr.join(timeout=10)
        assert not thr.is_alive(), "Paired FIFO wave pump deadlocked above OS pipe buffer capacity"
        assert "error" not in box, f"Unexpected pump error: {box.get('error')}"
        assert box["pairs_sent"] == expected
        assert len(d1.splitlines()) == expected * 4
        assert len(d2.splitlines()) == expected * 4


def test_stage4_two_step_minimap2_prefilter_rejects_onesided_satellite_and_closes_both_cases(tmp_path: Path) -> None:
    """Large-genome (`>= 200 kb`) Stage-4 prefilter recruits only two-sided gap-spanning reads and closes Case A + Case B gaps."""
    import gzip
    import random
    import shutil
    import pytest
    from focaloop.streamer import read_fasta

    if not shutil.which("minimap2"):
        pytest.skip("minimap2 required")

    rng = random.Random(20261213)
    sat_unit = "".join(rng.choices("ACGT", k=137))
    sat_block = (sat_unit * 45)[:6000]  # 6 kb equine-like satellite block adjacent to one side of gap 1

    c1_unique = "".join(rng.choices("ACGT", k=95_000))
    c1_left = c1_unique + sat_block
    fill_1 = "".join(rng.choices("ACGT", k=650))
    c2_mid = "".join(rng.choices("ACGT", k=95_000))
    fill_2_large = "".join(rng.choices("ACGT", k=18_000))  # 18 kb fill triggers Case B split alignments
    c3_right = "".join(rng.choices("ACGT", k=95_000))
    bg_scaf = "".join(rng.choices("ACGT", k=80_000))

    asm_fa = tmp_path / "large_scaffolds.fa"
    scaf1_seq = c1_left + ("N" * 200) + c2_mid + ("N" * 200) + c3_right
    asm_fa.write_text(f">scaffold_1\n{scaf1_seq}\n>scaffold_2\n{bg_scaf}\n", encoding="ascii")

    reads_fq_gz = tmp_path / "ul_reads.fastq.gz"
    with gzip.open(reads_fq_gz, "wt", encoding="ascii") as gz:
        def _w_fq(rid: str, seq: str) -> None:
            gz.write(f"@{rid} comment=1\n{seq}\n+\n{'I' * len(seq)}\n")

        # 60 background reads carrying the exact 6 kb satellite repeat (old 19-mer any() kept 100% of these!)
        for i in range(60):
            noise_l = "".join(rng.choices("ACGT", k=4000))
            noise_r = "".join(rng.choices("ACGT", k=4000))
            _w_fq(f"sat_bg_{i}", noise_l + sat_block + noise_r)

        # 30 background reads from scaffold_2 far from any gap
        for i in range(30):
            off = (i * 1500) % 40_000
            _w_fq(f"scaf2_bg_{i}", bg_scaf[off : off + 12_000])

        # 4 true spanning UL reads for Gap 1 (spanning unique left + 6 kb satellite + 650 bp fill + right flank)
        for i in range(4):
            s_seq = c1_left[-(12_000 + i * 80) :] + fill_1 + c2_mid[: (10_000 + i * 80)]
            _w_fq(f"span_g1_{i}", s_seq)

        # 4 true spanning UL reads for Gap 2 (18 kb large insert -> Case B split alignments)
        for i in range(4):
            s_seq2 = c2_mid[-(10_000 + i * 90) :] + fill_2_large + c3_right[: (10_000 + i * 90)]
            _w_fq(f"span_g2_{i}", s_seq2)

    out_fa = tmp_path / "closed_scaffolds.fa"
    res = close_gaps_with_long_reads(asm_fa, [reads_fq_gz], out_fa, read_preset="map-ont", threads=4)
    assert res["n_gaps_total"] == 2
    assert res["n_gaps_closed"] == 2, f"Expected both gaps closed: {res}"
    # All 90 one-sided satellite / non-gap reads are rejected before Pass 2!
    assert res["n_baited_reads"] == 8, f"Expected only 8 two-sided spanning reads recruited, got {res['n_baited_reads']}"
    closed_recs = {sid: seq for sid, seq, _ in read_fasta(out_fa)}
    assert closed_recs["scaffold_1"] == (c1_left + fill_1 + c2_mid + fill_2_large + c3_right)
    assert closed_recs["scaffold_2"] == bg_scaf



