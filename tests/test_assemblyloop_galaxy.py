"""Comprehensive tests for `focaloop.assemblyloop`: C99 kernels, Wave-0 scout, HD-01 decon, UL-ONT zoom, `--resume-state`, warm AGP query, CLI, and Galaxy XML."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

from focaloop.cli import main as cli_main
from focaloop.galaxy_lint import lint_tool_xml
from focaloop.assemblyloop import ASM_BINS, ensure_asm_native_bins
from focaloop.assemblyloop.contig import fasta_contiguity_stats, gfa_to_fasta, should_skip_purge_dups
from focaloop.assemblyloop.decon import run_sensor_and_partition_fasta
from focaloop.assemblyloop.hic_loop import WaveStopController, choose_hic_execution_plan
from focaloop.assemblyloop.scout import compute_auto_keep_frac, detect_hic_enzyme_preset, estimate_genome_from_kmer_hist
from focaloop.assemblyloop.state_ops import rebuild_fasta_from_agp, write_agp_rows
from focaloop.assemblyloop.zoom import close_gaps_with_long_reads
from focaloop.streamer import read_fasta

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_native_c99_binaries_compile_portably(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOCALOOP_BUILD_NATIVE_DIR", str(tmp_path / "native"))
    monkeypatch.setenv("FOCALOOP_PORTABLE_ISA", "1")
    bins = ensure_asm_native_bins(force=True)
    assert set(bins) == set(ASM_BINS)
    for exe in bins.values():
        assert exe.is_file() and os.access(exe, os.X_OK)


def test_hd01_gate_protects_gc_rich_microchromosome_and_catches_gc60_cobiont(tmp_path: Path) -> None:
    bins = ensure_asm_native_bins()
    decon = bins["asm_decon_core"]

    rng = random.Random(2026)
    mito_core = "".join(rng.choices("ACGT", k=16000))
    circ_mito = mito_core + mito_core[:140]
    cutibacterium = "".join(rng.choices("GCGCAT", k=9000))  # ~67% GC cobiont
    dot_microchr = ("CCCTAA" * 10) + "".join(rng.choices("GCGCAT", k=14000)) + ("TTAGGG" * 10)
    satellite = "GGCCTTAAGGCCGATCGATCGATCGTAGCTAGCTAGCGATCGATCGTAGCTAG" * 80

    hall_fa = tmp_path / "hall.fa"
    hall_fa.write_text(f">PROK|cutibacterium\n{cutibacterium}\n>MITO|finch_mt\n{mito_core}\n")
    sk_bin = tmp_path / "hall.bin"
    subprocess.run([str(decon), "--build-sketch", str(hall_fa), str(sk_bin)], check=True)

    asm_fa = tmp_path / "asm.fa"
    asm_fa.write_text(
        f">mt_contig\n{circ_mito}\n"
        f">SUPER_16_MHC\n{dot_microchr}\n"
        f">cobiont_cutibacterium\n{cutibacterium}\n"
        f">centro_satellite\n{satellite}\n"
    )
    decs = {
        d.contig: d
        for d in run_sensor_and_partition_fasta(
            asm_fa,
            tmp_path / "nuclear.fa",
            tmp_path / "organelle.fa",
            tmp_path / "cobionts.fa",
            tmp_path / "audit.tsv",
            sketch_bin=sk_bin,
            trans_macro_per_kb_map={"SUPER_16_MHC": 0.35},
            compositional_outlier_set={"SUPER_16_MHC", "cobiont_cutibacterium"},
        )
    }
    assert decs["mt_contig"].verdict == "ORGANELLE_MITO"
    assert "circularized_bp=16000" in (tmp_path / "organelle.fa").read_text()
    assert decs["SUPER_16_MHC"].verdict == "HOST_RESCUED"
    assert ">SUPER_16_MHC" in (tmp_path / "nuclear.fa").read_text()
    assert decs["cobiont_cutibacterium"].verdict == "CONFIRMED_COBIONT"
    assert ">cobiont_cutibacterium" in (tmp_path / "cobionts.fa").read_text()
    assert decs["centro_satellite"].circular_overlap_bp == 0


def test_cli_assemblyloop_e2e_resume_and_warm_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    rng = random.Random(77)
    chr_seq = "".join(rng.choices("ACGT", k=6000))
    gap_seq = "".join(rng.choices("ACGT", k=400))
    left_part = chr_seq[:2900]
    right_part = chr_seq[3300:]

    # Tile reads across left_part (2900 bp -> scaffold_1) and right_part (2700 bp -> scaffold_2), leaving a 400-bp gap
    reads_fq = tmp_path / "reads.fastq"
    with open(reads_fq, "w") as f:
        for idx, sub in enumerate([
            left_part[:1700], left_part[1000:],
            right_part[:1600], right_part[1000:],
        ]):
            f.write(f"@r{idx}\n{sub}\n+\n{'I'*len(sub)}\n")

    prim_fa = tmp_path / "primary.fa"
    hap_dir = tmp_path / "haps"
    org_fa = tmp_path / "org.fa"
    pre_dir = tmp_path / "pretext"
    sum_tsv = tmp_path / "summary.tsv"
    rep_html = tmp_path / "report.html"
    state_arc = tmp_path / "state.focaloop.tar.zst"

    rc = cli_main([
        "assemblyloop",
        "--sample-name", "toy_sp",
        "--tech", "ont",
        "--mode", "haploid",
        "--long-reads", str(reads_fq),
        "--state-dir", str(tmp_path / "sdir1"),
        "--state-archive", str(state_arc),
        "--out-primary", str(prim_fa),
        "--out-haplotypes-dir", str(hap_dir),
        "--out-organelle", str(org_fa),
        "--out-pretext-dir", str(pre_dir),
        "--out-summary", str(sum_tsv),
        "--out-report", str(rep_html),
    ])
    assert rc == 0
    assert prim_fa.is_file() and (hap_dir / "primary.fasta").is_file()
    assert state_arc.is_file() and "Focaloop AssemblyLoop Report" in rep_html.read_text()

    # Incremental `--resume-state` gap-closing upgrade (>= 3 concordant spanning reads)
    ul_fq = tmp_path / "ul_bridge.fastq"
    with open(ul_fq, "w") as ful:
        for k in range(4):
            bridge = left_part[-(750 + k * 25) :] + gap_seq + right_part[: (750 + k * 25)]
            ful.write(f"@ul{k}\n{bridge}\n+\n{'I'*len(bridge)}\n")
    joined_state = tmp_path / "joined.focaloop.tar.zst"

    q_tbl = tmp_path / "query.tsv"
    q_verd = tmp_path / "verdict.json"
    rc_q = cli_main([
        "query",
        "--state", str(state_arc),
        "--contrast", "agp:join:scaffold_1:scaffold_2",
        "--out-table", str(q_tbl),
        "--out-verdict", str(q_verd),
        "--out-state-archive", str(joined_state),
    ])
    assert rc_q == 0
    verdict = json.loads(q_verd.read_text())
    assert verdict["new_bytes"] == 0 and verdict["mode"] == "agp:join"
    assert verdict["verdict"]["confirmed"] is None
    assert verdict["verdict"]["discovery_pvalue"] is None

    # Resume from joined_state to close the 200-N join gap using ul_fq!
    res_prim = tmp_path / "resumed_primary.fa"
    rc_r = cli_main([
        "assemblyloop",
        "--sample-name", "toy_sp_v2",
        "--resume-state", str(joined_state),
        "--tech", "ont",
        "--ul-reads", str(ul_fq),
        "--state-dir", str(tmp_path / "sdir2"),
        "--out-primary", str(res_prim),
        "--out-haplotypes-dir", str(tmp_path / "haps2"),
        "--out-organelle", str(tmp_path / "org2.fa"),
        "--out-pretext-dir", str(tmp_path / "pre2"),
        "--out-summary", str(tmp_path / "sum2.tsv"),
        "--out-report", str(tmp_path / "rep2.html"),
    ])
    assert rc_r == 0
    assert res_prim.is_file()
    resumed_seq = read_fasta(res_prim)[0][1]
    assert "N" not in resumed_seq and resumed_seq == (left_part + gap_seq + right_part)


def test_assemblyloop_galaxy_xml_passes_strict_linter() -> None:
    import re
    import xml.etree.ElementTree as ET

    tools_dir = REPO_ROOT / "tools" / "focaloop"
    xml_path = tools_dir / "assemblyloop.xml"
    ca_path = tools_dir / "chrom_align.xml"
    assert xml_path.is_file() and ca_path.is_file()

    # 1. AssemblyLoop consumer-grade UX invariants
    root = ET.parse(xml_path).getroot()
    assert root.get("id") == "focaloop_assemblyloop"
    assert root.get("profile") == "@PROFILE@"
    cmd = root.find("command")
    assert cmd is not None and cmd.get("detect_errors") == "exit_code"
    cmd_txt = cmd.text or ""
    assert "@THREADS@" in cmd_txt
    assert "GALAXY_MEMORY_MB" in cmd_txt and '--memory-max-gib "\\$MEM_GIB"' in cmd_txt
    assert "$advanced_options.enable_gap_closing" in cmd_txt

    inputs_el = root.find("inputs")
    assert inputs_el is not None
    top_children = [(c.tag, c.get("name") or c.get("argument")) for c in list(inputs_el)]
    assert top_children == [
        ("conditional", "run_mode"),
        ("conditional", "phasing"),
        ("section", "advanced_options"),
    ]
    assert len(inputs_el.findall(".//conditional[@name='phasing']")) == 1
    assert inputs_el.find("./conditional[@name='run_mode']/param[@name='run_type']").get("display") == "radio"
    assert inputs_el.find("./conditional[@name='phasing']/param[@argument='--mode']").get("display") == "radio"
    hic_dip_params = list(inputs_el.find("./conditional[@name='phasing']/when[@value='hic_diploid']"))
    assert len(hic_dip_params) == 1 and hic_dip_params[0].get("name") == "hic_reads"

    adv = inputs_el.find("./section[@name='advanced_options']")
    assert adv is not None and adv.get("expanded") == "false"
    for toggle in ("include_organelle", "include_summary_tsv", "include_pretext", "emit_cobionts"):
        t_el = adv.find(f"./param[@name='{toggle}']")
        assert t_el is not None and t_el.get("checked") == "false"
    assert adv.find("./param[@name='sample_name_override']") is not None

    outputs = root.find("outputs")
    assert outputs is not None and len(list(outputs)) == 9
    unfiltered_outputs = [o.get("name") for o in list(outputs) if o.find("filter") is None]
    assert unfiltered_outputs == ["primary_assembly", "haplotypes", "assembly_report", "assembly_state"]

    tests_el = root.find("tests")
    assert tests_el is not None and len(tests_el.findall("test")) >= 2
    test_list = tests_el.findall("test")
    assert test_list[0].get("expect_num_outputs") == "4"
    assert test_list[1].get("expect_num_outputs") == "7"
    td_file = tools_dir / "test-data" / "assemblyloop" / "reads.fastq"
    ref_file = tools_dir / "test-data" / "assemblyloop" / "ref.fasta"
    assert td_file.is_file() and td_file.stat().st_size < 100_000
    assert ref_file.is_file() and ref_file.stat().st_size < 50_000

    # 2. ChromAlign consumer-grade UX invariants
    ca_root = ET.parse(ca_path).getroot()
    assert "reference alignment identity (qv-scale)" in (ca_root.findtext("description") or "").lower()
    ca_inputs = ca_root.find("inputs")
    assert ca_inputs is not None
    ca_top = [(c.tag, c.get("name") or c.get("argument")) for c in list(ca_inputs)]
    assert ca_top == [
        ("param", "--asm-fasta"),
        ("conditional", "ref_source"),
        ("section", "advanced_options"),
    ]
    assert ca_inputs.find("./conditional[@name='ref_source']/param[@name='source']").get("display") == "radio"
    ca_adv = ca_inputs.find("./section[@name='advanced_options']")
    assert ca_adv is not None and ca_adv.get("expanded") == "false"
    assert ca_adv.find("./param[@name='include_summary_json']").get("checked") == "false"
    assert ca_adv.find("./param[@argument='--sample-label']") is not None
    ca_unfiltered = [o.get("name") for o in list(ca_root.find("outputs")) if o.find("filter") is None]
    assert ca_unfiltered == ["chrom_align_tsv", "synteny_svg", "chrom_align_report"]

    # 3. Zero orphaned params + optional official Galaxy XSD & lint check
    for w_path in (xml_path, ca_path):
        w_root = ET.parse(w_path).getroot()
        w_cmd = (w_root.findtext("command") or "") + "\n" + "\n".join(
            cf.text or "" for cf in w_root.findall(".//configfile")
        )
        for p_el in w_root.findall(".//inputs//param"):
            pname = p_el.get("name") or (p_el.get("argument") or "").lstrip("-").replace("-", "_")
            assert re.search(r"(?:[$]|[.]|\[['\"])" + re.escape(pname) + r"\b", w_cmd), (
                f"Orphaned param {pname!r} in {w_path.name}"
            )
    try:
        import lxml.etree as etree
        from galaxy.tool_util import lint as gx_lint, parser as gx_parser
    except ImportError:
        return
    xsd_env = os.environ.get("GALAXY_XSD_PATH", "")
    xsd_schema = etree.XMLSchema(etree.parse(xsd_env)) if (xsd_env and Path(xsd_env).is_file()) else None
    for w_path in (xml_path, ca_path):
        ts = gx_parser.get_tool_source(str(w_path))
        ctx = gx_lint.LintContext("all")
        gx_lint.lint_tool_source_with(ctx, ts)
        assert not ctx.error_messages, ctx.error_messages
        assert not ctx.warn_messages, ctx.warn_messages
        if xsd_schema is not None:
            assert xsd_schema.validate(ts.xml_tree), xsd_schema.error_log


def test_assemblyloop_stage1_ul_filtering_and_graph_bridging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage-1 --ul-reads filters short ONT fragments via asm_trim_core and bridges disjoint HiFi islands."""
    import random

    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    rng = random.Random(20261210)
    left_island = "".join(rng.choices("ACGT", k=3000))
    repeat_bridge = "".join(rng.choices("ACGT", k=1200))
    right_island = "".join(rng.choices("ACGT", k=3000))
    true_chrom = left_island + repeat_bridge + right_island

    hifi_fq = tmp_path / "hifi.fq"
    with open(hifi_fq, "w", encoding="ascii") as fh:
        for i in range(4):
            fh.write(f"@hifi_l_{i}\n{left_island}\n+\n{'I' * len(left_island)}\n")
            fh.write(f"@hifi_r_{i}\n{right_island}\n+\n{'I' * len(right_island)}\n")

    # Mix short (<4000 bp) ONT junk reads with ultra-long (>=5000 bp) spanning reads
    ul_fq = tmp_path / "ont_ul.fq"
    short_junk = "".join(rng.choices("ACGT", k=1500))
    ul_span = left_island[-2000:] + repeat_bridge + right_island[:2000]  # 5200 bp
    with open(ul_fq, "w", encoding="ascii") as fu:
        for j in range(5):
            fu.write(f"@ont_short_{j}\n{short_junk}\n+\n{'I' * len(short_junk)}\n")
        for u in range(3):
            fu.write(f"@ont_ul_{u}\n{ul_span}\n+\n{'I' * len(ul_span)}\n")

    out_prim = tmp_path / "ul_bridged_primary.fa"
    out_sum = tmp_path / "ul_bridged_summary.tsv"
    sdir = tmp_path / "ul_bridged_state"
    rc = cli_main([
        "assemblyloop",
        "--sample-name", "horse_toy",
        "--tech", "hifi",
        "--mode", "primary_alt",
        "--genome-size-bp", str(len(true_chrom)),
        "--long-reads", str(hifi_fq),
        "--ul-reads", str(ul_fq),
        "--ul-min-len", "4000",
        "--max-ul-cov", "100.0",
        "--compleasm-lineage", "none",
        "--state-dir", str(sdir),
        "--out-primary", str(out_prim),
        "--out-haplotypes-dir", str(tmp_path / "haps"),
        "--out-organelle", str(tmp_path / "org.fa"),
        "--out-pretext-dir", str(tmp_path / "pre"),
        "--out-summary", str(out_sum),
        "--out-report", str(tmp_path / "rep.html"),
    ])
    assert rc == 0
    recs = read_fasta(out_prim)
    assert len(recs) == 1 and recs[0][1] == true_chrom
    from focaloop.engine import STATE_META

    meta = json.loads((sdir / STATE_META).read_text(encoding="utf-8"))
    assert meta["ul_stage1"]["enabled"] is True
    assert meta["ul_stage1"]["short_discarded"] == 5
    assert meta["ul_stage1"]["kept_reads"] == 3
    sum_txt = out_sum.read_text(encoding="utf-8")
    assert "ul_stage1_enabled\tTrue" in sum_txt
    assert "ul_stage1_short_discarded\t5" in sum_txt
    assert "ul_stage1_kept_reads\t3" in sum_txt


def test_compleasm_readonly_db_overlay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read-only CVMFS/container compleasm_db mounts succeed via writable work_dir symlink overlay."""
    from focaloop.runners_assemblyloop import _run_compleasm_if_available

    ro_db = tmp_path / "ro_compleasm_db"
    lin_dir = ro_db / "mammalia_odb12"
    lin_dir.mkdir(parents=True)
    (lin_dir / "hmms").mkdir()
    hash_file = ro_db / "file_versions.tsv.hash"
    hash_file.write_text("deadbeef\n", encoding="utf-8")
    (ro_db / "file_versions.tsv").write_text("mammalia_odb12\t1\n", encoding="utf-8")

    fake_bin_dir = tmp_path / "bin"
    fake_bin_dir.mkdir()
    fake_compleasm = fake_bin_dir / "compleasm"
    fake_compleasm.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out_d = pathlib.Path(args[args.index('-o') + 1])\n"
        "lib_d = pathlib.Path(args[args.index('-L') + 1])\n"
        "lin = args[args.index('-l') + 1]\n"
        "# Reproduce upstream compleasm opening file_versions.tsv.hash for write\n"
        "with open(lib_d / 'file_versions.tsv.hash', 'a', encoding='utf-8') as fh:\n"
        "    fh.write('')\n"
        "assert (lib_d / lin).is_dir()\n"
        "(out_d / lin).mkdir(parents=True, exist_ok=True)\n"
        "(out_d / 'summary.txt').write_text('S:98.50%, 985\\nD:0.50%, 5\\nF:0.50%, 5\\nM:0.50%, 5\\nN:1000\\n')\n"
        "(out_d / lin / 'full_table.tsv').write_text('#Busco id\\tStatus\\tSequence\\nB1\\tSingle\\tctg1\\n')\n",
        encoding="utf-8",
    )
    fake_compleasm.chmod(0o755)
    asm_fa = tmp_path / "asm.fa"
    asm_fa.write_text(">ctg1\n" + ("ACGT" * 500) + "\n", encoding="ascii")
    work_d = tmp_path / "work"
    work_d.mkdir()

    hash_file.chmod(0o444)
    ro_db.chmod(0o555)
    try:
        monkeypatch.setenv("FOCALOOP_COMPLEASM_DB", str(ro_db))
        monkeypatch.setenv("PATH", f"{fake_bin_dir}:{os.environ.get('PATH', '')}")
        stats, per_ctg, ft, status = _run_compleasm_if_available(
            asm_fa, "mammalia_odb12", threads=2, work_dir=work_d, genome_size_bp=2_650_000_000
        )
        assert status == "OK(mammalia_odb12)"
        assert stats is not None and float(stats["S"]) == 98.5
        assert per_ctg.get("ctg1") == 1 and ft is not None and ft.is_file()
    finally:
        ro_db.chmod(0o755)
        hash_file.chmod(0o644)


def test_assemblyloop_resume_state_late_hic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Late-arriving Hi-C on --resume-state scaffolds saved primary contigs with YaHS --no-contig-ec and emits Pretext."""
    from focaloop.engine import STATE_META

    monkeypatch.setenv("FOCALOOP_ALLOW_TOY_FALLBACK", "1")
    rng = random.Random(20261211)

    def _rand_unique_seq(n: int) -> str:
        return "".join(rng.choices("ACGT", k=n))

    ctg_a = _rand_unique_seq(20_000)
    ctg_b = _rand_unique_seq(18_000)

    # Day 1: HiFi + Stage-1 UL contig-only run (two disjoint chromosome arms)
    hifi_fq = tmp_path / "day1_hifi.fq"
    with open(hifi_fq, "w", encoding="ascii") as fh:
        for i in range(3):
            fh.write(f"@hf_a_{i}\n{ctg_a}\n+\n{'I' * len(ctg_a)}\n")
            fh.write(f"@hf_b_{i}\n{ctg_b}\n+\n{'I' * len(ctg_b)}\n")

    ul_fq = tmp_path / "day1_ul.fq"
    with open(ul_fq, "w", encoding="ascii") as fu:
        fu.write(f"@ul_a\n{ctg_a}\n+\n{'I' * len(ctg_a)}\n")

    state_day1 = tmp_path / "day1.state.tar.zst"
    prim_day1 = tmp_path / "day1_primary.fa"
    org_day1 = tmp_path / "day1_org.fa"
    rc1 = cli_main([
        "assemblyloop",
        "--sample-name", "eprz_late_hic",
        "--tech", "hifi",
        "--mode", "primary_alt",
        "--genome-size-bp", "38000",
        "--long-reads", str(hifi_fq),
        "--ul-reads", str(ul_fq),
        "--ul-min-len", "18000",
        "--compleasm-lineage", "none",
        "--state-dir", str(tmp_path / "sdir_day1"),
        "--state-archive", str(state_day1),
        "--out-primary", str(prim_day1),
        "--out-haplotypes-dir", str(tmp_path / "haps_day1"),
        "--out-organelle", str(org_day1),
        "--out-pretext-dir", str(tmp_path / "pre_day1"),
        "--out-summary", str(tmp_path / "sum_day1.tsv"),
        "--out-report", str(tmp_path / "rep_day1.html"),
    ])
    assert rc1 == 0
    recs_day1 = read_fasta(prim_day1)
    assert len(recs_day1) == 2

    # Inject a pre-extracted mitogenome into Day-1 state archive to verify Day-2 late-Hi-C resume preserves it
    sdir_d1 = tmp_path / "sdir_day1"
    (sdir_d1 / "organelle.fa").write_text(">mt_circular\n" + _rand_unique_seq(16_000) + "\n", encoding="ascii")
    from focaloop.archive import pack_state

    pack_state(sdir_d1, state_day1)

    # Day 2: Late-arriving paired-end Hi-C links the right end of ctg_a to the left end of ctg_b
    def _revcomp(s: str) -> str:
        return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]

    hic_r1 = tmp_path / "day2_hic_R1.fq"
    hic_r2 = tmp_path / "day2_hic_R2.fq"
    with open(hic_r1, "w", encoding="ascii") as f1, open(hic_r2, "w", encoding="ascii") as f2:
        pid = 0
        # Intra-contig pairs across ctg_a and ctg_b
        for s_body in (ctg_a, ctg_b):
            for p1 in range(500, len(s_body) - 3000, 600):
                p2 = min(len(s_body) - 200, p1 + 1800)
                r1_s = s_body[p1 : p1 + 150]
                r2_s = _revcomp(s_body[p2 - 150 : p2])
                f1.write(f"@hic_{pid}/1\n{r1_s}\n+\n{'I' * 150}\n")
                f2.write(f"@hic_{pid}/2\n{r2_s}\n+\n{'I' * 150}\n")
                pid += 1
        # Dense inter-contig proximity-ligation pairs linking tail of ctg_a to head of ctg_b
        for off in range(0, 6000, 120):
            pa = len(ctg_a) - 6500 + off
            pb = 300 + (off % 5500)
            r1_s = ctg_a[pa : pa + 150]
            r2_s = _revcomp(ctg_b[pb : pb + 150])
            for dup_shift in (0, 7):
                r1_u = ctg_a[pa + dup_shift : pa + dup_shift + 150]
                r2_u = _revcomp(ctg_b[pb + dup_shift : pb + dup_shift + 150])
                f1.write(f"@hic_{pid}/1\n{r1_u}\n+\n{'I' * 150}\n")
                f2.write(f"@hic_{pid}/2\n{r2_u}\n+\n{'I' * 150}\n")
                pid += 1

    prim_day2 = tmp_path / "day2_primary.fa"
    org_day2 = tmp_path / "day2_org.fa"
    pre_day2 = tmp_path / "pre_day2"
    rep_day2 = tmp_path / "rep_day2.html"
    sdir_day2 = tmp_path / "sdir_day2"
    state_day2 = tmp_path / "day2.state.tar.zst"
    rc2 = cli_main([
        "assemblyloop",
        "--sample-name", "eprz_late_hic",
        "--resume-state", str(state_day1),
        "--hic-r1", str(hic_r1),
        "--hic-r2", str(hic_r2),
        "--compleasm-lineage", "none",
        "--state-dir", str(sdir_day2),
        "--state-archive", str(state_day2),
        "--out-primary", str(prim_day2),
        "--out-haplotypes-dir", str(tmp_path / "haps_day2"),
        "--out-organelle", str(org_day2),
        "--out-pretext-dir", str(pre_day2),
        "--out-summary", str(tmp_path / "sum_day2.tsv"),
        "--out-report", str(rep_day2),
    ])
    assert rc2 == 0
    meta2 = json.loads((sdir_day2 / STATE_META).read_text(encoding="utf-8"))
    assert meta2["effective_mode"] == "resume_hic_primary_alt"
    assert meta2["yahs_no_contig_ec"] is True
    assert meta2["ul_stage1_preserved"] is True
    assert meta2["organelle_status"] == "FOUND(1)"
    assert org_day2.is_file() and org_day2.stat().st_size >= 15_000
    assert (pre_day2 / "hap1.pretext").is_file()
    assert len(meta2["hap1_waves"]) >= 1
    recs_day2 = read_fasta(prim_day2)
    assert len(recs_day2) <= len(recs_day1)
    assert sum(len(s) for _, s, *_ in recs_day2) >= 38_000
    assert "Resume Hi-C Phasing Note" in rep_day2.read_text(encoding="utf-8")
