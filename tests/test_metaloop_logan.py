"""Regression tests for MetaLoop abundance-weighted Logan unitig profiling and P0.4 route safeguards."""

from __future__ import annotations

import gzip
from pathlib import Path
import random

import numpy as np
import pandas as pd
import pytest

from benchmarks.simulation.logan_synth import build_logan_unitigs
from focaloop.metaloop.db_resolver import resolve_amr_vf_db, resolve_metaloop_data_asset
from focaloop.metaloop.io_ingest import open_text_any
from focaloop.metaloop.logan_meta import resolve_metaloop_logan_cohort
from focaloop.metaloop.runner import run_metaloop_galaxy


def _load_species_marker_templates(target_clades: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Load real bundled species marker sequences for the requested clades."""
    mp = resolve_metaloop_data_asset("shotgun_species_markers.fasta.gz", required=True)
    assert mp is not None
    out: dict[str, list[tuple[str, str]]] = {c: [] for c in target_clades}
    cur_hdr = ""
    cur_clade = ""
    cur_seq: list[str] = []
    with gzip.open(mp, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_clade in out and cur_seq:
                    out[cur_clade].append((cur_hdr, "".join(cur_seq).upper()))
                cur_hdr = ln[1:].strip().split()[0]
                parts = cur_hdr.split("|")
                cur_clade = parts[1] if len(parts) >= 2 else parts[0]
                cur_seq = []
            elif cur_clade in out:
                cur_seq.append(ln.strip())
        if cur_clade in out and cur_seq:
            out[cur_clade].append((cur_hdr, "".join(cur_seq).upper()))
    for c in target_clades:
        assert len(out[c]) >= 8, f"Expected >=8 bundled markers for {c}, got {len(out[c])}"
    return out


def _load_first_amr_gene() -> tuple[str, str]:
    amr_ref = resolve_amr_vf_db(None, panel="amr")
    assert amr_ref.path.is_file()
    cur_id = ""
    cur_seq: list[str] = []
    with open_text_any(amr_ref.path) as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur_id and len("".join(cur_seq)) >= 600:
                    return cur_id.split("|")[0], "".join(cur_seq).upper()
                cur_id = ln[1:].strip().split()[0]
                cur_seq = []
            else:
                cur_seq.append(ln.strip())
    assert cur_id and cur_seq
    return cur_id.split("|")[0], "".join(cur_seq).upper()


def _simulate_pe_shotgun_from_templates(
    templates: list[tuple[str, float]],
    r1_out: Path,
    r2_out: Path,
    *,
    read_len: int = 125,
    insert_len: int = 260,
    err_rate: float = 0.002,
    seed: int = 42,
) -> None:
    """Simulate paired-end shotgun FASTQ reads across templates at specified per-base read depths."""
    rng = random.Random(seed)
    comp = str.maketrans("ACGT", "TGCA")
    bases = "ACGT"
    q_line = "I" * read_len
    rec_idx = 0
    with gzip.open(r1_out, "wt", encoding="ascii") as f1, gzip.open(r2_out, "wt", encoding="ascii") as f2:
        for seq_raw, depth in templates:
            # Pad short marker templates slightly with deterministic flanking sequence so terminal bases get full PE coverage
            flank = "".join(bases[(i * 7 + 3) % 4] for i in range(180))
            seq = flank + seq_raw + flank
            L = len(seq)
            if L < insert_len + 10:
                continue
            n_pairs = max(1, int(round(depth * L / (2.0 * read_len))))
            for _ in range(n_pairs):
                st = rng.randint(0, L - insert_len)
                frag = seq[st : st + insert_len]
                m1 = list(frag[:read_len])
                m2 = list(frag[-read_len:].translate(comp)[::-1])
                if err_rate > 0.0:
                    for m in (m1, m2):
                        for i in range(read_len):
                            if rng.random() < err_rate:
                                orig = m[i]
                                alt = bases[(bases.find(orig) + rng.randint(1, 3)) % 4] if orig in bases else "A"
                                m[i] = alt
                rec_idx += 1
                s1 = "".join(m1)
                s2 = "".join(m2)
                f1.write(f"@r{rec_idx}/1\n{s1}\n+\n{q_line}\n")
                f2.write(f"@r{rec_idx}/2\n{s2}\n+\n{q_line}\n")


def test_metaloop_logan_abundance_weighted_taxonomy_amr_and_strains(tmp_path: Path) -> None:
    """Abundance-weighted Logan unitig route must preserve skewed species ratios, AMR detection, and shared strains."""
    clades = [
        "s__Escherichia_coli",
        "s__Staphylococcus_aureus",
        "s__Listeria_monocytogenes",
    ]
    markers = _load_species_marker_templates(clades)
    amr_sym, amr_seq = _load_first_amr_gene()

    # Two samples sharing the exact same strains at skewed abundances:
    # Sample 1: 50x : 15x : 5x  (71.43% : 21.43% : 7.14%)
    # Sample 2: 10x : 45x : 15x (14.29% : 64.29% : 21.43%)
    sample_depths = [
        ("mock_s1", [50.0, 15.0, 5.0]),
        ("mock_s2", [10.0, 45.0, 15.0]),
    ]
    r1_files: list[Path] = []
    r2_files: list[Path] = []
    unitig_files: list[Path] = []
    sids: list[str] = []

    for idx, (sid, depths) in enumerate(sample_depths):
        sids.append(sid)
        tpls: list[tuple[str, float]] = []
        for c, dp in zip(clades, depths):
            for _hdr, mseq in markers[c][:20]:
                tpls.append((mseq, dp))
        tpls.append((amr_seq, 30.0))
        r1 = tmp_path / f"{sid}_R1.fastq.gz"
        r2 = tmp_path / f"{sid}_R2.fastq.gz"
        _simulate_pe_shotgun_from_templates(tpls, r1, r2, read_len=125, seed=100 + idx)
        ufa = tmp_path / f"{sid}.unitigs.fa"
        u_info = build_logan_unitigs([r1, r2], ufa, sid, abundance_min=2)
        assert u_info["n_unitigs"] > 10
        r1_files.append(r1)
        r2_files.append(r2)
        unitig_files.append(ufa)

    # 1. Run MetaLoop through abundance-weighted Logan unitig route
    st_logan = run_metaloop_galaxy(
        mode="auto",
        reads=unitig_files,
        read_ids=sids,
        logan_mode="logan_only",
        adaptive_stop=False,
        out_abundance=tmp_path / "logan_abund.tsv",
        out_taxonomy=tmp_path / "logan_tax.tsv",
        out_amr=tmp_path / "logan_amr.tsv",
        out_report=tmp_path / "logan_report.html",
        state_dir=tmp_path / "logan_state",
        threads=2,
    )
    assert st_logan["summary"]["effective_mode"] == "shotgun"
    assert st_logan["summary"]["quantification_route"] == "logan_unitigs"
    assert st_logan["summary"]["stop_reason"] == "logan_unitigs_complete"

    meta_pq = pd.read_parquet(tmp_path / "logan_state" / "sample_metadata.parquet")
    assert set(meta_pq["quantification_route"]) == {"logan_unitigs"}

    # 2. Run MetaLoop through full-depth raw FASTQ route
    st_raw = run_metaloop_galaxy(
        mode="shotgun",
        reads_r1=r1_files,
        reads_r2=r2_files,
        read_ids=sids,
        logan_mode="off",
        adaptive_stop=False,
        out_abundance=tmp_path / "raw_abund.tsv",
        out_taxonomy=tmp_path / "raw_tax.tsv",
        out_amr=tmp_path / "raw_amr.tsv",
        out_report=tmp_path / "raw_report.html",
        state_dir=tmp_path / "raw_state",
        threads=2,
    )
    assert st_raw["summary"]["quantification_route"] == "raw_reads"

    ab_lg = pd.read_csv(tmp_path / "logan_abund.tsv", sep="\t").set_index("feature_id")
    ab_rw = pd.read_csv(tmp_path / "raw_abund.tsv", sep="\t").set_index("feature_id")
    assert set(ab_lg.index) == set(ab_rw.index)
    ab_lg.index = [str(i).split("|")[0] for i in ab_lg.index]
    ab_rw.index = [str(i).split("|")[0] for i in ab_rw.index]

    # Exact taxon set (100% recall, 100% precision) and skewed relative abundance agreement within 5 percentage points
    assert set(ab_lg.index) == set(clades)
    assert set(ab_rw.index) == set(clades)
    for sid in sids:
        v_lg = ab_lg.loc[clades, sid].to_numpy(dtype=float)
        v_rw = ab_rw.loc[clades, sid].to_numpy(dtype=float)
        max_abs_err = float(np.max(np.abs(v_lg - v_rw)))
        assert max_abs_err <= 5.0, f"{sid}: Logan={v_lg} vs Raw={v_rw} (max diff {max_abs_err:.2f} pct pts)"
        assert list(np.argsort(-v_lg)) == list(np.argsort(-v_rw))

    # AMR gene detected in both samples and shared strains detected across mock_s1 vs mock_s2
    amr_lg = pd.read_csv(tmp_path / "logan_amr.tsv", sep="\t")
    assert len(amr_lg) >= 2
    assert set(amr_lg["sample_id"]) == set(sids)
    assert st_logan["summary"]["n_strain_events"] >= 3


def test_metaloop_p0_4_forbids_mixed_logan_and_raw_cohorts(tmp_path: Path, monkeypatch) -> None:
    """MetaLoop must refuse mixed Logan unitig and raw FASTQ cohorts and fall back uniformly on partial SRA availability."""
    u_fa = tmp_path / "s1.unitigs.fa"
    u_fa.write_text(">0 LN:i:60 KC:i:300 ka:f:10.0\n" + ("ACGT" * 15) + "\n", encoding="utf-8")
    raw_fq = tmp_path / "s2.fastq"
    raw_fq.write_text("@r1\n" + ("ACGT" * 20) + "\n+\n" + ("I" * 80) + "\n", encoding="utf-8")

    # 1. Mixed local Logan unitig FASTA + local raw FASTQ refused even in --logan-mode auto
    with pytest.raises(ValueError, match="Mixing Logan unitigs"):
        run_metaloop_galaxy(
            mode="shotgun",
            reads=[u_fa, raw_fq],
            read_ids=["s1", "s2"],
            logan_mode="auto",
            out_report=tmp_path / "mix_rep.html",
            state_dir=tmp_path / "mix_state",
        )

    # 2. Local Logan unitig FASTA with --logan-mode off refused
    with pytest.raises(ValueError, match="cannot be quantified with --logan-mode off"):
        run_metaloop_galaxy(
            mode="shotgun",
            reads=[u_fa],
            read_ids=["s1"],
            logan_mode="off",
            out_report=tmp_path / "off_rep.html",
            state_dir=tmp_path / "off_state",
        )

    # 3. Partial INSDC Logan availability (1/2 available): uniform raw fallback in auto, refusal in logan_only
    acc_txt = tmp_path / "accs.txt"
    acc_txt.write_text("SRR100001\nSRR100002\n", encoding="utf-8")
    monkeypatch.setattr(
        "focaloop.metaloop.logan_meta.probe_logan_runs",
        lambda accs, **kw: {
            "logan_runs": ["SRR100001"],
            "fallback_runs": ["SRR100002"],
            "probes": {
                "SRR100001": {"accession": "SRR100001", "available": True, "content_length": 50000, "url": "https://s3.amazonaws.com/logan-pub/u/SRR100001/SRR100001.unitigs.fa.zst"},
                "SRR100002": {"accession": "SRR100002", "available": False, "content_length": 0, "url": ""},
            },
        },
    )
    route_auto, specs_auto = resolve_metaloop_logan_cohort(
        logan_mode="auto",
        mode="shotgun",
        reads=None,
        reads_r1=None,
        reads_r2=None,
        read_ids=None,
        single_read_ids=None,
        sra_accession_list=acc_txt,
        manifest_path=None,
        meta_df=None,
        feature_table_path=None,
        otu_tables=None,
        demux_qza=None,
        mux_r1=None,
        assemblies=None,
    )
    assert route_auto == "raw_reads"
    assert specs_auto == []

    with pytest.raises(ValueError, match="unavailable: SRR100002"):
        resolve_metaloop_logan_cohort(
            logan_mode="logan_only",
            mode="shotgun",
            reads=None,
            reads_r1=None,
            reads_r2=None,
            read_ids=None,
            single_read_ids=None,
            sra_accession_list=acc_txt,
            manifest_path=None,
            meta_df=None,
            feature_table_path=None,
            otu_tables=None,
            demux_qza=None,
            mux_r1=None,
            assemblies=None,
        )
