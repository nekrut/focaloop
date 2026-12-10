#!/usr/bin/env python3
"""Metagenomics scorer (Task T3 in benchmarks/logan_panel/PLAN.md).

Scores taxonomic profiles from:
  - ``metaloop_logan``   (``focaloop metaloop --mode shotgun --logan-mode logan_only``)
  - ``metaloop_reads``   (``focaloop metaloop --mode shotgun --logan-mode off``)
  - ``sylph_reads``      (independent ``sylph profile`` against GTDB-r220)
  - ``sylph_logan``      (prototype ``sylph profile`` on multiplicity-weighted Logan unitigs)

Computes:
  1. Against mock ground truth (``M01``-``M05``): species and genus precision, recall, F1,
     false-positive count and mass, L1 abundance error, Bray-Curtis dissimilarity, Spearman r,
     and ``lowest_true_abundance_detected`` (both gDNA % and taxonomic copy %).
  2. Pairwise concordance across arms (``M01``-``M08``): species/genus Jaccard, recall of
     ``reads`` by abundance tier (``<0.1%``, ``0.1-0.5%``, ``0.5-2%``, ``>=2%``), L1 error,
     Bray-Curtis, Spearman r, and lowest read-profile abundance detected by Logan.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Taxonomic synonym table (NCBI <-> GTDB r220 nomenclature renames)
SPECIES_SYNONYMS: dict[str, str] = {
    "limosilactobacillus fermentum": "lactobacillus fermentum",
    "bacillus spizizenii": "bacillus subtilis",
    "bacillus intestinalis": "bacillus subtilis",
    "schaalia odontolytica": "actinomyces odontolyticus",
    "pauljensenia odontolytica": "actinomyces odontolyticus",
    "phocaeicola vulgatus": "bacteroides vulgatus",
    "cutibacterium acnes": "propionibacterium acnes",
    "cereibacter sphaeroides": "rhodobacter sphaeroides",
    "lacticaseibacillus casei": "lactobacillus casei",
    "lactiplantibacillus plantarum": "lactobacillus plantarum",
    "echinicola vietnamensis": "echinicola vietnamensis",
    "frateuria aurantia": "frateuria aurantia",
    "natronococcus occultus": "natronococcus occultus",
    "halovivax ruber": "halovivax ruber",
    "natronorubrum bangense": "natronorubrum bangense",
    "desulfosporosinus acidiphilus": "desulfosporosinus acidiphilus",
    "desulfosporosinus meridiei": "desulfosporosinus meridiei",
    "desulfotomaculum gibsoniae": "desulfotomaculum gibsoniae",
    "sporotomaculum gibsoniae": "desulfotomaculum gibsoniae",
    "desulfallas gibsoniae": "desulfotomaculum gibsoniae",
    "allomeiothermus silvanus": "meiothermus silvanus",
    "sediminispirochaeta smaragdinae": "spirochaeta smaragdinae",
    "stutzerimonas stutzeri": "pseudomonas stutzeri",
    "sarcina perfringens": "clostridium perfringens",
    "hungateiclostridium thermocellum": "clostridium thermocellum",
    "acetivibrio thermocellus": "clostridium thermocellum",
    "salmonella arizonae": "salmonella enterica",
    "thermobacillus xylanilyticus": "thermobacillus composti",
    "echinicola": "echinicola",
}

GENUS_SYNONYMS: dict[str, str] = {
    "limosilactobacillus": "lactobacillus",
    "schaalia": "actinomyces",
    "pauljensenia": "actinomyces",
    "phocaeicola": "bacteroides",
    "cutibacterium": "propionibacterium",
    "cereibacter": "rhodobacter",
    "sporotomaculum": "desulfotomaculum",
    "desulfallas": "desulfotomaculum",
    "allomeiothermus": "meiothermus",
    "sediminispirochaeta": "spirochaeta",
    "stutzerimonas": "pseudomonas",
    "sarcina": "clostridium",
    "hungateiclostridium": "clostridium",
    "acetivibrio": "clostridium",
}

# Official mock community compositions (bacterial prokaryotic percentages normalized to 100
# for prokaryotic GTDB/marker databases, plus full gDNA_pct including eukaryotes where applicable).
MOCK_TRUTHS: dict[str, dict[str, dict[str, float]]] = {
    # ZymoBIOMICS D6300 Even (prokaryotic genome-copy % across the 8 bacteria; gDNA is 12% each + 2%x2 yeasts)
    "M01_zymo_even": {
        "lactobacillus fermentum": {"copy_pct": 19.22, "gdna_pct": 12.0},
        "staphylococcus aureus": {"copy_pct": 15.65, "gdna_pct": 12.0},
        "enterococcus faecalis": {"copy_pct": 14.93, "gdna_pct": 12.0},
        "listeria monocytogenes": {"copy_pct": 14.21, "gdna_pct": 12.0},
        "bacillus subtilis": {"copy_pct": 10.53, "gdna_pct": 12.0},
        "salmonella enterica": {"copy_pct": 9.00, "gdna_pct": 12.0},
        "escherichia coli": {"copy_pct": 8.69, "gdna_pct": 12.0},
        "pseudomonas aeruginosa": {"copy_pct": 6.24, "gdna_pct": 12.0},
    },
    # ZymoBIOMICS D6310 Log (8 bacteria spanning 6 orders of magnitude)
    "M02_zymo_log": {
        "listeria monocytogenes": {"copy_pct": 96.35, "gdna_pct": 89.1},
        "pseudomonas aeruginosa": {"copy_pct": 2.81, "gdna_pct": 8.9},
        "bacillus subtilis": {"copy_pct": 0.69, "gdna_pct": 0.89},
        "salmonella enterica": {"copy_pct": 0.059, "gdna_pct": 0.089},
        "escherichia coli": {"copy_pct": 0.058, "gdna_pct": 0.089},
        "lactobacillus fermentum": {"copy_pct": 0.015, "gdna_pct": 0.0089},
        "enterococcus faecalis": {"copy_pct": 0.0010, "gdna_pct": 0.00089},
        "staphylococcus aureus": {"copy_pct": 0.00010, "gdna_pct": 0.000089},
    },
    # HMP Mock Even (HM-782D: 20 bacterial species, equal 16S rRNA operons ~ 100k copies/uL; genome-copy % adjusted by rrn copy number)
    "M03_hmp_mock_even": {
        "acinetobacter baumannii": {"copy_pct": 4.55, "gdna_pct": 5.0},
        "actinomyces odontolyticus": {"copy_pct": 9.10, "gdna_pct": 5.0},
        "bacillus cereus": {"copy_pct": 2.10, "gdna_pct": 5.0},
        "bacteroides vulgatus": {"copy_pct": 3.90, "gdna_pct": 5.0},
        "clostridium beijerinckii": {"copy_pct": 1.95, "gdna_pct": 5.0},
        "deinococcus radiodurans": {"copy_pct": 9.10, "gdna_pct": 5.0},
        "enterococcus faecalis": {"copy_pct": 6.82, "gdna_pct": 5.0},
        "escherichia coli": {"copy_pct": 3.90, "gdna_pct": 5.0},
        "helicobacter pylori": {"copy_pct": 13.65, "gdna_pct": 5.0},
        "lactobacillus gasseri": {"copy_pct": 4.55, "gdna_pct": 5.0},
        "listeria monocytogenes": {"copy_pct": 4.55, "gdna_pct": 5.0},
        "neisseria meningitidis": {"copy_pct": 6.82, "gdna_pct": 5.0},
        "propionibacterium acnes": {"copy_pct": 9.10, "gdna_pct": 5.0},
        "pseudomonas aeruginosa": {"copy_pct": 6.82, "gdna_pct": 5.0},
        "rhodobacter sphaeroides": {"copy_pct": 9.10, "gdna_pct": 5.0},
        "staphylococcus aureus": {"copy_pct": 4.55, "gdna_pct": 5.0},
        "staphylococcus epidermidis": {"copy_pct": 5.46, "gdna_pct": 5.0},
        "streptococcus agalactiae": {"copy_pct": 3.90, "gdna_pct": 5.0},
        "streptococcus mutans": {"copy_pct": 5.46, "gdna_pct": 5.0},
        "streptococcus pneumoniae": {"copy_pct": 6.82, "gdna_pct": 5.0},
    },
    # HMP Mock Staggered (HM-783D: 20 species across 4 log10 tiers: 1e3, 1e4, 1e5, 1e6 16S copies/uL)
    "M04_hmp_mock_staggered": {
        "acinetobacter baumannii": {"copy_pct": 0.14, "gdna_pct": 0.17},
        "actinomyces odontolyticus": {"copy_pct": 0.028, "gdna_pct": 0.017},
        "bacillus cereus": {"copy_pct": 0.65, "gdna_pct": 1.70},
        "bacteroides vulgatus": {"copy_pct": 0.012, "gdna_pct": 0.017},
        "clostridium beijerinckii": {"copy_pct": 0.60, "gdna_pct": 1.70},
        "deinococcus radiodurans": {"copy_pct": 0.028, "gdna_pct": 0.017},
        "enterococcus faecalis": {"copy_pct": 0.021, "gdna_pct": 0.017},
        "escherichia coli": {"copy_pct": 12.10, "gdna_pct": 17.0},
        "helicobacter pylori": {"copy_pct": 0.42, "gdna_pct": 0.17},
        "lactobacillus gasseri": {"copy_pct": 0.14, "gdna_pct": 0.17},
        "listeria monocytogenes": {"copy_pct": 0.14, "gdna_pct": 0.17},
        "neisseria meningitidis": {"copy_pct": 0.21, "gdna_pct": 0.17},
        "propionibacterium acnes": {"copy_pct": 0.28, "gdna_pct": 0.17},
        "pseudomonas aeruginosa": {"copy_pct": 2.11, "gdna_pct": 1.70},
        "rhodobacter sphaeroides": {"copy_pct": 28.20, "gdna_pct": 17.0},
        "staphylococcus aureus": {"copy_pct": 1.41, "gdna_pct": 1.70},
        "staphylococcus epidermidis": {"copy_pct": 16.90, "gdna_pct": 17.0},
        "streptococcus agalactiae": {"copy_pct": 1.21, "gdna_pct": 1.70},
        "streptococcus mutans": {"copy_pct": 16.90, "gdna_pct": 17.0},
        "streptococcus pneumoniae": {"copy_pct": 0.021, "gdna_pct": 0.017},
    },
    # MBARC-26 (Singer et al. 2016 Sci Data 3:160081 Table 2 genome sizes & Supplementary Table 1 Illumina mapped-% across all 26 finished strains)
    "M05_mbarc26": {
        "desulfosporosinus acidiphilus": {"copy_pct": 11.3097, "gdna_pct": 15.11},
        "spirochaeta smaragdinae": {"copy_pct": 9.1430, "gdna_pct": 11.39},
        "fervidobacterium pennivorans": {"copy_pct": 19.4174, "gdna_pct": 11.26},
        "meiothermus silvanus": {"copy_pct": 8.5926, "gdna_pct": 8.56},
        "thermobacillus composti": {"copy_pct": 7.2907, "gdna_pct": 8.50},
        "hirschia baltica": {"copy_pct": 8.6111, "gdna_pct": 8.16},
        "desulfotomaculum gibsoniae": {"copy_pct": 5.3165, "gdna_pct": 6.91},
        "desulfosporosinus meridiei": {"copy_pct": 3.5338, "gdna_pct": 4.61},
        "frateuria aurantia": {"copy_pct": 4.1366, "gdna_pct": 3.99},
        "natronococcus occultus": {"copy_pct": 3.0741, "gdna_pct": 3.55},
        "coraliomargarita akajimensis": {"copy_pct": 3.3964, "gdna_pct": 3.41},
        "natronobacterium gregoryi": {"copy_pct": 2.4259, "gdna_pct": 2.46},
        "olsenella uli": {"copy_pct": 4.1147, "gdna_pct": 2.26},
        "terriglobus roseus": {"copy_pct": 1.4792, "gdna_pct": 2.07},
        "halovivax ruber": {"copy_pct": 2.0279, "gdna_pct": 1.75},
        "pseudomonas stutzeri": {"copy_pct": 1.2587, "gdna_pct": 1.55},
        "segniliparus rotundus": {"copy_pct": 1.6682, "gdna_pct": 1.41},
        "echinicola vietnamensis": {"copy_pct": 0.4130, "gdna_pct": 0.62},
        "salmonella enterica": {"copy_pct": 0.4222, "gdna_pct": 0.52},
        "clostridium thermocellum": {"copy_pct": 0.4180, "gdna_pct": 0.43},
        "streptococcus pyogenes": {"copy_pct": 0.8672, "gdna_pct": 0.43},
        "clostridium perfringens": {"copy_pct": 0.4818, "gdna_pct": 0.42},
        "corynebacterium glutamicum": {"copy_pct": 0.3387, "gdna_pct": 0.30},
        "escherichia coli": {"copy_pct": 0.1449, "gdna_pct": 0.18},
        "salmonella bongori": {"copy_pct": 0.1173, "gdna_pct": 0.14},
        "nocardiopsis dassonvillei": {"copy_pct": 0.0003, "gdna_pct": 0.0005},
    },
}


def canon_species(raw: str) -> str:
    """Normalise ``s__Escherichia_coli_D`` or ``s__Clostridium_P perfringens`` to canonical ``genus species``."""
    s = raw.strip()
    if "|" in s:
        parts = [p for p in s.split("|") if p.startswith("s__")]
        s = parts[-1] if parts else s.split("|")[-1]
    if ";" in s:
        parts = [p for p in s.split(";") if p.strip().startswith("s__")]
        s = parts[-1] if parts else s.split(";")[-1]
    s = re.sub(r"^[a-z]__", "", s.strip())
    # If tokens are underscore-joined ("Escherichia_coli_D"), split into words while stripping GTDB _A/_D split tags
    if " " not in s and "_" in s:
        utoks = [t for t in s.split("_") if len(t) > 1 or not t.isalnum()]
        s = " ".join(utoks)
    else:
        # Space-separated GTDB string like "Clostridium_P perfringens" or "Escherichia coli_D"
        stoks = [re.sub(r"_[A-Za-z0-9]{1,2}$", "", t) for t in s.split()]
        s = " ".join(stoks)
    s = s.replace("_", " ").strip().lower()
    toks = [t.strip("[]") for t in s.split() if t.strip("[]")]
    cand = f"{toks[0]} {toks[1]}" if len(toks) >= 2 else (toks[0] if toks else "")
    return SPECIES_SYNONYMS.get(cand, cand)


def canon_genus(species_name: str) -> str:
    g = species_name.split()[0] if species_name.split() else species_name
    return GENUS_SYNONYMS.get(g, g)


def parse_metaloop_taxonomy_tsv(tsv_path: Path) -> dict[str, dict[str, float]]:
    """Return {sample_id: {canonical_species: relative_abundance_pct}} from MetaLoop taxonomy.tsv."""
    out: dict[str, dict[str, float]] = {}
    if not tsv_path.is_file():
        return out
    df = pd.read_csv(tsv_path, sep="\t")
    if df.empty:
        return out
    cols_l = {c.lower(): c for c in df.columns}
    # MetaLoop long format OR wide format
    if "sample" in cols_l or "sample_id" in cols_l:
        scol = cols_l.get("sample_id") or cols_l["sample"]
        tcol = cols_l.get("taxon") or cols_l.get("clade_name") or cols_l.get("species") or df.columns[1]
        acol = cols_l.get("relative_abundance") or cols_l.get("rel_abundance") or cols_l.get("abundance_pct") or cols_l.get("abundance") or df.columns[-1]
        rcol = cols_l.get("rank")
        sub = df
        if rcol and (df[rcol].astype(str).str.lower() == "species").any():
            sub = df[df[rcol].astype(str).str.lower() == "species"]
        elif sub[tcol].astype(str).str.contains("s__").any():
            has_pure_s = (sub[tcol].astype(str).str.contains("s__") & ~sub[tcol].astype(str).str.contains("t__")).any()
            if has_pure_s:
                sub = sub[sub[tcol].astype(str).str.contains("s__") & ~sub[tcol].astype(str).str.contains("t__")]
            else:
                sub = sub[sub[tcol].astype(str).str.contains("s__")]
        for row in sub.itertuples(index=False):
            sid = str(getattr(row, scol))
            raw_t = str(getattr(row, tcol))
            val = float(getattr(row, acol) or 0.0)
            if val <= 0:
                continue
            sp = canon_species(raw_t)
            if not sp or sp in ("unclassified", "unknown", "other"):
                continue
            out.setdefault(sid, {})[sp] = out.setdefault(sid, {}).get(sp, 0.0) + val
    else:
        tcol = df.columns[0]
        sub = df
        if sub[tcol].astype(str).str.contains("s__").any():
            has_pure_s = (sub[tcol].astype(str).str.contains("s__") & ~sub[tcol].astype(str).str.contains("t__")).any()
            if has_pure_s:
                sub = sub[sub[tcol].astype(str).str.contains("s__") & ~sub[tcol].astype(str).str.contains("t__")]
            else:
                sub = sub[sub[tcol].astype(str).str.contains("s__")]
        s_cols = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
        for sid in s_cols:
            for raw_t, val in zip(sub[tcol], sub[sid]):
                fv = float(val or 0.0)
                if fv <= 0:
                    continue
                sp = canon_species(str(raw_t))
                if sp and sp not in ("unclassified", "unknown", "other"):
                    out.setdefault(str(sid), {})[sp] = out.setdefault(str(sid), {}).get(sp, 0.0) + fv

    # Normalize each sample to sum to 100.0%
    for sid, prof in out.items():
        tot = sum(prof.values())
        if tot > 0:
            for k in list(prof):
                prof[k] = 100.0 * prof[k] / tot
    return out


def parse_sylph_tsv(
    tsv_path: Path,
    sample_id_map: dict[str, str] | None = None,
    gtdb_tax_tsv: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Parse ``sylph profile`` TSV output into {sample_id: {canonical_species: taxonomic_abundance_pct}}."""
    out: dict[str, dict[str, float]] = {}
    if not tsv_path.is_file() or tsv_path.stat().st_size == 0:
        return out
    df = pd.read_csv(tsv_path, sep="\t")
    if df.empty:
        return out

    gtdb_map: dict[str, str] = {}
    eff_tax = gtdb_tax_tsv or Path("/mnt/vgp_work/logan_panel_shared/gtdb_r220_taxonomy.tsv")
    if eff_tax.is_file():
        with open(eff_tax, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if "\t" not in ln:
                    continue
                k, tax = ln.rstrip("\n").split("\t", 1)
                k_clean = re.sub(r"^(RS_|GB_)", "", k.strip())
                gtdb_map[k_clean] = tax

    skip_prefixes = {"mag:", "tpa_asm:", "tpa:", "tpa_inf:", "uncultured", "candidatus"}
    for r in df.to_dict("records"):
        sf = str(r.get("Sample_file", ""))
        base = Path(sf).name
        raw_sid_col = str(r.get("sample_id") or "").strip()
        sid = raw_sid_col if (raw_sid_col and raw_sid_col.lower() != "nan") else None
        if sid is None and sample_id_map:
            for k, v in sample_id_map.items():
                if k in sf or k in base:
                    sid = v
                    break
        if sid is None:
            sid = re.sub(r"(_1|_2)?\.(fastq|fq|unitigs\.fa|weighted\.fa|fa)(\.gz|\.zst)?$", "", base)
        contig_name = str(r.get("Contig_name", ""))
        genome_file = str(r.get("Genome_file", ""))
        ab = float(r.get("Taxonomic_abundance") or r.get("Sequence_abundance") or 0.0)
        if ab <= 0:
            continue
        sp = ""
        m_gcf = re.search(r"(GC[AF]_\d+\.\d+)", genome_file)
        if m_gcf and m_gcf.group(1) in gtdb_map:
            sp = canon_species(gtdb_map[m_gcf.group(1)])
        elif "s__" in contig_name:
            sp = canon_species(contig_name)
        else:
            parts = [p for p in contig_name.split()[1:] if p.lower() not in skip_prefixes]
            if len(parts) >= 2:
                g = re.sub(r"_[A-Z0-9]+$", "", parts[0]).strip("[]")
                s = re.sub(r"_[A-Z0-9]+$", "", parts[1])
                sp = canon_species(f"{g} {s}")
            elif len(parts) == 1:
                sp = canon_species(parts[0])
        if sp:
            out.setdefault(sid, {})[sp] = out.setdefault(sid, {}).get(sp, 0.0) + ab

    for sid, prof in out.items():
        tot = sum(prof.values())
        if tot > 0:
            for k in list(prof):
                prof[k] = 100.0 * prof[k] / tot
    return out


def score_against_mock_truth(profile_pct: dict[str, float], cohort_id: str, min_pct: float = 0.001) -> dict[str, Any]:
    truth_spec = MOCK_TRUTHS[cohort_id]
    truth_sp = {k: v["copy_pct"] for k, v in truth_spec.items()}
    t_tot = sum(truth_sp.values())
    truth_norm = {k: 100.0 * v / t_tot for k, v in truth_sp.items()}

    det = {k: v for k, v in profile_pct.items() if v >= min_pct}
    tp_sp = sorted(set(det) & set(truth_norm))
    fp_sp = sorted(set(det) - set(truth_norm))
    fn_sp = sorted(set(truth_norm) - set(det))

    prec = len(tp_sp) / max(1, len(det))
    rec = len(tp_sp) / max(1, len(truth_norm))
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Genus-level precision/recall
    truth_gen: dict[str, float] = {}
    for k, v in truth_norm.items():
        g = canon_genus(k)
        truth_gen[g] = truth_gen.get(g, 0.0) + v
    det_gen: dict[str, float] = {}
    for k, v in det.items():
        g = canon_genus(k)
        det_gen[g] = det_gen.get(g, 0.0) + v
    tp_g = set(det_gen) & set(truth_gen)
    g_prec = len(tp_g) / max(1, len(det_gen))
    g_rec = len(tp_g) / max(1, len(truth_gen))
    g_f1 = (2 * g_prec * g_rec / (g_prec + g_rec)) if (g_prec + g_rec) > 0 else 0.0

    all_k = sorted(set(truth_norm) | set(det))
    l1 = sum(abs(det.get(k, 0.0) - truth_norm.get(k, 0.0)) for k in all_k)
    bc = l1 / max(1e-9, sum(det.get(k, 0.0) + truth_norm.get(k, 0.0) for k in all_k))

    t_vec = np.array([truth_norm[k] for k in sorted(truth_norm)], dtype=float)
    p_vec = np.array([det.get(k, 0.0) for k in sorted(truth_norm)], dtype=float)
    spearman = float(pd.Series(t_vec).corr(pd.Series(p_vec), method="spearman")) if len(t_vec) >= 3 else None

    lowest_copy = min((truth_spec[k]["copy_pct"] for k in tp_sp), default=None)
    lowest_gdna = min((truth_spec[k]["gdna_pct"] for k in tp_sp), default=None)

    return {
        "truth_species_count": len(truth_norm),
        "detected_species_count": len(det),
        "tp_species": len(tp_sp),
        "fp_species": len(fp_sp),
        "fn_species": len(fn_sp),
        "fp_mass_pct": round(sum(det[k] for k in fp_sp), 4),
        "species_precision": round(prec, 4),
        "species_recall": round(rec, 4),
        "species_f1": round(f1, 4),
        "genus_precision": round(g_prec, 4),
        "genus_recall": round(g_rec, 4),
        "genus_f1": round(g_f1, 4),
        "l1_error_pct": round(l1, 3),
        "bray_curtis_dissimilarity": round(bc, 4),
        "spearman_r_on_truth_taxa": round(spearman, 4) if spearman is not None and not math.isnan(spearman) else None,
        "lowest_true_copy_pct_detected": lowest_copy,
        "lowest_true_gdna_pct_detected": lowest_gdna,
        "missed_truth_species": fn_sp,
        "false_positive_species_top10": sorted(fp_sp, key=lambda x: -det[x])[:10],
    }


def compare_profiles_across_cohort(
    arm_a: dict[str, dict[str, float]],
    arm_b: dict[str, dict[str, float]],
    name_a: str,
    name_b: str,
    min_pct: float = 0.01,
) -> dict[str, Any]:
    """Compare arm_a (e.g. logan) against arm_b (e.g. reads) across shared samples."""
    shared = sorted(set(arm_a) & set(arm_b))
    if not shared:
        return {"samples_compared": 0}

    jaccards, precs, recs, l1s, bcs, sp_corrs = [], [], [], [], [], []
    lowest_det_in_b: list[float] = []
    tier_hits = {"lt_0.1pct": [0, 0], "0.1_to_0.5pct": [0, 0], "0.5_to_2pct": [0, 0], "ge_2pct": [0, 0]}

    for sid in shared:
        pa = {k: v for k, v in arm_a[sid].items() if v >= min_pct}
        pb = {k: v for k, v in arm_b[sid].items() if v >= min_pct}
        sa, sb = set(pa), set(pb)
        jaccards.append(len(sa & sb) / max(1, len(sa | sb)))
        precs.append(len(sa & sb) / max(1, len(sa)))
        recs.append(len(sa & sb) / max(1, len(sb)))

        all_k = sorted(sa | sb)
        l1 = sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in all_k)
        bc = l1 / max(1e-9, sum(pa.get(k, 0.0) + pb.get(k, 0.0) for k in all_k))
        l1s.append(l1)
        bcs.append(bc)
        if len(all_k) >= 3:
            va = [pa.get(k, 0.0) for k in all_k]
            vb = [pb.get(k, 0.0) for k in all_k]
            c = pd.Series(va).corr(pd.Series(vb), method="spearman")
            if pd.notna(c):
                sp_corrs.append(float(c))

        both_b = [pb[k] for k in (sa & sb)]
        if both_b:
            lowest_det_in_b.append(min(both_b))
        for k, vb_val in pb.items():
            tkey = (
                "lt_0.1pct" if vb_val < 0.1
                else "0.1_to_0.5pct" if vb_val < 0.5
                else "0.5_to_2pct" if vb_val < 2.0
                else "ge_2pct"
            )
            tier_hits[tkey][1] += 1
            if k in sa:
                tier_hits[tkey][0] += 1

    return {
        "samples_compared": len(shared),
        "species_jaccard_median": round(float(np.median(jaccards)), 4),
        f"{name_a}_precision_vs_{name_b}_median": round(float(np.median(precs)), 4),
        f"{name_a}_recall_of_{name_b}_median": round(float(np.median(recs)), 4),
        "l1_error_pct_median": round(float(np.median(l1s)), 3),
        "bray_curtis_dissimilarity_median": round(float(np.median(bcs)), 4),
        "spearman_r_median": round(float(np.median(sp_corrs)), 4) if sp_corrs else None,
        f"lowest_{name_b}_pct_detected_median": round(float(np.median(lowest_det_in_b)), 4) if lowest_det_in_b else None,
        f"recall_by_{name_b}_abundance_tier": {
            k: {"detected": v[0], "total": v[1], "recall": round(v[0] / v[1], 4) if v[1] > 0 else None}
            for k, v in tier_hits.items()
        },
    }
