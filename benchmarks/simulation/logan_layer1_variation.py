#!/usr/bin/env python3
"""Layer 1 (synthetic, variation): Logan unitig route versus raw-read route against known truth.

A mutant copy of a haploid reference segment carries isolated SNVs, SNV pairs closer than one
k-mer (31 bp), ordinary indels and homopolymer indels. Reads from the mutant and the reference
are mixed at a chosen allele fraction and depth. Each mixture is called twice with
``focaloop variationloop --ploidy haploid``: from the reads (``wgs_stream``) and from
Logan-format unitigs built from the same reads (``logan_unitigs``). Calls are normalised with
``bcftools norm`` and scored against the truth by variant class.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import logan_synth as L  # noqa: E402

READ_LEN = 150
BASES = "ACGT"


def read_fasta_first(path: Path, max_bp: int) -> tuple[str, str]:
    name, chunks, n = "", [], 0
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    break
                name = line[1:].split()[0]
            else:
                chunks.append(line.strip().upper())
                n += len(chunks[-1])
                if n >= max_bp:
                    break
    return name, "".join(chunks)[:max_bp]


def make_truth(ref: str, rng: np.random.Generator, n_snv: int, n_pair: int, n_indel: int, n_hp: int) -> list[dict]:
    """Choose non-overlapping variants. Positions are 0-based on the reference."""
    n = len(ref)
    taken = np.zeros(n, dtype=bool)
    taken[:500] = True
    taken[-500:] = True
    out: list[dict] = []

    def free(lo: int, hi: int) -> bool:
        return lo >= 0 and hi < n and not taken[max(0, lo - 60):hi + 60].any() and "N" not in ref[lo:hi + 1]

    def snv(pos: int, klass: str) -> None:
        alt = rng.choice([b for b in BASES if b != ref[pos]])
        out.append({"pos": pos, "ref": ref[pos], "alt": str(alt), "class": klass})

    tries = 0
    while sum(v["class"] == "snv_isolated" for v in out) < n_snv and tries < 50 * n_snv:
        tries += 1
        p = int(rng.integers(0, n))
        if free(p, p):
            snv(p, "snv_isolated")
            taken[p] = True
    made = 0
    while made < n_pair and tries < 10 ** 7:
        tries += 1
        p = int(rng.integers(0, n))
        gap = int(rng.integers(3, 26))
        if free(p, p + gap):
            snv(p, "snv_clustered")
            snv(p + gap, "snv_clustered")
            taken[p:p + gap + 1] = True
            made += 1
    made = 0
    while made < n_indel and tries < 10 ** 7:
        tries += 1
        p = int(rng.integers(0, n))
        ln = int(rng.integers(1, 4))
        if not free(p, p + ln + 1):
            continue
        # avoid homopolymer / repeat context so the representation is unique
        ctx = ref[p - 3:p + ln + 4]
        if any(ctx[i] == ctx[i + 1] for i in range(len(ctx) - 1)):
            continue
        if rng.random() < 0.5:
            out.append({"pos": p, "ref": ref[p:p + ln + 1], "alt": ref[p], "class": "deletion"})
        else:
            ins = "".join(rng.choice(list(BASES), ln))
            if ins[0] == ref[p] or ins[-1] == ref[p + 1]:
                continue
            out.append({"pos": p, "ref": ref[p], "alt": ref[p] + ins, "class": "insertion"})
        taken[p:p + ln + 2] = True
        made += 1
    # homopolymer runs of length >= 5: +/- 1 base, anchored on the base before the run
    runs = []
    i = 1
    while i < n - 1:
        j = i
        while j + 1 < n and ref[j + 1] == ref[i]:
            j += 1
        if j - i + 1 >= 5 and ref[i] != "N":
            runs.append((i, j))
        i = j + 1
    rng.shuffle(runs)
    made = 0
    for (a, b) in runs:
        if made >= n_hp:
            break
        if not free(a - 1, b + 1):
            continue
        if rng.random() < 0.5:
            out.append({"pos": a - 1, "ref": ref[a - 1:a + 1], "alt": ref[a - 1], "class": "homopolymer_indel"})
        else:
            out.append({"pos": a - 1, "ref": ref[a - 1], "alt": ref[a - 1] + ref[a], "class": "homopolymer_indel"})
        taken[a - 1:b + 2] = True
        made += 1
    out.sort(key=lambda v: v["pos"])
    return out


def apply_variants(ref: str, variants: list[dict]) -> str:
    parts, cur = [], 0
    for v in variants:
        parts.append(ref[cur:v["pos"]])
        parts.append(v["alt"])
        cur = v["pos"] + len(v["ref"])
    parts.append(ref[cur:])
    return "".join(parts)


def write_vcf(path: Path, contig: str, length: int, variants: list[dict]) -> None:
    with open(path, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write(f"##contig=<ID={contig},length={length}>\n")
        fh.write('##INFO=<ID=CLASS,Number=1,Type=String,Description="simulated variant class">\n')
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for v in variants:
            fh.write(f"{contig}\t{v['pos'] + 1}\t.\t{v['ref']}\t{v['alt']}\t.\tPASS\tCLASS={v['class']}\n")


def norm_keys(vcf: Path, ref_fa: Path, fields: str) -> list[list[str]]:
    """Normalise (split multiallelics, left-align) and return rows of CHROM, POS, REF, ALT plus extra fields."""
    p1 = subprocess.run(["bcftools", "norm", "-f", str(ref_fa), "-m", "-any", str(vcf)], capture_output=True, text=True)
    if p1.returncode != 0:
        raise RuntimeError(f"bcftools norm failed on {vcf}: {p1.stderr[-400:]}")
    p2 = subprocess.run(["bcftools", "query", "-f", f"%CHROM\\t%POS\\t%REF\\t%ALT{fields}\\n", "-"],
                        input=p1.stdout, capture_output=True, text=True)
    if p2.returncode != 0:
        raise RuntimeError(f"bcftools query failed on {vcf}: {p2.stderr[-400:]}")
    return [ln.split("\t") for ln in p2.stdout.splitlines() if ln.strip()]


def simulate_mixture(
    rng,
    ref_codes,
    mut_codes,
    depth: float,
    af: float,
    out_prefix: Path,
    read_len: int = READ_LEN,
) -> tuple[Path, Path, int]:
    n_pairs = int(depth * len(ref_codes) / (2 * read_len))
    n_mut = int(rng.binomial(n_pairs, af))
    concat = np.concatenate([ref_codes, mut_codes])
    offs = np.array([0, len(ref_codes)], dtype=np.int64)
    lens = np.array([len(ref_codes), len(mut_codes)], dtype=np.int64)
    tidx = np.concatenate([np.zeros(n_pairs - n_mut, dtype=np.int64), np.ones(n_mut, dtype=np.int64)])
    rng.shuffle(tidx)
    r1, r2 = Path(f"{out_prefix}_1.fastq"), Path(f"{out_prefix}_2.fastq")
    w = L.ReadWriter(r1, r2)
    frag_mean = max(350.0, 2.0 * float(read_len) + 60.0)
    L.simulate_pairs(rng, concat, offs, lens, tidx, w, read_len=int(read_len), frag_mean=frag_mean, frag_sd=40.0, err=0.003)
    w.close()
    return r1, r2, n_pairs


def call(mode: str, sample: str, inputs: list[Path], ref_fa: Path, out: Path, threads: int, min_wsaf: float | None) -> dict:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cmd = [sys.executable, "-m", "focaloop.cli", "variationloop", "--ploidy", "haploid",
           "--ref-fasta", str(ref_fa), "--threads", str(threads), "--sample-name", sample,
           "--state-dir", str(out / "state"), "--out-variants", str(out / "variants.tsv"),
           "--out-vcf", str(out / "calls.vcf"), "--out-report", str(out / "report.html")]
    if min_wsaf is not None:
        cmd += ["--min-wsaf", str(min_wsaf)]
    if mode == "logan":
        cmd += ["--analysis-mode", "logan_unitigs", "--reads", str(inputs[0]), "--read-ids", sample]
    else:
        cmd += ["--analysis-mode", "wgs_stream", "--logan-mode", "off", "--no-adaptive-stop",
                "--max-byte-fraction", "1.0", "--reads-r1", str(inputs[0]), "--reads-r2", str(inputs[1]),
                "--read-ids", sample]
    t0 = time.time()
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    (out / "log.txt").write_text(res.stdout + "\n" + res.stderr)
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr[-600:], "wall_s": time.time() - t0}
    return {"ok": True, "wall_s": time.time() - t0}


def score(vcf: Path, ref_fa: Path, truth_vcf: Path, af: float) -> dict:
    truth = {(r[0], r[1], r[2], r[3]): r[4] for r in norm_keys(truth_vcf, ref_fa, "\\t%INFO/CLASS")}
    rows = None
    for fld in ("[\\t%WSAF]", "[\\t%AF]", ""):
        try:
            rows = norm_keys(vcf, ref_fa, fld)
            has_af = bool(fld)
            break
        except RuntimeError:
            continue
    if rows is None:
        raise RuntimeError(f"could not parse {vcf}")
    calls = {}
    for r in rows:
        key = (r[0], r[1], r[2], r[3])
        est = None
        if has_af and len(r) > 4:
            try:
                est = float(r[4].split(",")[0])
            except ValueError:
                est = None
        calls[key] = est
    classes = sorted(set(truth.values()))
    by_class = {}
    for c in classes:
        keys = [k for k, v in truth.items() if v == c]
        hit = [k for k in keys if k in calls]
        afs = [calls[k] for k in hit if calls[k] is not None]
        by_class[c] = {
            "n_truth": len(keys), "recall": len(hit) / max(1, len(keys)),
            "median_est_af": float(np.median(afs)) if afs else None,
            "mean_abs_af_error": float(np.mean([abs(a - af) for a in afs])) if afs else None,
        }
    tp = sum(1 for k in calls if k in truth)
    fp = len(calls) - tp
    return {"n_calls": len(calls), "tp": tp, "fp": fp, "precision": tp / max(1, len(calls)),
            "recall": tp / max(1, len(truth)), "by_class": by_class}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--segment-bp", type=int, default=1_500_000)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "logan_layer1_variation.json")
    ap.add_argument("--afs", type=float, nargs="+", default=[0.02, 0.05, 0.10, 0.20, 0.50, 1.0])
    ap.add_argument("--depths", type=float, nargs="+", default=[50, 200])
    ap.add_argument("--read-lengths", type=int, nargs="+", default=[READ_LEN])
    ap.add_argument("--min-wsaf", type=float, default=0.01)
    ap.add_argument("--also-default-threshold", action="store_true", help="also call each mixture with the default --min-wsaf")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    contig, ref = read_fasta_first(args.genome, args.segment_bp)
    contig = "seg1"
    ref_fa = args.work / "ref.fa"
    ref_fa.write_text(f">{contig}\n" + "\n".join(ref[i:i + 80] for i in range(0, len(ref), 80)) + "\n")
    subprocess.run(["samtools", "faidx", str(ref_fa)], check=True)
    variants = make_truth(ref, rng, n_snv=600, n_pair=100, n_indel=150, n_hp=50)
    truth_vcf = args.work / "truth.vcf"
    write_vcf(truth_vcf, contig, len(ref), variants)
    mut = apply_variants(ref, variants)
    ref_codes, mut_codes = L.encode(ref, rng), L.encode(mut, rng)
    recs = []
    thresholds = [args.min_wsaf] + ([None] if args.also_default_threshold else [])
    for rl in args.read_lengths:
        for depth in args.depths:
            for af in args.afs:
                tag = f"rl{int(rl)}_d{int(depth)}_af{af}"
                d = args.work / tag
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir()
                r1, r2, n_pairs = simulate_mixture(rng, ref_codes, mut_codes, depth, af, d / "mix", read_len=int(rl))
                ust = L.build_logan_unitigs([r1, r2], d / "mix.unitigs.fa", "SYNV", threads=args.threads)
                rec = {"read_len": int(rl), "depth": depth, "af": af, "n_pairs": n_pairs, "unitigs": ust,
                       "fastq_bytes": r1.stat().st_size + r2.stat().st_size, "routes": {}}
                for thr in thresholds:
                    tname = "default" if thr is None else f"min_wsaf_{thr}"
                    for mode, inputs in (("logan", [d / "mix.unitigs.fa"]), ("raw", [r1, r2])):
                        info = call(mode, "mix", inputs, ref_fa, d / f"{mode}_{tname}", args.threads, thr)
                        if info["ok"]:
                            try:
                                info.update(score(d / f"{mode}_{tname}" / "calls.vcf", ref_fa, truth_vcf, af))
                            except Exception as exc:  # keep going so one bad cell does not lose the grid
                                info.update({"ok": False, "error": f"scoring failed: {exc}"})
                        rec["routes"][f"{mode}|{tname}"] = info
                        print(f"{tag} {mode} {tname}: "
                              + (f"recall {info.get('recall', float('nan')):.3f} precision {info.get('precision', float('nan')):.3f}"
                                 if info["ok"] else f"FAILED {info.get('error', '')[-200:]}"), flush=True)
                shutil.rmtree(d, ignore_errors=True)
                recs.append(rec)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps({
                    "description": "Layer 1 synthetic Logan vs raw, haploid variant calling",
                    "segment_bp": len(ref), "read_lengths": [int(x) for x in args.read_lengths],
                    "truth": {c: sum(v["class"] == c for v in variants) for c in sorted({v["class"] for v in variants})},
                    "cells": recs}, indent=1) + "\n")


if __name__ == "__main__":
    main()
