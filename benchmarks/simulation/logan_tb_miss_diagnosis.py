#!/usr/bin/env python3
"""Why does the Logan variant route miss fixed SNVs that both read-based routes call?

Works on the output directory of ``logan_layer2_tb_variants.py``. For every isolated fixed SNV
called by the raw Focaloop route and by the bwa-mem2 + bcftools baseline, the script asks, in order:

  1. Are the 31-mers carrying the alternate allele present in the Logan unitigs at all?
  2. If so, does a unitig carrying the allele align over the site, and with what mapping quality?
  3. If so, the allele reached the caller with a confident alignment.

The same measurements are taken for SNVs that the Logan route did call, as a comparison group.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from logan_layer2_tb_variants import is_snv, load_calls, sh  # noqa: E402

K = 31
_RC = str.maketrans("ACGT", "TGCA")


def rc(s: str) -> str:
    return s.translate(_RC)[::-1]


def read_ref(path: Path) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    name = None
    with open(path) as fh:
        for ln in fh:
            if ln.startswith(">"):
                name = ln[1:].split()[0]
                seqs[name] = []
            elif name:
                seqs[name].append(ln.strip().upper())
    return {k: "".join(v) for k, v in seqs.items()}


def alt_kmers(ref: dict[str, str], key: tuple) -> list[str]:
    """Canonical 31-mers that cover the site on the reference background with the alternate base."""
    seq = ref[key[0]]
    p = int(key[1]) - 1
    lo, hi = max(0, p - K + 1), min(len(seq), p + K)
    win = seq[lo:p] + key[3] + seq[p + 1:hi]
    out = []
    for i in range(len(win) - K + 1):
        km = win[i:i + K]
        out.append(min(km, rc(km)))
    return out


def scan_unitigs(fa: Path, wanted: set[str]) -> dict[str, tuple[float, int]]:
    """k-mer -> (unitig mean abundance, unitig length) for the wanted canonical k-mers."""
    found: dict[str, tuple[float, int]] = {}
    ka = 0.0
    with open(fa) as fh:
        for ln in fh:
            if ln.startswith(">"):
                ka = 0.0
                for tok in ln.split():
                    if tok.startswith("ka:f:"):
                        ka = float(tok[5:])
                continue
            s = ln.strip().upper()
            n = len(s)
            for i in range(n - K + 1):
                km = s[i:i + K]
                if km in wanted:
                    found[km] = (ka, n)
                else:
                    r = rc(km)
                    if r in wanted:
                        found[r] = (ka, n)
    return found


def align_unitigs(fa: Path, ref: Path, out: Path, threads: int) -> Path:
    bam = out / "unitigs.bam"
    if not bam.is_file():
        sh(f"bwa-mem2 mem -t {threads} {ref} {fa} 2>/dev/null | samtools sort -@2 -o {bam} - && samtools index {bam}")
    return bam


def site_support(bam: Path, keys: list[tuple]) -> dict[tuple, dict]:
    """Per site: unitig alignments covering it, how many carry the alternate base, best mapping quality among those."""
    import pysam

    res = {}
    with pysam.AlignmentFile(str(bam)) as af:
        for k in keys:
            pos = int(k[1]) - 1
            cover = alt = 0
            best_mq = -1
            ref_mq = -1
            for col in af.pileup(k[0], pos, pos + 1, truncate=True, min_base_quality=0, ignore_orphans=False, max_depth=100000):
                for pr in col.pileups:
                    if pr.is_del or pr.is_refskip or pr.query_position is None:
                        continue
                    aln = pr.alignment
                    if aln.is_secondary:
                        continue
                    cover += 1
                    base = aln.query_sequence[pr.query_position].upper()
                    if base == k[3]:
                        alt += 1
                        best_mq = max(best_mq, aln.mapping_quality)
                    else:
                        ref_mq = max(ref_mq, aln.mapping_quality)
            res[k] = {"cover": cover, "alt": alt, "alt_best_mapq": best_mq, "other_best_mapq": ref_mq}
    return res


def classify(n_found: int, n_kmers: int, sup: dict, min_mapq: int) -> str:
    if n_found == 0:
        return "allele_kmers_absent_from_unitigs"
    if sup["alt"] == 0:
        return "allele_in_unitigs_not_aligned_over_site" if n_found == n_kmers else "allele_kmers_partial_not_aligned_over_site"
    if sup["alt_best_mapq"] < min_mapq:
        return "allele_aligned_low_mapping_quality"
    return "allele_aligned_confidently"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="work directory of logan_layer2_tb_variants.py")
    ap.add_argument("--ref-fasta", type=Path, required=True)
    ap.add_argument("--accessions", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "logan_tb_miss_diagnosis.json")
    ap.add_argument("--fixed-af", type=float, default=0.75)
    ap.add_argument("--cluster-bp", type=int, default=31)
    ap.add_argument("--min-mapq", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    ref = read_ref(args.ref_fasta)
    out: dict = {"min_mapq": args.min_mapq, "isolates": {}}
    for acc in args.accessions:
        w = args.work / acc
        calls = {
            "logan": load_calls(w / "logan" / "calls.vcf", args.ref_fasta, True),
            "raw": load_calls(w / "raw" / "calls.vcf", args.ref_fasta, True),
            "baseline": load_calls(w / "baseline" / "calls.vcf", args.ref_fasta, False),
        }
        fixed = {n: {k for k, af in c.items() if af is None or af >= args.fixed_af} for n, c in calls.items()}
        pos = sorted({(k[0], int(k[1])) for s in fixed.values() for k in s})
        clustered = set()
        for a, b in zip(pos, pos[1:]):
            if a[0] == b[0] and b[1] - a[1] < args.cluster_bp:
                clustered.update((a, b))
        iso = {n: {k for k in s if is_snv(k) and (k[0], int(k[1])) not in clustered} for n, s in fixed.items()}
        agreed = iso["raw"] & iso["baseline"]
        groups = {"missed_by_logan": sorted(agreed - iso["logan"]), "called_by_logan": sorted(agreed & iso["logan"])}
        kmers = {k: alt_kmers(ref, k) for g in groups.values() for k in g}
        found = scan_unitigs(w / f"{acc}.unitigs.fa", {km for v in kmers.values() for km in v})
        bam = align_unitigs(w / f"{acc}.unitigs.fa", args.ref_fasta, w, args.threads)
        rec: dict = {}
        for gname, keys in groups.items():
            sup = site_support(bam, keys)
            cats: Counter = Counter()
            detail = defaultdict(list)
            for k in keys:
                hit = [found[km] for km in kmers[k] if km in found]
                cat = classify(len(hit), len(kmers[k]), sup[k], args.min_mapq)
                cats[cat] += 1
                detail["frac_kmers_found"].append(len(hit) / len(kmers[k]))
                if hit:
                    detail["unitig_abundance"].append(float(np.median([h[0] for h in hit])))
                    detail["unitig_length"].append(float(np.median([h[1] for h in hit])))
                if sup[k]["alt"]:
                    detail["alt_mapq"].append(sup[k]["alt_best_mapq"])
                # is the allele anywhere in the Logan call set, at any allele fraction?
                af = calls["logan"].get(k, "absent")
                detail["in_logan_calls"].append(0 if af == "absent" else 1)
            rec[gname] = {
                "n": len(keys), "categories": dict(cats),
                "median_frac_allele_kmers_in_unitigs": float(np.median(detail["frac_kmers_found"])) if keys else None,
                "unitig_abundance_quartiles": [float(x) for x in np.percentile(detail["unitig_abundance"], [25, 50, 75])] if detail["unitig_abundance"] else None,
                "unitig_length_quartiles": [float(x) for x in np.percentile(detail["unitig_length"], [25, 50, 75])] if detail["unitig_length"] else None,
                "alt_mapq_quartiles": [float(x) for x in np.percentile(detail["alt_mapq"], [25, 50, 75])] if detail["alt_mapq"] else None,
                "present_in_logan_calls_any_af": int(sum(detail["in_logan_calls"])),
            }
        out["isolates"][acc] = rec
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
        print(acc, json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main()
