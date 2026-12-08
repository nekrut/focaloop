#!/usr/bin/env python3
"""Layer 2 (real data, variants): the same public isolates through three routes.

  logan     ``focaloop variationloop --analysis-mode logan_unitigs`` on the Logan unitigs
  raw       ``focaloop variationloop --analysis-mode wgs_stream`` on all reads
  baseline  bwa-mem2 + bcftools mpileup/call (independent of Focaloop)

There is no truth set for these isolates, so the output is three-way concordance on
normalised alleles, split into single-nucleotide variants and indels.

Expected files in ``--data``: ``<acc>_1.fastq.gz``, ``<acc>_2.fastq.gz``, ``<acc>.unitigs.fa.zst``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from logan_layer1_variation import call, norm_keys  # noqa: E402


def sh(cmd: str) -> None:
    res = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{cmd}\n{res.stderr[-800:]}")


def baseline(acc: str, r1: Path, r2: Path, ref: Path, out: Path, threads: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not Path(f"{ref}.bwt.2bit.64").is_file():
        sh(f"bwa-mem2 index {ref}")
    bam = out / "aln.bam"
    sh(f"bwa-mem2 mem -t {threads} {ref} {r1} {r2} 2>/dev/null | samtools sort -@2 -m 500M -o {bam} - && samtools index {bam}")
    sh(f"bcftools mpileup -f {ref} -a AD,DP -d 2000 -q 20 -Q 20 {bam} 2>/dev/null | bcftools call -mv --ploidy 1 -Ov -o {out}/raw_calls.vcf")
    sh(f"bcftools view -i 'QUAL>=30 && INFO/DP>=8' {out}/raw_calls.vcf -Ov -o {out}/calls.vcf")
    depth = subprocess.run(["bash", "-c", f"samtools depth -a {bam} | awk '{{s+=$3}} END {{print s/NR}}'"], capture_output=True, text=True).stdout.strip()
    return {"ok": True, "wall_s": time.time() - t0, "mean_depth": float(depth or 0)}


def load_calls(vcf: Path, ref: Path, focaloop: bool) -> dict[tuple, float | None]:
    """Normalised allele -> alternate-allele fraction (None when unavailable)."""
    out: dict[tuple, float | None] = {}
    if focaloop:
        rows = None
        for fld in ("[\\t%WSAF]", "[\\t%AF]", ""):
            try:
                rows = norm_keys(vcf, ref, fld)
                break
            except RuntimeError:
                continue
        for r in rows or []:
            try:
                af = float(r[4].split(",")[0]) if len(r) > 4 else None
            except ValueError:
                af = None
            out[(r[0], r[1], r[2], r[3])] = af
    else:
        for r in norm_keys(vcf, ref, "[\\t%AD]"):
            try:
                ad = [float(x) for x in r[4].split(",")]
                af = ad[1] / max(1.0, ad[0] + ad[1])
            except (ValueError, IndexError):
                af = None
            out[(r[0], r[1], r[2], r[3])] = af
    return out


def is_snv(k: tuple) -> bool:
    return len(k[2]) == 1 and len(k[3]) == 1


def three_way(sets: dict[str, set]) -> dict:
    lg, rw, bl = sets["logan"], sets["raw"], sets["baseline"]
    res = {
        "n_logan": len(lg), "n_raw": len(rw), "n_baseline": len(bl),
        "all_three": len(lg & rw & bl),
        "logan_and_raw_only": len((lg & rw) - bl), "logan_and_baseline_only": len((lg & bl) - rw),
        "raw_and_baseline_only": len((rw & bl) - lg),
        "logan_only": len(lg - rw - bl), "raw_only": len(rw - lg - bl), "baseline_only": len(bl - lg - rw),
    }
    for a in ("logan", "raw"):
        s = sets[a]
        res[f"{a}_recall_of_baseline"] = len(s & bl) / max(1, len(bl))
        res[f"{a}_precision_vs_baseline"] = len(s & bl) / max(1, len(s))
    res["logan_recall_of_raw"] = len(lg & rw) / max(1, len(rw))
    res["logan_precision_vs_raw"] = len(lg & rw) / max(1, len(lg))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ref-fasta", type=Path, required=True)
    ap.add_argument("--accessions", nargs="+", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "logan_layer2_tb_variants.json")
    ap.add_argument("--fixed-af", type=float, default=0.75, help="allele fraction treated as a fixed (consensus) variant")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cluster-bp", type=int, default=31, help="a call with another call this close (any route) counts as clustered")
    ap.add_argument("--reuse", action="store_true", help="rescore existing call sets without rerunning the three routes")
    args = ap.parse_args()
    prior = json.loads(args.out.read_text())["isolates"] if args.reuse and args.out.is_file() else {}

    out = {"reference": args.ref_fasta.name, "fixed_af": args.fixed_af, "isolates": {}}
    for acc in args.accessions:
        r1, r2 = args.data / f"{acc}_1.fastq.gz", args.data / f"{acc}_2.fastq.gz"
        uz = args.data / f"{acc}.unitigs.fa.zst"
        w = args.work / acc
        w.mkdir(parents=True, exist_ok=True)
        ufa = w / f"{acc}.unitigs.fa"
        if not ufa.is_file():
            sh(f"zstd -dc {uz} > {ufa}")
        runs = prior[acc]["runs"] if acc in prior else {
            "logan": call("logan", acc, [ufa], args.ref_fasta, w / "logan", args.threads, None),
            "raw": call("raw", acc, [r1, r2], args.ref_fasta, w / "raw", args.threads, None),
            "baseline": baseline(acc, r1, r2, args.ref_fasta, w / "baseline", args.threads),
        }
        rec = {"runs": runs, "input_bytes": {"fastq_gz": r1.stat().st_size + r2.stat().st_size, "logan_unitigs_zst": uz.stat().st_size}}
        if all(v.get("ok") for v in runs.values()):
            calls = {
                "logan": load_calls(w / "logan" / "calls.vcf", args.ref_fasta, True),
                "raw": load_calls(w / "raw" / "calls.vcf", args.ref_fasta, True),
                "baseline": load_calls(w / "baseline" / "calls.vcf", args.ref_fasta, False),
            }
            for label, keep in (("all_calls", lambda af: True), ("fixed", lambda af: af is None or af >= args.fixed_af)):
                kept = {n: {k for k, af in c.items() if keep(af)} for n, c in calls.items()}
                # a site is "clustered" when any route places another call within one k-mer of it
                pos = sorted({(k[0], int(k[1])) for s_ in kept.values() for k in s_})
                clustered = set()
                for a, b in zip(pos, pos[1:]):
                    if a[0] == b[0] and b[1] - a[1] < args.cluster_bp:
                        clustered.update((a, b))

                def iso(k: tuple) -> bool:
                    return (k[0], int(k[1])) not in clustered

                for kind, pred in (("snv", is_snv), ("indel", lambda k: not is_snv(k)),
                                   ("snv_isolated", lambda k: is_snv(k) and iso(k)),
                                   ("snv_clustered", lambda k: is_snv(k) and not iso(k))):
                    sets = {n: {k for k in s_ if pred(k)} for n, s_ in kept.items()}
                    rec[f"{label}_{kind}"] = three_way(sets)
        out["isolates"][acc] = rec
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
        print(acc, json.dumps({k: v for k, v in rec.items() if k.startswith("fixed") or k == "runs"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
