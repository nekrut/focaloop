#!/usr/bin/env python3
"""Helpers for the Logan-versus-reads panel (see PLAN.md and panel.yaml in this directory).

  verify   Query ENA for every cohort in panel.yaml and check that its runs exist in Logan.
           Prints read length, depth, size and Logan coverage per cohort.
  manifest Build a Focaloop expression manifest for a list of runs, with the ENA columns
           the Logan route needs to scale counts (read_count, base_count, library_layout).

Neither command downloads reads.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ENA = ("https://www.ebi.ac.uk/ena/portal/api/filereport?accession={acc}&result=read_run&format=tsv&limit=0&fields="
       "run_accession,sample_accession,sample_alias,sample_title,scientific_name,library_strategy,library_layout,"
       "instrument_platform,read_count,base_count,fastq_bytes,fastq_ftp,first_public")
LOGAN = "https://s3.amazonaws.com/logan-pub/u/{acc}/{acc}.unitigs.fa.zst"


def ena_runs(accession: str, timeout: int = 120) -> list[dict]:
    """Rows for a study, sample or run accession."""
    with urllib.request.urlopen(ENA.format(acc=accession), timeout=timeout) as fh:
        text = fh.read().decode()
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def logan_bytes(run: str, timeout: int = 30) -> int | None:
    """Size of the Logan unitig file for a run, or None when the run is not in Logan."""
    req = urllib.request.Request(LOGAN.format(acc=run), method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as fh:
            return int(fh.headers.get("Content-Length") or 0)
    except Exception:
        return None


def read_length(row: dict) -> float | None:
    try:
        mates = 2 if row["library_layout"] == "PAIRED" else 1
        return int(row["base_count"]) / int(row["read_count"]) / mates
    except (ValueError, ZeroDivisionError, KeyError):
        return None


def select(rows: list[dict], where: dict | None) -> list[dict]:
    """Keep rows whose fields equal (or, for a list, are among) the values in ``where``."""
    for key, val in (where or {}).items():
        vals = set(val) if isinstance(val, list) else {val}
        rows = [r for r in rows if r.get(key) in vals]
    return rows


def cohort_rows(cohort: dict) -> list[dict]:
    src = cohort.get("source", {})
    rows: list[dict] = []
    for acc in src.get("accessions") or src.get("runs") or []:
        rows += ena_runs(acc)
    rows = select(rows, src.get("where"))
    if src.get("runs"):
        keep = set(src["runs"])
        rows = [r for r in rows if r["run_accession"] in keep]
    return [r for r in rows if r.get("read_count")]


def cmd_verify(args: argparse.Namespace) -> None:
    import yaml

    panel = yaml.safe_load(args.panel.read_text())
    out = []
    for c in panel["cohorts"]:
        if args.only and c["id"] not in args.only:
            continue
        if not (c.get("source", {}).get("accessions") or c.get("source", {}).get("runs")):
            print(f"{c['id']}: no ENA source (uses {c.get('source', {}).get('repo_manifest', 'n/a')})")
            continue
        try:
            rows = cohort_rows(c)
        except Exception as exc:  # network or parse failure: report and move on
            print(f"{c['id']}: ENA query failed: {exc}")
            continue
        if not rows:
            print(f"{c['id']}: no runs match the selector")
            continue
        lens = [x for x in map(read_length, rows) if x]
        reads = [int(r["read_count"]) for r in rows]
        gb = sum(int(b) for r in rows for b in r["fastq_bytes"].split(";") if b) / 1e9
        probe = rows[:: max(1, len(rows) // args.probe)][: args.probe]
        sizes = [logan_bytes(r["run_accession"]) for r in probe]
        rec = {
            "id": c["id"], "runs": len(rows),
            "layout": dict(Counter(r["library_layout"] for r in rows)),
            "read_len_median": round(statistics.median(lens)) if lens else None,
            "reads_per_run_median_M": round(statistics.median(reads) / 1e6, 1),
            "fastq_GB": round(gb, 1),
            "logan_probe": f"{sum(s is not None for s in sizes)}/{len(sizes)}",
            "newest_public": max(r["first_public"] for r in rows),
        }
        out.append(rec)
        print(json.dumps(rec), flush=True)
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n")


def cmd_manifest(args: argparse.Namespace) -> None:
    """Conditions come from a two-column TSV: run or sample accession, condition."""
    cond = {}
    for ln in args.conditions.read_text().splitlines():
        if ln.strip() and not ln.startswith("#"):
            k, v = ln.split("\t")[:2]
            cond[k.strip()] = v.strip()
    rows: list[dict] = []
    for acc in args.accessions:
        rows += ena_runs(acc)
    lines = ["sample_id\tcondition\trun_or_url\trun_accession\tread_count\tfastq_ftp\tfastq_bytes\tbase_count\tlibrary_layout"]
    used = 0
    for r in rows:
        c = cond.get(r["run_accession"]) or cond.get(r["sample_accession"]) or cond.get(r["sample_alias"])
        if not c or not r.get("fastq_ftp"):
            continue
        sample = r["sample_alias"] if args.sample_from == "alias" else r["sample_accession"] if args.sample_from == "sample" else r["run_accession"]
        lines.append("\t".join([sample, c, r["run_accession"], r["run_accession"], r["read_count"], r["fastq_ftp"],
                                r["fastq_bytes"], r["base_count"], r["library_layout"]]))
        used += 1
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {used} runs to {args.out} ({len(rows) - used} runs had no condition or no FASTQ)", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--panel", type=Path, default=Path(__file__).with_name("panel.yaml"))
    v.add_argument("--only", nargs="*", help="cohort ids to check (default: all)")
    v.add_argument("--probe", type=int, default=5, help="runs per cohort to look up in Logan")
    v.add_argument("--out", type=Path)
    v.set_defaults(fn=cmd_verify)
    m = sub.add_parser("manifest")
    m.add_argument("--accessions", nargs="+", required=True, help="ENA study, sample or run accessions")
    m.add_argument("--conditions", type=Path, required=True)
    m.add_argument("--sample-from", choices=("run", "sample", "alias"), default="run",
                   help="what identifies a biological sample; runs sharing it are merged")
    m.add_argument("--out", type=Path, required=True)
    m.set_defaults(fn=cmd_manifest)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
