#!/usr/bin/env python3
"""Containerized Jetstream2 runner for the 30-cohort Logan-versus-reads panel.

Runs inside ``ghcr.io/nekrut/focaloop:0.5.4`` with ``/repo`` mounted to the fixed
Focaloop branch, ``/dev/shm/logan_panel_work`` for local RAM scratch (deleted as soon
as ``results/<cohort_id>.json`` is written), and ``/mnt/vgp_work/logan_panel_shared``
for shared read-only reference assemblies and truth sets.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import gzip
import json
import math
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "benchmarks" / "simulation") not in sys.path:
    sys.path.insert(0, str(REPO / "benchmarks" / "simulation"))
if str(REPO / "benchmarks" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "benchmarks" / "scripts"))

from benchmarks.logan_panel.salmon_independent import run_salmon_deseq2_arm  # noqa: E402
from benchmarks.logan_panel.score_metagenomics import (  # noqa: E402
    MOCK_TRUTHS,
    compare_profiles_across_cohort,
    parse_metaloop_taxonomy_tsv,
    parse_sylph_tsv,
    score_against_mock_truth,
)
from focaloop.metaloop.logan_meta import write_multiplicity_weighted_unitigs_for_sylph  # noqa: E402
from focaloop.metaloop.runner import run_metaloop_galaxy  # noqa: E402
from focaloop.ncbi_ref import fetch_ncbi_assembly  # noqa: E402
from logan_layer2_tb_variants import baseline as run_bwa_bcftools_haploid  # noqa: E402
from logan_layer2_tb_variants import is_snv, load_calls, three_way  # noqa: E402

FOCALOOP_CORE_COMMIT = "8408fe034ae8c73da5524cd24bc01ebfb73349de"
PINNED_CONTAINER_IMAGE = "ghcr.io/nekrut/focaloop:0.5.4"
PINNED_CONTAINER_DIGEST = "sha256:b5491dfdbb2770f85164f34ed3c45ddeeeef8855e0c0d5952ced46b97fecc285"
LOGAN_S3_URL = "https://s3.amazonaws.com/logan-pub/u/{acc}/{acc}.unitigs.fa.zst"


EXPRESSION_SPECS: dict[str, dict[str, Any]] = {
    "E01_yeast_snf2": {
        "label": "ENA PRJEB5348 (S. cerevisiae, 16 WT + 6 snf2 deletion, 2 lanes each + 48-WT null)",
        "ref": "GCF_000146045.2",
        "design": "~condition",
        "contrast": "condition:snf2:wt",
        "sanity_gene": "YOR290C",
        "null_groups": "wt",
        "null_arms": "8,20",
        "null_manifest": "E01_yeast_wt48_null.tsv",
        "run_adaptive_arm": True,
    },
    "E02_ecoli_cip_32bp": {
        "label": "E. coli ciprofloxacin response (2x32 bp operating-floor cohort, 32 libraries)",
        "ref": "GCF_000005845.2",
        "design": "~condition",
        "contrast": "condition:S_plus_030m:S_minus_030m",
        "null_groups": "none",
    },
    "E03_ecoli_mero": {
        "label": "E. coli meropenem response (2x76 bp, 32 libraries)",
        "ref": "GCF_000005845.2",
        "design": "~condition",
        "contrast": "condition:S_plus_060m:S_minus_060m",
        "null_groups": "none",
    },
    "E04_kpneumoniae_cip": {
        "label": "K. pneumoniae ciprofloxacin response (32 libraries)",
        "ref": "GCF_000240185.1",
        "design": "~condition",
        "contrast": "condition:S_plus_030m:S_minus_030m",
        "null_groups": "none",
    },
    "E05_paeruginosa_cip": {
        "label": "P. aeruginosa high-GC ciprofloxacin response (32 libraries)",
        "ref": "GCF_000014625.1",
        "design": "~condition",
        "contrast": "condition:S_plus_060m:S_minus_060m",
        "null_groups": "none",
    },
    "E06_pa14_antibiotics": {
        "label": "P. aeruginosa PA14 antibiotic exposure (2x45 bp, 18 samples / 24 runs)",
        "ref": "GCF_000014625.1",
        "design": "~condition",
        "contrast": "condition:cip:water",
        "null_groups": "none",
    },
    "E07_saureus_levo": {
        "label": "S. aureus low-GC levofloxacin response (39 libraries)",
        "ref": "GCF_000009645.1",
        "design": "~condition",
        "contrast": "condition:S_plus_060m:S_minus_060m",
        "null_groups": "none",
    },
    "E08_human_airway": {
        "label": "Human airway smooth muscle dexamethasone vs untreated (GSE52778, 2x63 bp, 8 libraries)",
        "ref": "GCF_000001405.40",
        "design": "~cell_line+condition",
        "contrast": "condition:dex:untreated",
        "null_groups": "none",
    },
    "E09_mouse_bottomly": {
        "label": "Mouse striatum DBA/2J vs C57BL/6J (GSE26024, 76 bp SE, 21 libraries)",
        "ref": "GCF_000001635.27",
        "design": "~batch+condition",
        "contrast": "condition:D2:B6",
        "null_groups": "B6,D2",
        "null_arms": "5",
    },
    "E10_human_seqc": {
        "label": "SEQC Human Sample A vs B at BGI flowcell AC0AYTACXX (GSE47774, 2x100 bp, 8 libraries / 64 runs + ERCC92)",
        "ref": "GCF_000001405.40",
        "with_ercc92": True,
        "design": "~condition",
        "contrast": "condition:A:B",
        "null_groups": "none",
    },
    "E11_human_sarscov2_infection": {
        "label": "Human A549-ACE2 SARS-CoV-2 infected vs mock Series6 (GSE147507, ~138 bp SE, 6 libraries)",
        "ref": "GCF_000001405.40",
        "design": "~condition",
        "contrast": "condition:infected:mock",
        "null_groups": "none",
    },
    "E12_human_deep_75pe": {
        "label": "Human deep 2x75 bp PROTECT pediatric UC vs Control (PRJNA429769, ~42M pairs/run, 16 libraries)",
        "ref": "GCF_000001405.40",
        "design": "~sex+condition",
        "contrast": "condition:UC:Control",
        "null_groups": "none",
        "run_adaptive_arm": True,
    },
    "E13_fly_pasilla": {
        "label": "D. melanogaster pasilla CG8144 RNAi vs untreated (GSE18508, mixed 37 bp PE + 45/75 bp SE, 7 samples / 22 runs)",
        "ref": "GCF_000001215.4",
        "design": "~lib_type+condition",
        "contrast": "condition:treated:untreated",
        "sanity_gene": "ps",
        "null_groups": "none",
    },
    "E14_zebrafinch_100pe": {
        "label": "Taeniopygia guttata song nucleus RA 50 DPH vs 20 DPH (PRJNA790926, 2x100 bp, 22 libraries)",
        "ref": "GCF_003957565.2",
        "design": "~sex+condition",
        "contrast": "condition:DPH50:DPH20",
        "null_groups": "DPH20,DPH50",
        "null_arms": "5",
    },
}


def build_provenance_block(vm_flavor: str) -> dict[str, Any]:
    try:
        git_sha = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        git_sha = os.environ.get("FOCALOOP_GIT_SHA", "unknown")
    mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "focaloop_commit": git_sha,
        "focaloop_core_commit": FOCALOOP_CORE_COMMIT,
        "container_image": PINNED_CONTAINER_IMAGE,
        "container_digest": PINNED_CONTAINER_DIGEST,
        "vm_flavor": vm_flavor,
        "vm_hostname": os.environ.get("HOST_HOSTNAME") or socket.gethostname(),
        "vcpus": os.cpu_count() or 0,
        "ram_gib": round(mem_bytes / (1024 ** 3), 1),
        "platform": platform.platform(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def ensure_ncbi_ref(acc: str, shared_dir: Path, need_annotation: bool = True) -> dict[str, Path]:
    """Thread/process-safe cached NCBI assembly fetch under shared_dir/ncbi_refs/<acc>."""
    dst = shared_dir / "ncbi_refs" / acc
    marker = dst / (".READY_ANNOT" if need_annotation else ".READY_FA")

    def _probe_ready() -> dict[str, Path] | None:
        if not marker.is_file():
            return None
        fas = sorted(dst.rglob("*_genomic.fna.gz")) + sorted(dst.rglob("*.fna")) + sorted(dst.rglob("*.fa"))
        gffs = sorted(dst.rglob("*_genomic.gff.gz")) + sorted(dst.rglob("*.gff*")) + sorted(dst.rglob("*.gtf*"))
        if fas and (not need_annotation or gffs):
            res = {"fasta": fas[0]}
            if gffs:
                res["annotation"] = gffs[0]
            return res
        return None

    # Lockless fast-path when pre-cached on shared NFS
    ready = _probe_ready()
    if ready is not None:
        return ready

    lock_dir = shared_dir / "ncbi_refs" / f".lock_{acc}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(300):
        try:
            os.mkdir(lock_dir)
            break
        except FileExistsError:
            try:
                if time.time() - lock_dir.stat().st_mtime > 600.0:
                    shutil.rmtree(lock_dir, ignore_errors=True)
                    continue
            except OSError:
                pass
            time.sleep(2.0)
    try:
        ready = _probe_ready()
        if ready is not None:
            return ready
        fetched = fetch_ncbi_assembly(acc, dst, need_annotation=need_annotation)
        marker.write_text("ok\n")
        return fetched
    finally:
        try:
            os.rmdir(lock_dir)
        except OSError:
            pass


def ensure_ercc92_files(shared_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Unpack ERCC92.fa, ERCC92.gff3, ERCC_Controls_Analysis.txt, and SEQC TaqMan qPCR truth."""
    sdir = shared_dir / "seqc_truth"
    ercc_fa = sdir / "ERCC92.fa"
    ercc_gff = sdir / "ERCC92.gff3"
    if not (ercc_fa.is_file() and ercc_gff.is_file()):
        with zipfile.ZipFile(sdir / "ERCC92.zip") as zf:
            zf.extractall(sdir)
        gtf_p = sdir / "ERCC92.gtf"
        # Convert ERCC92 single-exon GTF into clean GFF3 gene+mRNA+exon+CDS records
        lines = ["##gff-version 3"]
        seqs = {}
        cur = None
        buf = []
        for ln in ercc_fa.read_text().splitlines():
            if ln.startswith(">"):
                if cur:
                    seqs[cur] = len("".join(buf))
                cur = ln[1:].split()[0]
                buf = []
            elif cur:
                buf.append(ln.strip())
        if cur:
            seqs[cur] = len("".join(buf))
        for eid, slen in sorted(seqs.items()):
            lines.append(f"{eid}\tERCC\tgene\t1\t{slen}\t.\t+\t.\tID=gene-{eid};Name={eid};gene_id={eid};gene_biotype=protein_coding")
            lines.append(f"{eid}\tERCC\tmRNA\t1\t{slen}\t.\t+\t.\tID=rna-{eid};Parent=gene-{eid};transcript_id={eid};gene_id={eid}")
            lines.append(f"{eid}\tERCC\texon\t1\t{slen}\t.\t+\t.\tID=exon-{eid};Parent=rna-{eid};transcript_id={eid};gene_id={eid}")
        ercc_gff.write_text("\n".join(lines) + "\n")
    return ercc_fa, ercc_gff, sdir / "ERCC_Controls_Analysis.txt", sdir / "GSE56457_SEQC_qPCR_GEOSub.txt.gz"


def download_logan_unitig(acc: str, dst_zst: Path) -> int:
    dst_zst.parent.mkdir(parents=True, exist_ok=True)
    if dst_zst.is_file() and dst_zst.stat().st_size > 100:
        return dst_zst.stat().st_size
    url = LOGAN_S3_URL.format(acc=acc)
    tmp = dst_zst.with_suffix(".tmp")
    for attempt in range(4):
        tmp.unlink(missing_ok=True)
        rc = subprocess.run(
            ["curl", "-fsSL", "--retry", "4", "--retry-all-errors", "-o", str(tmp), url],
            capture_output=True, text=True,
        ).returncode
        if rc == 0 and tmp.is_file() and tmp.stat().st_size > 50:
            tmp.replace(dst_zst)
            return dst_zst.stat().st_size
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed downloading Logan unitigs for {acc} from {url}")


import threading

_SPLIT_BIN_LOCK = threading.Lock()
_XSRA_PAIR_SPLIT_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    char *hdr, *seq, *qual;
    size_t hcap, scap, qcap;
    size_t hlen, slen, qlen;
    size_t stem_len;
} rec_t;

static int read_rec(FILE *in, rec_t *r, char **plus, size_t *pcap) {
    ssize_t nh = getline(&r->hdr, &r->hcap, in);
    if (nh <= 0) return 0;
    ssize_t ns = getline(&r->seq, &r->scap, in);
    ssize_t np = getline(plus, pcap, in);
    ssize_t nq = getline(&r->qual, &r->qcap, in);
    if (ns <= 0 || np <= 0 || nq <= 0 || r->hdr[0] != '@') return -1;
    while (nh > 0 && (r->hdr[nh - 1] == '\n' || r->hdr[nh - 1] == '\r')) r->hdr[--nh] = '\0';
    while (ns > 0 && (r->seq[ns - 1] == '\n' || r->seq[ns - 1] == '\r')) r->seq[--ns] = '\0';
    while (nq > 0 && (r->qual[nq - 1] == '\n' || r->qual[nq - 1] == '\r')) r->qual[--nq] = '\0';
    r->hlen = (size_t)nh;
    r->slen = (size_t)ns;
    r->qlen = (size_t)nq;
    size_t tok = 0;
    while (tok < r->hlen && r->hdr[tok] != ' ' && r->hdr[tok] != '\t') tok++;
    if (tok > 3 && (r->hdr[tok - 2] == '.' || r->hdr[tok - 2] == '/') &&
        (r->hdr[tok - 1] == '0' || r->hdr[tok - 1] == '1' || r->hdr[tok - 1] == '2')) {
        r->stem_len = tok - 2;
    } else {
        r->stem_len = tok;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int fd1 = atoi(argv[1]);
    int fd2 = atoi(argv[2]);
    FILE *out1 = fdopen(fd1, "wb");
    FILE *out2 = fdopen(fd2, "wb");
    if (!out1 || !out2) return 2;
    static char buf_in[1 << 20], buf1[1 << 20], buf2[1 << 20];
    setvbuf(stdin, buf_in, _IOFBF, sizeof(buf_in));
    setvbuf(out1, buf1, _IOFBF, sizeof(buf1));
    setvbuf(out2, buf2, _IOFBF, sizeof(buf2));

    rec_t prev = {0}, cur = {0};
    char *plus = NULL;
    size_t pcap = 0;
    int has_prev = 0;
    unsigned long long pairs = 0;

    for (;;) {
        int st = read_rec(stdin, &cur, &plus, &pcap);
        if (st == 0) break;
        if (st < 0) { fclose(out1); fclose(out2); return 3; }
        if (has_prev && prev.stem_len == cur.stem_len &&
            memcmp(prev.hdr, cur.hdr, prev.stem_len) == 0 &&
            prev.slen > 0 && cur.slen > 0 &&
            prev.slen == prev.qlen && cur.slen == cur.qlen) {
            fwrite(prev.hdr, 1, prev.stem_len, out1);
            fputs("/1\n", out1);
            fwrite(prev.seq, 1, prev.slen, out1);
            fputs("\n+\n", out1);
            fwrite(prev.qual, 1, prev.qlen, out1);
            fputc('\n', out1);

            fwrite(cur.hdr, 1, cur.stem_len, out2);
            fputs("/2\n", out2);
            fwrite(cur.seq, 1, cur.slen, out2);
            fputs("\n+\n", out2);
            fwrite(cur.qual, 1, cur.qlen, out2);
            fputc('\n', out2);

            pairs++;
            has_prev = 0;
        } else {
            rec_t tmp = prev;
            prev = cur;
            cur = tmp;
            has_prev = 1;
        }
    }
    free(plus);
    if (fflush(out1) != 0 || fflush(out2) != 0) return 4;
    fclose(out1);
    fclose(out2);
    return pairs > 0 ? 0 : 5;
}
"""


def _ensure_xsra_pair_splitter() -> Path:
    bin_p = Path("/tmp") / f"focaloop_xsra_pair_split_{os.getuid()}"
    if bin_p.is_file() and os.access(bin_p, os.X_OK):
        return bin_p
    with _SPLIT_BIN_LOCK:
        if bin_p.is_file() and os.access(bin_p, os.X_OK):
            return bin_p
        c_src = bin_p.with_suffix(".c")
        tmp_b = bin_p.with_suffix(".tmp")
        c_src.write_text(_XSRA_PAIR_SPLIT_C, encoding="utf-8")
        cc = shutil.which("gcc") or shutil.which("cc") or "gcc"
        subprocess.run([cc, "-O3", str(c_src), "-o", str(tmp_b)], check=True)
        os.chmod(tmp_b, 0o755)
        tmp_b.replace(bin_p)
        return bin_p


def download_run_fastqs(acc: str, layout: str, fastq_ftp: str, dst_dir: Path, threads: int = 8) -> tuple[list[Path], int]:
    """Download or dump lockstep-paired FASTQ(.gz) for one INSDC run via xsra interleaved splitter with ENA HTTP fallback."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    if layout == "PAIRED":
        r1 = dst_dir / f"{acc}_1.fastq.gz"
        r2 = dst_dir / f"{acc}_2.fastq.gz"
        if r1.is_file() and r2.is_file() and r1.stat().st_size > 100 and r2.stat().st_size > 100:
            return [r1, r2], r1.stat().st_size + r2.stat().st_size
    else:
        se = dst_dir / f"{acc}.fastq.gz"
        if se.is_file() and se.stat().st_size > 100:
            return [se], se.stat().st_size

    # 1. Try xsra dump from AWS S3 ODP:
    #    For PAIRED runs, never use 'xsra dump -s -T >1' (which races R1/R2 block flushes across threads).
    #    Instead stream interleaved stdout ('xsra dump -P https -t -T N') into our C lockstep pair splitter + bgzip.
    xdir = dst_dir / f"_xsra_{acc}"
    shutil.rmtree(xdir, ignore_errors=True)
    xdir.mkdir(parents=True, exist_ok=True)
    bgzip_bin = shutil.which("bgzip")
    if layout == "PAIRED":
        try:
            split_bin = _ensure_xsra_pair_splitter()
            r1_tmp = xdir / f"{acc}_1.fastq.gz.tmp"
            r2_tmp = xdir / f"{acc}_2.fastq.gz.tmp"
            bgz_t = str(max(1, min(4, threads // 2)))
            enc1_cmd = [bgzip_bin, "-c", "-l", "3", "-@", bgz_t] if bgzip_bin else ["gzip", "-1", "-c"]
            enc2_cmd = [bgzip_bin, "-c", "-l", "3", "-@", bgz_t] if bgzip_bin else ["gzip", "-1", "-c"]
            with open(r1_tmp, "wb") as f_o1, open(r2_tmp, "wb") as f_o2:
                p_xsra = subprocess.Popen(
                    ["xsra", "dump", "-P", "https", "-t", "-T", str(max(2, min(12, threads))), acc],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                p_enc1 = subprocess.Popen(enc1_cmd, stdin=subprocess.PIPE, stdout=f_o1, stderr=subprocess.DEVNULL)
                p_enc2 = subprocess.Popen(enc2_cmd, stdin=subprocess.PIPE, stdout=f_o2, stderr=subprocess.DEVNULL)
                assert p_xsra.stdout is not None and p_enc1.stdin is not None and p_enc2.stdin is not None
                fd1, fd2 = p_enc1.stdin.fileno(), p_enc2.stdin.fileno()
                p_spl = subprocess.Popen(
                    [str(split_bin), str(fd1), str(fd2)],
                    stdin=p_xsra.stdout, stderr=subprocess.DEVNULL, pass_fds=(fd1, fd2),
                )
                p_xsra.stdout.close()
                p_enc1.stdin.close()
                p_enc2.stdin.close()
                rc_spl = p_spl.wait()
                rc_xsra = p_xsra.wait()
                rc_e1 = p_enc1.wait()
                rc_e2 = p_enc2.wait()
            if rc_xsra == 0 and rc_spl == 0 and rc_e1 == 0 and rc_e2 == 0 and r1_tmp.stat().st_size > 100 and r2_tmp.stat().st_size > 100:
                r1 = dst_dir / f"{acc}_1.fastq.gz"
                r2 = dst_dir / f"{acc}_2.fastq.gz"
                r1_tmp.replace(r1)
                r2_tmp.replace(r2)
                shutil.rmtree(xdir, ignore_errors=True)
                return [r1, r2], r1.stat().st_size + r2.stat().st_size
        except Exception:
            pass
    else:
        xres = subprocess.run(
            ["xsra", "dump", "-P", "https", "-s", "-t", "-c", "g", "-T", str(max(2, min(12, threads))), "-o", str(xdir), "-p", f"{acc}_", acc],
            capture_output=True, text=True,
        )
        segs = sorted(p for p in xdir.glob(f"{acc}_*.fq.gz") if p.stat().st_size > 100) + sorted(
            p for p in xdir.glob(f"{acc}_*.fastq.gz") if p.stat().st_size > 100
        )
        if xres.returncode == 0 and segs:
            se = dst_dir / f"{acc}.fastq.gz"
            segs[0].replace(se)
            shutil.rmtree(xdir, ignore_errors=True)
            return [se], se.stat().st_size
    shutil.rmtree(xdir, ignore_errors=True)

    # 2. Download strictly paired _1/_2 (or SE) FASTQs from ENA HTTP
    ena_urls_pre = [u.strip() for u in (fastq_ftp or "").split(";") if u.strip() and "sra-pub-run-odp" not in u]
    urls = list(ena_urls_pre)
    if not urls:
        eurl = f"https://www.ebi.ac.uk/ena/portal/api/filereport?accession={acc}&result=read_run&format=tsv&fields=fastq_ftp"
        with urllib.request.urlopen(eurl, timeout=30) as r:
            rows = list(csv.DictReader(r.read().decode().splitlines(), delimiter="\t"))
        if rows and rows[0].get("fastq_ftp"):
            urls = [u.strip() for u in rows[0]["fastq_ftp"].split(";") if u.strip()]
    if layout == "PAIRED" and len(urls) >= 2:
        paired_only = sorted(u for u in urls if u.endswith(("_1.fastq.gz", "_2.fastq.gz")))
        urls = paired_only if len(paired_only) == 2 else urls[:2]
    has_aria2 = shutil.which("aria2c") is not None
    out_files: list[Path] = []
    tot_b = 0
    for idx, raw_u in enumerate(urls, 1):
        u = raw_u if raw_u.startswith(("http://", "https://")) else f"http://{raw_u}"
        u = u.replace("https://ftp.sra.ebi.ac.uk/", "http://ftp.sra.ebi.ac.uk/")
        fn = f"{acc}_{idx}.fastq.gz" if layout == "PAIRED" else f"{acc}.fastq.gz"
        dst = dst_dir / fn
        tmp = dst.with_suffix(".tmp")
        ok = False
        for attempt in range(5):
            tmp.unlink(missing_ok=True)
            rc = 1
            if has_aria2:
                rc = subprocess.run(
                    ["aria2c", "-x", "4", "-s", "4", "--retry-wait=3", "-m", "5", "-q", "-d", str(dst_dir), "-o", tmp.name, u],
                    capture_output=True, text=True,
                ).returncode
            if rc != 0 or not tmp.is_file() or tmp.stat().st_size < 100:
                tmp.unlink(missing_ok=True)
                rc = subprocess.run(
                    ["curl", "-4", "-fsSL", "--http1.1", "--retry", "5", "--retry-all-errors", "-o", str(tmp), u],
                    capture_output=True, text=True,
                ).returncode
            if rc == 0 and tmp.is_file() and tmp.stat().st_size > 100:
                tmp.replace(dst)
                ok = True
                break
            time.sleep(3 * (attempt + 1))
        if not ok:
            raise RuntimeError(f"Failed downloading FASTQ {u} for {acc}")
        out_files.append(dst)
        tot_b += dst.stat().st_size
    return out_files, tot_b


def _run_timed_cli(cmd: list[str], log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as lfh:
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=lfh, stderr=subprocess.STDOUT, text=True)
        _, status, rusage = os.wait4(proc.pid, 0)
    wall_s = time.monotonic() - t0
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"CLI failed (rc={rc}): {' '.join(cmd)}\n{tail}")
    rss_mib = round(float(rusage.ru_maxrss) / 1024.0, 2) if rusage and rusage.ru_maxrss else None
    return {"wall_s": round(wall_s, 3), "peak_rss_mib": rss_mib}


def _extract_expr_state_telemetry(state_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    st_json = state_dir / "focaloop_state.json"
    if st_json.is_file():
        st = json.loads(st_json.read_text())
        summ = st.get("loop_summary") or st.get("summary") or {}
        for k in (
            "winner",
            "quantification_route",
            "stop_reason",
            "binding_condition",
            "pct_archive_streamed",
            "cohort_pct_archive_streamed",
            "bytes_streamed_total",
            "bytes_streamed_global",
            "bytes_streamed_zoom",
            "total_archive_bytes",
            "total_bytes_downloaded",
            "total_logan_bytes",
            "wire_reduction_x",
            "iterations",
            "wall_seconds",
        ):
            if k in summ:
                out[k] = summ[k]
    sm_pq = state_dir / "sample_metadata.parquet"
    if sm_pq.is_file():
        df = pq.read_table(sm_pq).to_pandas()
        for col in ("bytes_downloaded", "logan_bytes", "wire_bytes", "bytes_streamed_total"):
            if col in df.columns:
                s = pd.to_numeric(df[col], errors="coerce").fillna(0).sum()
                if s > 0:
                    out[f"sum_{col}"] = int(s)
    return out


# ============================================================================
# 1. EXPRESSION ENGINE (E01 - E14)
# ============================================================================
def run_expression_cohort(cohort_id: str, work: Path, shared: Path, out_json: Path, threads: int, vm_flavor: str) -> None:
    spec = EXPRESSION_SPECS[cohort_id]
    man_path = REPO / "benchmarks" / "logan_panel" / "manifests" / f"{cohort_id}.tsv"
    ref = ensure_ncbi_ref(spec["ref"], shared, need_annotation=True)
    ref_fa, ref_gff = ref["fasta"], ref["annotation"]

    extra_ref_flags: list[str] = []
    ref_specs: list[tuple[str, Path, Path]] = [(spec["ref"], ref_fa, ref_gff)]
    ercc_truth_p: Path | None = None
    taqman_truth_p: Path | None = None
    if spec.get("with_ercc92"):
        import gzip as _gzip
        ercc_fa, ercc_gff, ercc_truth_p, taqman_truth_p = ensure_ercc92_files(shared)
        comb_dir = work / "ref_with_ercc92"
        comb_dir.mkdir(parents=True, exist_ok=True)
        comb_fa = comb_dir / "primary_with_ERCC92.fna.gz"
        comb_gff = comb_dir / "primary_with_ERCC92.gff.gz"
        if not (comb_fa.is_file() and comb_gff.is_file()):
            shutil.copyfile(ref_fa, comb_fa)
            with open(comb_fa, "ab") as fh_fa:
                fh_fa.write(_gzip.compress(b"\n" + ercc_fa.read_bytes() + b"\n", compresslevel=3))
            shutil.copyfile(ref_gff, comb_gff)
            ercc_gff_body = "\n".join(
                ln for ln in ercc_gff.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")
            )
            with open(comb_gff, "ab") as fh_gf:
                fh_gf.write(_gzip.compress(("\n" + ercc_gff_body + "\n").encode("utf-8"), compresslevel=3))
        ref_fa, ref_gff = comb_fa, comb_gff
        ref_specs = [(spec["ref"], ref_fa, ref_gff)]

    # Compute median read length & covariates from manifest
    man_df = pd.read_csv(man_path, sep="\t", dtype=str)
    rls = []
    for r in man_df.to_dict("records"):
        try:
            mates = 2 if r.get("library_layout") == "PAIRED" else 1
            rls.append(int(r["base_count"]) / max(1, int(r["read_count"])) / mates)
        except Exception:
            pass
    med_rl = float(statistics.median(rls)) if rls else 75.0
    cov_cols = [t.strip() for t in spec["design"].lstrip("~").split("+") if t.strip() and t.strip() != "condition"]
    cov_flags = ["--covariates", ",".join(cov_cols)] if cov_cols else []

    def _run_three_arms_on_manifest(
        m_path: Path,
        r_root: Path,
        run_adaptive: bool = False,
        contrast_override: str | None = None,
        design_override: str | None = None,
    ) -> tuple[dict[str, Any], list[str]]:
        r_root.mkdir(parents=True, exist_ok=True)
        arm_tel: dict[str, Any] = {}
        extra_routes: list[str] = []
        eff_contrast = contrast_override or spec["contrast"]
        eff_design = design_override or spec["design"]
        eff_cov_cols = [t.strip() for t in eff_design.lstrip("~").split("+") if t.strip() and t.strip() != "condition"]
        eff_cov_flags = ["--covariates", ",".join(eff_cov_cols)] if eff_cov_cols else []

        def _recover_cli_wall_s(log_p: Path) -> float:
            if log_p.is_file():
                txt = log_p.read_text(encoding="utf-8", errors="replace")
                m_w = re.findall(r"\bwall=([0-9.]+)s", txt)
                if m_w:
                    return round(float(m_w[-1]), 3)
                s1 = [float(x) for x in re.findall(r"Stage 1 winner: .*?\(([0-9.]+)s\)", txt)]
                its = [float(x) for x in re.findall(r"\[iter \d+\].*?\[([0-9.]+)s\]", txt)]
                if s1 or its:
                    return round(sum(s1) + sum(its), 3)
            return 0.0

        # Arm 1: Logan
        lg_dir = r_root / "logan"
        if (lg_dir / "de.tsv").is_file() and (lg_dir / "state").is_dir():
            print(f"[{cohort_id}] Reusing completed Arm 1 (logan) checkpoint...", flush=True)
            t_lg = {"wall_s": _recover_cli_wall_s(lg_dir / "run.log"), "peak_rss_mib": None, "reused_checkpoint": True}
            t_lg.update(_extract_expr_state_telemetry(lg_dir / "state"))
            arm_tel["logan"] = t_lg
        else:
            lg_cmd = [
                sys.executable, "-m", "focaloop.cli", "expressionloop",
                "--manifest", str(m_path),
                "--ref-fasta", str(ref_fa), "--ref-gtf", str(ref_gff),
                *extra_ref_flags,
                "--design", eff_design, "--contrast", eff_contrast,
                *eff_cov_flags,
                "--logan-mode", "logan_only",
                "--threads", str(threads),
                "--state-dir", str(lg_dir / "state"),
                "--out-de", str(lg_dir / "de.tsv"),
                "--out-report", str(lg_dir / "report.html"),
            ]
            print(f"[{cohort_id}] Running Arm 1 (logan)...", flush=True)
            t_lg = _run_timed_cli(lg_cmd, lg_dir / "run.log")
            t_lg.update(_extract_expr_state_telemetry(lg_dir / "state"))
            arm_tel["logan"] = t_lg

        # Stage all FASTQs once in parallel into local RAM scratch (/scratch) for Arm 2 (raw_full) + Arm 3 (salmon_deseq2)
        mdf = pd.read_csv(m_path, sep="\t", dtype=str).fillna("")
        m_records = mdf.to_dict("records")
        staged_fq_dir = r_root / "staged_fastqs"
        staged_fq_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{cohort_id}] Staging {len(m_records)} FASTQ runs once in parallel to {staged_fq_dir}...", flush=True)
        t_fq0 = time.monotonic()

        def _stage_one_expr_run(sr: dict[str, str]) -> tuple[str, str, list[Path], int]:
            acc = (sr.get("run_accession") or sr["run_or_url"]).strip()
            lay_r = (sr.get("library_layout") or "PAIRED").strip().upper()
            eff_lay = "PAIRED" if "PAIR" in lay_r or lay_r == "PE" else "SINGLE"
            per_t = max(4, min(10, threads // max(1, min(6, len(m_records)))))
            fpaths, nb = download_run_fastqs(acc, eff_lay, sr.get("fastq_ftp", ""), staged_fq_dir / acc, threads=per_t)
            return acc, eff_lay, fpaths, nb

        staged_by_acc: dict[str, tuple[str, list[Path], int]] = {}
        with ThreadPoolExecutor(max_workers=min(6, max(1, len(m_records)))) as ex:
            for acc, eff_lay, fpaths, nb in ex.map(_stage_one_expr_run, m_records):
                staged_by_acc[acc] = (eff_lay, fpaths, nb)
        shared_fq_dl_s = time.monotonic() - t_fq0
        shared_fq_bytes = sum(v[2] for v in staged_by_acc.values())
        stage_tel_p = staged_fq_dir / "_stage_telemetry.json"
        if shared_fq_dl_s >= 1.0:
            stage_tel_p.write_text(
                json.dumps({"shared_fastq_download_wall_s": round(shared_fq_dl_s, 3), "shared_fastq_bytes": int(shared_fq_bytes)}) + "\n",
                encoding="utf-8",
            )
        elif stage_tel_p.is_file():
            try:
                prev_st = json.loads(stage_tel_p.read_text(encoding="utf-8"))
                shared_fq_dl_s = float(prev_st.get("shared_fastq_download_wall_s", shared_fq_dl_s))
            except Exception:
                pass
        print(
            f"[{cohort_id}] Staged {len(staged_by_acc)} runs ({shared_fq_bytes / (1024**3):.2f} GiB) in {shared_fq_dl_s:.1f}s",
            flush=True,
        )

        # Build local staged manifest for local_bytes streaming (100% of reads, zero duplicate network transfer)
        local_rows: list[dict[str, str]] = []
        for sr in m_records:
            acc = (sr.get("run_accession") or sr["run_or_url"]).strip()
            eff_lay, fpaths, nb = staged_by_acc[acc]
            lr = {k: v for k, v in sr.items() if k not in {"run_accession", "fastq_ftp", "fastq_md5"}}
            lr["run_id"] = acc
            lr["run_or_url"] = str(fpaths[0])
            lr["mate2_url"] = str(fpaths[1]) if (eff_lay == "PAIRED" and len(fpaths) >= 2) else ""
            lr["fastq_bytes"] = ";".join(str(p.stat().st_size) for p in fpaths)
            local_rows.append(lr)
        staged_m_path = r_root / "staged_local_manifest.tsv"
        pd.DataFrame(local_rows).to_csv(staged_m_path, sep="\t", index=False)

        try:
            # Arm 2: Reads full (--max-byte-fraction 1.0 --no-adaptive-stop --no-zoom, Task T6)
            rw_dir = r_root / "raw_full"
            if (rw_dir / "de.tsv").is_file() and (rw_dir / "state").is_dir():
                print(f"[{cohort_id}] Reusing completed Arm 2 (raw_full) checkpoint...", flush=True)
                cw_s = _recover_cli_wall_s(rw_dir / "run.log")
                t_rw = {
                    "compute_wall_s": cw_s,
                    "shared_fastq_download_wall_s": round(shared_fq_dl_s, 3),
                    "wall_s": round(cw_s + shared_fq_dl_s, 3),
                    "peak_rss_mib": None,
                    "reused_checkpoint": True,
                }
                t_rw.update(_extract_expr_state_telemetry(rw_dir / "state"))
                arm_tel["raw_full"] = t_rw
            else:
                rw_cmd = [
                    sys.executable, "-m", "focaloop.cli", "expressionloop",
                    "--manifest", str(staged_m_path), "--allow-local-manifest-paths",
                    "--ref-fasta", str(ref_fa), "--ref-gtf", str(ref_gff),
                    *extra_ref_flags,
                    "--design", eff_design, "--contrast", eff_contrast,
                    *eff_cov_flags,
                    "--logan-mode", "off", "--no-adaptive-stop", "--no-zoom", "--max-byte-fraction", "1.0",
                    "--threads", str(threads),
                    "--state-dir", str(rw_dir / "state"),
                    "--out-de", str(rw_dir / "de.tsv"),
                    "--out-report", str(rw_dir / "report.html"),
                ]
                print(f"[{cohort_id}] Running Arm 2 (raw_full, max_byte_fraction=1.0)...", flush=True)
                t_rw = _run_timed_cli(rw_cmd, rw_dir / "run.log")
                t_rw["compute_wall_s"] = t_rw["wall_s"]
                t_rw["shared_fastq_download_wall_s"] = round(shared_fq_dl_s, 3)
                t_rw["wall_s"] = round(float(t_rw["compute_wall_s"]) + shared_fq_dl_s, 3)
                t_rw.update(_extract_expr_state_telemetry(rw_dir / "state"))
                arm_tel["raw_full"] = t_rw

            # Optional Adaptive Stop + Matched Fixed Subsample (P2 Todo 13 on E12 & E01, deterministic local_bytes prefix ablation)
            if run_adaptive:
                ad_dir = r_root / "raw_default"
                if (ad_dir / "de.tsv").is_file() and (ad_dir / "state").is_dir():
                    print(f"[{cohort_id}] Reusing completed raw_default checkpoint...", flush=True)
                    cw_ad = _recover_cli_wall_s(ad_dir / "run.log")
                    t_ad = {"wall_s": cw_ad, "compute_wall_s": cw_ad, "shared_fastq_download_wall_s": round(shared_fq_dl_s, 3), "reused_checkpoint": True}
                    t_ad.update(_extract_expr_state_telemetry(ad_dir / "state"))
                    arm_tel["raw_default"] = t_ad
                else:
                    ad_cmd = [
                        sys.executable, "-m", "focaloop.cli", "expressionloop",
                        "--manifest", str(staged_m_path), "--allow-local-manifest-paths",
                        "--ref-fasta", str(ref_fa), "--ref-gtf", str(ref_gff),
                        *extra_ref_flags,
                        "--design", spec["design"], "--contrast", spec["contrast"],
                        *cov_flags,
                        "--logan-mode", "off",
                        "--threads", str(threads),
                        "--state-dir", str(ad_dir / "state"),
                        "--out-de", str(ad_dir / "de.tsv"),
                        "--out-report", str(ad_dir / "report.html"),
                    ]
                    print(f"[{cohort_id}] Running optional raw_default (adaptive_stop=True)...", flush=True)
                    t_ad = _run_timed_cli(ad_cmd, ad_dir / "run.log")
                    t_ad["compute_wall_s"] = t_ad["wall_s"]
                    t_ad["shared_fastq_download_wall_s"] = round(shared_fq_dl_s, 3)
                    t_ad.update(_extract_expr_state_telemetry(ad_dir / "state"))
                    arm_tel["raw_default"] = t_ad

                pct_s = float(t_ad.get("cohort_pct_archive_streamed") or t_ad.get("pct_archive_streamed") or 100.0) / 100.0
                if 0.05 <= pct_s < 0.95:
                    sub_dir = r_root / "raw_matched_subsample"
                    if (sub_dir / "de.tsv").is_file() and (sub_dir / "state").is_dir():
                        print(f"[{cohort_id}] Reusing completed raw_matched_subsample checkpoint...", flush=True)
                        cw_sub = _recover_cli_wall_s(sub_dir / "run.log")
                        t_sub = {"wall_s": cw_sub, "compute_wall_s": cw_sub, "reused_checkpoint": True}
                        t_sub.update(_extract_expr_state_telemetry(sub_dir / "state"))
                        arm_tel["raw_matched_subsample"] = t_sub
                        extra_routes.append("raw_matched_subsample")
                    else:
                        sub_cmd = [
                            sys.executable, "-m", "focaloop.cli", "expressionloop",
                            "--manifest", str(staged_m_path), "--allow-local-manifest-paths",
                            "--ref-fasta", str(ref_fa), "--ref-gtf", str(ref_gff),
                            *extra_ref_flags,
                            "--design", spec["design"], "--contrast", spec["contrast"],
                            *cov_flags,
                            "--logan-mode", "off", "--no-adaptive-stop", "--no-zoom",
                            "--max-byte-fraction", f"{pct_s:.4f}",
                            "--threads", str(threads),
                            "--state-dir", str(sub_dir / "state"),
                            "--out-de", str(sub_dir / "de.tsv"),
                            "--out-report", str(sub_dir / "report.html"),
                        ]
                        print(f"[{cohort_id}] Running matched fixed subsample ({pct_s:.4f})...", flush=True)
                        t_sub = _run_timed_cli(sub_cmd, sub_dir / "run.log")
                        t_sub.update(_extract_expr_state_telemetry(sub_dir / "state"))
                        arm_tel["raw_matched_subsample"] = t_sub
                        extra_routes.append("raw_matched_subsample")

            # Arm 3: Independent Salmon 2.12.0 selective alignment + tximport + standalone PyDESeq2 (reusing staged FASTQs!)
            runs_by_sid: dict[str, list[dict[str, str]]] = {}
            meta_rows: dict[str, dict[str, str]] = {}
            for r in m_records:
                sid = r["sample_id"]
                runs_by_sid.setdefault(sid, []).append(r)
                if sid not in meta_rows:
                    meta_rows[sid] = {k: v for k, v in r.items() if k not in {
                        "sample_id", "run_or_url", "run_accession", "read_count", "base_count",
                        "fastq_ftp", "fastq_bytes", "fastq_md5", "library_layout", "spots_with_mates",
                    }}

            sample_fqs: dict[str, dict[str, Any]] = {}
            for sid, sruns in runs_by_sid.items():
                r1s, r2s, ses = [], [], []
                b_tot = 0
                lay_sid = "SINGLE"
                for sr in sruns:
                    acc = (sr.get("run_accession") or sr["run_or_url"]).strip()
                    eff_lay, fpaths, nb = staged_by_acc[acc]
                    lay_sid = eff_lay
                    b_tot += nb
                    if eff_lay == "PAIRED":
                        r1s.append(fpaths[0])
                        r2s.append(fpaths[1])
                    else:
                        ses.append(fpaths[0])
                if lay_sid == "PAIRED":
                    sample_fqs[sid] = {"layout": "PAIRED", "r1": r1s, "r2": r2s, "fastq_bytes": b_tot}
                else:
                    sample_fqs[sid] = {"layout": "SINGLE", "se": ses, "fastq_bytes": b_tot}

            meta_df = pd.DataFrame.from_dict(meta_rows, orient="index")
            existing_cat = rw_dir / "state" / "panexpr_state" / "catalog"
            print(f"[{cohort_id}] Running Arm 3 (salmon_deseq2)...", flush=True)
            t_sal = run_salmon_deseq2_arm(
                sample_fastqs=sample_fqs,
                meta_df=meta_df,
                ref_specs=ref_specs,
                contrast=eff_contrast.split(":"),
                design=eff_design,
                out_dir=r_root / "salmon_deseq2",
                work_dir=r_root / "tmp_salmon",
                median_read_len=med_rl,
                threads=threads,
                download_wall_s=round(shared_fq_dl_s, 3),
                fastq_bytes=int(shared_fq_bytes),
                existing_catalog_dir=existing_cat,
            )
            t_sal["shared_fastq_download_wall_s"] = round(shared_fq_dl_s, 3)
            t_sal["wall_s"] = round(float(t_sal.get("total_wall_s", float(t_sal.get("compute_wall_s", 0.0)) + shared_fq_dl_s)), 3)
            t_sal["fastq_bytes"] = int(shared_fq_bytes)
            arm_tel["salmon_deseq2"] = t_sal
        finally:
            shutil.rmtree(staged_fq_dir, ignore_errors=True)
        return arm_tel, extra_routes

    main_root = work / "arms"
    arm_tel, extra_routes = _run_three_arms_on_manifest(man_path, main_root, run_adaptive=bool(spec.get("run_adaptive_arm")))

    null_root: Path | None = None
    if spec.get("null_manifest"):
        nm_path = REPO / "benchmarks" / "logan_panel" / "manifests" / spec["null_manifest"]
        null_root = work / "null_arms"
        print(f"[{cohort_id}] Running 48-WT null cohort ({nm_path.name})...", flush=True)
        ntel, _ = _run_three_arms_on_manifest(
            nm_path,
            null_root,
            run_adaptive=False,
            contrast_override="condition:wt_b:wt_a",
            design_override="~condition",
        )
        arm_tel["null_cohort_48wt"] = ntel

    prov = build_provenance_block(vm_flavor)
    prov["median_read_len_bp"] = round(med_rl, 1)
    prov["arm_metrics"] = arm_tel
    prov_p = work / "provenance.json"
    prov_p.write_text(json.dumps(prov, indent=1) + "\n")

    score_cmd = [
        sys.executable, str(REPO / "benchmarks" / "simulation" / "logan_layer2_3_yeast.py"),
        "--root", str(main_root),
        "--manifest", str(man_path),
        "--cohort-id", cohort_id,
        "--cohort-label", spec["label"],
        "--contrast", spec["contrast"],
        "--design", spec["design"],
        "--null-groups", spec.get("null_groups", "none"),
        "--null-arms", spec.get("null_arms", "8"),
        "--splits", "40",
        "--workers", str(min(16, max(4, threads // 2))),
        "--provenance-json", str(prov_p),
        "--out", str(out_json),
    ]
    if spec.get("sanity_gene"):
        score_cmd += ["--sanity-gene", spec["sanity_gene"]]
    if null_root is not None:
        score_cmd += ["--null-root", str(null_root)]
    if extra_routes:
        score_cmd += ["--extra-routes", *extra_routes]
    if ercc_truth_p is not None:
        score_cmd += ["--ercc-truth", str(ercc_truth_p)]
    if taqman_truth_p is not None:
        score_cmd += ["--taqman-truth", str(taqman_truth_p)]

    print(f"[{cohort_id}] Scoring expression cohort -> {out_json}...", flush=True)
    res = subprocess.run(score_cmd, cwd=REPO, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Scorer failed on {cohort_id}:\n{res.stderr[-1500:]}")


# ============================================================================
# 2. VARIANTS ENGINE (V01 - V07)
# ============================================================================
def _build_tb_marin_mask(ref_fa: Path, gff_path: Path) -> tuple[str, np.ndarray, float]:
    """Return (contig_name, boolean_callable_mask_1based, callable_fraction) for H37Rv non-PE/PPE/IS6110/exact-repeat>=61bp."""
    from focaloop.panexpr.catalog import iter_features, load_fasta
    seqs = load_fasta(ref_fa)
    ctg, seq = next(iter(seqs.items()))
    L = len(seq)
    masked = np.zeros(L + 2, dtype=bool)
    for feat in iter_features(gff_path):
        if feat.contig != ctg:
            continue
        blob = " ".join(f"{k}={v}" for k, v in feat.attrs.items()).lower()
        if any(tok in blob for tok in ("pe_pgrs", "ppe", "pe family", "gene=pe", "gene=ppe", "transposase", "insertion sequence", "is6110", "integrase", "phage")):
            a = max(1, feat.start - 50)
            b = min(L, feat.end + 50)
            masked[a:b + 1] = True
    # Also mask >=61 bp exact multi-copy k-mer tracts (two consecutive overlapping 31-mers occurring >=2x in H37Rv)
    comp = str.maketrans("ACGT", "TGCA")
    counts: dict[str, int] = {}
    for i in range(0, L - 30):
        kmer = seq[i:i + 31]
        rc = kmer.translate(comp)[::-1]
        ck = kmer if kmer <= rc else rc
        counts[ck] = counts.get(ck, 0) + 1
    dup = np.zeros(L, dtype=bool)
    for i in range(0, L - 30):
        kmer = seq[i:i + 31]
        rc = kmer.translate(comp)[::-1]
        ck = kmer if kmer <= rc else rc
        if counts[ck] >= 2:
            dup[i] = True
    # Run of >=31 consecutive duplicate 31-mer starts == >=61 bp exact repeat
    run = 0
    for i in range(L):
        if dup[i]:
            run += 1
        else:
            if run >= 31:
                a = max(1, (i - run) + 1)
                b = min(L, i + 30)
                masked[a:b + 1] = True
            run = 0
    if run >= 31:
        masked[max(1, L - run):L + 1] = True
    callable_1b = ~masked
    callable_1b[0] = False
    frac = float(callable_1b[1:L + 1].mean())
    return ctg, callable_1b, frac


def _run_haploid_isolate_three_way(
    acc: str,
    sample_id: str,
    ref_fa: Path,
    fastq_ftp: str,
    iso_work: Path,
    threads: int,
    min_wsaf: float = 0.25,
    fixed_af: float = 0.75,
) -> tuple[dict[str, Any], dict[str, dict[tuple, float | None]]]:
    iso_work.mkdir(parents=True, exist_ok=True)
    uz = iso_work / f"{acc}.unitigs.fa.zst"
    logan_b = download_logan_unitig(acc, uz)
    ufa = iso_work / f"{acc}.unitigs.fa"
    subprocess.run(["bash", "-c", f"zstd -dc '{uz}' > '{ufa}'"], check=True)

    fqs, fq_b = download_run_fastqs(acc, "PAIRED", fastq_ftp, iso_work / "fq", threads=min(12, threads))
    r1, r2 = fqs[0], fqs[1]

    def _call_focaloop(mode: str) -> dict[str, Any]:
        od = iso_work / mode
        od.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "focaloop.cli", "variationloop",
            "--ploidy", "haploid", "--ref-fasta", str(ref_fa),
            "--threads", str(threads), "--sample-name", sample_id,
            "--min-wsaf", str(min_wsaf),
            "--state-dir", str(od / "state"),
            "--out-variants", str(od / "variants.tsv"),
            "--out-vcf", str(od / "calls.vcf"),
            "--out-report", str(od / "report.html"),
        ]
        if mode == "logan":
            cmd += ["--analysis-mode", "logan_unitigs", "--reads", str(ufa), "--read-ids", sample_id]
        else:
            cmd += ["--analysis-mode", "wgs_stream", "--logan-mode", "off", "--no-adaptive-stop",
                    "--max-byte-fraction", "1.0", "--reads-r1", str(r1), "--reads-r2", str(r2), "--read-ids", sample_id]
        tel = _run_timed_cli(cmd, od / "run.log")
        tel["ok"] = True
        return tel

    runs = {
        "logan": _call_focaloop("logan"),
        "raw": _call_focaloop("raw"),
        "baseline": run_bwa_bcftools_haploid(acc, r1, r2, ref_fa, iso_work / "baseline", threads),
    }
    calls = {
        "logan": load_calls(iso_work / "logan" / "calls.vcf", ref_fa, True),
        "raw": load_calls(iso_work / "raw" / "calls.vcf", ref_fa, True),
        "baseline": load_calls(iso_work / "baseline" / "calls.vcf", ref_fa, False),
    }
    rec: dict[str, Any] = {
        "runs": runs,
        "input_bytes": {"fastq_gz": int(fq_b), "logan_unitigs_zst": int(logan_b)},
    }
    for label, keep in (("all_calls", lambda af: True), ("fixed", lambda af: af is None or af >= fixed_af)):
        kept = {n: {k for k, af in c.items() if keep(af)} for n, c in calls.items()}
        pos = sorted({(k[0], int(k[1])) for s_ in kept.values() for k in s_})
        clustered = set()
        for a, b in zip(pos, pos[1:]):
            if a[0] == b[0] and b[1] - a[1] < 31:
                clustered.update((a, b))
        for kind, pred in (
            ("snv", is_snv),
            ("indel", lambda k: not is_snv(k)),
            ("snv_isolated", lambda k: is_snv(k) and (k[0], int(k[1])) not in clustered),
            ("snv_clustered", lambda k: is_snv(k) and (k[0], int(k[1])) in clustered),
        ):
            rec[f"{label}_{kind}"] = three_way({n: {k for k in s_ if pred(k)} for n, s_ in kept.items()})
    return rec, calls


def _gunzip_to(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if str(src).endswith(".gz"):
        with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    else:
        shutil.copyfile(src, dst)
    subprocess.run(["samtools", "faidx", str(dst)], check=True)
    return dst


def _ensure_zymo_refs_dir(shared: Path, work: Path) -> Path:
    zdir = work / "zymo_refs"
    zdir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(shared / "refs" / "ZymoBIOMICS.STD.refseq.v2.zip") as zf:
        zf.extractall(zdir)
    return zdir


def run_variants_cohort(cohort_id: str, work: Path, shared: Path, out_json: Path, threads: int, vm_flavor: str) -> None:
    prov = build_provenance_block(vm_flavor)

    if cohort_id == "V01_tb_isolates":
        ref_info = ensure_ncbi_ref("GCF_000195955.2", shared, need_annotation=True)
        ref_fa = _gunzip_to(ref_info["fasta"], work / "ref" / "h37rv.fa")
        subprocess.run(["bwa-mem2", "index", str(ref_fa)], capture_output=True, check=True)
        _, marin_mask, marin_frac = _build_tb_marin_mask(ref_fa, ref_info["annotation"])

        rows = list(csv.DictReader(open(REPO / "benchmarks" / "logan_panel" / "manifests" / "V01_tb_isolates.tsv"), delimiter="\t"))
        isolates: dict[str, Any] = {}
        for idx, r in enumerate(rows, 1):
            acc = r["run_accession"]
            iw = work / "iso" / acc
            print(f"[V01_tb_isolates {idx}/{len(rows)}] {acc}...", flush=True)
            rec, calls = _run_haploid_isolate_three_way(acc, acc, ref_fa, r.get("fastq_ftp", ""), iw, threads)
            # Add Marin-callable isolated fixed SNV score
            kept = {n: {k for k, af in c.items() if (af is None or af >= 0.75) and is_snv(k) and int(k[1]) < len(marin_mask) and marin_mask[int(k[1])]} for n, c in calls.items()}
            pos = sorted({(k[0], int(k[1])) for s_ in kept.values() for k in s_})
            clustered = set()
            for a, b in zip(pos, pos[1:]):
                if a[0] == b[0] and b[1] - a[1] < 31:
                    clustered.update((a, b))
            rec["fixed_snv_isolated_marin_callable"] = three_way({n: {k for k in s_ if (k[0], int(k[1])) not in clustered} for n, s_ in kept.items()})
            isolates[acc] = rec
            shutil.rmtree(iw, ignore_errors=True)

        rec_u = [v["fixed_snv_isolated"]["logan_recall_of_baseline"] for v in isolates.values()]
        rec_m = [v["fixed_snv_isolated_marin_callable"]["logan_recall_of_baseline"] for v in isolates.values()]
        pre_u = [v["fixed_snv_isolated"]["logan_precision_vs_baseline"] for v in isolates.values()]
        out = {
            "cohort_id": cohort_id,
            "provenance": prov,
            "reference": "GCF_000195955.2 (M. tuberculosis H37Rv)",
            "marin_callable_genome_fraction": round(marin_frac, 4),
            "n_isolates": len(isolates),
            "summary": {
                "logan_fixed_snv_isolated_recall_unmasked_median": round(float(np.median(rec_u)), 4),
                "logan_fixed_snv_isolated_recall_marin_callable_median": round(float(np.median(rec_m)), 4),
                "logan_fixed_snv_isolated_precision_unmasked_median": round(float(np.median(pre_u)), 4),
                "total_fastq_bytes": int(sum(v["input_bytes"]["fastq_gz"] for v in isolates.values())),
                "total_logan_bytes": int(sum(v["input_bytes"]["logan_unitigs_zst"] for v in isolates.values())),
                "total_wall_s_by_route": {
                    rt: round(sum(float(v["runs"][rt]["wall_s"]) for v in isolates.values()), 2)
                    for rt in ("logan", "raw", "baseline")
                },
            },
            "isolates": isolates,
        }
        out_json.write_text(json.dumps(out, indent=1) + "\n")
        return

    if cohort_id == "V02_zymo_isolates":
        zdir = _ensure_zymo_refs_dir(shared, work)
        fa_by_name = {p.name: p for p in zdir.rglob("*.fasta")}
        rows = list(csv.DictReader(open(REPO / "benchmarks" / "logan_panel" / "manifests" / "V02_zymo_isolates.tsv"), delimiter="\t"))
        isolates = {}
        for idx, r in enumerate(rows, 1):
            acc = r["run_accession"]
            zfa = fa_by_name[r["ref_id"]]
            iw = work / "iso" / acc
            ref_fa = _gunzip_to(zfa, iw / "ref" / zfa.name)
            genome_bp = sum(int(ln.split()[1]) for ln in (Path(f"{ref_fa}.fai")).read_text().splitlines() if ln.strip())
            print(f"[V02_zymo_isolates {idx}/{len(rows)}] {acc} vs {zfa.name}...", flush=True)
            rec, calls = _run_haploid_isolate_three_way(acc, acc, ref_fa, r.get("fastq_ftp", ""), iw, threads)
            fixed = {n: {k for k, af in c.items() if af is None or af >= 0.75} for n, c in calls.items()}
            confirmed_drift = fixed["raw"] & fixed["baseline"]
            fp_logan = fixed["logan"] - confirmed_drift
            fp_raw = fixed["raw"] - fixed["baseline"]
            fp_base = fixed["baseline"] - fixed["raw"]
            rec["genome_bp"] = genome_bp
            rec["false_positive_audit"] = {
                "confirmed_strain_drift_sites_in_both_read_routes": len(confirmed_drift),
                "logan_fp_calls": len(fp_logan),
                "logan_fp_snvs": sum(1 for k in fp_logan if is_snv(k)),
                "logan_fp_per_mb": round(len(fp_logan) / (genome_bp / 1e6), 4),
                "raw_unconfirmed_calls": len(fp_raw),
                "baseline_unconfirmed_calls": len(fp_base),
            }
            isolates[acc] = rec
            shutil.rmtree(iw, ignore_errors=True)
        out = {
            "cohort_id": cohort_id,
            "provenance": prov,
            "n_isolates": len(isolates),
            "summary": {
                "total_logan_fp_calls_across_8_genomes": int(sum(v["false_positive_audit"]["logan_fp_calls"] for v in isolates.values())),
                "median_logan_fp_per_mb": round(float(np.median([v["false_positive_audit"]["logan_fp_per_mb"] for v in isolates.values()])), 4),
                "total_fastq_bytes": int(sum(v["input_bytes"]["fastq_gz"] for v in isolates.values())),
                "total_logan_bytes": int(sum(v["input_bytes"]["logan_unitigs_zst"] for v in isolates.values())),
                "total_wall_s_by_route": {
                    rt: round(sum(float(v["runs"][rt]["wall_s"]) for v in isolates.values()), 2)
                    for rt in ("logan", "raw", "baseline")
                },
            },
            "isolates": isolates,
        }
        out_json.write_text(json.dumps(out, indent=1) + "\n")
        return

    if cohort_id == "V03_zymo_inferred_truth":
        from logan_layer1_variation import norm_keys
        zdir = _ensure_zymo_refs_dir(shared, work)
        fa_by_name = {p.name: p for p in zdir.rglob("*.fasta")}
        rows = list(csv.DictReader(open(REPO / "benchmarks" / "logan_panel" / "manifests" / "V03_zymo_inferred_truth.tsv"), delimiter="\t"))
        isolates = {}
        for idx, r in enumerate(rows, 1):
            acc = r["run_accession"]
            iw = work / "iso" / acc
            ref_info = ensure_ncbi_ref(r["ref_id"], shared, need_annotation=False)
            ref_fa = _gunzip_to(ref_info["fasta"], iw / "ref" / f"{r['ref_id']}.fa")
            z_asm = fa_by_name[r["zymo_truth_fasta"]]
            print(f"[V03_zymo_inferred_truth {idx}/{len(rows)}] {acc} ({r['species_or_group']}) vs {r['ref_id']}...", flush=True)

            # Build whole-genome assembly alignment truth VCF + 1-to-1 callable syntenic intervals via minimap2 asm5 + paftools.js call
            paf_call_txt = iw / "asm_truth.pafcall"
            truth_vcf = iw / "asm_truth.vcf"
            subprocess.run(
                ["bash", "-o", "pipefail", "-c",
                 f"minimap2 -t {threads} -cx asm5 --cs '{ref_fa}' '{z_asm}' 2>/dev/null | sort -k6,6 -k8,8n > '{iw}/asm.paf' && "
                 f"k8 $(command -v paftools.js) call -L 10000 -l 2000 '{iw}/asm.paf' > '{paf_call_txt}' && "
                 f"k8 $(command -v paftools.js) call -f '{ref_fa}' -L 10000 -l 2000 '{iw}/asm.paf' > '{truth_vcf}'"],
                check=True,
            )
            callable_by_ctg: dict[str, np.ndarray] = {}
            for ln in Path(f"{ref_fa}.fai").read_text().splitlines():
                if ln.strip():
                    cn, cl = ln.split()[0], int(ln.split()[1])
                    callable_by_ctg[cn] = np.zeros(cl + 2, dtype=bool)
            for ln in paf_call_txt.read_text().splitlines():
                if ln.startswith("R\t"):
                    parts = ln.split("\t")
                    cn, s0, e0 = parts[1], int(parts[2]), int(parts[3])
                    if cn in callable_by_ctg:
                        callable_by_ctg[cn][max(1, s0 + 1):min(len(callable_by_ctg[cn]) - 1, e0) + 1] = True

            def _in_callable(k: tuple) -> bool:
                arr = callable_by_ctg.get(k[0])
                return bool(arr is not None and int(k[1]) < len(arr) and arr[int(k[1])])

            truth_all = {(x[0], x[1], x[2], x[3]) for x in norm_keys(truth_vcf, ref_fa, "") if _in_callable(x)}
            rec, calls = _run_haploid_isolate_three_way(acc, acc, ref_fa, r.get("fastq_ftp", ""), iw, threads)
            truth_scores = {}
            for rt in ("logan", "raw", "baseline"):
                fixed_rt = {k for k, af in calls[rt].items() if (af is None or af >= 0.75) and _in_callable(k)}
                for kind, pred in (("snv", is_snv), ("indel", lambda k: not is_snv(k))):
                    t_s = {k for k in truth_all if pred(k)}
                    c_s = {k for k in fixed_rt if pred(k)}
                    tp = len(t_s & c_s)
                    prec = tp / max(1, len(c_s))
                    reca = tp / max(1, len(t_s))
                    truth_scores[f"{rt}_{kind}"] = {
                        "n_truth": len(t_s),
                        "n_calls_in_syntenic": len(c_s),
                        "tp": tp,
                        "precision": round(prec, 4),
                        "recall": round(reca, 4),
                        "f1": round(2 * prec * reca / max(1e-9, prec + reca), 4),
                    }
            rec["assembly_alignment_truth"] = truth_scores
            isolates[acc] = rec
            shutil.rmtree(iw, ignore_errors=True)
        out = {
            "cohort_id": cohort_id,
            "provenance": prov,
            "truth_method": "minimap2 -cx asm5 --cs + paftools.js call whole-genome alignment of closed Zymo assembly against divergent RefSeq strain",
            "isolates": isolates,
        }
        out_json.write_text(json.dumps(out, indent=1) + "\n")
        return

    if cohort_id == "V04_human_giab":
        # Task T4 + live diploid HG002 chr20-22 benchmark against GIAB v4.2.1 with rtg vcfeval
        acc = "SRR12898349"
        grch38_gz = shared / "refs" / "GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta.gz"
        if not grch38_gz.is_file():
            grch38_gz.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                "curl", "-fsSL", "-o", str(grch38_gz),
                "https://s3.amazonaws.com/giab/release/references/GRCh38/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta.gz",
            ], check=True)
        # Extract chr20, chr21, chr22 reference (162.2 Mb <= 400 Mb Logan pileup span gate; fast index & clean chr20-22 scoring)
        full_ref = _gunzip_to(grch38_gz, work / "ref" / "GRCh38_no_alt.fa")
        sub_ref = work / "ref" / "GRCh38_chr20_22.fa"
        subprocess.run(["bash", "-c", f"samtools faidx '{full_ref}' chr20 chr21 chr22 > '{sub_ref}' && samtools faidx '{sub_ref}'"], check=True)
        full_ref.unlink(missing_ok=True)
        bed_20_22 = work / "ref" / "chr20_22.bed"
        bed_lines = []
        for ln in Path(f"{sub_ref}.fai").read_text().splitlines():
            if ln.strip():
                cn, cl = ln.split()[0], int(ln.split()[1])
                bed_lines.append(f"{cn}\t0\t{cl}")
        bed_20_22.write_text("\n".join(bed_lines) + "\n")

        # Prepare GIAB v4.2.1 truth VCF & confident BED restricted to chr20-22
        giab_dir = shared / "giab_v421"
        truth_vcf_all = giab_dir / "HG002_GRCh38_1_22_v4.2.1_benchmark.vcf.gz"
        truth_bed_all = giab_dir / "HG002_GRCh38_1_22_v4.2.1_benchmark_noinconsistent.bed"
        truth_bed_sub = work / "truth_chr20_22.bed"
        truth_bed_sub.write_text(
            "\n".join(ln for ln in truth_bed_all.read_text().splitlines() if ln.startswith(("chr20\t", "chr21\t", "chr22\t"))) + "\n"
        )
        truth_vcf_sub = work / "truth_chr20_22.vcf.gz"
        subprocess.run(["bcftools", "view", "-r", "chr20,chr21,chr22", "-Oz", "-o", str(truth_vcf_sub), str(truth_vcf_all)], check=True)
        subprocess.run(["bcftools", "index", "-t", str(truth_vcf_sub)], check=True)

        # Arm 1: Logan diploid unitigs on chr20-22 (with k15 host/target pre-filter via sub_ref)
        uz = work / f"{acc}.unitigs.fa.zst"
        print(f"[V04_human_giab] Downloading Logan unitigs for {acc}...", flush=True)
        t_dl_u0 = time.monotonic()
        logan_b = download_logan_unitig(acc, uz)
        dl_u_s = time.monotonic() - t_dl_u0

        lg_dir = work / "logan"
        lg_cmd = [
            sys.executable, "-m", "focaloop.cli", "variationloop",
            "--ploidy", "diploid", "--analysis-mode", "logan_unitigs",
            "--ref-fasta", str(sub_ref), "--targets-bed", str(bed_20_22),
            "--reads", str(uz), "--read-ids", "HG002", "--sample-name", "HG002",
            "--threads", str(threads),
            "--state-dir", str(lg_dir / "state"),
            "--out-variants", str(lg_dir / "variants.tsv"),
            "--out-vcf", str(lg_dir / "calls.vcf.gz"),
            "--out-report", str(lg_dir / "report.html"),
        ]
        print("[V04_human_giab] Running Arm 1 (logan_unitigs --ploidy diploid)...", flush=True)
        t_lg = _run_timed_cli(lg_cmd, lg_dir / "run.log")
        t_lg["download_wall_s"] = round(dl_u_s, 3)
        t_lg["input_bytes"] = int(logan_b)
        subprocess.run(["bcftools", "index", "-f", "-t", str(lg_dir / "calls.vcf.gz")], check=True)

        # Dump paired FASTQs for SRR12898349 once for raw + independent bwa-mem2/bcftools
        print(f"[V04_human_giab] Dumping paired FASTQs for {acc}...", flush=True)
        t_fq0 = time.monotonic()
        fqs, fq_b = download_run_fastqs(acc, "PAIRED", "", work / "fq", threads=min(16, threads))
        fq_dl_s = time.monotonic() - t_fq0
        r1, r2 = fqs[0], fqs[1]

        # Pre-filter reads aligning/matching chr20-22 via bwa-mem2 once? NO: for raw_full and baseline on full WGS reads against chr20-22:
        # Wait: aligning 304M 151bp pairs to full GRCh38 vs sub_ref: aligning whole-genome reads ONLY to chr20-22 without chr1-19 decoys would force paralogous chr1-19 reads onto chr20-22!
        # So build bwa-mem2 index on FULL GRCh38_no_alt.fa once, extract chr20-22 BAM + chr20-22 mapped pairs cleanly, or align against full GRCh38_no_alt!
        full_ref2 = _gunzip_to(grch38_gz, work / "full_ref" / "GRCh38_no_alt.fa")
        print("[V04_human_giab] Indexing full GRCh38_no_alt with bwa-mem2...", flush=True)
        t_bl0 = time.monotonic()
        subprocess.run(["bwa-mem2", "index", str(full_ref2)], capture_output=True, check=True)

        # Arm 3: Independent bwa-mem2 (full GRCh38) -> chr20-22 BAM -> bcftools diploid call
        bl_dir = work / "baseline"
        bl_dir.mkdir(parents=True, exist_ok=True)
        bam_20_22 = bl_dir / "chr20_22.bam"
        subprocess.run(
            ["bash", "-o", "pipefail", "-c",
             f"bwa-mem2 mem -t {threads} '{full_ref2}' '{r1}' '{r2}' 2>/dev/null "
             f"| samtools view -u -@ 8 -e 'rname==\"chr20\" || rname==\"chr21\" || rname==\"chr22\"' - "
             f"| samtools sort -@ 8 -m 2G -o '{bam_20_22}' - && samtools index -@ 8 '{bam_20_22}'"],
            check=True,
        )
        subprocess.run(
            ["bash", "-o", "pipefail", "-c",
             f"bcftools mpileup -f '{sub_ref}' -R '{bed_20_22}' -a AD,DP -d 1000 -q 20 -Q 20 '{bam_20_22}' 2>/dev/null "
             f"| bcftools call -mv --ploidy GRCh38 -Ou "
             f"| bcftools view -i 'QUAL>=20 && INFO/DP>=8' -Oz -o '{bl_dir}/calls.vcf.gz' && bcftools index -t '{bl_dir}/calls.vcf.gz'"],
            check=True,
        )
        t_bl = {"wall_s": round(time.monotonic() - t_bl0, 3), "download_wall_s": round(fq_dl_s, 3), "input_bytes": int(fq_b)}

        # Arm 2: Focaloop diploid_wgs (--logan-mode off --no-adaptive-stop --max-byte-fraction 1.0) on full GRCh38 restricted to --targets-bed chr20_22.bed
        rw_dir = work / "raw_full"
        rw_cmd = [
            sys.executable, "-m", "focaloop.cli", "variationloop",
            "--ploidy", "diploid", "--analysis-mode", "diploid_wgs",
            "--logan-mode", "off", "--no-adaptive-stop", "--max-byte-fraction", "1.0",
            "--host-depletion-mode", "off",
            "--ref-fasta", str(full_ref2), "--targets-bed", str(bed_20_22),
            "--reads-r1", str(r1), "--reads-r2", str(r2), "--read-ids", "HG002", "--sample-name", "HG002",
            "--threads", str(threads),
            "--state-dir", str(rw_dir / "state"),
            "--out-variants", str(rw_dir / "variants.tsv"),
            "--out-vcf", str(rw_dir / "calls.vcf.gz"),
            "--out-report", str(rw_dir / "report.html"),
        ]
        print("[V04_human_giab] Running Arm 2 (Focaloop diploid_wgs raw_full)...", flush=True)
        t_rw = _run_timed_cli(rw_cmd, rw_dir / "run.log")
        t_rw["download_wall_s"] = round(fq_dl_s, 3)
        t_rw["input_bytes"] = int(fq_b)
        subprocess.run(["bcftools", "index", "-f", "-t", str(rw_dir / "calls.vcf.gz")], check=True)
        # Free ~60 GiB of staged WGS FASTQs now that both read-based arms have completed
        shutil.rmtree(work / "fq", ignore_errors=True)

        # Also re-run Arm 1 Logan against full_ref2 + --targets-bed chr20_22.bed so decoy chromosomes chr1-19 absorb off-target paralog unitigs!
        lg_full_dir = work / "logan_fullref"
        lg_full_cmd = [
            sys.executable, "-m", "focaloop.cli", "variationloop",
            "--ploidy", "diploid", "--analysis-mode", "logan_unitigs",
            "--ref-fasta", str(full_ref2), "--targets-bed", str(bed_20_22),
            "--reads", str(uz), "--read-ids", "HG002", "--sample-name", "HG002",
            "--threads", str(threads),
            "--state-dir", str(lg_full_dir / "state"),
            "--out-variants", str(lg_full_dir / "variants.tsv"),
            "--out-vcf", str(lg_full_dir / "calls.vcf.gz"),
            "--out-report", str(lg_full_dir / "report.html"),
        ]
        print("[V04_human_giab] Running Arm 1b (logan_unitigs diploid with full GRCh38 index + chr20-22 BED)...", flush=True)
        t_lg_full = _run_timed_cli(lg_full_cmd, lg_full_dir / "run.log")
        t_lg_full["download_wall_s"] = round(dl_u_s, 3)
        t_lg_full["input_bytes"] = int(logan_b)
        subprocess.run(["bcftools", "index", "-f", "-t", str(lg_full_dir / "calls.vcf.gz")], check=True)

        # Score all VCFs against GIAB v4.2.1 chr20-22 using rtg vcfeval (if mounted) + normalized allele+GT scoring
        rtg_bin = Path("/mnt/vgp_inputs/v051_inputs/eval_tools_env/bin/rtg")
        rtg_env = {**os.environ, "RTG_MEM": "24G"}
        sdf_dir = work / "ref_sdf"
        has_rtg = rtg_bin.is_file()
        if has_rtg:
            subprocess.run([str(rtg_bin), "format", "-o", str(sdf_dir), str(full_ref2)], capture_output=True, check=True, env=rtg_env)

        def _score_giab_vcf(cand_vcf: Path, tag: str) -> dict[str, Any]:
            # Filter to chr20-22 (-t works without index on streams/files), normalize alleles, then reheader sample name
            reh_v = work / f"reh_{tag}.vcf.gz"
            norm_v = work / f"norm_{tag}.vcf.gz"
            hdr_s = subprocess.run(["bcftools", "query", "-l", str(cand_vcf)], capture_output=True, text=True, check=True).stdout.splitlines()
            s_old = hdr_s[0] if hdr_s else "HG002"
            ren = work / f"ren_{tag}.txt"
            ren.write_text(f"{s_old} HG002\n")
            subprocess.run(
                ["bash", "-o", "pipefail", "-c",
                 f"bcftools view -t chr20,chr21,chr22 -f 'PASS,.' -Ou '{cand_vcf}' "
                 f"| bcftools norm -f '{sub_ref}' -m -any -Oz -o '{reh_v}' "
                 f"&& bcftools reheader -s '{ren}' -o '{norm_v}' '{reh_v}' "
                 f"&& bcftools index -f -t '{norm_v}'"],
                check=True,
            )
            res_d: dict[str, Any] = {}
            if has_rtg:
                eval_d = work / f"vcfeval_{tag}"
                shutil.rmtree(eval_d, ignore_errors=True)
                rc_rtg = subprocess.run(
                    [str(rtg_bin), "vcfeval", "-b", str(truth_vcf_sub), "-c", str(norm_v), "-e", str(truth_bed_sub),
                     "-t", str(sdf_dir), "-T", str(min(16, threads)), "-o", str(eval_d)],
                    capture_output=True, text=True, env=rtg_env,
                )
                if rc_rtg.returncode == 0 and (eval_d / "summary.txt").is_file():
                    res_d["rtg_vcfeval_all_summary"] = (eval_d / "summary.txt").read_text()
                    # Parse None threshold line
                    for ln in (eval_d / "summary.txt").read_text().splitlines():
                        parts = ln.split()
                        if len(parts) >= 8 and parts[0] == "None":
                            res_d["rtg_vcfeval"] = {
                                "tp_baseline": int(parts[1]),
                                "tp_call": int(parts[2]),
                                "fp": int(parts[3]),
                                "fn": int(parts[4]),
                                "precision": float(parts[5]),
                                "recall": float(parts[6]),
                                "f1": float(parts[7]),
                            }
            # Also stratify SNV vs Indel inside confident BED via bcftools query
            t_q = subprocess.run(
                ["bcftools", "view", "-R", str(truth_bed_sub), str(truth_vcf_sub)],
                capture_output=True, text=True, check=True,
            ).stdout
            t_norm = subprocess.run(
                ["bash", "-o", "pipefail", "-c", f"bcftools norm -f '{sub_ref}' -m -any - | bcftools query -f '%CHROM\\t%POS\\t%REF\\t%ALT[\\t%GT]\\n'"],
                input=t_q, capture_output=True, text=True, check=True,
            ).stdout.splitlines()
            c_norm = subprocess.run(
                ["bcftools", "query", "-R", str(truth_bed_sub), "-f", "%CHROM\\t%POS\\t%REF\\t%ALT[\\t%GT]\\n", str(norm_v)],
                capture_output=True, text=True, check=True,
            ).stdout.splitlines()

            def _canon_gt(g: str) -> str:
                toks = sorted(re.split(r"[/|]", g.strip()))
                return "/".join(toks)

            t_map = {(p[0], p[1], p[2], p[3]): _canon_gt(p[4]) for p in (x.split("\t") for x in t_norm if x.strip()) if len(p) >= 5 and "1" in p[4]}
            c_map = {(p[0], p[1], p[2], p[3]): _canon_gt(p[4]) for p in (x.split("\t") for x in c_norm if x.strip()) if len(p) >= 5 and "1" in p[4]}
            for kind, pred in (("snv", lambda k: len(k[2]) == 1 and len(k[3]) == 1), ("indel", lambda k: len(k[2]) != 1 or len(k[3]) != 1)):
                tk = {k: v for k, v in t_map.items() if pred(k)}
                ck = {k: v for k, v in c_map.items() if pred(k)}
                tp_al = len(set(tk) & set(ck))
                tp_gt = sum(1 for k in (set(tk) & set(ck)) if tk[k] == ck[k])
                prec = tp_al / max(1, len(ck))
                reca = tp_al / max(1, len(tk))
                res_d[f"confident_{kind}"] = {
                    "n_truth": len(tk),
                    "n_calls": len(ck),
                    "tp_allele": tp_al,
                    "tp_exact_gt": tp_gt,
                    "allele_precision": round(prec, 4),
                    "allele_recall": round(reca, 4),
                    "allele_f1": round(2 * prec * reca / max(1e-9, prec + reca), 4),
                    "gt_concordance_on_tp": round(tp_gt / max(1, tp_al), 4),
                }
            return res_d

        out = {
            "cohort_id": cohort_id,
            "provenance": prov,
            "t4_diploid_support_finding": {
                "supported": True,
                "details": (
                    "variationloop --analysis-mode logan_unitigs --ploidy diploid natively genotypes 0/0, 0/1, and 1/1 "
                    "using an overdispersed Beta-Binomial model on scaled unitig abundance (0.45 * ka), subject to "
                    "a <= 400 Mb --targets-bed span gate (chr20-22 = 162.2 Mb) and single-accession ka>=2 depth."
                ),
            },
            "run_accession": acc,
            "target_chromosomes": ["chr20", "chr21", "chr22"],
            "arm_metrics": {
                "logan_fullref_chr20_22": t_lg_full,
                "logan_chr20_22_only": t_lg,
                "raw_full_diploid_wgs": t_rw,
                "independent_bwa_mem2_bcftools": t_bl,
            },
            "giab_v421_scores": {
                "logan_fullref_chr20_22": _score_giab_vcf(lg_full_dir / "calls.vcf.gz", "logan_fullref"),
                "logan_chr20_22_only": _score_giab_vcf(lg_dir / "calls.vcf.gz", "logan_sub"),
                "raw_full_diploid_wgs": _score_giab_vcf(rw_dir / "calls.vcf.gz", "raw_full"),
                "independent_bwa_mem2_bcftools": _score_giab_vcf(bl_dir / "calls.vcf.gz", "baseline"),
            },
        }
        out_json.write_text(json.dumps(out, indent=1) + "\n")
        return

    if cohort_id == "V05_pfalciparum":
        from run_variationloop_v050_crai_and_queries import _parse_vcf_alt_calls, _score_pf8_sentinels

        pf_fa_src = Path("/mnt/vgp_inputs/v051_inputs/pf8/Pf3D7_v54.fa")
        pf_truth_pq = Path("/mnt/vgp_inputs/focaloop_v051_stage/inputs/pf8_truth_200.parquet")
        ref_fa = _gunzip_to(pf_fa_src, work / "ref" / "Pf3D7_v54.fa")
        subprocess.run(["bwa-mem2", "index", str(ref_fa)], capture_output=True, check=True)
        truth_df = pq.read_table(pf_truth_pq).to_pandas()

        rows = list(csv.DictReader(open(REPO / "benchmarks" / "logan_panel" / "manifests" / "V05_pfalciparum.tsv"), delimiter="\t"))
        isolates = {}
        vcfs_by_route: dict[str, list[Path]] = {"logan": [], "raw": [], "baseline": []}
        vdir = work / "merged_vcfs"
        vdir.mkdir(parents=True, exist_ok=True)

        for idx, r in enumerate(rows, 1):
            sid = r["sample_id"]
            acc = r["run_accession"]
            iw = work / "iso" / acc
            print(f"[V05_pfalciparum {idx}/{len(rows)}] {sid} ({acc})...", flush=True)
            rec, _ = _run_haploid_isolate_three_way(acc, sid, ref_fa, r.get("fastq_ftp", ""), iw, threads)
            for rt in ("logan", "raw", "baseline"):
                src_v = iw / rt / "calls.vcf"
                dst_v = vdir / f"{rt}_{idx:02d}_{sid}.vcf.gz"
                ren = iw / f"ren_{rt}.txt"
                old_s = subprocess.run(["bcftools", "query", "-l", str(src_v)], capture_output=True, text=True, check=True).stdout.splitlines()
                if old_s:
                    ren.write_text(f"{old_s[0]} {sid}\n")
                    subprocess.run(["bash", "-o", "pipefail", "-c", f"bcftools reheader -s '{ren}' '{src_v}' | bcftools view -Oz -o '{dst_v}' && bcftools index -t '{dst_v}'"], check=True)
                    vcfs_by_route[rt].append(dst_v)
            isolates[sid] = rec
            shutil.rmtree(iw, ignore_errors=True)

        sub_truth = truth_df[truth_df["Sample"].isin([r["sample_id"] for r in rows])].copy()
        sentinel_scores = {}
        for rt, vlist in vcfs_by_route.items():
            mv = vdir / f"merged_{rt}.vcf.gz"
            subprocess.run(["bcftools", "merge", "-0", "-Oz", "-o", str(mv), *[str(p) for p in vlist]], check=True)
            sentinel_scores[rt] = _score_pf8_sentinels(_parse_vcf_alt_calls(mv), sub_truth)

        rec_snv = [v["fixed_snv_isolated"]["logan_recall_of_baseline"] for v in isolates.values()]
        pre_snv = [v["fixed_snv_isolated"]["logan_precision_vs_baseline"] for v in isolates.values()]
        out = {
            "cohort_id": cohort_id,
            "provenance": prov,
            "reference": "Pf3D7_v54 (AT-rich P. falciparum 3D7)",
            "n_isolates": len(isolates),
            "pf8_drug_resistance_sentinel_truth": sentinel_scores,
            "summary": {
                "logan_fixed_snv_isolated_recall_median": round(float(np.median(rec_snv)), 4),
                "logan_fixed_snv_isolated_precision_median": round(float(np.median(pre_snv)), 4),
                "total_fastq_bytes": int(sum(v["input_bytes"]["fastq_gz"] for v in isolates.values())),
                "total_logan_bytes": int(sum(v["input_bytes"]["logan_unitigs_zst"] for v in isolates.values())),
                "total_wall_s_by_route": {
                    rt: round(sum(float(v["runs"][rt]["wall_s"]) for v in isolates.values()), 2)
                    for rt in ("logan", "raw", "baseline")
                },
            },
            "isolates": isolates,
        }
        out_json.write_text(json.dumps(out, indent=1) + "\n")
        return

    if cohort_id == "V06_sarscov2":
        ref_info = ensure_ncbi_ref("GCF_009858895.2", shared, need_annotation=False)
        ref_fa = _gunzip_to(ref_info["fasta"], work / "ref" / "NC_045512.2.fa")
        subprocess.run(["bwa-mem2", "index", str(ref_fa)], capture_output=True, check=True)
        rows = list(csv.DictReader(open(REPO / "benchmarks" / "logan_panel" / "manifests" / "V06_sarscov2.tsv"), delimiter="\t"))
        isolates = {}
        for idx, r in enumerate(rows, 1):
            acc = r["run_accession"]
            iw = work / "iso" / acc
            print(f"[V06_sarscov2 {idx}/{len(rows)}] {acc}...", flush=True)
            rec, calls = _run_haploid_isolate_three_way(acc, acc, ref_fa, r.get("fastq_ftp", ""), iw, threads, min_wsaf=0.02, fixed_af=0.75)
            # Also run low-frequency pileup scan on baseline BAM (DP>=50, ALT_AD>=5, 0.02<=AF<0.75) so real minority SNVs are compared across all 3 arms!
            bam = iw / "baseline" / "aln.bam"
            mp_out = subprocess.run(
                ["bash", "-o", "pipefail", "-c",
                 f"bcftools mpileup -f '{ref_fa}' -a AD,DP -d 50000 -q 20 -Q 20 '{bam}' 2>/dev/null "
                 f"| bcftools query -f '%CHROM\\t%POS\\t%REF\\t%ALT[\\t%AD\\t%DP]\\n'"],
                capture_output=True, text=True, check=True,
            ).stdout.splitlines()
            bl_min: set[tuple] = set()
            for ln in mp_out:
                parts = ln.split("\t")
                if len(parts) < 6 or parts[3] == "<*>":
                    continue
                alts = [a for a in parts[3].split(",") if a != "<*>"]
                ads = [int(x) for x in parts[4].split(",")]
                dp = max(1, sum(ads))
                if dp < 50:
                    continue
                for ai, alt_b in enumerate(alts, 1):
                    if ai < len(ads) and len(parts[2]) == 1 and len(alt_b) == 1:
                        af_v = ads[ai] / dp
                        if ads[ai] >= 5 and 0.02 <= af_v < 0.75:
                            bl_min.add((parts[0], parts[1], parts[2], alt_b))
            lg_min = {k for k, af in calls["logan"].items() if is_snv(k) and af is not None and 0.02 <= af < 0.75}
            rw_min = {k for k, af in calls["raw"].items() if is_snv(k) and af is not None and 0.02 <= af < 0.75}
            rec["minority_snv_0.02_to_0.75"] = three_way({"logan": lg_min, "raw": rw_min, "baseline": bl_min})
            isolates[acc] = rec
            shutil.rmtree(iw, ignore_errors=True)

        rec_cons = [v["fixed_snv"]["logan_recall_of_baseline"] for v in isolates.values() if v["fixed_snv"]["n_baseline"] > 0]
        pre_cons = [v["fixed_snv"]["logan_precision_vs_baseline"] for v in isolates.values() if v["fixed_snv"]["n_logan"] > 0]
        out = {
            "cohort_id": cohort_id,
            "provenance": prov,
            "reference": "NC_045512.2 (GCF_009858895.2 SARS-CoV-2 Wuhan-Hu-1)",
            "n_isolates": len(isolates),
            "summary": {
                "logan_consensus_snv_recall_median": round(float(np.median(rec_cons)), 4) if rec_cons else None,
                "logan_consensus_snv_precision_median": round(float(np.median(pre_cons)), 4) if pre_cons else None,
                "total_minority_snvs_confirmed_raw_and_pileup": int(sum(
                    v["minority_snv_0.02_to_0.75"]["all_three"] + v["minority_snv_0.02_to_0.75"]["raw_and_baseline_only"]
                    for v in isolates.values()
                )),
                "total_minority_snvs_detected_all_three": int(sum(v["minority_snv_0.02_to_0.75"]["all_three"] for v in isolates.values())),
                "total_fastq_bytes": int(sum(v["input_bytes"]["fastq_gz"] for v in isolates.values())),
                "total_logan_bytes": int(sum(v["input_bytes"]["logan_unitigs_zst"] for v in isolates.values())),
                "total_wall_s_by_route": {
                    rt: round(sum(float(v["runs"][rt]["wall_s"]) for v in isolates.values()), 2)
                    for rt in ("logan", "raw", "baseline")
                },
            },
            "isolates": isolates,
        }
        out_json.write_text(json.dumps(out, indent=1) + "\n")
        return

    if cohort_id == "V07_minority_mixtures":
        ref_info = ensure_ncbi_ref("GCF_000005845.2", shared, need_annotation=False)
        ec_fa = _gunzip_to(ref_info["fasta"], work / "ecoli.fa")
        tmp_out = work / "v07_grid.json"
        cmd = [
            sys.executable, str(REPO / "benchmarks" / "simulation" / "logan_layer1_variation.py"),
            "--genome", str(ec_fa),
            "--work", str(work / "sim"),
            "--out", str(tmp_out),
            "--read-lengths", "100", "150", "250",
            "--depths", "50", "200", "500", "1000",
            "--afs", "0.02", "0.05", "0.10", "0.20", "0.50", "1.0",
            "--min-wsaf", "0.01",
            "--also-default-threshold",
            "--threads", str(min(16, threads)),
        ]
        res = subprocess.run(cmd, cwd=REPO)
        if res.returncode != 0:
            raise RuntimeError(f"V07 simulation failed (rc={res.returncode})")
        payload = json.loads(tmp_out.read_text())
        payload["cohort_id"] = cohort_id
        payload["provenance"] = prov
        out_json.write_text(json.dumps(payload, indent=1) + "\n")
        return

    raise ValueError(f"Unknown variants cohort {cohort_id!r}")


# ============================================================================
# 3. METAGENOMICS ENGINE (M01 - M09)
# ============================================================================
def run_metagenomics_cohort(cohort_id: str, work: Path, shared: Path, out_json: Path, threads: int, vm_flavor: str) -> None:
    prov = build_provenance_block(vm_flavor)
    syldb = shared / "gtdb-r220-c200-dbv1.syldb"

    if cohort_id == "M09_gene_and_strain":
        amr_fa = REPO / "benchmarks" / "manifests" / "expression_phase1" / "amr_panel.fa"
        zdir = _ensure_zymo_refs_dir(shared, work)
        # Concatenate the 8 Zymo D6300 bacterial reference genomes
        bact_8 = [
            "Bacillus_subtilis_complete_genome.fasta",
            "Enterococcus_faecalis_complete_genome.fasta",
            "Escherichia_coli_complete_genome.fasta",
            "Lactobacillus_fermentum_complete_genome.fasta",
            "Listeria_monocytogenes_complete_genome.fasta",
            "Pseudomonas_aeruginosa_complete_genome.fasta",
            "Salmonella_enterica_complete_genome.fasta",
            "Staphylococcus_aureus_complete_genome.fasta",
        ]
        fa_by_name = {p.name: p for p in zdir.rglob("*.fasta")}
        concat_z = work / "zymo8_concat.fa"
        ctg_to_sp: dict[str, str] = {}
        with open(concat_z, "w", encoding="utf-8") as out_f:
            for fn in bact_8:
                sp_tag = fn.replace("_complete_genome.fasta", "")
                for ln in fa_by_name[fn].read_text().splitlines():
                    if ln.startswith(">"):
                        cid = f"{sp_tag}__{ln[1:].split()[0]}"
                        ctg_to_sp[cid] = sp_tag
                        out_f.write(f">{cid}\n")
                    else:
                        out_f.write(ln + "\n")
        subprocess.run(["samtools", "faidx", str(concat_z)], check=True)
        subprocess.run(["bwa-mem2", "index", str(concat_z)], capture_output=True, check=True)

        # Part A: AMR gene detection on M01, M02, and M06 using amr_panel.fa
        amr_results: dict[str, Any] = {}
        for src_cid in ("M01_zymo_even", "M02_zymo_log", "M06_gut_ibdmdb"):
            rows = list(csv.DictReader(open(REPO / "benchmarks" / "logan_panel" / "manifests" / f"{src_cid}.tsv"), delimiter="\t"))
            cw = work / "amr" / src_cid
            cw.mkdir(parents=True, exist_ok=True)
            def _dl_amr_one(r_row: dict[str, str]) -> tuple[str, Path, Path, Path]:
                acc0 = r_row["run_accession"]
                uz0 = cw / f"{acc0}.unitigs.fa.zst"
                download_logan_unitig(acc0, uz0)
                fqs0, _ = download_run_fastqs(acc0, r_row["library_layout"], r_row.get("fastq_ftp", ""), cw / "fq" / acc0, threads=6)
                return r_row["sample_id"], uz0, fqs0[0], fqs0[1]

            u_files, r1_files, r2_files, sids = [], [], [], []
            with ThreadPoolExecutor(max_workers=min(6, max(1, len(rows)))) as ex:
                for sid, uz, fq1, fq2 in ex.map(_dl_amr_one, rows):
                    sids.append(sid)
                    u_files.append(uz)
                    r1_files.append(fq1)
                    r2_files.append(fq2)

            run_metaloop_galaxy(
                mode="shotgun", reads=u_files, read_ids=sids, logan_mode="logan_only",
                amr_db=amr_fa, adaptive_stop=False, threads=threads,
                state_dir=cw / "lg_state", out_abundance=cw / "lg_abund.tsv",
                out_amr=cw / "lg_amr.tsv", out_report=cw / "lg_rep.html",
            )
            run_metaloop_galaxy(
                mode="shotgun", reads_r1=r1_files, reads_r2=r2_files, read_ids=sids, logan_mode="off",
                amr_db=amr_fa, adaptive_stop=False, max_byte_fraction=1.0, threads=threads,
                state_dir=cw / "rw_state", out_abundance=cw / "rw_abund.tsv",
                out_amr=cw / "rw_amr.tsv", out_report=cw / "rw_rep.html",
            )
            lg_amr = pd.read_csv(cw / "lg_amr.tsv", sep="\t") if (cw / "lg_amr.tsv").is_file() else pd.DataFrame()
            rw_amr = pd.read_csv(cw / "rw_amr.tsv", sep="\t") if (cw / "rw_amr.tsv").is_file() else pd.DataFrame()
            gcol_l = next((c for c in lg_amr.columns if c.lower() in ("gene", "gene_id", "feature_id", "amr_gene", "symbol")), lg_amr.columns[0] if len(lg_amr.columns) else "")
            gcol_r = next((c for c in rw_amr.columns if c.lower() in ("gene", "gene_id", "feature_id", "amr_gene", "symbol")), rw_amr.columns[0] if len(rw_amr.columns) else "")
            set_l = set(lg_amr[gcol_l].astype(str)) if gcol_l and not lg_amr.empty else set()
            set_r = set(rw_amr[gcol_r].astype(str)) if gcol_r and not rw_amr.empty else set()
            amr_results[src_cid] = {
                "samples": len(sids),
                "amr_genes_logan": len(set_l),
                "amr_genes_reads": len(set_r),
                "amr_genes_both": len(set_l & set_r),
                "jaccard": round(len(set_l & set_r) / max(1, len(set_l | set_r)), 4) if (set_l or set_r) else 1.0,
                "logan_precision_vs_reads": round(len(set_l & set_r) / max(1, len(set_l)), 4) if set_l else 1.0,
                "logan_recall_of_reads": round(len(set_l & set_r) / max(1, len(set_r)), 4) if set_r else 1.0,
            }
            shutil.rmtree(cw, ignore_errors=True)

        # Part B: Strain-level calling of M01 (ERR2984773) and M02 (ERR2935805) against Zymo 8-member closed references
        strain_results: dict[str, Any] = {}
        for src_cid, acc in (("M01_zymo_even", "ERR2984773"), ("M02_zymo_log", "ERR2935805")):
            rows = list(csv.DictReader(open(REPO / "benchmarks" / "logan_panel" / "manifests" / f"{src_cid}.tsv"), delimiter="\t"))
            sw = work / "strain" / src_cid
            rec, calls = _run_haploid_isolate_three_way(acc, acc, concat_z, rows[0].get("fastq_ftp", ""), sw, threads, min_wsaf=0.05, fixed_af=0.50)
            # Breadth/callable coverage per member species via baseline BAM depth vs Logan unitig alignment depth
            bam_b = sw / "baseline" / "aln.bam"
            dp_txt = subprocess.run(["samtools", "coverage", str(bam_b)], capture_output=True, text=True, check=True).stdout.splitlines()
            by_member = {}
            for ln in dp_txt:
                if ln.startswith("#") or not ln.strip():
                    continue
                p = ln.split("\t")
                sp = ctg_to_sp.get(p[0], p[0])
                if sp not in by_member:
                    by_member[sp] = {"reads_cov_pct": float(p[5]), "reads_mean_depth": float(p[6])}
            rec["baseline_member_coverage"] = by_member
            strain_results[src_cid] = rec
            shutil.rmtree(sw, ignore_errors=True)

        out = {
            "cohort_id": cohort_id,
            "provenance": prov,
            "amr_panel_detection": amr_results,
            "zymo_strain_snvs": strain_results,
        }
        out_json.write_text(json.dumps(out, indent=1) + "\n")
        return

    # M01 - M08 taxonomic profiling cohorts
    man_path = REPO / "benchmarks" / "logan_panel" / "manifests" / f"{cohort_id}.tsv"
    rows = list(csv.DictReader(open(man_path), delimiter="\t"))
    sids = [r["sample_id"] for r in rows]
    lay = rows[0].get("library_layout", "PAIRED")

    # Stage ONLY Logan unitigs first so expanded weighted FASTAs never coexist with multi-decade-GiB raw FASTQs in /dev/shm
    u_dir = work / "unitigs"
    fq_dir = work / "fastqs"
    w_u_dir = work / "weighted_unitigs"
    u_dir.mkdir(parents=True, exist_ok=True)
    w_u_dir.mkdir(parents=True, exist_ok=True)

    u_files: list[Path] = []
    r1_files: list[Path] = []
    r2_files: list[Path] = []
    se_files: list[Path] = []
    logan_bytes = 0
    fastq_bytes = 0
    sid_by_acc = {r["run_accession"]: r["sample_id"] for r in rows}

    t_udl0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(rows)))) as ex:
        u_res = list(ex.map(lambda r: (u_dir / f"{r['run_accession']}.unitigs.fa.zst", download_logan_unitig(r["run_accession"], u_dir / f"{r['run_accession']}.unitigs.fa.zst")), rows))
    for uz, nb_u in u_res:
        u_files.append(uz)
        logan_bytes += nb_u
    u_dl_s = time.monotonic() - t_udl0

    # Arm 1: MetaLoop native Logan unitig route in 1-sample chunks so expanded weighted FASTAs stay well below /dev/shm usrquota
    eff_tax_db = str(syldb) if syldb.is_file() else None
    lg_out = work / "metaloop_logan"
    lg_out.mkdir(parents=True, exist_ok=True)
    lg_chunk_dirs: list[Path] = []
    t0 = time.monotonic()
    if len(sids) > 1:
        chunk_sz = 1
        for ci, start_i in enumerate(range(0, len(sids), chunk_sz)):
            c_dir = lg_out / f"chunk_{ci:02d}"
            (c_dir / "tmp").mkdir(parents=True, exist_ok=True)
            env_c = os.environ.copy()
            env_c["TMPDIR"] = str(c_dir / "tmp")
            payload_lg = {
                "mode": "shotgun",
                "reads": [str(p) for p in u_files[start_i:start_i + chunk_sz]],
                "read_ids": list(sids[start_i:start_i + chunk_sz]),
                "taxonomy_db": eff_tax_db,
                "logan_mode": "logan_only",
                "adaptive_stop": False,
                "threads": threads,
                "state_dir": str(c_dir / "state"),
                "out_abundance": str(c_dir / "abundance.tsv"),
                "out_taxonomy": str(c_dir / "taxonomy.tsv"),
                "out_report": str(c_dir / "report.html"),
            }
            code_lg = "import json, sys; from focaloop.metaloop.runner import run_metaloop_galaxy; run_metaloop_galaxy(**json.loads(sys.argv[1]))"
            subprocess.run([sys.executable, "-c", code_lg, json.dumps(payload_lg)], check=True, env=env_c)
            shutil.rmtree(c_dir / "tmp", ignore_errors=True)
            lg_chunk_dirs.append(c_dir)
    else:
        run_metaloop_galaxy(
            mode="shotgun",
            reads=u_files,
            read_ids=sids,
            taxonomy_db=eff_tax_db,
            logan_mode="logan_only",
            adaptive_stop=False,
            threads=threads,
            state_dir=lg_out / "state",
            out_abundance=lg_out / "abundance.tsv",
            out_taxonomy=lg_out / "taxonomy.tsv",
            out_report=lg_out / "report.html",
        )
        shutil.rmtree(work / "tmp", ignore_errors=True)
        (work / "tmp").mkdir(parents=True, exist_ok=True)
    lg_compute_s = time.monotonic() - t0

    # Arm 3b: Prototype Sylph GTDB-r220 on multiplicity-weighted Logan unitigs (in 2-sample chunks before downloading raw FASTQs)
    sylph_logan_tsv = work / "sylph_logan.tsv"

    def _write_raw_logan_weighted_fa(uz_path: Path, dst_fa: Path, r_row: dict[str, str], max_copies: int = 128) -> int:
        mates_r = 2.0 if (r_row.get("library_layout") or "PAIRED").upper() == "PAIRED" else 1.0
        rc_r = int(r_row.get("read_count") or 0)
        bc_r = int(r_row.get("base_count") or 0)
        rlen_r = max(31.0, (bc_r / (rc_r * mates_r))) if (rc_r > 0 and bc_r > 0) else 125.0
        eff_kpb = max(0.05, max(1.0, rlen_r - 30.0) / rlen_r)
        ka_re = re.compile(r"\b(?:ka|km):f:([0-9.]+)")
        kc_re = re.compile(r"\b(?:KC|kc):i:([0-9]+)")
        proc = subprocess.Popen(["zstd", "-dc", str(uz_path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        assert proc.stdout is not None
        n_w = 0
        cur_hdr = ""
        seq_parts: list[str] = []
        uid = 0
        with open(dst_fa, "w", encoding="utf-8") as fo:
            def _emit(hdr_s: str, seq_s: str) -> None:
                nonlocal n_w, uid
                if len(seq_s) < 31:
                    return
                m_ka = ka_re.search(hdr_s)
                if m_ka:
                    ka_v = max(1.0, float(m_ka.group(1)))
                else:
                    m_kc = kc_re.search(hdr_s)
                    ka_v = max(1.0, float(m_kc.group(1)) / max(1.0, len(seq_s) - 30.0)) if m_kc else 2.0
                copies = min(max_copies, max(1, int(round(ka_v / eff_kpb))))
                for ci in range(copies):
                    fo.write(f">u{uid}_c{ci}\n{seq_s}\n")
                    n_w += 1
                uid += 1

            for ln in proc.stdout:
                if ln.startswith(">"):
                    if cur_hdr:
                        _emit(cur_hdr, "".join(seq_parts))
                    cur_hdr = ln.strip()
                    seq_parts = []
                else:
                    st = ln.strip()
                    if st:
                        seq_parts.append(st)
            if cur_hdr:
                _emit(cur_hdr, "".join(seq_parts))
        proc.stdout.close()
        proc.wait()
        return n_w

    t0 = time.monotonic()
    if syldb.is_file():
        header_ln: str | None = None
        body_lines: list[str] = []
        chunk_sz = 1
        pairs_ru = list(zip(rows, u_files))
        for ci, start_i in enumerate(range(0, len(pairs_ru), chunk_sz)):
            sub_pairs = pairs_ru[start_i:start_i + chunk_sz]
            w_chunk_files: list[Path] = []
            for r_item, uz_item in sub_pairs:
                wfa = w_u_dir / f"{r_item['run_accession']}.weighted.fa"
                _write_raw_logan_weighted_fa(uz_item, wfa, r_item)
                w_chunk_files.append(wfa)
            chunk_tsv = w_u_dir / f"sylph_logan_chunk_{ci:02d}.tsv"
            subprocess.run(
                ["sylph", "profile", str(syldb), "-r", *[str(p) for p in w_chunk_files], "-t", str(threads), "-o", str(chunk_tsv)],
                check=True, capture_output=True, text=True,
            )
            for wf in w_chunk_files:
                wf.unlink(missing_ok=True)
            if chunk_tsv.is_file() and chunk_tsv.stat().st_size > 0:
                lns = chunk_tsv.read_text(encoding="utf-8", errors="replace").splitlines()
                if lns:
                    if header_ln is None:
                        header_ln = lns[0]
                    body_lines.extend(lns[1:])
            chunk_tsv.unlink(missing_ok=True)
        if header_ln is not None:
            sylph_logan_tsv.write_text("\n".join([header_ln, *body_lines]) + "\n", encoding="utf-8")
    syl_lg_s = time.monotonic() - t0
    # Free all unitigs and weighted unitig scratch before staging raw FASTQs
    shutil.rmtree(w_u_dir, ignore_errors=True)
    shutil.rmtree(u_dir, ignore_errors=True)

    # Now stage raw FASTQs into /dev/shm for Arm 2 (metaloop_reads) + Arm 3a (independent_sylph_reads)
    fq_dir.mkdir(parents=True, exist_ok=True)
    t_fqdl0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(6, max(1, len(rows)))) as ex:
        fq_res = list(ex.map(lambda r: (r["library_layout"], *download_run_fastqs(r["run_accession"], r["library_layout"], r.get("fastq_ftp", ""), fq_dir / r["run_accession"], threads=max(4, min(12, threads // max(1, min(6, len(rows))))))), rows))
    for r_lay, fqs, nb in fq_res:
        fastq_bytes += nb
        if r_lay == "PAIRED":
            r1_files.append(fqs[0])
            r2_files.append(fqs[1])
        else:
            se_files.append(fqs[0])
    fq_dl_s = time.monotonic() - t_fqdl0

    # Arm 2: MetaLoop full-depth reads route (--logan-mode off --max-byte-fraction 1.0)
    rw_out = work / "metaloop_reads"
    rw_out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    rw_sample_dirs: list[Path] = []
    if len(sids) > 1:
        # Run per-sample isolated subprocesses, capping concurrency by MemAvailable (each loads ~14 GiB syldb -> ~18 GiB RSS)
        avail_meta_b = 0
        try:
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ln.startswith("MemAvailable:"):
                    avail_meta_b = int(ln.split()[1]) * 1024
                    break
        except Exception:
            avail_meta_b = 0
        per_sample_work_b = (18 << 30) + int(1.5 * (fastq_bytes / max(1, len(sids))))
        ram_cap_meta = max(1, int((avail_meta_b * 0.65) // max(18 << 30, per_sample_work_b))) if avail_meta_b > 0 else 2
        n_par = min(3, len(sids), ram_cap_meta)
        per_thr = max(4, threads // n_par)

        def _run_one_meta_read_sample(idx_s: int) -> Path:
            s_dir = rw_out / f"sample_{idx_s:02d}"
            (s_dir / "tmp").mkdir(parents=True, exist_ok=True)
            env_s = os.environ.copy()
            env_s["TMPDIR"] = str(s_dir / "tmp")
            payload = {
                "mode": "shotgun",
                "taxonomy_db": eff_tax_db,
                "logan_mode": "off",
                "adaptive_stop": False,
                "max_byte_fraction": 1.0,
                "threads": per_thr,
                "state_dir": str(s_dir / "state"),
                "out_abundance": str(s_dir / "abundance.tsv"),
                "out_taxonomy": str(s_dir / "taxonomy.tsv"),
                "out_report": str(s_dir / "report.html"),
            }
            if lay == "PAIRED":
                payload["reads_r1"] = [str(r1_files[idx_s])]
                payload["reads_r2"] = [str(r2_files[idx_s])]
                payload["read_ids"] = [sids[idx_s]]
            else:
                payload["reads"] = [str(se_files[idx_s])]
                payload["single_read_ids"] = [sids[idx_s]]
            code = "import json, sys; from focaloop.metaloop.runner import run_metaloop_galaxy; run_metaloop_galaxy(**json.loads(sys.argv[1]))"
            subprocess.run([sys.executable, "-c", code, json.dumps(payload)], check=True, env=env_s)
            shutil.rmtree(s_dir / "tmp", ignore_errors=True)
            return s_dir

        with ThreadPoolExecutor(max_workers=n_par) as ex:
            rw_sample_dirs = list(ex.map(_run_one_meta_read_sample, range(len(sids))))
    elif lay == "PAIRED":
        run_metaloop_galaxy(
            mode="shotgun",
            reads_r1=r1_files,
            reads_r2=r2_files,
            read_ids=sids,
            taxonomy_db=eff_tax_db,
            logan_mode="off",
            adaptive_stop=False,
            max_byte_fraction=1.0,
            threads=threads,
            state_dir=rw_out / "state",
            out_abundance=rw_out / "abundance.tsv",
            out_taxonomy=rw_out / "taxonomy.tsv",
            out_report=rw_out / "report.html",
        )
    else:
        run_metaloop_galaxy(
            mode="shotgun",
            reads=se_files,
            single_read_ids=sids,
            taxonomy_db=eff_tax_db,
            logan_mode="off",
            adaptive_stop=False,
            max_byte_fraction=1.0,
            threads=threads,
            state_dir=rw_out / "state",
            out_abundance=rw_out / "abundance.tsv",
            out_taxonomy=rw_out / "taxonomy.tsv",
            out_report=rw_out / "report.html",
        )
    rw_compute_s = time.monotonic() - t0

    # Arm 3a: Independent Sylph GTDB-r220 on raw reads
    sylph_reads_tsv = work / "sylph_reads.tsv"
    t0 = time.monotonic()
    if syldb.is_file():
        if lay == "PAIRED":
            subprocess.run(
                ["sylph", "profile", str(syldb), "-1", *[str(p) for p in r1_files], "-2", *[str(p) for p in r2_files],
                 "-t", str(threads), "-o", str(sylph_reads_tsv)],
                check=True, capture_output=True, text=True,
            )
        else:
            subprocess.run(
                ["sylph", "profile", str(syldb), "-r", *[str(p) for p in se_files], "-t", str(threads), "-o", str(sylph_reads_tsv)],
                check=True, capture_output=True, text=True,
            )
    syl_rw_s = time.monotonic() - t0
    shutil.rmtree(fq_dir, ignore_errors=True)

    def _load_metaloop_arm_profile(arm_dir: Path) -> dict[str, dict[str, float]]:
        long_tsv = arm_dir / "state" / "shotgun_taxonomy_long.tsv"
        if long_tsv.is_file() and long_tsv.stat().st_size > 0:
            head_ln = long_tsv.open("r", encoding="utf-8", errors="replace").readline()
            if "Genome_file" in head_ln:
                return parse_sylph_tsv(long_tsv, sample_id_map=sid_by_acc)
        return parse_metaloop_taxonomy_tsv(arm_dir / "abundance.tsv")

    if lg_chunk_dirs:
        prof_ml_lg = {}
        for cd_i in lg_chunk_dirs:
            prof_ml_lg.update(_load_metaloop_arm_profile(cd_i))
    else:
        prof_ml_lg = _load_metaloop_arm_profile(lg_out)
    if rw_sample_dirs:
        prof_ml_rw = {}
        for sd_i in rw_sample_dirs:
            prof_ml_rw.update(_load_metaloop_arm_profile(sd_i))
    else:
        prof_ml_rw = _load_metaloop_arm_profile(rw_out)
    prof_sy_rw = parse_sylph_tsv(sylph_reads_tsv, sample_id_map=sid_by_acc)
    prof_sy_lg = parse_sylph_tsv(sylph_logan_tsv, sample_id_map=sid_by_acc)

    prov["arm_metrics"] = {
        "metaloop_logan": {"download_wall_s": round(u_dl_s, 3), "compute_wall_s": round(lg_compute_s, 3), "total_wall_s": round(u_dl_s + lg_compute_s, 3), "input_bytes": int(logan_bytes)},
        "metaloop_reads": {"download_wall_s": round(fq_dl_s, 3), "compute_wall_s": round(rw_compute_s, 3), "total_wall_s": round(fq_dl_s + rw_compute_s, 3), "input_bytes": int(fastq_bytes)},
        "independent_sylph_reads": {"download_wall_s": round(fq_dl_s, 3), "compute_wall_s": round(syl_rw_s, 3), "total_wall_s": round(fq_dl_s + syl_rw_s, 3), "input_bytes": int(fastq_bytes)},
        "prototype_sylph_logan": {"download_wall_s": round(u_dl_s, 3), "compute_wall_s": round(syl_lg_s, 3), "total_wall_s": round(u_dl_s + syl_lg_s, 3), "input_bytes": int(logan_bytes)},
    }

    out: dict[str, Any] = {
        "cohort_id": cohort_id,
        "provenance": prov,
        "n_samples": len(sids),
        "concordance": {
            "metaloop_logan_vs_metaloop_reads": compare_profiles_across_cohort(prof_ml_lg, prof_ml_rw, "metaloop_logan", "metaloop_reads"),
            "metaloop_logan_vs_sylph_reads": compare_profiles_across_cohort(prof_ml_lg, prof_sy_rw, "metaloop_logan", "sylph_reads"),
            "metaloop_reads_vs_sylph_reads": compare_profiles_across_cohort(prof_ml_rw, prof_sy_rw, "metaloop_reads", "sylph_reads"),
            "sylph_logan_vs_sylph_reads": compare_profiles_across_cohort(prof_sy_lg, prof_sy_rw, "sylph_logan", "sylph_reads"),
        },
    }
    if cohort_id in MOCK_TRUTHS:
        sid0 = sids[0]
        out["mock_truth_evaluation"] = {
            "metaloop_logan": score_against_mock_truth(prof_ml_lg.get(sid0, {}), cohort_id),
            "metaloop_reads": score_against_mock_truth(prof_ml_rw.get(sid0, {}), cohort_id),
            "independent_sylph_reads": score_against_mock_truth(prof_sy_rw.get(sid0, {}), cohort_id),
            "prototype_sylph_logan": score_against_mock_truth(prof_sy_lg.get(sid0, {}), cohort_id),
        }
    out_json.write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", required=True, help="cohort ID from benchmarks/logan_panel/panel.yaml")
    ap.add_argument("--work-root", type=Path, default=Path("/dev/shm/logan_panel_work"))
    ap.add_argument("--shared-dir", type=Path, default=Path("/mnt/vgp_work/logan_panel_shared"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--vm-flavor", default="m3.2xl")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--resume-work", action="store_true", help="reuse completed arm subdirectories if already present in work-root")
    args = ap.parse_args()

    cid = args.cohort.strip()
    out_json = args.out or (REPO / "benchmarks" / "logan_panel" / "results" / f"{cid}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    c_work = args.work_root / cid
    if not args.resume_work:
        shutil.rmtree(c_work, ignore_errors=True)
    c_work.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(c_work / "tmp")
    (c_work / "tmp").mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    try:
        if cid.startswith("E"):
            run_expression_cohort(cid, c_work, args.shared_dir, out_json, args.threads, args.vm_flavor)
        elif cid.startswith("V"):
            run_variants_cohort(cid, c_work, args.shared_dir, out_json, args.threads, args.vm_flavor)
        elif cid.startswith("M"):
            run_metagenomics_cohort(cid, c_work, args.shared_dir, out_json, args.threads, args.vm_flavor)
        else:
            raise SystemExit(f"Unrecognised cohort prefix in {cid!r}")
        print(f"[DONE] {cid} completed in {time.monotonic() - t0:.1f}s -> {out_json}", flush=True)
    finally:
        if not args.keep_work:
            shutil.rmtree(c_work, ignore_errors=True)


if __name__ == "__main__":
    main()
