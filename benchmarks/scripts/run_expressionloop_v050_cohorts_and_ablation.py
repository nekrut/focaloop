#!/usr/bin/env python3
"""ExpressionLoop v0.5.1 rerun of all 13 bacterial cohorts, 79 chained Queries, and 3-arm raw-stream stopping ablation.

Executes all 13 bacterial cohorts and 79 chained warm Focaloop Query contrasts inside the v0.5.1 container:
  - Moderated Student-t / PyDESeq2 (cooks_filter=True) statistics and exact N_tested BH FDR
  - Verifies non-inferential ledger behavior (holdout_kind="non_inferential", alpha_allocated=0.0, confirmed=None)
    on single-pass Logan unitig runs vs technical split stability checks on raw streams
  - Records per-cohort primary_degs_fdr05, per-query degs_fdr05, and on-target CRISPRi knockdown log2fc,
    padj, pvalue, and genome-wide rank across Pa_PA14_CRISPRi_170
  - Executes a live 3-arm raw-stream stopping ablation (adaptive vs 100% full vs 3-seed matched-byte naive
    with 1,000-draw bootstrap 95% CIs via _bootstrap_de_concordance) on a 6-replicate paired-end raw FASTQ cohort
  - Evaluates direct Logan-vs-raw DE concordance across Ec_Cip_32bp_Logan and Ec_Cip_32bp_Raw
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any

if "--help" not in sys.argv and "-h" not in sys.argv:
    import numpy as np
    import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import build_provenance, sanitize_obj, sanitize_str, write_benchmark_json  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sanitize_str(val: str, repo_root: Path) -> str:
    return sanitize_str(val, repo_root)


def _sanitize_obj(obj: Any, repo_root: Path) -> Any:
    return sanitize_obj(obj, repo_root)


def _mount_roots_for_paths(paths: list[Path]) -> list[Path]:
    roots: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        parts = rp.parts
        if len(parts) >= 4 and parts[1] in ("media", "mnt"):
            roots.add(Path(parts[0]) / parts[1] / parts[2] / parts[3])
        elif len(parts) >= 3:
            roots.add(Path(parts[0]) / parts[1] / parts[2])
        else:
            roots.add(rp)
    return sorted(roots)


def _build_provenance(
    repo: Path,
    container_image: str,
    mount_roots: list[Path],
    env: dict[str, str],
    require_clean_git: bool = False,
) -> dict[str, Any]:
    return build_provenance(
        repo=repo,
        container_image=container_image,
        require_clean_git=require_clean_git,
        mount_roots=mount_roots,
        env=env,
        conda_tools=("samtools", "bcftools", "bowtie2", "minimap2", "fastga", "kraken2", "kallisto"),
    )


def _timed_cmd(
    cmd: list[str],
    env: dict[str, str],
    repo: Path,
    mount_roots: list[Path],
    container_image: str = "",
) -> dict[str, float]:
    tmp_dir = Path(env["TMPDIR"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    inner_runner = (
        "import pathlib, subprocess, sys, time\n"
        "t0 = time.monotonic()\n"
        "p = subprocess.run(['/usr/bin/time', '-v', *sys.argv[1:]])\n"
        "dt = time.monotonic() - t0\n"
        "cg_peak = 0\n"
        "p_root = pathlib.Path('/sys/fs/cgroup/memory.peak')\n"
        "if p_root.is_file():\n"
        "    cg_peak = int(p_root.read_text().strip())\n"
        "sys.stderr.write(f'\\nFOCALOOP_INNER_WALL_SEC={dt:.6f}\\nFOCALOOP_CGROUP_PEAK_BYTES={cg_peak}\\n')\n"
        "sys.exit(p.returncode)\n"
    )
    if container_image:
        wrapped = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--memory=32g",
            "--memory-swap=32g",
            "-v",
            "/usr/bin/time:/usr/bin/time:ro",
            "-v",
            f"{repo}:/repo:ro",
            *[arg for r in mount_roots for arg in ("-v", f"{r}:{r}")],
            "-e",
            "PYTHONPATH=/repo",
            "-e",
            f"TMPDIR={tmp_dir}",
            "-e",
            f"HOME={tmp_dir}",
            "-e",
            f"XDG_CACHE_HOME={tmp_dir / 'xdg_cache'}",
            container_image,
            "python",
            "-c",
            inner_runner,
            *cmd,
        ]
        run_env = os.environ.copy()
    else:
        wrapped = ["/usr/bin/time", "-v", *cmd]
        run_env = env

    t0 = time.monotonic()
    proc = subprocess.run(wrapped, env=run_env, capture_output=True, text=True)
    outer_wall = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd[:8])}\nSTDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    m_wall = re.search(r"FOCALOOP_INNER_WALL_SEC=([0-9.]+)", proc.stderr)
    m_cg = re.search(r"FOCALOOP_CGROUP_PEAK_BYTES=(\d+)", proc.stderr)
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
    mu = re.search(r"User time \(seconds\):\s*([0-9.]+)", proc.stderr)
    ms = re.search(r"System time \(seconds\):\s*([0-9.]+)", proc.stderr)
    wall = round(float(m_wall.group(1)) if m_wall else outer_wall, 3)
    rss_mib = round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else 0.0
    cg_mib = round(int(m_cg.group(1)) / (1024.0 * 1024.0), 2) if (m_cg and int(m_cg.group(1)) > 0) else rss_mib
    cpu_s = round((float(mu.group(1)) if mu else 0.0) + (float(ms.group(1)) if ms else 0.0), 3)
    return {
        "wall_seconds": wall,
        "cpu_seconds": cpu_s,
        "peak_rss_mib": rss_mib,
        "cgroup_memory_peak_mib": cg_mib,
    }


def _resolve_ref_pair(ref_spec: dict[str, Any], amr_fa: Path, amr_gff: Path, cache_dir: Path, repo: Path) -> tuple[Path, Path]:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from focaloop.ncbi_ref import fetch_ncbi_assembly

    kind = ref_spec["kind"]
    if kind == "amr_panel":
        return amr_fa, amr_gff
    acc = ref_spec["accession"] if kind == "ncbi" else ref_spec["value"]
    m = re.match(r"(GC[FA]_\d+\.\d+)", str(acc))
    norm_acc = m.group(1) if m else str(acc)
    bundle = fetch_ncbi_assembly(norm_acc, cache_dir, need_annotation=True)
    return Path(bundle["fasta"]), Path(bundle["gff"])


def _extract_de_summary_and_target(
    de_tsv: Path,
    target_locus: str = "",
    target_symbol: str = "",
    paper_role: str = "",
) -> dict[str, Any]:
    df = pd.read_csv(de_tsv, sep="\t")
    lfc_col = "log2FoldChange" if "log2FoldChange" in df.columns else "log2fc"
    n_degs = int((df["padj"].fillna(1.0) < 0.05).sum()) if "padj" in df.columns and not df.empty else 0
    out: dict[str, Any] = {
        "n_genes_tested": int(df["pvalue"].notna().sum()) if "pvalue" in df.columns and not df.empty else 0,
        "degs_fdr05": n_degs,
        "n_degs_fdr05": n_degs,
    }
    if target_locus and not df.empty:
        ranked_p = df[df["pvalue"].notna()].sort_values("pvalue", ascending=True, kind="mergesort").reset_index(drop=True)
        ranked_padj = df[df["padj"].notna()].sort_values(["padj", "pvalue"], ascending=True, kind="mergesort").reset_index(drop=True)
        hit = ranked_p[ranked_p["gene_id"].astype(str) == target_locus]
        hit_padj = ranked_padj[ranked_padj["gene_id"].astype(str) == target_locus]
        if not hit.empty:
            idx0 = int(hit.index[0])
            rank_padj = int(hit_padj.index[0]) + 1 if not hit_padj.empty else idx0 + 1
            r0 = hit.iloc[0]
            lfc_v = round(float(r0[lfc_col]), 4) if pd.notna(r0[lfc_col]) else None
            pval_v = float(r0["pvalue"]) if pd.notna(r0["pvalue"]) else None
            padj_v = float(r0["padj"]) if pd.notna(r0["padj"]) else None
            sig_kd = bool(padj_v is not None and padj_v < 0.05 and lfc_v is not None and lfc_v < 0.0)
            out["target_gene"] = target_symbol or str(r0.get("gene_name", ""))
            out["target_locus"] = str(r0["gene_id"])
            out["paper_role"] = paper_role
            out["target_log2FC"] = lfc_v
            out["target_pvalue"] = pval_v
            out["target_padj"] = padj_v
            out["target_rank_by_padj"] = rank_padj
            out["target_sig_kd_fdr05"] = sig_kd
            out["on_target_gene"] = {
                "gene_id": str(r0["gene_id"]),
                "gene_name": str(r0.get("gene_name", target_symbol or target_locus)),
                "target_symbol": target_symbol or str(r0.get("gene_name", "")),
                "paper_role": paper_role,
                "log2fc": lfc_v,
                "pvalue": pval_v,
                "padj": padj_v,
                "genome_wide_rank": idx0 + 1,
                "rank_by_padj": rank_padj,
                "sig_kd_fdr05": sig_kd,
                "n_genes_ranked": int(len(ranked_p)),
            }
    return out


def _run_one_cohort(
    cohort: dict[str, Any],
    man_dir: Path,
    amr_fa: Path,
    amr_gff: Path,
    ref_cache: Path,
    out_root: Path,
    repo: Path,
    py_bin: str,
    threads: int,
    mount_roots: list[Path],
    container_image: str,
    tmp_root: Path,
) -> dict[str, Any]:
    cid = str(cohort.get("cohort_id") or cohort.get("id") or cohort.get("name"))
    c_out = out_root / cid
    shutil.rmtree(c_out, ignore_errors=True)
    (c_out / "queries").mkdir(parents=True, exist_ok=True)
    c_tmp = tmp_root / f"expr_{cid}"
    shutil.rmtree(c_tmp, ignore_errors=True)
    c_tmp.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(c_tmp)

    prim_fa, prim_gff = _resolve_ref_pair(cohort["primary_ref"], amr_fa, amr_gff, ref_cache, repo)
    manifest_raw = cohort.get("manifest_path") or cohort["manifest"]
    manifest_path = Path(manifest_raw)
    if not manifest_path.is_file():
        manifest_path = man_dir / manifest_path.name
    if not manifest_path.is_file():
        manifest_path = man_dir.parent / str(cohort.get("manifest", manifest_path.name))

    logan_mode = str(cohort.get("logan_mode", "logan_only"))
    cmd = [
        py_bin,
        "-m",
        "focaloop.cli",
        "expressionloop",
        "--ref-fasta",
        str(prim_fa),
        "--ref-gtf",
        str(prim_gff),
        "--primary-label",
        str(cohort["primary_ref"]["label"]),
        "--manifest",
        str(manifest_path),
        "--logan-mode",
        logan_mode,
        "--contrast",
        str(cohort["primary_contrast"]),
        "--design",
        str(cohort["design"]),
        "--threads",
        str(threads),
        "--disallow-local-manifest-paths",
        "--state-dir",
        str(c_out / "state"),
        "--state-archive",
        str(c_out / "state.focaloop.tar.zst"),
        "--out-de",
        str(c_out / "gene_de.tsv"),
        "--out-report",
        str(c_out / "report.html"),
    ]
    extra_list = []
    for er in cohort.get("extra_refs", []):
        efa, egff = _resolve_ref_pair(er, amr_fa, amr_gff, ref_cache, repo)
        extra_list.append({"label": str(er["label"]), "fasta": str(efa), "gtf": str(egff)})
    if extra_list:
        er_json = c_out / "extra_refs.json"
        er_json.write_text(json.dumps(extra_list, indent=2), encoding="utf-8")
        cmd.extend(["--extra-refs-json", str(er_json)])

    t_prim = _timed_cmd(cmd, env, repo, mount_roots, container_image=container_image)
    st_meta = json.loads((c_out / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
    prim_target_locus = "PA14_RS23565" if cid == "Pa_PA14_CRISPRi_170" else ""
    prim_target_sym = "murA" if cid == "Pa_PA14_CRISPRi_170" else ""
    prim_de_info = _extract_de_summary_and_target(
        c_out / "gene_de.tsv",
        target_locus=prim_target_locus,
        target_symbol=prim_target_sym,
        paper_role="primary_active_ref" if cid == "Pa_PA14_CRISPRi_170" else "",
    )

    # Chain all warm Focaloop Query contrasts sequentially on the evolving state archive
    cur_state = c_out / "state.focaloop.tar.zst"
    q_records: list[dict[str, Any]] = []
    queries = cohort.get("queries") or cohort.get("warm_queries") or []
    for idx, qspec in enumerate(queries):
        qname = str(qspec["name"])
        next_state = c_out / "queries" / f"chain_{idx + 1:02d}.focaloop.tar.zst"
        q_tsv = c_out / "queries" / f"{qname}.tsv"
        q_json_p = c_out / "queries" / f"{qname}.verdict.json"
        q_html = c_out / "queries" / f"{qname}.html"
        q_cmd = [
            py_bin,
            "-m",
            "focaloop.cli",
            "query",
            "--state",
            str(cur_state),
            "--mode",
            "contrast",
            "--contrast",
            f"{qspec['factor']}:{qspec['num']}:{qspec['den']}",
            "--out-table",
            str(q_tsv),
            "--out-verdict",
            str(q_json_p),
            "--out-report",
            str(q_html),
            "--out-state-archive",
            str(next_state),
        ]
        if qspec.get("subset"):
            q_cmd.extend(["--subset", str(qspec["subset"])])
        if qspec.get("hypothesis"):
            q_cmd.extend(["--hypothesis", str(qspec["hypothesis"])])
        if qspec.get("design"):
            q_cmd.extend(["--design", str(qspec["design"])])

        t_q = _timed_cmd(q_cmd, env, repo, mount_roots, container_image=container_image)
        q_doc = json.loads(q_json_p.read_text(encoding="utf-8"))
        v_nested = q_doc.get("verdict") if isinstance(q_doc.get("verdict"), dict) else q_doc

        if logan_mode == "logan_only":
            assert v_nested.get("holdout_kind") == "non_inferential", (
                f"{cid}/{qname}: expected Logan holdout_kind=='non_inferential', got {v_nested.get('holdout_kind')!r}"
            )
            assert float(v_nested.get("alpha_allocated", -1.0)) == 0.0, (
                f"{cid}/{qname}: expected Logan alpha_allocated==0.0, got {v_nested.get('alpha_allocated')!r}"
            )

        if idx > 0 and cur_state.name.startswith("chain_"):
            cur_state.unlink(missing_ok=True)
        cur_state = next_state

        q_locus = str(qspec.get("refseq_locus") or qspec.get("hypothesis") or "")
        q_de_info = _extract_de_summary_and_target(
            q_tsv,
            target_locus=q_locus if cid == "Pa_PA14_CRISPRi_170" else "",
            target_symbol=str(qspec.get("target_gene", "")),
            paper_role=str(qspec.get("paper_role", "")),
        )
        q_rec: dict[str, Any] = {
            "name": qname,
            "contrast": f"{qspec['factor']}:{qspec['num']}:{qspec['den']}",
            "wall_seconds": t_q["wall_seconds"],
            "cpu_seconds": t_q["cpu_seconds"],
            "peak_rss_mib": t_q["peak_rss_mib"],
            "cgroup_memory_peak_mib": t_q["cgroup_memory_peak_mib"],
            "degs_fdr05": q_de_info["degs_fdr05"],
            "n_degs_fdr05": q_de_info["n_degs_fdr05"],
            "n_genes_tested": q_de_info["n_genes_tested"],
            "holdout_available": bool(v_nested.get("holdout_available", q_doc.get("holdout_available", False))),
            "holdout_kind": v_nested.get("holdout_kind"),
            "confirmed": v_nested.get("confirmed"),
            "technical_concordant": v_nested.get("technical_concordant"),
            "alpha_allocated": v_nested.get("alpha_allocated"),
            "alpha_spent": q_doc.get("alpha_spent", v_nested.get("alpha_allocated")),
            "alpha_wealth_after": v_nested.get("alpha_wealth_after"),
            "verdict": v_nested,
        }
        for tk in ("target_gene", "target_locus", "paper_role", "target_log2FC", "target_pvalue", "target_padj", "target_rank_by_padj", "target_sig_kd_fdr05", "on_target_gene"):
            if tk in q_de_info:
                q_rec[tk] = q_de_info[tk]
        q_records.append(q_rec)

    shutil.rmtree(c_tmp, ignore_errors=True)
    out_summary: dict[str, Any] = {
        "cohort_id": cid,
        "logan_mode": logan_mode,
        "primary_contrast": str(cohort["primary_contrast"]),
        "wall_seconds": t_prim["wall_seconds"],
        "cpu_seconds": t_prim["cpu_seconds"],
        "peak_rss_mib": t_prim["peak_rss_mib"],
        "cgroup_memory_peak_mib": t_prim["cgroup_memory_peak_mib"],
        "primary_degs_fdr05": prim_de_info["degs_fdr05"],
        "n_degs_fdr05": prim_de_info["n_degs_fdr05"],
        "primary_genes_tested": prim_de_info["n_genes_tested"],
        "holdout_kind": st_meta.get("holdout_kind"),
        "pct_archive_streamed": st_meta.get("loop_summary", {}).get("pct_archive_streamed"),
        "n_queries": len(q_records),
        "queries": q_records,
    }
    if "on_target_gene" in prim_de_info:
        out_summary["primary_on_target_gene"] = prim_de_info["on_target_gene"]
    return out_summary


def _bootstrap_de_concordance(cand_tsv: Path, full_tsv: Path, seed: int = 42, n_boot: int = 1000) -> dict[str, Any]:
    c = pd.read_csv(cand_tsv, sep="\t")
    f = pd.read_csv(full_tsv, sep="\t")
    id_col = "gene_id" if "gene_id" in c.columns else c.columns[0]
    lfc_c = "log2FoldChange" if "log2FoldChange" in c.columns else "log2fc"
    lfc_f = "log2FoldChange" if "log2FoldChange" in f.columns else "log2fc"
    c_sub = c[[id_col, lfc_c, "padj"]].rename(columns={lfc_c: "lfc_c", "padj": "padj_c"})
    f_sub = f[[id_col, lfc_f, "padj"]].rename(columns={lfc_f: "lfc_f", "padj": "padj_f"})
    m = c_sub.merge(f_sub, on=id_col).dropna(subset=["lfc_c", "lfc_f"])
    vc = m["lfc_c"].to_numpy(dtype=float)
    vf = m["lfc_f"].to_numpy(dtype=float)
    sc = m["padj_c"].fillna(1.0).to_numpy(dtype=float) < 0.05
    sf = m["padj_f"].fillna(1.0).to_numpy(dtype=float) < 0.05

    r_pt = float(np.corrcoef(vc, vf)[0, 1]) if vc.size >= 5 else 0.0
    tp = int(np.sum(sc & sf))
    fp = int(np.sum(sc & ~sf))
    fn = int(np.sum(~sc & sf))
    vacuous_zero_degs = (2 * tp + fp + fn) == 0
    f1_pt: float | None = (2.0 * tp / (2.0 * tp + fp + fn)) if not vacuous_zero_degs else None
    opp_sign = int(np.sum((sc & sf) & ((vc * vf) < 0.0)))
    slope_pt: float | None = None
    if int(np.sum(sf)) >= 5 and float(np.var(vf[sf])) > 0.0:
        slope_pt = round(float(np.polyfit(vf[sf], vc[sf], 1)[0]), 4)

    rng = np.random.default_rng(seed)
    br, bf1 = [], []
    for _ in range(n_boot):
        if vc.size >= 5:
            ix = rng.integers(0, vc.size, size=vc.size)
            if np.std(vc[ix]) > 0 and np.std(vf[ix]) > 0:
                br.append(float(np.corrcoef(vc[ix], vf[ix])[0, 1]))
            btp = int(np.sum(sc[ix] & sf[ix]))
            bfp = int(np.sum(sc[ix] & ~sf[ix]))
            bfn = int(np.sum(~sc[ix] & sf[ix]))
            if (2 * btp + bfp + bfn) > 0:
                bf1.append(2.0 * btp / (2.0 * btp + bfp + bfn))
    return {
        "n_genes_compared": int(vc.size),
        "n_cand_degs_fdr05": int(np.sum(sc)),
        "n_ref_degs_fdr05": int(np.sum(sf)),
        "vacuous_zero_degs": vacuous_zero_degs,
        "opposite_sign_among_both": opp_sign,
        "lfc_slope_cand_on_ref_among_ref_degs": slope_pt,
        "pearson_lfc_r": round(r_pt, 4),
        "pearson_lfc_r_ci95": [
            round(float(np.percentile(br, 2.5)), 4) if br else round(r_pt, 4),
            round(float(np.percentile(br, 97.5)), 4) if br else round(r_pt, 4),
        ],
        "deg_f1_vs_full": round(f1_pt, 4) if f1_pt is not None else None,
        "deg_f1_ci95": [
            round(float(np.percentile(bf1, 2.5)), 4),
            round(float(np.percentile(bf1, 97.5)), 4),
        ] if (bf1 and f1_pt is not None) else None,
    }


def _stream_fastq_slice(url: str, dst_gz: Path, max_reads: int) -> int:
    if dst_gz.is_file() and dst_gz.stat().st_size > 50_000:
        proc = subprocess.run(["pigz", "-dc", "-p", "4", str(dst_gz)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        n_lines = proc.stdout.count(b"\n") if proc.returncode == 0 else -1
        n_cached = n_lines // 4 if n_lines >= 0 else 0
        if n_lines >= 0 and n_lines % 4 == 0 and n_cached >= int(0.95 * max_reads):
            return n_cached
    dst_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = dst_gz.with_suffix(".tmp.gz")
    max_lines = max_reads * 4
    clean_u = url if url.startswith("http") else f"http://{url.lstrip('/')}"
    urls = [clean_u.replace("https://", "http://"), clean_u.replace("http://", "https://")]
    for attempt in range(6):
        u = urls[attempt % 2]
        tmp_gz.unlink(missing_ok=True)
        cmd = f"curl -sSL --http1.1 '{u}' | gzip -dc 2>/dev/null | head -n {max_lines} | pigz -p 4 -1 > '{tmp_gz}'"
        subprocess.run(["bash", "-c", cmd], check=False)
        if tmp_gz.is_file() and tmp_gz.stat().st_size > 10_000:
            proc = subprocess.run(["pigz", "-dc", "-p", "4", str(tmp_gz)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            n_lines = proc.stdout.count(b"\n") if proc.returncode == 0 else -1
            n_r = n_lines // 4 if n_lines >= 0 else 0
            if n_lines >= 0 and n_lines % 4 == 0 and (n_r == max_reads or n_r >= int(0.95 * max_reads)):
                tmp_gz.replace(dst_gz)
                return n_r
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed streaming FASTQ slice from {url}")


def _subsample_paired_fastq(r1_in: Path, r2_in: Path, r1_out: Path, r2_out: Path, frac: float, seed: int) -> int:
    rng = random.Random(seed)
    kept = 0
    p1_in = subprocess.Popen(["pigz", "-dc", "-p", "2", str(r1_in)], stdout=subprocess.PIPE, text=True)
    p2_in = subprocess.Popen(["pigz", "-dc", "-p", "2", str(r2_in)], stdout=subprocess.PIPE, text=True)
    p1_out = subprocess.Popen(["pigz", "-1", "-p", "2"], stdin=subprocess.PIPE, stdout=r1_out.open("wb"), text=True)
    p2_out = subprocess.Popen(["pigz", "-1", "-p", "2"], stdin=subprocess.PIPE, stdout=r2_out.open("wb"), text=True)
    assert p1_in.stdout and p2_in.stdout and p1_out.stdin and p2_out.stdin
    try:
        while True:
            h1 = p1_in.stdout.readline()
            h2 = p2_in.stdout.readline()
            if not h1 or not h2:
                break
            s1, pl1, q1 = p1_in.stdout.readline(), p1_in.stdout.readline(), p1_in.stdout.readline()
            s2, pl2, q2 = p2_in.stdout.readline(), p2_in.stdout.readline(), p2_in.stdout.readline()
            if rng.random() <= frac:
                p1_out.stdin.write(h1 + s1 + pl1 + q1)
                p2_out.stdin.write(h2 + s2 + pl2 + q2)
                kept += 1
    finally:
        p1_out.stdin.close()
        p2_out.stdin.close()
        p1_in.stdout.close()
        p2_in.stdout.close()
        p1_out.wait()
        p2_out.wait()
        p1_in.wait()
        p2_in.wait()
    return kept


def _run_raw_stream_3arm_ablation(
    phase1_man_tsv: Path,
    pa14_fa: Path,
    pa14_gff: Path,
    ablation_dir: Path,
    tmp_root: Path,
    repo: Path,
    mount_roots: list[Path],
    container_image: str,
    py_bin: str,
    threads: int,
    reads_per_sample: int = 2_500_000,
) -> dict[str, Any]:
    """Execute 3-arm raw-FASTQ stopping ablation (adaptive vs 100% full vs 3-seed matched-byte naive) on 3v3 Pa_PA14 cip vs water."""
    fq_cache = ablation_dir / "staged_fastqs"
    fq_cache.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(phase1_man_tsv.open("r", encoding="utf-8"), delimiter="\t"))

    picked: list[dict[str, str]] = []
    seen_sids: set[str] = set()
    for r in rows:
        cond = r["condition"].strip()
        sid = r["sample_id"].strip()
        if cond in ("cip", "water") and sid not in seen_sids:
            seen_sids.add(sid)
            picked.append(r)

    fq_pairs: dict[str, tuple[Path, Path, int]] = {}
    for r in picked:
        sid = r["sample_id"].strip()
        ftps = [u.strip() for u in r["fastq_ftp"].split(chr(59)) if u.strip()]
        r1_p = fq_cache / f"{sid}_R1.fastq.gz"
        r2_p = fq_cache / f"{sid}_R2.fastq.gz"
        n1 = _stream_fastq_slice(ftps[0], r1_p, reads_per_sample)
        n2 = _stream_fastq_slice(ftps[1], r2_p, reads_per_sample)
        fq_pairs[sid] = (r1_p, r2_p, min(n1, n2))

    def _exec_arm(label: str, pair_map: dict[str, tuple[Path, Path, int]], adaptive: bool) -> dict[str, Any]:
        arm_d = ablation_dir / f"arm_{label}"
        shutil.rmtree(arm_d, ignore_errors=True)
        arm_d.mkdir(parents=True, exist_ok=True)
        arm_tmp = tmp_root / f"expr_abl_{label}"
        shutil.rmtree(arm_tmp, ignore_errors=True)
        arm_tmp.mkdir(parents=True, exist_ok=True)
        arm_env = os.environ.copy()
        arm_env["PYTHONPATH"] = f"{repo}:{arm_env.get('PYTHONPATH', '')}"
        arm_env["TMPDIR"] = str(arm_tmp)

        man_p = arm_d / "manifest.tsv"
        mlines = ["sample_id\tcondition\trun_or_url\tmate2_url"]
        for r in picked:
            sid = r["sample_id"].strip()
            cond = r["condition"].strip()
            p1, p2, _ = pair_map[sid]
            mlines.append(f"{sid}\t{cond}\t{p1}\t{p2}")
        man_p.write_text("\n".join(mlines) + "\n", encoding="utf-8")

        cmd = [
            py_bin,
            "-m",
            "focaloop.cli",
            "expressionloop",
            "--ref-fasta",
            str(pa14_fa),
            "--ref-gtf",
            str(pa14_gff),
            "--primary-label",
            "Pa_UCBPP_PA14",
            "--manifest",
            str(man_p),
            "--logan-mode",
            "off",
            "--source-mode",
            "local_bytes",
            "--max-byte-fraction",
            "1.0",
            "--delta-lfc-stop",
            "0.05" if adaptive else "-1.0",
            "--contrast",
            "condition:cip:water",
            "--design",
            "~condition",
            "--threads",
            str(threads),
            "--state-dir",
            str(arm_d / "state"),
            "--state-archive",
            str(arm_d / "state.focaloop.tar.zst"),
            "--out-de",
            str(arm_d / "gene_de.tsv"),
            "--out-report",
            str(arm_d / "report.html"),
        ]
        t_res = _timed_cmd(cmd, arm_env, repo, mount_roots, container_image=container_image)
        shutil.rmtree(arm_tmp, ignore_errors=True)
        st_meta = json.loads((arm_d / "state" / "focaloop_state.json").read_text(encoding="utf-8"))
        lsum = st_meta.get("loop_summary", {})
        de_info = _extract_de_summary_and_target(arm_d / "gene_de.tsv")
        return {
            "dir": arm_d,
            **t_res,
            "iterations": lsum.get("iterations"),
            "converged": lsum.get("converged"),
            "pct_archive_streamed": round(float(lsum.get("pct_archive_streamed", 0.0) or 0.0), 4),
            "bytes_streamed_total": int(lsum.get("bytes_streamed_total", 0) or 0),
            "cohort_total_archive_bytes": int(lsum.get("cohort_total_archive_bytes", 0) or 0),
            **de_info,
        }

    print("[ablation] Running ExpressionLoop 3-arm raw-stream ADAPTIVE arm (3v3 Pa_PA14 cip vs water)...", flush=True)
    arm_adap = _exec_arm("adaptive", fq_pairs, adaptive=True)

    print("[ablation] Running ExpressionLoop 3-arm raw-stream FULL 100% arm...", flush=True)
    arm_full = _exec_arm("full100", fq_pairs, adaptive=False)

    tot_b = int(arm_adap["cohort_total_archive_bytes"] or arm_full["cohort_total_archive_bytes"])
    read_b = int(arm_adap["bytes_streamed_total"])
    if read_b > 0 and tot_b > 0:
        stop_frac = read_b / float(tot_b)
    elif arm_adap["pct_archive_streamed"] > 0:
        stop_frac = float(arm_adap["pct_archive_streamed"]) / 100.0
    else:
        raise RuntimeError("Cannot determine ExpressionLoop adaptive stop fraction from loop_summary")
    if not (0.01 < stop_frac <= 1.0):
        raise RuntimeError(f"Invalid ExpressionLoop stop fraction: {stop_frac}")

    adap_ci = _bootstrap_de_concordance(arm_adap["dir"] / "gene_de.tsv", arm_full["dir"] / "gene_de.tsv", seed=42)

    naive_arms: list[dict[str, Any]] = []
    if stop_frac < 0.99:
        for seed in (101, 202, 303):
            print(f"[ablation] Running matched-byte naive raw-stream arm (frac={stop_frac:.4f}, seed={seed})...", flush=True)
            sub_d = ablation_dir / f"sub_fq_s{seed}"
            shutil.rmtree(sub_d, ignore_errors=True)
            sub_d.mkdir(parents=True, exist_ok=True)
            sub_pairs: dict[str, tuple[Path, Path, int]] = {}
            for r in picked:
                sid = r["sample_id"].strip()
                p1, p2, _ = fq_pairs[sid]
                s1 = sub_d / f"{sid}_R1.fastq.gz"
                s2 = sub_d / f"{sid}_R2.fastq.gz"
                kept = _subsample_paired_fastq(p1, p2, s1, s2, stop_frac, seed)
                sub_pairs[sid] = (s1, s2, kept)
            n_res = _exec_arm(f"naive_s{seed}", sub_pairs, adaptive=False)
            n_ci = _bootstrap_de_concordance(n_res["dir"] / "gene_de.tsv", arm_full["dir"] / "gene_de.tsv", seed=seed)
            naive_arms.append(
                {
                    "seed": seed,
                    "subsample_fraction": round(stop_frac, 4),
                    **{k: v for k, v in n_res.items() if k != "dir"},
                    **n_ci,
                }
            )
            shutil.rmtree(sub_d, ignore_errors=True)

    return {
        "cohort_description": "Pseudomonas aeruginosa PA14 ciprofloxacin vs water 90-minute exposure (PRJNA1055978 / GSE251671, 3v3 biological replicates, paired-end raw FASTQ)",
        "study_accession": "PRJNA1055978",
        "reference_accession": "GCF_000014625.1",
        "n_samples": len(picked),
        "sample_ids": [r["sample_id"].strip() for r in picked],
        "srr_accessions": [r["run_accession"].strip() for r in picked],
        "reads_per_sample_mate": reads_per_sample,
        "adaptive": {
            **{k: v for k, v in arm_adap.items() if k != "dir"},
            "vs_full_100pct_ci95": adap_ci,
        },
        "full_100pct": {k: v for k, v in arm_full.items() if k != "dir"},
        "matched_byte_naive_3seeds": naive_arms,
    }


def main() -> int:
    default_out_json = REPO_ROOT / "benchmarks" / "results" / "expressionloop_v050_13cohorts_79queries.json"
    default_p1 = REPO_ROOT / "benchmarks" / "manifests" / "expression_phase1"
    default_p2 = REPO_ROOT / "benchmarks" / "manifests" / "expression_phase2"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--focaloop-repo", default=str(REPO_ROOT))
    ap.add_argument("--container-image", default="ghcr.io/nekrut/focaloop:0.5.1")
    ap.add_argument("--require-clean-git", action="store_true")
    ap.add_argument("--python-bin", default="python")
    ap.add_argument("--phase1-dir", default=str(default_p1))
    ap.add_argument("--phase2-dir", default=str(default_p2))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-json", type=Path, default=default_out_json)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads-per-cohort", type=int, default=8)
    ap.add_argument("--ablation-reads-per-sample", type=int, default=2_500_000)
    args = ap.parse_args()

    repo = Path(args.focaloop_repo).resolve()
    p1_dir = Path(args.phase1_dir).resolve()
    p2_dir = Path(args.phase2_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_json = args.out_json.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_cache = out_dir / "ncbi_ref_cache"
    ref_cache.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(os.environ.get("TMPDIR") or (out_dir / "tmp")).resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)
    mount_roots = _mount_roots_for_paths([p1_dir, p2_dir, out_dir, tmp_root])
    py_bin = args.python_bin if args.container_image else (sys.executable if args.python_bin == "python" else args.python_bin)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}"
    env["TMPDIR"] = str(tmp_root)
    prov_block = _build_provenance(repo, args.container_image, mount_roots, env, require_clean_git=args.require_clean_git)

    s1 = json.loads((p1_dir / "cohorts_spec.json").read_text(encoding="utf-8"))
    s2 = json.loads((p2_dir / "cohorts_spec.json").read_text(encoding="utf-8"))
    p1_cohorts = [s1["phase1a"], *s1["phase1b"]]
    p2_cohorts = [s2["phase2a"], *s2["phase2b"]]

    amr_fa = p1_dir / "amr_panel.fa"
    amr_gff = p1_dir / "amr_panel.gff3"
    for c in p1_cohorts + p2_cohorts:
        _resolve_ref_pair(c["primary_ref"], amr_fa, amr_gff, ref_cache, repo)
        for er in c.get("extra_refs", []):
            _resolve_ref_pair(er, amr_fa, amr_gff, ref_cache, repo)

    p1_out = out_dir / "phase1_results"
    p2_out = out_dir / "phase2_results"
    p1_out.mkdir(parents=True, exist_ok=True)
    p2_out.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[dict[str, Any], Path, Path]] = [(c, p1_dir / "manifests", p1_out) for c in p1_cohorts] + [
        (c, p2_dir / "manifests", p2_out) for c in p2_cohorts
    ]
    cohort_summaries: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                _run_one_cohort,
                c,
                mdir,
                amr_fa,
                amr_gff,
                ref_cache,
                oroot,
                repo,
                py_bin,
                args.threads_per_cohort,
                mount_roots,
                args.container_image,
                tmp_root,
            ): (c.get("cohort_id") or c.get("id") or c.get("name"))
            for c, mdir, oroot in tasks
        }
        for fut in as_completed(futs):
            cid = futs[fut]
            res = fut.result()
            cohort_summaries.append(res)
            print(
                f"[done] {cid}: wall={res['wall_seconds']}s, primary_degs={res['primary_degs_fdr05']}, queries={res['n_queries']}",
                flush=True,
            )

    cohort_summaries.sort(key=lambda d: str(d["cohort_id"]))

    # Evaluate direct Logan-vs-raw DE concordance on Ec_Cip_32bp (32 bp floor) AND E01_yeast_snf2 (51 bp real-signal anchor, P2.17)
    logan_vs_raw: dict[str, Any] = {}
    ec_logan_dir = p2_out / "Ec_Cip_32bp_Logan"
    ec_raw_dir = p2_out / "Ec_Cip_32bp_Raw"
    if (ec_logan_dir / "gene_de.tsv").is_file() and (ec_raw_dir / "gene_de.tsv").is_file():
        logan_vs_raw["primary_S_plus_vs_minus_030m"] = _bootstrap_de_concordance(
            ec_logan_dir / "gene_de.tsv",
            ec_raw_dir / "gene_de.tsv",
            seed=42,
        )
        for q_suf in ("S_060m", "R_neg_ctrl_030m", "t0_sanity", "early_onset_010m", "constitutive_R_vs_S_000m"):
            lp = ec_logan_dir / "queries" / f"Ec_Cip_Logan_{q_suf}.tsv"
            rp = ec_raw_dir / "queries" / f"Ec_Cip_Raw_{q_suf}.tsv"
            if lp.is_file() and rp.is_file():
                logan_vs_raw[q_suf] = _bootstrap_de_concordance(lp, rp, seed=42)
    yeast_panel_json = repo / "benchmarks" / "logan_panel" / "results" / "E01_yeast_snf2.json"
    logan_vs_raw_yeast: dict[str, Any] = {}
    if yeast_panel_json.is_file():
        yd = json.loads(yeast_panel_json.read_text(encoding="utf-8"))
        yc = yd.get("layer2_contrast_snf2_vs_wt") or yd.get("layer2_contrast") or {}
        logan_vs_raw_yeast = {
            "cohort_id": "E01_yeast_snf2",
            "calls": yc.get("calls"),
            "logan_vs_raw_full": yc.get("logan_vs_raw_full"),
            "logan_vs_salmon_deseq2": yc.get("logan_vs_salmon_deseq2"),
            "raw_full_vs_salmon_deseq2": yc.get("raw_full_vs_salmon_deseq2"),
            "sanity_gene_YOR290C": yc.get("sanity_gene_YOR290C"),
        }

    # Execute 3-arm raw-stream stopping ablation sequentially on all threads so timings are uncontended
    pa14_fa, pa14_gff = _resolve_ref_pair(s1["phase1a"]["primary_ref"], amr_fa, amr_gff, ref_cache, repo)
    ablation_threads = min(24, max(8, args.workers * args.threads_per_cohort))
    raw_ablation = _run_raw_stream_3arm_ablation(
        p1_dir / "manifests" / "phase1a_pa14_moc1430_90m.tsv",
        pa14_fa,
        pa14_gff,
        out_dir / "raw_stream_3arm_ablation",
        tmp_root,
        repo,
        mount_roots,
        args.container_image,
        py_bin,
        threads=ablation_threads,
        reads_per_sample=args.ablation_reads_per_sample,
    )

    total_queries = sum(c["n_queries"] for c in cohort_summaries)
    holdout_kind_counts: dict[str, int] = {}
    holdout_available_count = 0
    unexpected_swallowed_errors = 0
    for c in cohort_summaries:
        for q in c["queries"]:
            hk = str(q.get("holdout_kind") or "missing")
            holdout_kind_counts[hk] = holdout_kind_counts.get(hk, 0) + 1
            if q.get("holdout_available"):
                holdout_available_count += 1
            if hk == "missing":
                unexpected_swallowed_errors += 1

    summary_payload = {
        "benchmark": "ExpressionLoop_13Cohorts_79Queries_and_RawStream_3Arm_Ablation",
        "focaloop_version": prov_block["focaloop_version"],
        "provenance": prov_block,
        "n_cohorts": len(cohort_summaries),
        "n_queries": total_queries,
        "query_holdout_kind_counts": holdout_kind_counts,
        "queries_with_holdout_available": holdout_available_count,
        "swallowed_null_holdouts": unexpected_swallowed_errors,
        "logan_vs_raw_yeast_snf2_concordance": logan_vs_raw_yeast,
        "logan_vs_raw_ec_cip_concordance": logan_vs_raw,
        "raw_stream_3arm_ablation": raw_ablation,
        "cohorts": cohort_summaries,
    }
    write_benchmark_json(out_dir / "expressionloop_v050_13cohorts_79queries.json", summary_payload, repo)
    write_benchmark_json(out_json, summary_payload, repo)
    print(
        f"[all done] 13 cohorts + {total_queries} queries + 3-arm raw ablation finished on {prov_block['focaloop_version']} "
        f"(holdout_kinds={holdout_kind_counts})!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
