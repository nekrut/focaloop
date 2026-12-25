"""Zero-download warm-state `focaloop query` operations for BackfillLoop state bundles."""

from __future__ import annotations

import html
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ..archive import pack_state
from ..engine import write_json
from ..hooks import HypothesisLedger
from ..reports import _BASE_CSS
from ..state import FocaloopStateStore


def _apply_subset(df: pd.DataFrame, subset: str | None) -> pd.DataFrame:
    if not subset or df.empty:
        return df
    out = df
    for clause in str(subset).strip().split():
        if "=" not in clause:
            continue
        col, val = clause.split("=", 1)
        if col in out.columns:
            out = out[out[col].astype(str) == val]
    return out


def _read_patched_fa_zst(path: Path) -> dict[str, str]:
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    proc = subprocess.Popen(["zstd", "-dc", "-q", str(path)], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    seqs: dict[str, str] = {}
    hdr: str | None = None
    buf: list[str] = []
    for ln in proc.stdout:
        if ln.startswith(">"):
            if hdr is not None:
                seqs[hdr] = "".join(buf)
            hdr = ln[1:].strip().split()[0]
            buf = []
        else:
            buf.append(ln.strip())
    if hdr is not None:
        seqs[hdr] = "".join(buf)
    proc.wait()
    return seqs


def run_backfillloop_warm_query(
    *,
    state_dir: Path,
    meta: Mapping[str, Any],
    contrast: str,
    actor: str,
    out_table: str | Path,
    out_verdict: str | Path,
    hypothesis: str | None = None,
    subset: str | None = None,
    alpha_budget: float = 0.05,
    out_report: str | Path | None = None,
    out_state_archive: str | Path | None = None,
    out_fasta: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    c = (contrast or "patches:summary").strip()

    prov_df = pd.read_parquet(state_dir / "provenance.parquet")
    sra_df = pd.read_parquet(state_dir / "sra_runs.parquet")
    contam_df = pd.read_parquet(state_dir / "sra_contam_hits.parquet") if (state_dir / "sra_contam_hits.parquet").is_file() else pd.DataFrame()
    fs_df = pd.read_parquet(state_dir / "frameshifts.parquet")
    wave_df = pd.read_parquet(state_dir / "wave_telemetry.parquet")

    if c in ("patches:summary", "summary"):
        sub = _apply_subset(prov_df, subset)
        if hypothesis and "gene_id" in sub.columns:
            sub = sub[sub["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False)]
        if sub.empty:
            table = pd.DataFrame([{"assembly": meta.get("assembly"), "tier": "ALL", "n_patches": 0, "total_net_gain_nt": 0}])
        else:
            table = (
                sub.groupby("tier", dropna=False)
                .agg(
                    n_patches=("gene_id", "count"),
                    total_net_gain_nt=("net_gain_nt", "sum"),
                    mean_net_gain_nt=("net_gain_nt", "mean"),
                    mean_mdl_gain_nats=("mdl_gain_nats", "mean"),
                )
                .reset_index()
            )
    elif c == "patches:accepted":
        table = _apply_subset(prov_df, subset)
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False)]
    elif c == "patches:polished":
        table = _apply_subset(prov_df, subset)
        if "n_polished_nt" in table.columns:
            table = table[pd.to_numeric(table["n_polished_nt"], errors="coerce").fillna(0) > 0]
        else:
            table = table.iloc[0:0]
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False)]
    elif c == "patches:corroborated":
        table = _apply_subset(prov_df, subset)
        col = "n_corroborating_runs" if "n_corroborating_runs" in table.columns else "n_supporting_waves"
        if col in table.columns:
            table = table[pd.to_numeric(table[col], errors="coerce").fillna(0) >= 2]
        else:
            table = table.iloc[0:0]
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False)]
    elif c == "patches:low_support":
        table = _apply_subset(prov_df, subset)
        if not table.empty:
            runs_col = "n_corroborating_runs" if "n_corroborating_runs" in table.columns else "n_supporting_waves"
            n_runs = pd.to_numeric(table[runs_col], errors="coerce").fillna(1) if runs_col in table.columns else 1
            ka_vals = pd.to_numeric(table["ka"], errors="coerce").fillna(0.0) if "ka" in table.columns else 0.0
            table = table[(n_runs <= 1) & (ka_vals < 10.0)]
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False)]
    elif c in ("sra:contaminated", "sra:flagged"):
        table = _apply_subset(sra_df, subset)
        if not table.empty and "sra_trust_tier" in table.columns:
            table = table[table["sra_trust_tier"].isin((
                "TIER1_MISLABELED_SWAP",
                "TIER2_GROSS_CONTAMINATION",
                "TIER3_CRYPTIC_STAGE2_BLEED",
            ))]
    elif c == "sra:all":
        table = _apply_subset(sra_df, subset)
    elif c == "sra:contam_hits":
        table = _apply_subset(contam_df, subset)
        if hypothesis and "target_id" in table.columns:
            table = table[table["target_id"].astype(str).str.contains(hypothesis, case=False, na=False)]
    elif c == "frameshifts:summary":
        sub = _apply_subset(fs_df, subset)
        if hypothesis and "gene_id" in sub.columns:
            sub = sub[sub["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False)]
        if sub.empty:
            table = pd.DataFrame([{"verdict": "NONE", "n_loci": 0}])
        else:
            table = sub.groupby("verdict", dropna=False).size().reset_index(name="n_loci")
    elif c == "frameshifts:artifact":
        table = _apply_subset(fs_df, subset)
        if not table.empty and "verdict" in table.columns:
            table = table[table["verdict"] == "ASSEMBLY_OR_TOGA_ARTIFACT"]
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False)]
    elif c == "waves:telemetry":
        table = _apply_subset(wave_df, subset)
    else:
        raise ValueError(
            f"Unsupported backfillloop query contrast {c!r}. "
            "Use one of: patches:summary, patches:accepted, patches:polished, patches:corroborated, "
            "patches:low_support, sra:contaminated, sra:all, sra:contam_hits, frameshifts:summary, "
            "frameshifts:artifact, waves:telemetry."
        )

    out_t = Path(out_table)
    out_t.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_t, sep="\t", index=False)

    n_fasta_written = 0
    if out_fasta:
        seqs = _read_patched_fa_zst(state_dir / "patched_accepted.fa.zst")
        keep = set(seqs.keys())
        if "gene_id" in table.columns and c in ("patches:accepted", "patches:polished", "patches:corroborated", "patches:low_support"):
            keep = set(table["gene_id"].astype(str).tolist())
        elif hypothesis:
            keep = {k for k in keep if hypothesis.lower() in k.lower()}
        out_f = Path(out_fasta)
        out_f.parent.mkdir(parents=True, exist_ok=True)
        with open(out_f, "w", encoding="utf-8") as fh:
            for k in sorted(keep):
                if k in seqs:
                    fh.write(f">{k}\n{seqs[k]}\n")
                    n_fasta_written += 1

    store = FocaloopStateStore(state_dir)
    ledger = HypothesisLedger.from_store(store, alpha_budget=alpha_budget)
    qid = f"q{(ledger._query_index + 1):04d}"
    spec = f"backfill:{c}" + (f":{hypothesis}" if hypothesis else "")
    lv = ledger.evaluate_query(
        qid,
        actor,
        spec,
        float(len(table)),
        None,
        None,
        None,
        store=store,
        holdout_available=False,
        allow_reward=False,
        holdout_kind="non_inferential",
    )

    verdict: dict[str, Any] = {
        "engine": "backfillloop",
        "mode": "backfill",
        "assembly": meta.get("assembly"),
        "contrast": c,
        "hypothesis": hypothesis,
        "subset": subset,
        "actor": actor,
        "new_bytes": 0,
        "n_rows": int(len(table)),
        "n_fasta_written": n_fasta_written,
        "alpha_wealth_after": float(lv.alpha_wealth_after),
        "verdict": lv.__dict__,
        "wall_seconds": round(time.time() - t0, 4),
    }
    write_json(out_verdict, verdict)

    if out_report:
        tbl_html = table.head(200).to_html(index=False, border=0)
        doc = (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
            f"<title>Focaloop Backfill Query — {html.escape(str(meta.get('assembly')))}</title>"
            f"{_BASE_CSS}</head><body><div class='container'>"
            f"<h1>Focaloop Backfill Query: <code>{html.escape(c)}</code></h1>"
            f"<p>Assembly: <b>{html.escape(str(meta.get('assembly')))}</b> | "
            f"Rows: <b>{len(table)}</b> | New network bytes: <b>0</b></p>"
            f"{tbl_html}</div></body></html>"
        )
        rp = Path(out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(doc, encoding="utf-8")

    if out_state_archive:
        pack_state(state_dir, out_state_archive)

    return verdict
