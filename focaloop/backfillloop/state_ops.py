"""Zero-download warm-state `focaloop query` operations for BackfillLoop state bundles."""

from __future__ import annotations

import html
import io
import time
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import zstandard as zstd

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
            vals = [v.strip() for v in val.split(",") if v.strip()]
            if len(vals) > 1:
                out = out[out[col].astype(str).isin(vals)]
            else:
                out = out[out[col].astype(str) == val]
    return out


def _read_patched_fa_zst(path: Path) -> dict[str, str]:
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    dctx = zstd.ZstdDecompressor()
    seqs: dict[str, str] = {}
    hdr: str | None = None
    buf: list[str] = []
    with open(path, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            with io.TextIOWrapper(reader, encoding="utf-8") as tf:
                for ln in tf:
                    if ln.startswith(">"):
                        if hdr is not None:
                            seqs[hdr] = "".join(buf)
                        hdr = ln[1:].strip().split()[0]
                        buf = []
                    else:
                        buf.append(ln.strip())
    if hdr is not None:
        seqs[hdr] = "".join(buf)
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
    parent_bundle_sha256: str = "",
) -> dict[str, Any]:
    t0 = time.time()
    c = (contrast or "patches:summary").strip()

    prov_df = pd.read_parquet(state_dir / "provenance.parquet")
    sra_df = pd.read_parquet(state_dir / "sra_runs.parquet")
    contam_df = (
        pd.read_parquet(state_dir / "sra_contam_hits.parquet")
        if (state_dir / "sra_contam_hits.parquet").is_file()
        else pd.DataFrame()
    )
    fs_df = (
        pd.read_parquet(state_dir / "frameshifts.parquet")
        if (state_dir / "frameshifts.parquet").is_file()
        else pd.DataFrame()
    )
    wave_df = pd.read_parquet(state_dir / "wave_telemetry.parquet")

    fasta_gene_ids: set[str] | None = None

    if c in ("patches:summary", "summary"):
        sub = _apply_subset(prov_df, subset)
        if hypothesis and "gene_id" in sub.columns:
            sub = sub[sub["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False, regex=False)]
        if "gene_id" in sub.columns:
            fasta_gene_ids = set(sub["gene_id"].astype(str).tolist())
        else:
            fasta_gene_ids = set()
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
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False, regex=False)]
        fasta_gene_ids = set(table["gene_id"].astype(str).tolist()) if "gene_id" in table.columns else set()
    elif c == "patches:polished":
        table = _apply_subset(prov_df, subset)
        if "n_polished_nt" in table.columns:
            table = table[pd.to_numeric(table["n_polished_nt"], errors="coerce").fillna(0) > 0]
        else:
            table = table.iloc[0:0]
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False, regex=False)]
        fasta_gene_ids = set(table["gene_id"].astype(str).tolist()) if "gene_id" in table.columns else set()
    elif c == "patches:corroborated":
        table = _apply_subset(prov_df, subset)
        col = "n_corroborating_runs" if "n_corroborating_runs" in table.columns else "n_supporting_waves"
        if col in table.columns:
            table = table[pd.to_numeric(table[col], errors="coerce").fillna(0) >= 2]
        else:
            table = table.iloc[0:0]
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False, regex=False)]
        fasta_gene_ids = set(table["gene_id"].astype(str).tolist()) if "gene_id" in table.columns else set()
    elif c == "patches:low_support":
        table = _apply_subset(prov_df, subset)
        if not table.empty:
            runs_col = "n_corroborating_runs" if "n_corroborating_runs" in table.columns else "n_supporting_waves"
            n_runs = (
                pd.to_numeric(table[runs_col], errors="coerce").fillna(1)
                if runs_col in table.columns
                else pd.Series(1.0, index=table.index, dtype=float)
            )
            ka_vals = (
                pd.to_numeric(table["ka"], errors="coerce").fillna(0.0)
                if "ka" in table.columns
                else pd.Series(0.0, index=table.index, dtype=float)
            )
            table = table[(n_runs <= 1) & (ka_vals < 10.0)]
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False, regex=False)]
        fasta_gene_ids = set(table["gene_id"].astype(str).tolist()) if "gene_id" in table.columns else set()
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
            table = table[table["target_id"].astype(str).str.contains(hypothesis, case=False, na=False, regex=False)]
    elif c == "frameshifts:summary":
        sub = _apply_subset(fs_df, subset)
        if hypothesis and "gene_id" in sub.columns:
            sub = sub[sub["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False, regex=False)]
        if sub.empty:
            table = pd.DataFrame([{"verdict": "NONE", "n_loci": 0}])
        else:
            table = sub.groupby("verdict", dropna=False).size().reset_index(name="n_loci")
    elif c == "frameshifts:artifact":
        table = _apply_subset(fs_df, subset)
        if not table.empty and "verdict" in table.columns:
            table = table[table["verdict"] == "ASSEMBLY_OR_TOGA_ARTIFACT"]
        if hypothesis and "gene_id" in table.columns:
            table = table[table["gene_id"].astype(str).str.contains(hypothesis, case=False, na=False, regex=False)]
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
        if fasta_gene_ids is not None:
            keep = fasta_gene_ids & set(seqs.keys())
        elif hypothesis:
            keep = {k for k in seqs.keys() if hypothesis.lower() in k.lower()}
        else:
            keep = set(seqs.keys())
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
        parent_bundle_sha256=parent_bundle_sha256,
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
        "parent_bundle_sha256": parent_bundle_sha256,
        "verdict": lv.__dict__,
        "wall_seconds": round(time.time() - t0, 4),
    }
    write_json(out_verdict, verdict)

    if out_report:
        tbl_html = table.head(200).to_html(index=False, border=0)
        asm_esc = html.escape(str(meta.get("assembly") or ""))
        c_esc = html.escape(c)
        hyp_esc = html.escape(str(hypothesis or "—"))
        sub_esc = html.escape(str(subset or "—"))
        doc = (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
            f"<title>Focaloop Backfill Query — {asm_esc}</title>"
            f"{_BASE_CSS}</head><body><div class='wrap'>"
            "<div class='hero'>"
            f"<h1>Focaloop Backfill Query: <code>{c_esc}</code></h1>"
            f"<p>Assembly: <code>{asm_esc}</code> | Hypothesis: <code>{hyp_esc}</code> | "
            f"Subset: <code>{sub_esc}</code></p>"
            "</div>"
            "<div class='kpis'>"
            f"<div class='kpi'><div class='label'>Matching Rows</div><div class='val'>{len(table):,}</div>"
            "<div class='sub'>Warm-state query table</div></div>"
            f"<div class='kpi'><div class='label'>FASTA Exported</div><div class='val'>{n_fasta_written:,}</div>"
            "<div class='sub'>Patched CDS sequences</div></div>"
            "<div class='kpi'><div class='label'>New Network Bytes</div><div class='val'>0</div>"
            "<div class='sub'>Zero-download warm query</div></div>"
            f"<div class='kpi'><div class='label'>Alpha Wealth</div><div class='val'>{float(lv.alpha_wealth_after):.4f}</div>"
            f"<div class='sub'>Query {html.escape(qid)}</div></div>"
            "</div>"
            f"<div class='section'><h2>Query Result (<code>{c_esc}</code>)</h2>{tbl_html}</div>"
            "</div></body></html>"
        )
        rp = Path(out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(doc, encoding="utf-8")

    if out_state_archive:
        pack_state(state_dir, out_state_archive)

    return verdict
