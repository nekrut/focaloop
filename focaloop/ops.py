"""Zero-new-byte warm-state query, Stage-0 bait screen, and ReadUntil steering export."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .archive import _hash_file, materialize_state, pack_state
from .engine import STATE_META, write_json
from .hooks import BaitPrefilter, HypothesisLedger, SteeringMask
from .state import FocaloopStateStore
from .stats import (
    contrast_table,
    fst_permutation,
    holdout_target_test_detailed,
    min_attainable_fst_perm_p,
)
from .streamer import FastqBlockReader, open_source, read_fasta
import warnings

LINEAGE_NOTE = (
    "Online alpha-wealth guarantees hold strictly along a single chained --out-state-archive "
    "lineage where each follow-up query consumes the updated state archive emitted by the prior query."
)


def parse_contrast(text: str) -> tuple[str, tuple[str, str]]:
    """``treated:control`` | ``condition:treated:control`` | ``treated,control`` | ``treated_vs_control`` | ``site=Mali:Ghana``."""
    field = "condition"
    if "=" in text:
        field, text = text.split("=", 1)
    elif text.count(":") == 2:
        fac, a, b = text.split(":", 2)
        if fac.strip() and a.strip() and b.strip():
            return fac.strip(), (a.strip(), b.strip())
    for sep in (":", ",", "_vs_"):
        if sep in text:
            a, b = text.split(sep, 1)
            if a and b:
                return field.strip(), (a.strip(), b.strip())
    raise ValueError(f"cannot parse contrast {text!r}, use A:B, factor:A:B, or field=A:B")


def _meta(state_dir: Path) -> dict[str, Any]:
    p = state_dir / STATE_META
    if not p.exists():
        raise FileNotFoundError(f"{state_dir}: missing {STATE_META}, not a focaloop state")
    return json.loads(p.read_text(encoding="utf-8"))


def run_query(
    state_ref: str | Path | None = None,
    contrast: str = "",
    actor: str = "human",
    out_table: str | Path = "",
    out_verdict: str | Path = "",
    hypothesis: str | None = None,
    mode: str = "auto",
    out_state_archive: str | Path | None = None,
    alpha_budget: float = 0.05,
    n_perm: int = 199,
    out_report: str | Path | None = None,
    design: str | None = None,
    subset: str | None = None,
    out_fasta: str | Path | None = None,
    subject_col: str | None = None,
    covariates: str = "",
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    eff_state_ref = state_ref if state_ref is not None else state_dir
    if eff_state_ref is None:
        raise ValueError("state_ref is required for run_query")
    ref_p = Path(eff_state_ref)
    input_sha = _hash_file(ref_p)[1] if ref_p.is_file() else ""
    state_dir, tmp = materialize_state(eff_state_ref)
    try:
        meta = _meta(state_dir)
        eng = meta.get("engine")
        if eng == "geneloop":
            raise ValueError(
                "Saved GeneLoop state bundles store genome annotation telemetry and cannot be queried for "
                "differential expression contrasts or population allele-frequency comparisons. "
                "Provide a state bundle from Focaloop ExpressionLoop, VariationLoop, ChromatinLoop, MetaLoop, or AssemblyLoop."
            )
        eff_mode_req = (mode or "auto").strip().lower()
        if eng == "backfillloop":
            if eff_mode_req not in ("auto", "backfill"):
                raise ValueError(
                    f"Mode {mode!r} is not valid for BackfillLoop state bundles (use --mode auto or --mode backfill)."
                )
            from .backfillloop.state_ops import run_backfillloop_warm_query

            out_bf = run_backfillloop_warm_query(
                state_dir=state_dir,
                meta=meta,
                contrast=contrast,
                actor=actor,
                out_table=out_table,
                out_verdict=out_verdict,
                hypothesis=hypothesis,
                subset=subset,
                alpha_budget=alpha_budget,
                out_report=out_report,
                out_state_archive=out_state_archive,
                out_fasta=out_fasta,
                parent_bundle_sha256=input_sha,
            )
            if isinstance(out_bf, dict):
                out_bf.setdefault("parent_bundle_sha256", input_sha)
                out_bf.setdefault("lineage_note", LINEAGE_NOTE)
                write_json(out_verdict, out_bf)
            return out_bf
        if eff_mode_req == "backfill":
            raise ValueError(
                f"Mode 'backfill' is only valid for BackfillLoop state bundles, not {eng or 'blueprint'} states."
            )
        if eng == "assemblyloop":
            from .assemblyloop.state_ops import run_assemblyloop_warm_query

            out_asm = run_assemblyloop_warm_query(
                state_dir=state_dir,
                meta=meta,
                contrast=contrast,
                actor=actor,
                out_table=out_table,
                out_verdict=out_verdict,
                mode=mode,
                hypothesis=hypothesis,
                alpha_budget=alpha_budget,
                out_report=out_report,
                out_state_archive=out_state_archive,
                out_fasta=out_fasta,
            )
            if isinstance(out_asm, dict):
                out_asm.setdefault("parent_bundle_sha256", input_sha)
                out_asm.setdefault("lineage_note", LINEAGE_NOTE)
                write_json(out_verdict, out_asm)
            return out_asm
        if eng in ("panexpr", "expressionloop", "malariavar", "variationloop", "chromatinloop", "metaloop"):
            from .galaxy_runners import run_warm_engine_query

            return run_warm_engine_query(
                state_dir=state_dir,
                meta=meta,
                contrast=contrast,
                actor=actor,
                out_table=out_table,
                out_verdict=out_verdict,
                hypothesis=hypothesis,
                design_override=design,
                covariates=covariates,
                subset=subset,
                mode=mode,
                n_perm=n_perm,
                out_report=out_report,
                out_state_archive=out_state_archive,
                alpha_budget=alpha_budget,
                parent_bundle_sha256=input_sha,
                subject_col=subject_col,
            )

        store = FocaloopStateStore(state_dir)
        from .galaxy_runners import _parse_auto_contrast_hint, _resolve_auto_query_contrast

        auto_hint = _parse_auto_contrast_hint(contrast)
        if auto_hint is not None:
            s_df_bp = pd.DataFrame(meta.get("samples") or [])
            is_fst_bp = mode == "fst" or (mode == "auto" and store.exists("allele_counts"))
            field, a, b = _resolve_auto_query_contrast(
                s_df_bp,
                auto_hint,
                prefer_fst_cols=is_fst_bp,
            )
        else:
            field, (a, b) = parse_contrast(contrast)
        level = {s["sample"]: str(s.get(field, "")) for s in meta["samples"]}
        sample_batch = {str(s["sample"]): str(s.get("batch", "") or "") for s in meta["samples"]}
        missing = [x for x in (a, b) if x not in level.values()]
        if missing:
            raise ValueError(f"contrast levels {missing} not present in sample field {field!r}")
        if mode == "auto":
            mode = "fst" if store.exists("allele_counts") else "contrast"
        holdout_kind = str(meta.get("holdout_kind") or "technical_split")
        ledger = HypothesisLedger.from_store(store, alpha_budget=alpha_budget)
        n_cand = 1
        h_avail = True
        holdout_non_inferential = False
        min_hold_p_fst: float | None = None

        if mode == "fst":
            alleles = store.read("allele_counts").to_pandas()
            rows = []
            res: dict[str, tuple[float, float]] = {}
            for part in ("discovery", "holdout"):
                sub = alleles[alleles["partition"] == part]
                res[part] = fst_permutation(sub, level, (a, b), n_perm=n_perm)
                rows.append(
                    {
                        "partition": part,
                        "statistic": "hudson_fst",
                        "estimate": res[part][0],
                        "pvalue": res[part][1] if part == "discovery" else np.nan,
                    }
                )
            table = pd.DataFrame(rows)
            spec = hypothesis or f"F_ST({field}: {a} vs {b}) > 0"
            d_est, d_p = res["discovery"]
            h_est, h_p = res["holdout"]
            h_avail = not math.isnan(h_est) and not math.isnan(h_p)
            hold_sub = alleles[alleles["partition"] == "holdout"]
            h_samps = sorted(hold_sub["sample"].astype(str).unique()) if not hold_sub.empty else []
            nh_a = sum(1 for s in h_samps if level.get(s) == a)
            nh_b = sum(1 for s in h_samps if level.get(s) == b)
            min_hold_p_fst = min_attainable_fst_perm_p(nh_a, nh_b)
            if holdout_kind == "biological_sample" and h_avail:
                h_alpha_req = min(ledger.holdout_alpha, 2.0 * ledger.wealth * ledger.spend_fraction)
                if min_hold_p_fst > h_alpha_req + 1e-12:
                    holdout_non_inferential = True
                    h_avail = False
                    warnings.warn(
                        f"Holdout F_ST permutation test with ({nh_a}, {nh_b}) samples has minimum attainable "
                        f"p-value {min_hold_p_fst:.4g} > required threshold {h_alpha_req:.4g}, marking holdout non_inferential.",
                        UserWarning,
                        stacklevel=2,
                    )
        else:
            acc = store.read("target_accumulators").to_pandas()
            disc = contrast_table(acc, level, (a, b), partition="discovery", sample_batch=sample_batch)
            if disc.empty:
                raise ValueError("no testable groups on the discovery partition")
            n_cand = max(1, int(disc["pvalue"].notna().sum()))
            if hypothesis and str(hypothesis).strip():
                gid = hypothesis.split("=", 1)[1].strip() if "=" in hypothesis else str(hypothesis).strip()
                hit = disc[disc["group_id"] == gid]
                if hit.empty:
                    raise ValueError(f"hypothesis group {gid!r} not found in state")
                row = hit.iloc[0]
            else:
                row = disc.iloc[0]
            gid = str(row["group_id"])
            spec = f"{field}:{a}_vs_{b}:group={gid}:log2fc!=0"
            d_est = float(row["log2fc"]) if pd.notna(row["log2fc"]) else 0.0
            d_p = float(row["pvalue"]) if pd.notna(row["pvalue"]) else 1.0
            h_est, h_p, h_avail, h_status = holdout_target_test_detailed(
                acc, level, (a, b), gid, sample_batch=sample_batch
            )
            if holdout_kind == "biological_sample" and h_status in ("confounded_batch", "saturated_design"):
                holdout_non_inferential = True
                h_avail = False
            # Never expose raw holdout p-values or fold changes across unqueried rows in out_table (S2)
            table = disc.rename(
                columns={
                    "log2fc": "log2fc_discovery",
                    "se": "se_discovery",
                    "z": "z_discovery",
                    "pvalue": "pvalue_discovery",
                    "padj": "padj_discovery",
                }
            )
            table["holdout_queried"] = table["group_id"].astype(str) == gid

        clean_est = 0.0 if (d_est is None or math.isnan(float(d_est))) else float(d_est)
        clean_dp = 1.0 if (d_p is None or math.isnan(float(d_p))) else float(d_p)
        qid = f"q{(ledger._query_index + 1):04d}"
        verdict = ledger.evaluate_query(
            qid,
            actor,
            spec,
            clean_est,
            clean_dp,
            h_est if (h_est is not None and math.isfinite(float(h_est))) else None,
            h_p if (h_avail and h_p is not None and math.isfinite(float(h_p))) else None,
            store=store,
            holdout_available=h_avail,
            holdout_kind=holdout_kind,
            holdout_non_inferential=holdout_non_inferential,
            n_candidates_selected_from=n_cand,
            parent_bundle_sha256=input_sha,
        )
        if mode != "fst":
            table["holdout_pass"] = [
                (bool(verdict.confirmed) if verdict.confirmed is not None else None) if is_q else None
                for is_q in table["holdout_queried"]
            ]
            table["technical_concordant"] = [
                bool(verdict.technical_concordant) if is_q else None for is_q in table["holdout_queried"]
            ]
        table.to_csv(out_table, sep="\t", index=False, float_format="%.6g")
        out = {
            "tool": "focaloop",
            "command": "query",
            "mode": mode,
            "contrast": {"field": field, "a": a, "b": b},
            "new_bytes": 0,
            "wall_seconds": round(time.time() - t0, 3),
            "holdout_available": verdict.holdout_available,
            "holdout_kind": verdict.holdout_kind,
            "fork_detected": verdict.fork_detected,
            "parent_bundle_sha256": input_sha,
            "lineage_note": LINEAGE_NOTE,
            "verdict": verdict.__dict__,
            "blueprint_id": meta.get("blueprint_id"),
        }
        if min_hold_p_fst is not None:
            out["min_attainable_holdout_pvalue"] = round(float(min_hold_p_fst), 6)
        write_json(out_verdict, out)
        if out_report:
            from .reports import render_query_report

            raw_eng = str(meta.get("blueprint_id") or meta.get("engine") or mode)
            disp_eng = {
                "panexpr": "ExpressionLoop",
                "expressionloop": "ExpressionLoop",
                "malariavar": "VariationLoop",
                "variationloop": "VariationLoop",
                "chromatinloop": "ChromatinLoop",
                "metaloop": "MetaLoop",
                "assemblyloop": "AssemblyLoop",
            }.get(raw_eng, raw_eng)
            vdict = {
                **verdict.__dict__,
                "wealth_after": verdict.alpha_wealth_after,
                "alpha_spent": verdict.alpha_allocated,
                "wall_seconds": out["wall_seconds"],
                "headline_metric": f"{mode}: {clean_est:.4g}",
                "headline_detail": spec,
                "parent_bundle_sha256": input_sha,
                "lineage_note": LINEAGE_NOTE,
            }
            render_query_report(
                out_report,
                engine=disp_eng,
                contrast_str=contrast,
                verdict=vdict,
                table_df=table,
            )
        if out_state_archive:
            pack_state(state_dir, out_state_archive)
        return out
    finally:
        if tmp is not None:
            tmp.cleanup()


def run_bait(
    query_fasta: str | Path,
    inputs: Sequence[str],
    state_dir: str | Path,
    out_tsv: str | Path,
    probe_bytes: int = 1 << 20,
    min_kmer_hits: int = 2,
    min_hit_reads: int = 2,
    k: int = 31,
    run_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    recs = read_fasta(query_fasta)
    if not recs:
        raise ValueError(f"{query_fasta}: no sequences")
    qname = recs[0][0] if len(recs) == 1 else Path(str(query_fasta)).stem
    bait = BaitPrefilter(qname, [r[1] for r in recs], k=k, min_kmer_hits_per_read=min_kmer_hits, min_hit_reads=min_hit_reads)
    store = FocaloopStateStore(state_dir)
    rows = []
    for i, ref in enumerate(inputs):
        rid = run_ids[i] if run_ids else _run_id(ref)
        srcs = open_source(ref, layout="auto")
        per_src_bytes = max(1024, int(probe_bytes) // max(1, len(srcs)))
        reads: list[str] = []
        consumed = 0
        for src in srcs:
            rd = FastqBlockReader(src, rid, block_bytes=per_src_bytes, holdout_fraction=0.0)
            blk = rd.next_block()
            if blk:
                reads.extend(blk.reads)
            consumed += rd.consumed_bytes
        s = bait.screen_reads(rid, reads, consumed, stream_tier=srcs[0].tier, store=store)
        rows.append(s.__dict__)
    df = pd.DataFrame(
        rows,
        columns=[
            "query_name",
            "run_id",
            "stream_tier",
            "probe_bytes",
            "probe_reads",
            "hit_reads",
            "hit_rate",
            "wilson_ci95_low",
            "pass_gate",
        ],
    )
    df.sort_values(["pass_gate", "wilson_ci95_low", "run_id"], ascending=[False, False, True]).to_csv(
        out_tsv, sep="\t", index=False, float_format="%.6g"
    )
    return df


def _run_id(ref: str) -> str:
    name = Path(str(ref)).name
    for ext in (".fastq.gz", ".fq.gz", ".fastq", ".fq", ".gz"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def run_steer(
    state_ref: str | Path,
    coords_bed: str | Path,
    out_bed: str | Path,
    out_telemetry: str | Path | None = None,
    min_precision: float | None = None,
    iteration: int | None = None,
    out_state_archive: str | Path | None = None,
) -> dict[str, Any]:
    state_dir, tmp = materialize_state(state_ref)
    try:
        meta = _meta(state_dir)
        store = FocaloopStateStore(state_dir)
        acc_all = store.read("target_accumulators").to_pandas()
        disc = acc_all[acc_all["partition"] == "discovery"]
        holdout_fraction = float(meta.get("stop_gate", {}).get("holdout_fraction", 0.0))
        use_disc = holdout_fraction > 0 and not disc.empty and disc["effective_count"].sum() > 0
        acc = disc if use_disc else acc_all
        thr = float(min_precision if min_precision is not None else meta["stop_gate"]["min_posterior_precision"])
        g = acc.groupby("group_id")[["effective_count", "assignment_variance"]].sum()
        tech = (g["assignment_variance"] + g["effective_count"]) / (g["effective_count"] + 0.5) ** 2
        precision = 1.0 / tech.clip(lower=1e-12)
        settled = set(precision[precision >= thr].index)
        seqs = {tid: seq for tid, seq, _ in read_fasta(state_dir / meta["targets_file"])}
        group_targets: dict[str, list[str]] = acc_all.groupby("group_id")["target_id"].unique().apply(list).to_dict()
        enrich = {t: seqs[t] for gid, ts in group_targets.items() if gid not in settled for t in ts if t in seqs}
        deplete = {t: seqs[t] for gid, ts in group_targets.items() if gid in settled for t in ts if t in seqs}
        mask = SteeringMask(enrich, deplete)
        coords: dict[str, tuple[str, int, int]] = {}
        for line in Path(coords_bed).read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.split("\t")
            name = f[3]
            coords[name] = (f[0], int(f[1]), int(f[2]))
            for t in group_targets.get(name, []):
                coords.setdefault(t, (f[0], int(f[1]), int(f[2])))
        mask.export_read_until_bed(coords, out_bed)
        it = iteration
        if it is None:
            it = (store.read("steering_decisions").num_rows + 1) if store.exists("steering_decisions") else 1
        reason = "all targets settled: halt" if mask.halt_run else f"{len(enrich)} unsettled targets below precision {thr}"
        mask.record_telemetry(store, it, reason)
        out = {
            "tool": "focaloop",
            "command": "steer",
            "halt_run": bool(mask.halt_run),
            "iteration": it,
            "n_enrich_targets": len(mask.enrich_targets),
            "n_deplete_targets": len(mask.deplete_targets),
            "n_enrich_kmers": int(mask.enrich_kmers.size),
            "n_deplete_kmers": int(mask.deplete_kmers.size),
            "min_posterior_precision": thr,
            "reason": reason,
            "new_bytes": 0,
            "partitions": ["discovery"] if use_disc else ["discovery", "holdout"],
            "group_precision": {k: float(v) for k, v in precision.items()},
        }
        if out_telemetry:
            write_json(out_telemetry, out)
        if out_state_archive:
            pack_state(state_dir, out_state_archive)
        return out
    finally:
        if tmp is not None:
            tmp.cleanup()
