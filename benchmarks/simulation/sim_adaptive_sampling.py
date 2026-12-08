#!/usr/bin/env python3
"""Count-level calibration of ExpressionLoop adaptive sampling (early stop + borderline zoom).

A full-depth library is simulated per sample (negative-binomial gene counts). Streaming a
prefix of a library is modelled as drawing reads without replacement from it (multivariate
hypergeometric), so waves are nested exactly as in a real stream whose read order is random.

The decision functions are the production ones, imported from ``focaloop.panexpr``:
``fast_nb_mom_de``, ``de_with_uncertainty``, ``select_zoom_targets``, ``select_borderline``
and ``refit_genes_with_depth_offsets``. The wave scheduling, depth floors, stopping rule and
zoom budget are re-implemented here from ``focaloop/panexpr/loop.py`` (``Focaloop.allocate``,
``_floor_aware_next_fraction``, ``_sample_depth_floors_met``, ``run``), because the real loop
is coupled to FASTQ streams and mapping kernels. One read counts as one byte and every read
maps, so there is no placement ambiguity (``avar`` is zero).

Arms compared on the same simulated libraries:
  adaptive_zoom    early stop, then borderline zoom and per-gene refit (the shipped default)
  adaptive_nozoom  early stop only (the table before the zoom)
  full             every read
  naive            uniform random subsample at the bytes the adaptive arm used (global + zoom)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from focaloop.panexpr.solver import (  # noqa: E402
    de_with_uncertainty,
    fast_nb_mom_de,
    refit_genes_with_depth_offsets,
)
from focaloop.panexpr.zoom import select_borderline, select_zoom_targets  # noqa: E402

CONTRAST = ["condition", "a", "b"]
DESIGN = "~condition"
P_BINS = 20


@dataclass(frozen=True)
class SimSpec:
    n_genes: int = 5000
    n_per_arm: int = 3
    disp0: float = 0.05          # median gene-wise NB dispersion
    disp_sdlog: float = 0.3      # gene-to-gene scatter of the dispersion
    abundance_sdlog: float = 1.8
    lib_mean: float = 20e6       # reads per library at full depth
    lib_cv: float = 0.4
    frac_de: float = 0.0         # fraction of truly changed genes
    lfc_lo: float = 0.5
    lfc_hi: float = 2.0
    seed: int = 0


@dataclass(frozen=True)
class LoopParams:
    """Mirrors the defaults of ``focaloop.panexpr.loop.LoopConfig``."""
    initial_fraction: float = 0.0015
    growth: float = 2.2
    max_iterations: int = 12
    min_iterations: int = 2
    delta_lfc_stop: float = 0.05
    tech_var_stop: float = 0.25
    expressed_reads: float = 20.0
    zoom: bool = True
    zoom_extra_fraction: float = 0.01
    zoom_padj: tuple[float, float] = (0.002, 0.25)
    zoom_reads: tuple[float, float] = (5.0, 35.0)
    fast_intermediate_de: bool = True
    fast_de_min_groups: int = 5000
    min_mapped_per_sample: int | None = None
    abundant_sieve: bool = True
    sieve_low_reads_hi: float = 50.0
    sieve_max_rem_fraction: float = 0.30


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------

@dataclass
class Truth:
    full: np.ndarray            # samples x genes, int64 full-depth counts
    is_de: np.ndarray           # genes, bool
    true_lfc: np.ndarray        # genes, log2(a / b)
    samples: list[str]
    genes: list[str]
    meta: pd.DataFrame


def simulate(spec: SimSpec) -> Truth:
    rng = np.random.default_rng(spec.seed)
    g, n = spec.n_genes, spec.n_per_arm
    pi = rng.lognormal(0.0, spec.abundance_sdlog, g)
    pi /= pi.sum()
    disp = spec.disp0 * np.exp(rng.normal(0.0, spec.disp_sdlog, g))
    is_de = np.zeros(g, dtype=bool)
    lfc = np.zeros(g)
    n_de = int(round(spec.frac_de * g))
    if n_de:
        idx = rng.choice(g, n_de, replace=False)
        is_de[idx] = True
        lfc[idx] = rng.uniform(spec.lfc_lo, spec.lfc_hi, n_de) * rng.choice([-1.0, 1.0], n_de)
    sig = math.sqrt(math.log(1.0 + spec.lib_cv ** 2))
    lib = spec.lib_mean * np.exp(rng.normal(-0.5 * sig * sig, sig, 2 * n))
    cond = np.array(["a"] * n + ["b"] * n)
    rate = np.tile(pi, (2 * n, 1))
    rate[cond == "a"] *= 2.0 ** lfc
    bio = rng.gamma(1.0 / disp, disp, size=(2 * n, g))
    full = rng.poisson(rate * bio * lib[:, None]).astype(np.int64)
    samples = [f"{c}{i + 1}" for c in ("a", "b") for i in range(n)]
    genes = [f"g{j:05d}" for j in range(g)]
    meta = pd.DataFrame({"condition": cond}, index=pd.Index(samples, name="sample"))
    return Truth(full, is_de, lfc, samples, genes, meta)


def draw_reads(rng: np.random.Generator, remaining: np.ndarray, k: int) -> np.ndarray:
    """Draw ``k`` reads without replacement from one sample's remaining per-gene reads."""
    tot = int(remaining.sum())
    if k <= 0 or tot <= 0:
        return np.zeros_like(remaining)
    if k >= tot:
        return remaining.copy()
    return rng.multivariate_hypergeometric(remaining, k, method="marginals").astype(np.int64)


# --------------------------------------------------------------------------------------
# Loop emulation (scheduling and stopping re-implemented from focaloop/panexpr/loop.py)
# --------------------------------------------------------------------------------------

@dataclass
class LoopOutcome:
    de_pre: pd.DataFrame
    de_post: pd.DataFrame
    zoom_genes: list[str]
    iterations: int
    stop_reason: str
    frac_global: float
    frac_total: float
    zoom_frac: float
    n_exact_fits: int
    telemetry: list[dict] = field(default_factory=list)


class AdaptiveLoop:
    def __init__(self, truth: Truth, params: LoopParams, seed: int) -> None:
        self.t = truth
        self.p = params
        self.rng = np.random.default_rng(seed)
        self.total = truth.full.sum(axis=1).astype(np.int64)      # reads per library
        self.cum = np.zeros_like(truth.full)                      # streamed counts
        self.used = np.zeros(len(truth.samples), dtype=np.int64)  # streamed reads per library
        self.zero_avar = pd.DataFrame(0.0, index=truth.samples, columns=truth.genes)
        self.n_exact = 0
        self._disp_sf: tuple[pd.Series | None, pd.Series | None] = (None, None)

    # -- helpers mirroring loop.py ----------------------------------------------------
    def floor(self) -> int:
        if self.p.min_mapped_per_sample is not None:
            return max(0, int(self.p.min_mapped_per_sample))
        g = len(self.t.genes)
        if g < 500:
            return 0
        return min(15_000_000, max(1_500_000, 750 * g))

    def floors_met(self) -> bool:
        fl = self.floor()
        if fl <= 0:
            return True
        short = self.used < fl
        near_end = self.used >= 0.96 * self.total
        return not bool(np.any(short & ~near_end))

    def allocate(self, iteration: int, frac: float) -> np.ndarray:
        n_s = len(self.total)
        if iteration == 1:
            want = (self.total * frac).astype(np.int64)
        else:
            budget = float(np.sum((self.total * frac).astype(np.int64)))
            depth = self.used.astype(float)
            target = (depth.sum() + budget) / n_s
            s_want = np.maximum(target - depth, 0.25 * target)
            share = budget / n_s
            raw = budget * s_want / max(1.0, s_want.sum())
            want = np.minimum(4.0 * share, np.maximum(0.25 * share, raw)).astype(np.int64)
        rem = self.total - self.used
        want = np.minimum(want, rem)
        if iteration > 1:
            tail = rem - want
            snap = (want > 0) & (tail > 0) & (tail <= np.minimum(655, np.maximum(1, (0.02 * self.total).astype(np.int64))))
            want = np.where(snap, rem, want)
        return want

    def next_fraction(self, cur_frac: float, cum_pct: float) -> float:
        fl = self.floor()
        if fl < 1_000_000:
            return cur_frac * self.p.growth
        est_full = self.total.astype(float)
        need = np.minimum(1.0, (1.06 * fl) / np.maximum(1.0, est_full))
        min_est_full = float(est_full.min())
        min_cur = float(self.used.min())
        cur_cum = cum_pct / 100.0
        if min_est_full <= 1.20 * fl:
            if cur_cum < 0.35:
                return max(cur_frac * self.p.growth, 0.50 - cur_cum)
            return max(0.60, 1.02 - cur_cum)
        f_floor = float(need.max())
        if min_cur < 0.45 * fl:
            return max(0.005, min(0.50, max(cur_frac * 1.5, 0.55 * f_floor - cur_cum)))
        if min_cur < fl:
            return max(0.008, min(0.65, 1.06 * f_floor - cur_cum))
        return max(0.015, min(0.35, 0.55 * max(cur_cum, 0.02)))

    def counts_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.cum.astype(float), index=self.t.samples, columns=self.t.genes)

    def exact_de(self, iteration: int) -> pd.DataFrame:
        df, disp, sf = de_with_uncertainty(
            self.counts_frame(), self.zero_avar, self.t.meta, CONTRAST, DESIGN, None, None, None,
            iteration, self.p.expressed_reads, return_fit=True,
        )
        self._disp_sf = (disp, sf)
        self.n_exact += 1
        return df

    def solve(self, iteration: int, fast: bool) -> tuple[pd.DataFrame, bool]:
        use_fast = fast and len(self.t.genes) >= self.p.fast_de_min_groups
        if use_fast:
            self._disp_sf = (None, None)
            return fast_nb_mom_de(
                self.counts_frame(), self.zero_avar, self.t.meta, CONTRAST, DESIGN, None, None, None,
                iteration, self.p.expressed_reads,
            ), True
        return self.exact_de(iteration), False

    def conv_subset(self, df: pd.DataFrame) -> pd.DataFrame:
        min_r = max(float(self.p.expressed_reads), float(df["streamed_reads"].sum()) / 1_000_000.0)
        sub = df[(df["streamed_reads"] >= min_r) & df["log2fc"].notna()]
        if sub.empty:
            sub = df[(df["streamed_reads"] >= self.p.expressed_reads) & df["log2fc"].notna()]
        return sub

    # -- main loop ---------------------------------------------------------------------
    def run(self) -> LoopOutcome:
        p = self.p
        grand = float(self.total.sum())
        frac = p.initial_fraction
        prev_de: pd.DataFrame | None = None
        de: pd.DataFrame | None = None
        used_fast = False
        stop_reason = "max_iterations"
        telemetry: list[dict] = []
        it = 0
        for it in range(1, p.max_iterations + 1):
            alloc = self.allocate(it, frac)
            if int(alloc.sum()) <= 0:
                stop_reason = "archive_exhausted"
                it -= 1
                break
            for s in range(len(self.total)):
                inc = draw_reads(self.rng, self.t.full[s] - self.cum[s], int(alloc[s]))
                self.cum[s] += inc
                self.used[s] += int(inc.sum())
            de, used_fast = self.solve(it, fast=(p.fast_intermediate_de and it < p.max_iterations))
            pct = 100.0 * float(self.used.sum()) / max(1.0, grand)
            conv = self.conv_subset(de)
            med_tech = float(conv["tech_var_fraction"].median()) if len(conv) else 1.0
            med_delta = float("nan")
            if prev_de is not None:
                j = conv.set_index("group_id")[["log2fc"]].merge(
                    prev_de.set_index("group_id")[["log2fc", "streamed_reads"]],
                    left_index=True, right_index=True, how="inner", suffixes=("", "_prev"),
                )
                prev_min_r = max(float(p.expressed_reads), float(prev_de["streamed_reads"].sum()) / 1_000_000.0)
                j = j[j["streamed_reads"] >= prev_min_r]
                if len(j):
                    med_delta = float((j["log2fc"] - j["log2fc_prev"]).abs().median())
            converged = (
                it >= p.min_iterations
                and self.floors_met()
                and not np.isnan(med_delta)
                and med_delta < p.delta_lfc_stop
                and med_tech <= p.tech_var_stop
            )
            exhausted = pct >= 99.5 or bool(np.all(self.used >= self.total))
            reason = ""
            if exhausted:
                reason = "converged_at_exhaustion" if converged else "archive_exhausted"
            elif converged:
                reason = "converged_tech_var_below_bio_var"
            if reason and used_fast:
                de = self.exact_de(it)
                used_fast = False
                conv_ex = self.conv_subset(de)
                med_tech = float(conv_ex["tech_var_fraction"].median()) if len(conv_ex) else 1.0
                if converged and med_tech > p.tech_var_stop:
                    converged = False
                    if exhausted:
                        reason = "archive_exhausted"
                    elif it < p.max_iterations:
                        reason = ""
            telemetry.append({
                "iteration": it, "pct_archive": pct, "median_abs_delta_lfc": med_delta,
                "median_tech_var_fraction": med_tech, "stop_reason": reason,
            })
            prev_de = de
            if reason:
                stop_reason = reason
                break
            frac = self.next_fraction(frac, pct)
        assert de is not None
        if used_fast:
            de = self.exact_de(it)
        de_pre = de.copy()
        frac_global = float(self.used.sum()) / max(1.0, grand)

        # -- zoom ------------------------------------------------------------------------
        de_post = de_pre
        zoom_genes: list[str] = []
        zoom_frac = 0.0
        rem = self.total - self.used
        if p.zoom and bool(np.any(rem > 0)):
            n_groups = len(self.t.genes)
            use_sieve = p.abundant_sieve and n_groups >= 500 and p.zoom_extra_fraction <= 0.02
            if use_sieve:
                groups, _abundant = select_zoom_targets(
                    de_pre, padj_lo=p.zoom_padj[0], padj_hi=p.zoom_padj[1], low_reads_hi=p.sieve_low_reads_hi,
                )
                mean_mapped = float(self.used.mean())
                rem_slice = p.sieve_max_rem_fraction * max(0.0, 1.0 - frac_global)
                target = 28_000_000.0 if n_groups >= 20_000 else max(3_000_000.0, 2.0 * float(self.floor()))
                if mean_mapped > 0 and frac_global > 0:
                    needed = frac_global * max(0.35, (target - mean_mapped) / max(1.0, mean_mapped))
                    zoom_frac = max(p.zoom_extra_fraction, min(rem_slice, needed))
                else:
                    zoom_frac = max(p.zoom_extra_fraction, rem_slice)
            else:
                groups = select_borderline(de_pre, p.zoom_padj[0], p.zoom_padj[1], p.zoom_reads[0], p.zoom_reads[1])
                zoom_frac = p.zoom_extra_fraction
            if groups and zoom_frac > 0:
                gidx = np.array([self.t.genes.index(g) for g in groups]) if len(groups) < 50 else np.flatnonzero(
                    np.isin(np.array(self.t.genes), np.array(groups))
                )
                zoom_reads = np.minimum(rem, (self.total * zoom_frac).astype(np.int64))
                combined = self.cum.astype(float).copy()
                for s in range(len(self.total)):
                    inc = draw_reads(self.rng, self.t.full[s] - self.cum[s], int(zoom_reads[s]))
                    combined[s, gidx] += inc[gidx]
                depth_scale = pd.Series(
                    self.used / np.maximum(1, self.used + zoom_reads), index=self.t.samples, dtype=float,
                )
                counts_g = self.counts_frame()
                combined_df = pd.DataFrame(combined, index=self.t.samples, columns=self.t.genes)
                disp, sf = self._disp_sf
                de_post = refit_genes_with_depth_offsets(
                    de_pre, counts_g, self.t.meta, CONTRAST, list(groups), combined_df, depth_scale,
                    self.zero_avar, design=DESIGN, disp=disp, sf=sf,
                )
                zoom_genes = list(groups)
                frac_total = float(self.used.sum() + zoom_reads.sum()) / max(1.0, grand)
            else:
                frac_total = frac_global
                zoom_frac = 0.0
        else:
            frac_total = frac_global
        return LoopOutcome(
            de_pre, de_post, zoom_genes, it, stop_reason, frac_global, frac_total, zoom_frac, self.n_exact, telemetry,
        )


# --------------------------------------------------------------------------------------
# Reference arms and metrics
# --------------------------------------------------------------------------------------

def exact_de_on(truth: Truth, counts: np.ndarray) -> pd.DataFrame:
    cdf = pd.DataFrame(counts.astype(float), index=truth.samples, columns=truth.genes)
    avar = pd.DataFrame(0.0, index=truth.samples, columns=truth.genes)
    return de_with_uncertainty(cdf, avar, truth.meta, CONTRAST, DESIGN, None, None, None, 0, 20.0)


def naive_counts(truth: Truth, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros_like(truth.full)
    for s in range(truth.full.shape[0]):
        out[s] = draw_reads(rng, truth.full[s], int(truth.full[s].sum() * min(1.0, frac)))
    return out


def arm_metrics(de: pd.DataFrame, truth: Truth, subset: np.ndarray | None = None) -> dict:
    d = de.set_index("group_id").reindex(truth.genes)
    p = d["pvalue"].to_numpy(dtype=float)
    q = d["padj"].to_numpy(dtype=float)
    lfc = d["log2fc"].to_numpy(dtype=float)
    sel = np.ones(len(p), dtype=bool) if subset is None else subset
    null = sel & ~truth.is_de
    alt = sel & truth.is_de
    call = sel & (q < 0.05)
    has_p = ~np.isnan(p)
    n_calls = int(call.sum())
    n_false = int((call & ~truth.is_de).sum())
    n_true = int((call & truth.is_de).sum())
    wrong_sign = int((call & truth.is_de & (np.sign(lfc) != np.sign(truth.true_lfc))).sum())
    hist, _ = np.histogram(p[null & has_p], bins=P_BINS, range=(0.0, 1.0))
    return {
        "n_genes": int(sel.sum()),
        "n_null": int(null.sum()),
        "n_alt": int(alt.sum()),
        "n_null_with_p": int((null & has_p).sum()),
        "n_in_bh": int((sel & ~np.isnan(q)).sum()),
        "n_calls": n_calls,
        "n_false_calls": n_false,
        "n_true_calls": n_true,
        "n_wrong_sign_calls": wrong_sign,
        "fdp": (n_false / n_calls) if n_calls else 0.0,
        "tpr": (n_true / int(alt.sum())) if int(alt.sum()) else None,
        "null_p_lt_05": int((null & has_p & (p < 0.05)).sum()),
        "null_p_lt_01": int((null & has_p & (p < 0.01)).sum()),
        "null_p_hist": [int(x) for x in hist],
    }


def run_replicate(task: dict) -> dict:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    spec = SimSpec(**task["spec"])
    lp_kw = dict(task.get("loop", {}))
    if "zoom_padj" in lp_kw:
        lp_kw["zoom_padj"] = tuple(lp_kw["zoom_padj"])
    params = replace(LoopParams(), **lp_kw)
    truth = simulate(spec)
    loop = AdaptiveLoop(truth, params, seed=spec.seed + 1_000_003)
    out = loop.run()
    zmask = np.isin(np.array(truth.genes), np.array(out.zoom_genes)) if out.zoom_genes else np.zeros(len(truth.genes), bool)
    rec: dict = {
        "label": task["label"],
        "spec": asdict(spec),
        "loop": lp_kw,
        "iterations": out.iterations,
        "stop_reason": out.stop_reason,
        "frac_global": out.frac_global,
        "frac_total": out.frac_total,
        "zoom_frac": out.zoom_frac,
        "n_zoom_genes": len(out.zoom_genes),
        "n_exact_fits": out.n_exact_fits,
        "telemetry": out.telemetry,
        "arms": {
            "adaptive_zoom": arm_metrics(out.de_post, truth),
            "adaptive_nozoom": arm_metrics(out.de_pre, truth),
        },
        "zoomed_subset": {
            "post_zoom": arm_metrics(out.de_post, truth, zmask),
            "pre_zoom": arm_metrics(out.de_pre, truth, zmask),
        },
    }
    if task.get("reference_arms", True):
        de_full = exact_de_on(truth, truth.full)
        de_naive = exact_de_on(truth, naive_counts(truth, out.frac_total, spec.seed + 2_000_003))
        rec["arms"]["full"] = arm_metrics(de_full, truth)
        rec["arms"]["naive"] = arm_metrics(de_naive, truth)
        rec["zoomed_subset"]["full"] = arm_metrics(de_full, truth, zmask)
        rec["zoomed_subset"]["naive"] = arm_metrics(de_naive, truth, zmask)
    rec["wall_seconds"] = time.time() - t0
    return rec


# --------------------------------------------------------------------------------------
# Task grids and driver
# --------------------------------------------------------------------------------------

def main_grid(reps: int, n_genes: int) -> list[dict]:
    tasks = []
    for n in (3, 6):
        for disp0 in (0.02, 0.10):
            for frac_de, kind in ((0.0, "null"), (0.10, "spike")):
                for r in range(reps):
                    spec = SimSpec(n_genes=n_genes, n_per_arm=n, disp0=disp0, frac_de=frac_de,
                                   seed=10_000 * n + int(1000 * disp0) * 100 + (50_000 if frac_de else 0) + r)
                    tasks.append({"label": f"main|{kind}|n{n}|disp{disp0}", "spec": asdict(spec), "loop": {}})
    return tasks


SWEEP = {
    "floor_off": {"min_mapped_per_sample": 0},
    "floor_off_delta0.10": {"min_mapped_per_sample": 0, "delta_lfc_stop": 0.10},
    "floor_off_tech0.50": {"min_mapped_per_sample": 0, "tech_var_stop": 0.50},
    "floor_off_delta0.20_tech0.50": {"min_mapped_per_sample": 0, "delta_lfc_stop": 0.20, "tech_var_stop": 0.50},
    "zoom_window_wide": {"zoom_padj": [1e-4, 0.5]},
    "floor_off_zoom_window_wide": {"min_mapped_per_sample": 0, "zoom_padj": [1e-4, 0.5]},
    "legacy_borderline_zoom": {"abundant_sieve": False},
}


def sweep_grid(reps: int, n_genes: int) -> list[dict]:
    """Threshold sensitivity on the hardest main cell (n=3, low dispersion); seeds match the main grid."""
    tasks = []
    n, disp0 = 3, 0.02
    for name, lp in SWEEP.items():
        kinds = [(0.10, "spike")]
        if name in ("floor_off", "floor_off_delta0.20_tech0.50"):
            kinds.append((0.0, "null"))
        for frac_de, kind in kinds:
            for r in range(reps):
                spec = SimSpec(n_genes=n_genes, n_per_arm=n, disp0=disp0, frac_de=frac_de,
                               seed=10_000 * n + int(1000 * disp0) * 100 + (50_000 if frac_de else 0) + r)
                tasks.append({"label": f"sweep:{name}|{kind}|n{n}|disp{disp0}", "spec": asdict(spec), "loop": lp})
    return tasks


def summarize(records: list[dict]) -> dict:
    by: dict[str, list[dict]] = {}
    for r in records:
        by.setdefault(r["label"], []).append(r)
    out: dict[str, dict] = {}
    for label, rs in sorted(by.items()):
        cell: dict = {
            "replicates": len(rs),
            "mean_iterations": float(np.mean([r["iterations"] for r in rs])),
            "mean_frac_global": float(np.mean([r["frac_global"] for r in rs])),
            "mean_frac_total": float(np.mean([r["frac_total"] for r in rs])),
            "mean_zoom_genes": float(np.mean([r["n_zoom_genes"] for r in rs])),
            "stop_reasons": {k: int(v) for k, v in pd.Series([r["stop_reason"] for r in rs]).value_counts().items()},
            "arms": {},
            "zoomed_subset": {},
        }
        for block in ("arms", "zoomed_subset"):
            names = sorted({a for r in rs for a in r[block]})
            for a in names:
                ms = [r[block][a] for r in rs if a in r[block]]
                n_null_p = sum(m["n_null_with_p"] for m in ms)
                calls = np.array([m["n_calls"] for m in ms], dtype=float)
                false = np.array([m["n_false_calls"] for m in ms], dtype=float)
                fdp = np.array([m["fdp"] for m in ms], dtype=float)
                tprs = [m["tpr"] for m in ms if m["tpr"] is not None]
                hist = np.sum([m["null_p_hist"] for m in ms], axis=0)
                cell[block][a] = {
                    "replicates": len(ms),
                    "null_genes_with_p": int(n_null_p),
                    "null_frac_p_lt_05": (sum(m["null_p_lt_05"] for m in ms) / n_null_p) if n_null_p else None,
                    "null_frac_p_lt_01": (sum(m["null_p_lt_01"] for m in ms) / n_null_p) if n_null_p else None,
                    "mean_calls": float(calls.mean()),
                    "mean_false_calls": float(false.mean()),
                    "max_false_calls": int(false.max()),
                    "frac_reps_with_false_call": float((false > 0).mean()),
                    "fdr_mean_fdp": float(fdp.mean()),
                    "fdr_se": float(fdp.std(ddof=1) / math.sqrt(len(fdp))) if len(fdp) > 1 else None,
                    "fdr_pooled": float(false.sum() / calls.sum()) if calls.sum() else 0.0,
                    "mean_tpr": float(np.mean(tprs)) if tprs else None,
                    "wrong_sign_calls": int(sum(m["n_wrong_sign_calls"] for m in ms)),
                    "null_p_hist": [int(x) for x in hist],
                }
        out[label] = cell
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", choices=["main", "sweep", "both"], default="both")
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--sweep-reps", type=int, default=16)
    ap.add_argument("--n-genes", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--resume", action="store_true", help="skip tasks already present in the JSONL log")
    args = ap.parse_args()

    tasks: list[dict] = []
    if args.grid in ("main", "both"):
        tasks += main_grid(args.reps, args.n_genes)
    if args.grid in ("sweep", "both"):
        tasks += sweep_grid(args.sweep_reps, args.n_genes)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = args.out_dir / "replicates.jsonl"
    records: list[dict] = []
    if args.resume and log.exists():
        records = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        done = {(r["label"], r["spec"]["seed"]) for r in records}
        tasks = [t for t in tasks if (t["label"], t["spec"]["seed"]) not in done]
    elif log.exists():
        log.unlink()
    print(f"{len(tasks)} replicate tasks on {args.workers} workers", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, log.open("a") as fh:
        for i, rec in enumerate(pool.imap_unordered(run_replicate, tasks), 1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            records.append(rec)
            if i % 8 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done, {time.time() - t0:.0f}s elapsed", flush=True)
    summary = {
        "description": "Count-level calibration of ExpressionLoop early stopping and borderline zoom",
        "n_genes": args.n_genes,
        "alpha": 0.05,
        "p_hist_bins": P_BINS,
        "cells": summarize(records),
    }
    (args.out_dir / "adaptive_sampling_calibration.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {args.out_dir / 'adaptive_sampling_calibration.json'}")


if __name__ == "__main__":
    main()
