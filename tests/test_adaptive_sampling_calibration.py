"""Reduced count-level calibration checks for ExpressionLoop early stopping and borderline zoom.

The full grid lives in ``benchmarks/simulation/sim_adaptive_sampling.py``; these tests run a
few small simulated cohorts so a regression in the stop rule, zoom selection or per-gene
refit that inflates false discoveries is caught in CI.
"""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pydeseq2")

SIM_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "simulation"
sys.path.insert(0, str(SIM_DIR))

import sim_adaptive_sampling as sim  # noqa: E402

N_GENES = 800
SEEDS = (11, 12, 13)


def _spec(seed: int, frac_de: float) -> dict:
    return asdict(sim.SimSpec(n_genes=N_GENES, n_per_arm=3, disp0=0.05, lib_mean=12e6, frac_de=frac_de, seed=seed))


@pytest.fixture(scope="module")
def null_runs() -> list[dict]:
    return [sim.run_replicate({"label": "null", "spec": _spec(s, 0.0), "loop": {}}) for s in SEEDS]


@pytest.fixture(scope="module")
def spike_runs() -> list[dict]:
    return [sim.run_replicate({"label": "spike", "spec": _spec(s, 0.10), "loop": {}}) for s in SEEDS]


def test_prefix_draws_are_nested_and_exhaust_the_library() -> None:
    rng = np.random.default_rng(0)
    full = rng.poisson(50.0, 200).astype(np.int64)
    cum = np.zeros_like(full)
    for k in (100, 1000, 3000):
        inc = sim.draw_reads(rng, full - cum, k)
        assert int(inc.sum()) == k
        cum += inc
        assert np.all(cum <= full)
    cum += sim.draw_reads(rng, full - cum, 10 ** 9)
    assert np.array_equal(cum, full)


def test_loop_stops_early_only_after_depth_floor_and_stability(null_runs: list[dict]) -> None:
    for r in null_runs:
        assert r["stop_reason"] == "converged_tech_var_below_bio_var"
        assert r["iterations"] >= 2
        assert r["frac_global"] < 0.9
        assert r["frac_total"] <= 1.0
        last = r["telemetry"][-1]
        assert last["median_abs_delta_lfc"] < 0.05
        assert last["median_tech_var_fraction"] <= 0.25


def test_null_cohorts_yield_no_excess_false_calls(null_runs: list[dict]) -> None:
    adaptive = sum(r["arms"]["adaptive_zoom"]["n_false_calls"] for r in null_runs)
    full = sum(r["arms"]["full"]["n_false_calls"] for r in null_runs)
    assert adaptive <= full + 2
    n_p = sum(r["arms"]["adaptive_zoom"]["n_null_with_p"] for r in null_runs)
    lt05 = sum(r["arms"]["adaptive_zoom"]["null_p_lt_05"] for r in null_runs)
    assert lt05 / n_p < 0.075


def test_zoom_does_not_add_false_calls_among_zoomed_null_genes(null_runs: list[dict], spike_runs: list[dict]) -> None:
    for r in null_runs + spike_runs:
        post = r["zoomed_subset"]["post_zoom"]["n_false_calls"]
        full = r["zoomed_subset"]["full"]["n_false_calls"]
        pre = r["zoomed_subset"]["pre_zoom"]["n_false_calls"]
        assert post <= max(pre, full) + 3


def test_spiked_cohorts_keep_fdr_and_most_of_full_depth_power(spike_runs: list[dict]) -> None:
    fdp = np.mean([r["arms"]["adaptive_zoom"]["fdp"] for r in spike_runs])
    fdp_full = np.mean([r["arms"]["full"]["fdp"] for r in spike_runs])
    assert fdp <= max(0.10, fdp_full + 0.03)
    tpr = np.mean([r["arms"]["adaptive_zoom"]["tpr"] for r in spike_runs])
    tpr_full = np.mean([r["arms"]["full"]["tpr"] for r in spike_runs])
    assert tpr >= 0.85 * tpr_full
    assert sum(r["arms"]["adaptive_zoom"]["n_wrong_sign_calls"] for r in spike_runs) == 0
