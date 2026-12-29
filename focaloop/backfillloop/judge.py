"""Good-Turing UCB wave stopping judge for adaptive RNA-seq Dark Exome backfilling."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class WaveEvaluation:
    stop: bool
    reason: str
    pass_waves: int
    probed_runs: int
    cumulative_patched_genes: int
    cumulative_net_gain_nt: int
    delta_new_genes: int
    delta_net_gain_nt: int
    singleton_genes: int
    total_gene_wave_obs: int
    good_turing_p0: float
    good_turing_ucb: float
    novel_genes_per_10mb: float
    rel_nt_gain: float
    low_yield_streak: int


def _compute_good_turing(gene_wave_counts: dict[str, int]) -> tuple[int, int, float, float]:
    tot_obs = sum(gene_wave_counts.values())
    f1 = sum(1 for c in gene_wave_counts.values() if c == 1)
    if tot_obs <= 0:
        return 0, 0, 1.0, 1.0
    p0 = max(0.0, min(1.0, f1 / float(tot_obs)))
    ucb = max(0.0, min(1.0, (f1 + 1.96 * math.sqrt(f1 + 1.0)) / float(tot_obs)))
    return f1, tot_obs, p0, ucb


class GoodTuringBackfillJudge:
    """Stops streaming early once marginal Dark Exome recovery saturates, or expands past K=5."""

    def __init__(
        self,
        min_pass_waves: int = 3,
        max_pass_waves: int = 8,
        max_probe_runs: int = 16,
        gt_ucb_floor: float = 0.05,
        novel_genes_per_10mb_floor: float = 1.5,
        rel_nt_gain_floor: float = 0.01,
        patience: int = 2,
        adaptive_stop: bool = True,
    ) -> None:
        self.min_pass_waves = max(1, int(min_pass_waves))
        self.max_pass_waves = max(self.min_pass_waves, int(max_pass_waves))
        self.max_probe_runs = max(self.max_pass_waves, int(max_probe_runs))
        self.gt_ucb_floor = float(gt_ucb_floor)
        self.novel_genes_per_10mb_floor = float(novel_genes_per_10mb_floor)
        self.rel_nt_gain_floor = float(rel_nt_gain_floor)
        self.patience = max(1, int(patience))
        self.adaptive_stop = bool(adaptive_stop)

        self.pass_waves = 0
        self.probed_runs = 0
        self.low_yield_streak = 0
        self._gene_wave_counts: dict[str, int] = {}
        self._cumulative_gain_nt = 0

    def record_non_pass(self, remaining_candidates: int) -> WaveEvaluation:
        self.probed_runs += 1
        f1, tot_obs, p0, ucb = _compute_good_turing(self._gene_wave_counts)

        stop = False
        reason = "continue"
        if self.probed_runs >= self.max_probe_runs:
            stop = True
            reason = "max_probe_runs"
        elif remaining_candidates <= 0:
            stop = True
            reason = "pool_exhausted"

        return WaveEvaluation(
            stop=stop,
            reason=reason,
            pass_waves=self.pass_waves,
            probed_runs=self.probed_runs,
            cumulative_patched_genes=len(self._gene_wave_counts),
            cumulative_net_gain_nt=self._cumulative_gain_nt,
            delta_new_genes=0,
            delta_net_gain_nt=0,
            singleton_genes=f1,
            total_gene_wave_obs=tot_obs,
            good_turing_p0=round(p0, 5),
            good_turing_ucb=round(ucb, 5),
            novel_genes_per_10mb=0.0,
            rel_nt_gain=0.0,
            low_yield_streak=self.low_yield_streak,
        )

    def record_pass_wave(
        self,
        wave_accepted_genes: set[str],
        delta_new_genes: int,
        delta_net_gain_nt: int,
        wave_compressed_bytes: int,
        remaining_candidates: int,
        unsettled_targets: int = 1,
        uncovered_frameshifts: int = 0,
    ) -> WaveEvaluation:
        self.probed_runs += 1
        self.pass_waves += 1
        for gid in wave_accepted_genes:
            self._gene_wave_counts[gid] = self._gene_wave_counts.get(gid, 0) + 1
        self._cumulative_gain_nt += max(0, int(delta_net_gain_nt))

        f1, tot_obs, p0, ucb = _compute_good_turing(self._gene_wave_counts)

        wave_mb = max(0.1, float(wave_compressed_bytes) / 1e6)
        slope_10mb = float(delta_new_genes) / (wave_mb / 10.0)
        rel_gain = float(delta_net_gain_nt) / float(max(1, self._cumulative_gain_nt))

        if (
            self.pass_waves >= self.min_pass_waves
            and slope_10mb < self.novel_genes_per_10mb_floor
            and (ucb < self.gt_ucb_floor or rel_gain < self.rel_nt_gain_floor)
        ):
            self.low_yield_streak += 1
        else:
            self.low_yield_streak = 0

        stop = False
        reason = "continue"
        if (
            self.adaptive_stop
            and self.pass_waves >= self.min_pass_waves
            and unsettled_targets <= 0
            and uncovered_frameshifts <= 0
        ):
            stop = True
            reason = "all_targets_settled"
        elif (
            self.adaptive_stop
            and self.pass_waves >= self.min_pass_waves
            and self.low_yield_streak >= self.patience
        ):
            stop = True
            reason = "converged_good_turing" if len(self._gene_wave_counts) > 0 else "no_patches_plateau"
        elif self.pass_waves >= self.max_pass_waves:
            stop = True
            reason = "max_pass_waves"
        elif self.probed_runs >= self.max_probe_runs:
            stop = True
            reason = "max_probe_runs"
        elif remaining_candidates <= 0:
            stop = True
            reason = "pool_exhausted"

        return WaveEvaluation(
            stop=stop,
            reason=reason,
            pass_waves=self.pass_waves,
            probed_runs=self.probed_runs,
            cumulative_patched_genes=len(self._gene_wave_counts),
            cumulative_net_gain_nt=self._cumulative_gain_nt,
            delta_new_genes=int(delta_new_genes),
            delta_net_gain_nt=int(delta_net_gain_nt),
            singleton_genes=f1,
            total_gene_wave_obs=tot_obs,
            good_turing_p0=round(p0, 5),
            good_turing_ucb=round(ucb, 5),
            novel_genes_per_10mb=round(slope_10mb, 4),
            rel_nt_gain=round(rel_gain, 5),
            low_yield_streak=self.low_yield_streak,
        )
