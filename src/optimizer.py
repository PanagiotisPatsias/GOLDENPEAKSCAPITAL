from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class BaseloadResult:
    solar_fraction: float
    wind_fraction: float
    solar_capacity_mw: float
    wind_capacity_mw: float
    total_capacity_mw: float
    baseload_mw: float
    total_production_mwh: float
    curtailed_mwh: float
    curtailment_pct: float
    delivered_mwh: float
    capacity_factor: float
    baseload_capacity_factor: float
    cv_combined: float
    # fraction of perfect baseload actually delivered (1.0 = constant output)
    delivery_ratio: float
    hours_above_baseload_pct: float


@dataclass(frozen=True)
class CorrelationAnalysis:
    pearson_r: float
    pearson_p: float
    spearman_r: float
    spearman_p: float
    n_observations: int

    @property
    def is_significant(self) -> bool:
        return self.pearson_p < 0.01


def find_baseload_at_curtailment(
    combined: np.ndarray,
    max_curtailment_pct: float,
) -> float:
    """
    binary search for the baseload level that uses exactly the allowed curtailment budget.

    curtailment = energy produced above the baseload level (clipped/wasted).
    lower baseload → more energy above it → more curtailment.
    higher baseload → less energy above it → less curtailment.

    we want the LOWEST baseload where curtailment still satisfies the constraint,
    because that baseload level represents the maximum flat output we can commit to
    while staying within the waste budget.
    """
    total = combined.sum()
    if total == 0:
        return 0.0

    lo, hi = 0.0, float(combined.max())
    for _ in range(200):
        mid = (lo + hi) / 2.0
        curtailed = np.sum(np.maximum(combined - mid, 0.0))
        if curtailed / total > max_curtailment_pct:
            lo = mid
        else:
            hi = mid
    return lo


def evaluate_mix(
    solar_per_mw: np.ndarray,
    wind_per_mw: np.ndarray,
    solar_mw: float,
    wind_mw: float,
    max_curtailment_pct: float = 0.10,
) -> BaseloadResult:
    n = min(len(solar_per_mw), len(wind_per_mw))
    combined = solar_mw * solar_per_mw[:n] + wind_mw * wind_per_mw[:n]

    total_cap = solar_mw + wind_mw
    total_prod = float(combined.sum())
    mean_output = float(combined.mean())

    bl = find_baseload_at_curtailment(combined, max_curtailment_pct)
    curtailed = float(np.sum(np.maximum(combined - bl, 0.0)))
    delivered = total_prod - curtailed

    perfect_bl = bl * n
    delivery_ratio = delivered / perfect_bl if perfect_bl > 0 else 0.0

    cv = float(np.std(combined) / mean_output) if mean_output > 0 else float("inf")
    hrs_above = float(np.sum(combined >= bl) / n * 100)

    return BaseloadResult(
        solar_fraction=solar_mw / total_cap if total_cap > 0 else 0,
        wind_fraction=wind_mw / total_cap if total_cap > 0 else 0,
        solar_capacity_mw=solar_mw,
        wind_capacity_mw=wind_mw,
        total_capacity_mw=total_cap,
        baseload_mw=bl,
        total_production_mwh=total_prod,
        curtailed_mwh=curtailed,
        curtailment_pct=curtailed / total_prod * 100 if total_prod > 0 else 0,
        delivered_mwh=delivered,
        capacity_factor=mean_output / total_cap if total_cap > 0 else 0,
        baseload_capacity_factor=bl / total_cap if total_cap > 0 else 0,
        cv_combined=cv,
        delivery_ratio=delivery_ratio,
        hours_above_baseload_pct=hrs_above,
    )


def sweep_ratios(
    solar_per_mw: np.ndarray,
    wind_per_mw: np.ndarray,
    total_capacity_mw: float,
    max_curtailment_pct: float = 0.10,
    steps: int = 201,
) -> list[BaseloadResult]:
    results = []
    for i in range(steps):
        frac = i / (steps - 1)
        s_mw = total_capacity_mw * frac
        w_mw = total_capacity_mw * (1.0 - frac)
        results.append(evaluate_mix(
            solar_per_mw, wind_per_mw, s_mw, w_mw, max_curtailment_pct
        ))
    return results


def compute_correlation(
    solar_per_mw: np.ndarray,
    wind_per_mw: np.ndarray,
) -> CorrelationAnalysis:
    n = min(len(solar_per_mw), len(wind_per_mw))
    pr, pp = stats.pearsonr(solar_per_mw[:n], wind_per_mw[:n])
    sr, sp = stats.spearmanr(solar_per_mw[:n], wind_per_mw[:n])
    return CorrelationAnalysis(
        pearson_r=pr, pearson_p=pp,
        spearman_r=sr, spearman_p=sp,
        n_observations=n,
    )
