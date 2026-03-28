from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.optimizer import evaluate_mix, find_baseload_at_curtailment


@dataclass(frozen=True)
class YearlyResult:
    year: int
    baseload_mw: float
    curtailment_pct: float
    capacity_factor: float
    cv: float
    delivery_ratio: float


@dataclass(frozen=True)
class StabilityReport:
    yearly: list[YearlyResult]
    mean: float
    std: float
    ci_lower: float
    ci_upper: float
    is_stable: bool

    @property
    def cv(self) -> float:
        return self.std / self.mean if self.mean > 0 else float("inf")


@dataclass(frozen=True)
class SeasonalPattern:
    season: str
    solar_cf: float
    wind_cf: float
    combined_cf: float
    correlation: float


def yearly_stability(
    solar_per_mw: np.ndarray,
    wind_per_mw: np.ndarray,
    wind_timestamps: pd.DatetimeIndex,
    solar_mw: float,
    wind_mw: float,
    max_curtailment: float = 0.10,
) -> StabilityReport:
    """tests baseload consistency using each wind year as a natural replicate."""
    n_solar = len(solar_per_mw)

    wind_df = pd.DataFrame({
        "ts": wind_timestamps[:len(wind_per_mw)],
        "val": wind_per_mw[:len(wind_timestamps)],
    })
    wind_df["year"] = wind_df["ts"].dt.year

    results = []
    for year, grp in wind_df.groupby("year"):
        w_year = grp["val"].values
        n = min(n_solar, len(w_year))

        r = evaluate_mix(solar_per_mw[:n], w_year[:n], solar_mw, wind_mw, max_curtailment)
        results.append(YearlyResult(
            year=int(year),
            baseload_mw=r.baseload_mw,
            curtailment_pct=r.curtailment_pct,
            capacity_factor=r.capacity_factor,
            cv=r.cv_combined,
            delivery_ratio=r.delivery_ratio,
        ))

    bl_vals = [r.baseload_mw for r in results]
    mean_bl = float(np.mean(bl_vals))
    std_bl = float(np.std(bl_vals, ddof=1)) if len(bl_vals) > 1 else 0.0

    n_years = len(bl_vals)
    if n_years > 1:
        t_crit = stats.t.ppf(0.975, df=n_years - 1)
        margin = t_crit * std_bl / np.sqrt(n_years)
    else:
        margin = 0.0

    return StabilityReport(
        yearly=results,
        mean=mean_bl,
        std=std_bl,
        ci_lower=mean_bl - margin,
        ci_upper=mean_bl + margin,
        is_stable=(std_bl / mean_bl < 0.10) if mean_bl > 0 else False,
    )


def seasonal_patterns(
    solar_per_mw: np.ndarray,
    wind_per_mw: np.ndarray,
    timestamps: pd.DatetimeIndex,
    solar_mw: float,
    wind_mw: float,
) -> list[SeasonalPattern]:
    n = min(len(solar_per_mw), len(wind_per_mw), len(timestamps))
    total_cap = solar_mw + wind_mw

    df = pd.DataFrame({
        "month": timestamps[:n].month,
        "solar": solar_per_mw[:n],
        "wind": wind_per_mw[:n],
    })

    season_map = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }
    df["season"] = df["month"].map(season_map)

    patterns = []
    for season in ["Winter", "Spring", "Summer", "Autumn"]:
        sub = df[df["season"] == season]
        if len(sub) < 10:
            continue

        combined = sub["solar"] * solar_mw + sub["wind"] * wind_mw
        corr, _ = stats.pearsonr(sub["solar"], sub["wind"])

        patterns.append(SeasonalPattern(
            season=season,
            solar_cf=float(sub["solar"].mean()),
            wind_cf=float(sub["wind"].mean()),
            combined_cf=float(combined.mean()) / total_cap,
            correlation=float(corr),
        ))
    return patterns


def curtailment_sensitivity(
    solar_per_mw: np.ndarray,
    wind_per_mw: np.ndarray,
    solar_mw: float,
    wind_mw: float,
    levels: list[float] | None = None,
) -> list[dict]:
    if levels is None:
        levels = [0.03, 0.05, 0.07, 0.10, 0.12, 0.15, 0.20]

    results = []
    for lv in levels:
        r = evaluate_mix(solar_per_mw, wind_per_mw, solar_mw, wind_mw, lv)
        results.append({
            "max_curtailment_pct": lv * 100,
            "baseload_mw": r.baseload_mw,
            "actual_curtailment_pct": r.curtailment_pct,
            "delivered_mwh": r.delivered_mwh,
            "delivery_ratio": r.delivery_ratio,
        })
    return results
