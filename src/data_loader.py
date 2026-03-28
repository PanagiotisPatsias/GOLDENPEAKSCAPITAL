from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AssetProfile:
    """normalized hourly generation profile for a single asset type."""
    name: str
    capacity_mw: float
    hourly_mwh: np.ndarray
    timestamps: pd.DatetimeIndex

    @property
    def capacity_factor(self) -> float:
        return self.hourly_mwh.mean() / self.capacity_mw

    @property
    def total_energy_mwh(self) -> float:
        return float(self.hourly_mwh.sum())

    def per_mw_profile(self) -> np.ndarray:
        """production per mw of installed capacity — enables ratio-based scaling."""
        return self.hourly_mwh / self.capacity_mw


def load_solar(path: str | Path) -> AssetProfile:
    df = pd.read_csv(path, skiprows=2)
    df.columns = ["timestamp", "production_kwh"]
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%d/%m/%Y %H:%M")

    production_mwh = df["production_kwh"].values / 1000.0
    production_mwh = np.clip(production_mwh, 0.0, None)

    return AssetProfile(
        name="solar",
        capacity_mw=10.0,
        hourly_mwh=production_mwh,
        timestamps=pd.DatetimeIndex(df["timestamp"]),
    )


def load_wind(path: str | Path) -> AssetProfile:
    df = pd.read_excel(path, skiprows=2)
    capacity_mw = 48.3
    dates = pd.to_datetime(df.iloc[:, 0])
    hourly_cols = df.iloc[:, 1:25]

    # unpivot: each row (day) x 24 hour-columns -> long format
    records = []
    for i, date in enumerate(dates):
        for hour_idx in range(24):
            val = hourly_cols.iloc[i, hour_idx]
            ts = date + pd.Timedelta(hours=hour_idx)
            mwh = float(val) if pd.notna(val) else np.nan
            records.append((ts, mwh))

    result = pd.DataFrame(records, columns=["timestamp", "production_mwh"])
    result["production_mwh"] = result["production_mwh"].interpolate(method="linear")
    result["production_mwh"] = result["production_mwh"].clip(lower=0.0)

    return AssetProfile(
        name="wind",
        capacity_mw=capacity_mw,
        hourly_mwh=result["production_mwh"].values,
        timestamps=pd.DatetimeIndex(result["timestamp"]),
    )
