import numpy as np
import pytest

from src.data_loader import load_solar, load_wind


class TestLoadSolar:
    """solar loader must clean and normalize correctly."""

    def setup_method(self):
        self.solar = load_solar("Solar.CSV")

    def test_capacity(self):
        assert self.solar.capacity_mw == 10.0

    def test_hours_count(self):
        assert len(self.solar.hourly_mwh) == 8760

    def test_no_negative_values(self):
        assert np.all(self.solar.hourly_mwh >= 0.0)

    def test_capacity_factor_range(self):
        assert 0.05 < self.solar.capacity_factor < 0.30

    def test_per_mw_profile_range(self):
        pm = self.solar.per_mw_profile()
        assert np.all(pm >= 0.0)
        assert pm.max() <= 1.1  # allow small margin above 1.0


class TestLoadWind:
    """wind loader must unpivot, interpolate, and normalize correctly."""

    def setup_method(self):
        self.wind = load_wind("Wind.xlsx")

    def test_capacity(self):
        assert self.wind.capacity_mw == 48.3

    def test_hours_count(self):
        # 3 years of hourly data
        assert len(self.wind.hourly_mwh) >= 26000

    def test_no_nan_values(self):
        assert not np.any(np.isnan(self.wind.hourly_mwh))

    def test_no_negative_values(self):
        assert np.all(self.wind.hourly_mwh >= 0.0)

    def test_capacity_factor_range(self):
        assert 0.20 < self.wind.capacity_factor < 0.50

    def test_timestamps_match_data_length(self):
        assert len(self.wind.timestamps) == len(self.wind.hourly_mwh)
