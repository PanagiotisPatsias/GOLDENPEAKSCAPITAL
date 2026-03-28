import numpy as np
import pytest

from src.optimizer import (
    find_baseload_at_curtailment,
    evaluate_mix,
    sweep_ratios,
    compute_correlation,
)


class TestFindBaseloadAtCurtailment:
    """binary search must converge to the correct baseload level."""

    def test_constant_profile_with_zero_curtailment(self):
        # perfectly flat production with 0% budget — baseload = that constant
        combined = np.full(100, 20.0)
        bl = find_baseload_at_curtailment(combined, 0.0)
        assert bl == pytest.approx(20.0, abs=0.01)

    def test_zero_curtailment_returns_max(self):
        combined = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        bl = find_baseload_at_curtailment(combined, 0.0)
        assert bl == pytest.approx(50.0, abs=0.01)

    def test_full_curtailment_returns_zero(self):
        combined = np.array([10.0, 20.0, 30.0])
        bl = find_baseload_at_curtailment(combined, 1.0)
        assert bl == pytest.approx(0.0, abs=0.01)

    def test_curtailment_respects_budget(self):
        np.random.seed(42)
        combined = np.random.uniform(0, 50, size=8760)
        bl = find_baseload_at_curtailment(combined, 0.10)
        curtailed = np.sum(np.maximum(combined - bl, 0.0))
        assert curtailed / combined.sum() == pytest.approx(0.10, abs=0.001)

    def test_zero_production_returns_zero(self):
        combined = np.zeros(100)
        bl = find_baseload_at_curtailment(combined, 0.10)
        assert bl == 0.0


class TestEvaluateMix:
    """evaluate_mix must return consistent metrics."""

    def setup_method(self):
        np.random.seed(42)
        self.solar = np.random.uniform(0, 0.5, size=8760)
        self.wind = np.random.uniform(0, 0.8, size=8760)

    def test_curtailment_within_budget(self):
        r = evaluate_mix(self.solar, self.wind, 30.0, 30.0, 0.10)
        assert r.curtailment_pct <= 10.01

    def test_delivered_plus_curtailed_equals_total(self):
        r = evaluate_mix(self.solar, self.wind, 30.0, 30.0, 0.10)
        assert r.delivered_mwh + r.curtailed_mwh == pytest.approx(
            r.total_production_mwh, rel=1e-6
        )

    def test_fractions_sum_to_one(self):
        r = evaluate_mix(self.solar, self.wind, 20.0, 40.0, 0.10)
        assert r.solar_fraction + r.wind_fraction == pytest.approx(1.0)

    def test_capacity_factor_range(self):
        r = evaluate_mix(self.solar, self.wind, 30.0, 30.0, 0.10)
        assert 0.0 < r.capacity_factor < 1.0

    def test_delivery_ratio_range(self):
        r = evaluate_mix(self.solar, self.wind, 30.0, 30.0, 0.10)
        assert 0.0 < r.delivery_ratio <= 1.0

    def test_hours_above_baseload_range(self):
        r = evaluate_mix(self.solar, self.wind, 30.0, 30.0, 0.10)
        assert 0.0 <= r.hours_above_baseload_pct <= 100.0


class TestSweepRatios:
    """sweep must cover full range and find a valid optimum."""

    def setup_method(self):
        np.random.seed(42)
        self.solar = np.random.uniform(0, 0.5, size=8760)
        self.wind = np.random.uniform(0, 0.8, size=8760)

    def test_returns_correct_number_of_results(self):
        results = sweep_ratios(self.solar, self.wind, 60.0, steps=201)
        assert len(results) == 201

    def test_first_is_zero_solar(self):
        results = sweep_ratios(self.solar, self.wind, 60.0, steps=201)
        assert results[0].solar_fraction == pytest.approx(0.0, abs=0.01)

    def test_last_is_full_solar(self):
        results = sweep_ratios(self.solar, self.wind, 60.0, steps=201)
        assert results[-1].solar_fraction == pytest.approx(1.0, abs=0.01)

    def test_total_capacity_constant(self):
        results = sweep_ratios(self.solar, self.wind, 60.0, steps=11)
        for r in results:
            assert r.total_capacity_mw == pytest.approx(60.0, abs=0.01)


class TestCorrelation:
    """correlation analysis must detect known relationships."""

    def test_anticorrelated_signals(self):
        x = np.linspace(0, 1, 1000)
        corr = compute_correlation(x, 1 - x)
        assert corr.pearson_r < -0.9
        assert corr.is_significant

    def test_uncorrelated_signals(self):
        np.random.seed(42)
        x = np.random.uniform(0, 1, 10000)
        y = np.random.uniform(0, 1, 10000)
        corr = compute_correlation(x, y)
        assert abs(corr.pearson_r) < 0.05
