"""Tests for demand_forecaster module."""

import math
import pytest
from chamber_capacity.demand_forecaster import DemandForecaster, DemandRecord


def _make_history(n=100):
    """Generate synthetic weekly-pattern history."""
    records = []
    for i in range(n):
        t = i * 4  # every 4 hours
        # base + weekly pattern + noise
        base = 50 + 0.01 * t  # slight upward trend
        weekly = 10 * math.sin(2 * math.pi * t / (7 * 24))
        records.append(DemandRecord(timestamp_hours=t, gpu_hours_used=max(0, base + weekly)))
    return records


def test_fit_and_predict():
    records = _make_history()
    f = DemandForecaster(history=records)
    f.fit()

    last_t = records[-1].timestamp_hours
    future = [last_t + 24, last_t + 48, last_t + 168]
    results = f.predict(future)

    assert len(results) == 3
    for r in results:
        assert r.predicted_gpu_hours >= 0
        assert r.lower_bound <= r.predicted_gpu_hours <= r.upper_bound


def test_fit_requires_min_records():
    f = DemandForecaster(history=[DemandRecord(0, 10)])
    with pytest.raises(ValueError):
        f.fit()


def test_predict_before_fit():
    f = DemandForecaster(history=_make_history())
    with pytest.raises(RuntimeError):
        f.predict([100])


def test_predict_with_growth():
    records = _make_history()
    f = DemandForecaster(history=records)
    f.fit()

    last_t = records[-1].timestamp_hours
    future = [last_t + 7 * 24]  # 1 week ahead
    base = f.predict(future)
    grown = f.predict_with_growth(future, weekly_growth_rate=0.1)

    # Growth should increase prediction
    assert grown[0].predicted_gpu_hours > base[0].predicted_gpu_hours


def test_forecast_by_team():
    teams = {
        "ml": _make_history(50),
        "data": _make_history(50),
    }
    # tag teams
    for r in teams["ml"]:
        r.team = "ml"
    for r in teams["data"]:
        r.team = "data"

    f = DemandForecaster()
    future = [500, 600]
    results = f.forecast_by_team(teams, future)

    assert "ml" in results
    assert "data" in results
    assert len(results["ml"]) == 2


def test_predictions_are_non_negative():
    # Even with noisy data, predictions should be >= 0
    records = [DemandRecord(i, max(0, 5 - i)) for i in range(10)]
    f = DemandForecaster(history=records)
    f.fit()
    results = f.predict([20, 50, 100])
    for r in results:
        assert r.predicted_gpu_hours >= 0
        assert r.lower_bound >= 0
