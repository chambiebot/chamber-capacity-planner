"""Predict future GPU demand from historical usage.

Uses linear regression with weekly seasonality and team growth modeling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LinearRegression


@dataclass
class DemandRecord:
    """Single historical demand observation."""

    timestamp_hours: float  # hours since epoch / start
    gpu_hours_used: float
    team: str = "default"


@dataclass
class ForecastResult:
    """Forecast output for a single future time point."""

    timestamp_hours: float
    predicted_gpu_hours: float
    lower_bound: float
    upper_bound: float


@dataclass
class DemandForecaster:
    """Forecast GPU demand using linear trend + weekly seasonality + growth."""

    history: list[DemandRecord] = field(default_factory=list)
    _model: LinearRegression | None = field(default=None, repr=False)
    _residual_std: float = field(default=0.0, repr=False)

    # --- feature engineering ---------------------------------------------------

    @staticmethod
    def _features(t: float) -> list[float]:
        """Build feature vector: [t, sin(weekly), cos(weekly), sin(daily), cos(daily)]."""
        week_phase = 2 * math.pi * t / (7 * 24)
        day_phase = 2 * math.pi * t / 24
        return [t, math.sin(week_phase), math.cos(week_phase), math.sin(day_phase), math.cos(day_phase)]

    # --- public API ------------------------------------------------------------

    def add_records(self, records: list[DemandRecord]) -> None:
        self.history.extend(records)

    def fit(self) -> None:
        """Fit the model on current history."""
        if len(self.history) < 2:
            raise ValueError("Need at least 2 records to fit")

        X = np.array([self._features(r.timestamp_hours) for r in self.history])
        y = np.array([r.gpu_hours_used for r in self.history])

        self._model = LinearRegression()
        self._model.fit(X, y)

        residuals = y - self._model.predict(X)
        self._residual_std = float(np.std(residuals)) if len(residuals) > 1 else 0.0

    def predict(self, future_timestamps: list[float], confidence: float = 0.95) -> list[ForecastResult]:
        """Predict GPU demand at future timestamps."""
        if self._model is None:
            raise RuntimeError("Call fit() first")

        X = np.array([self._features(t) for t in future_timestamps])
        preds = self._model.predict(X)

        # simple normal CI
        z = 1.96 if confidence == 0.95 else 2.576
        results = []
        for t, p in zip(future_timestamps, preds):
            p_val = max(0.0, float(p))
            results.append(ForecastResult(
                timestamp_hours=t,
                predicted_gpu_hours=p_val,
                lower_bound=max(0.0, p_val - z * self._residual_std),
                upper_bound=p_val + z * self._residual_std,
            ))
        return results

    def predict_with_growth(
        self, future_timestamps: list[float], weekly_growth_rate: float = 0.05
    ) -> list[ForecastResult]:
        """Predict with compounding team growth applied on top of base forecast."""
        base = self.predict(future_timestamps)
        if not self.history:
            return base

        t0 = self.history[-1].timestamp_hours
        results = []
        for f in base:
            weeks_ahead = max(0.0, (f.timestamp_hours - t0) / (7 * 24))
            growth = (1 + weekly_growth_rate) ** weeks_ahead
            results.append(ForecastResult(
                timestamp_hours=f.timestamp_hours,
                predicted_gpu_hours=f.predicted_gpu_hours * growth,
                lower_bound=f.lower_bound * growth,
                upper_bound=f.upper_bound * growth,
            ))
        return results

    def forecast_by_team(self, teams_history: dict[str, list[DemandRecord]], future_timestamps: list[float]) -> dict[str, list[ForecastResult]]:
        """Forecast per-team demand independently."""
        results: dict[str, list[ForecastResult]] = {}
        for team, records in teams_history.items():
            forecaster = DemandForecaster(history=records)
            forecaster.fit()
            results[team] = forecaster.predict(future_timestamps)
        return results
