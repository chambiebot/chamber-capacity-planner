"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from chamber_capacity.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_forecast():
    history = [
        {"timestamp_hours": i * 4, "gpu_hours_used": 50 + i, "team": "ml"}
        for i in range(20)
    ]
    r = client.post("/forecast", json={
        "history": history,
        "future_timestamps": [100, 200],
    })
    assert r.status_code == 200
    data = r.json()
    assert len(data["forecasts"]) == 2


def test_forecast_too_few_records():
    r = client.post("/forecast", json={
        "history": [{"timestamp_hours": 0, "gpu_hours_used": 10, "team": "x"}],
        "future_timestamps": [100],
    })
    assert r.status_code == 400


def test_optimize_reservations():
    r = client.post("/optimize-reservations", json={
        "peak_demand_gpus": 64,
        "avg_demand_gpus": 40,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["total_gpus"] >= 64
    assert data["effective_availability"] >= 0.99


def test_compare_reservations():
    r = client.post("/compare-reservations", json={
        "peak_demand_gpus": 32,
        "avg_demand_gpus": 20,
    })
    assert r.status_code == 200
    data = r.json()
    assert "standard_95" in data
    assert "enterprise_999" in data


def test_simulate_queue():
    r = client.post("/simulate-queue", json={
        "total_gpus": 16,
        "num_synthetic_jobs": 50,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["total_jobs"] == 50
    assert data["completed_jobs"] == 50


def test_plan_budget():
    r = client.post("/plan-budget", json={
        "monthly_budget": 100000,
        "team_requests": [
            {"team": "ml", "requested_gpus": 16, "priority": 3, "min_gpus": 4, "gpu_type": "H100"},
            {"team": "data", "requested_gpus": 8, "priority": 1, "min_gpus": 2, "gpu_type": "A100"},
        ],
    })
    assert r.status_code == 200
    data = r.json()
    assert data["total_spent"] <= data["total_budget"]
    assert len(data["allocations"]) == 2


def test_scenario():
    r = client.post("/scenario", json={
        "name": "add GPUs",
        "gpu_delta": 16,
        "baseline_peak_gpus": 64,
        "baseline_avg_gpus": 40,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["scenario"] == "add GPUs"


# --- v2 endpoint tests -------------------------------------------------------

def test_whatif_add_gpus():
    r = client.post("/whatif", json={
        "name": "add H100s",
        "gpu_changes": [{"gpu_type": "H100", "count": 16}],
        "current_total_gpus": 64,
        "current_demand_gpus": 40,
        "weeks_to_project": 4,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["summary"]["adjusted_gpus"] == 80
    assert len(data["projections"]) == 5  # weeks 0-4


def test_whatif_team_growth():
    r = client.post("/whatif", json={
        "name": "team scaling",
        "team_growth": [
            {"team": "ml", "current_gpus": 20, "weekly_growth_rate": 0.10},
        ],
        "current_total_gpus": 64,
        "current_demand_gpus": 20,
        "weeks_to_project": 8,
    })
    assert r.status_code == 200
    data = r.json()
    assert len(data["projections"]) == 9


def test_whatif_compare():
    r = client.post("/whatif/compare", json={
        "scenarios": [
            {"name": "baseline"},
            {"name": "+16", "gpu_changes": [{"count": 16}]},
        ],
        "current_total_gpus": 64,
        "current_demand_gpus": 40,
    })
    assert r.status_code == 200
    data = r.json()
    assert len(data["scenarios"]) == 2


def test_monte_carlo_specific_mix():
    r = client.post("/monte-carlo", json={
        "peak_demand_gpus": 32,
        "avg_demand_gpus": 20,
        "reserved_gpus": 20,
        "on_demand_gpus": 6,
        "spot_gpus": 6,
        "num_simulations": 100,
    })
    assert r.status_code == 200
    data = r.json()
    assert "cost_mean" in data
    assert "availability_mean" in data
    assert "prob_sla_breach" in data


def test_monte_carlo_optimize():
    r = client.post("/monte-carlo", json={
        "peak_demand_gpus": 32,
        "avg_demand_gpus": 20,
        "num_simulations": 100,
    })
    assert r.status_code == 200
    data = r.json()
    assert "recommended_mix" in data
    assert data["recommended_mix"]["reserved"] >= 0


def test_heatmap_with_records():
    records = [
        {"hour_of_day": h, "day_of_week": d, "gpu_hours": 50.0 + h}
        for d in range(7) for h in range(24)
    ]
    r = client.post("/heatmap", json={"records": records})
    assert r.status_code == 200
    data = r.json()
    assert len(data["matrix"]) == 7
    assert "peak" in data
    assert "trough" in data


def test_heatmap_with_timestamps():
    timestamps = [float(i) for i in range(168)]
    gpu_hours = [40.0 + (i % 24) for i in range(168)]
    r = client.post("/heatmap", json={
        "timestamps_hours": timestamps,
        "gpu_hours": gpu_hours,
    })
    assert r.status_code == 200
    data = r.json()
    assert "matrix" in data
    assert data["total_avg"] > 0


def test_heatmap_by_team():
    records = [
        {"hour_of_day": h, "day_of_week": 0, "gpu_hours": 50.0, "team": "ml"}
        for h in range(24)
    ] + [
        {"hour_of_day": h, "day_of_week": 0, "gpu_hours": 30.0, "team": "data"}
        for h in range(24)
    ]
    r = client.post("/heatmap", json={"records": records, "by_team": True})
    assert r.status_code == 200
    data = r.json()
    assert "ml" in data
    assert "data" in data


def test_heatmap_missing_data():
    r = client.post("/heatmap", json={})
    assert r.status_code == 400


def test_heatmap_mismatched_lengths():
    r = client.post("/heatmap", json={
        "timestamps_hours": [1.0, 2.0],
        "gpu_hours": [10.0],
    })
    assert r.status_code == 400


def test_health_v2():
    r = client.get("/health")
    data = r.json()
    assert data["version"] == "0.2.0"
