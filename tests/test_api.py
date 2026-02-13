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
