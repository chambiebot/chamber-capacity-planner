"""Tests for queue_simulator module."""

import pytest
from chamber_capacity.queue_simulator import Job, generate_synthetic_jobs, simulate_queue


def test_basic_simulation():
    jobs = generate_synthetic_jobs(num_jobs=50, seed=42)
    result = simulate_queue(jobs, total_gpus=16, seed=42)

    assert result.total_jobs == 50
    assert result.completed_jobs == 50
    assert result.avg_wait_time >= 0
    assert result.p50_wait_time <= result.p95_wait_time
    assert result.p95_wait_time <= result.p99_wait_time
    assert 0 <= result.avg_utilization <= 1.0


def test_more_gpus_less_wait():
    jobs = generate_synthetic_jobs(num_jobs=100, seed=42)
    few = simulate_queue(jobs, total_gpus=8, seed=42)
    many = simulate_queue(jobs, total_gpus=64, seed=42)

    assert many.avg_wait_time <= few.avg_wait_time


def test_empty_jobs():
    result = simulate_queue([], total_gpus=8)
    assert result.total_jobs == 0
    assert result.completed_jobs == 0


def test_invalid_gpus():
    with pytest.raises(ValueError):
        simulate_queue([Job("j1", 0, 1, 1.0)], total_gpus=0)


def test_priority_scheduling():
    jobs = [
        Job("low", submit_time=0, gpu_count=4, duration_hours=2, priority=1),
        Job("high", submit_time=0, gpu_count=4, duration_hours=2, priority=10),
    ]
    result = simulate_queue(jobs, total_gpus=4, seed=42)
    # High priority should start first (lower wait)
    high_result = next(j for j in result.jobs if j.job_id == "high")
    low_result = next(j for j in result.jobs if j.job_id == "low")
    assert high_result.start_time <= low_result.start_time


def test_generate_synthetic_jobs():
    jobs = generate_synthetic_jobs(num_jobs=200, num_teams=5, seed=123)
    assert len(jobs) == 200
    teams = {j.team for j in jobs}
    assert len(teams) == 5


def test_deterministic():
    j1 = simulate_queue(generate_synthetic_jobs(seed=1), total_gpus=16, seed=1)
    j2 = simulate_queue(generate_synthetic_jobs(seed=1), total_gpus=16, seed=1)
    assert j1.avg_wait_time == j2.avg_wait_time
