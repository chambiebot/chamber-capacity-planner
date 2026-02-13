"""Tests for budget_planner module."""

from chamber_capacity.budget_planner import (
    HOURS_PER_MONTH,
    BudgetPlan,
    TeamRequest,
    plan_budget,
    suggest_gpu_type,
)


def test_basic_allocation():
    requests = [
        TeamRequest(team="ml", requested_gpus=16, priority=3, min_gpus=4),
        TeamRequest(team="data", requested_gpus=8, priority=1, min_gpus=2),
    ]
    plan = plan_budget(100_000, requests)

    assert plan.total_spent <= plan.total_budget
    assert plan.remaining_budget >= 0
    assert len(plan.allocations) == 2
    for a in plan.allocations:
        assert a.allocated_gpus >= 0
        assert a.monthly_cost >= 0


def test_empty_requests():
    plan = plan_budget(50_000, [])
    assert plan.total_spent == 0
    assert plan.remaining_budget == 50_000


def test_minimum_guarantees():
    requests = [
        TeamRequest(team="critical", requested_gpus=32, priority=5, min_gpus=8),
    ]
    plan = plan_budget(1_000_000, requests)
    alloc = plan.allocations[0]
    assert alloc.allocated_gpus >= 8


def test_budget_too_small_for_minimums():
    requests = [
        TeamRequest(team="big", requested_gpus=100, priority=5, min_gpus=50),
    ]
    plan = plan_budget(1000, requests)  # tiny budget
    assert len(plan.warnings) > 0


def test_priority_weighting():
    requests = [
        TeamRequest(team="high", requested_gpus=16, priority=5),
        TeamRequest(team="low", requested_gpus=16, priority=1),
    ]
    plan = plan_budget(200_000, requests)
    high_alloc = next(a for a in plan.allocations if a.team == "high")
    low_alloc = next(a for a in plan.allocations if a.team == "low")
    assert high_alloc.allocated_gpus >= low_alloc.allocated_gpus


def test_different_gpu_types():
    requests = [
        TeamRequest(team="ml", requested_gpus=8, gpu_type="H100"),
        TeamRequest(team="inference", requested_gpus=8, gpu_type="T4"),
    ]
    plan = plan_budget(100_000, requests)
    h100 = next(a for a in plan.allocations if a.team == "ml")
    t4 = next(a for a in plan.allocations if a.team == "inference")
    # H100 should cost more per GPU
    if h100.allocated_gpus > 0 and t4.allocated_gpus > 0:
        assert h100.monthly_cost / h100.allocated_gpus > t4.monthly_cost / t4.allocated_gpus


def test_suggest_gpu_type():
    assert suggest_gpu_type(5000) == "H100"
    assert suggest_gpu_type(500) == "T4"
