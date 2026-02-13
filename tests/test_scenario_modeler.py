"""Tests for scenario_modeler module."""

from chamber_capacity.queue_simulator import generate_synthetic_jobs
from chamber_capacity.scenario_modeler import (
    COMMON_SCENARIOS,
    Scenario,
    compare_scenarios,
    evaluate_scenario,
)


def test_add_gpus_scenario():
    scenario = Scenario(name="add GPUs", description="Add 16", gpu_delta=16)
    result = evaluate_scenario(scenario, baseline_peak_gpus=64, baseline_avg_gpus=40)
    assert result.reservation_mix is not None
    assert result.summary["scenario"] == "add GPUs"


def test_double_demand():
    scenario = Scenario(name="2x", description="Double", demand_multiplier=2.0)
    result = evaluate_scenario(scenario, baseline_peak_gpus=32, baseline_avg_gpus=20)
    # With doubled demand, should need more GPUs
    assert result.reservation_mix.total_gpus > 32


def test_with_queue_simulation():
    jobs = generate_synthetic_jobs(num_jobs=50, seed=42)
    scenario = Scenario(name="more GPUs", description="test", gpu_delta=16)
    result = evaluate_scenario(
        scenario,
        baseline_peak_gpus=32,
        baseline_avg_gpus=20,
        jobs=jobs,
        current_total_gpus=32,
    )
    assert result.queue_result is not None
    assert result.queue_result.completed_jobs > 0


def test_compare_scenarios():
    scenarios = [
        Scenario(name="baseline", description="no change"),
        Scenario(name="+16 GPUs", description="add", gpu_delta=16),
        Scenario(name="2x demand", description="double", demand_multiplier=2.0),
    ]
    results = compare_scenarios(scenarios, baseline_peak_gpus=64, baseline_avg_gpus=40)
    assert len(results) == 3
    for r in results:
        assert r.reservation_mix is not None


def test_common_scenarios_exist():
    assert "add_16_h100s" in COMMON_SCENARIOS
    assert "double_demand" in COMMON_SCENARIOS
    assert "spot_price_spike" in COMMON_SCENARIOS
    assert "tighter_sla" in COMMON_SCENARIOS


def test_demand_multiplier_increases_cost():
    base = evaluate_scenario(
        Scenario(name="base", description=""), baseline_peak_gpus=64, baseline_avg_gpus=40
    )
    doubled = evaluate_scenario(
        Scenario(name="2x", description="", demand_multiplier=2.0), baseline_peak_gpus=64, baseline_avg_gpus=40
    )
    assert doubled.reservation_mix.total_monthly_cost > base.reservation_mix.total_monthly_cost
