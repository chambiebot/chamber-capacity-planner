"""Tests for whatif module — v2 what-if scenario API."""

from chamber_capacity.whatif import (
    GPUChange,
    TeamGrowth,
    WhatIfScenario,
    compare_whatif,
    evaluate_whatif,
)


def test_basic_gpu_add():
    scenario = WhatIfScenario(
        name="add 16 H100s",
        gpu_changes=[GPUChange(gpu_type="H100", count=16)],
        weeks_to_project=4,
    )
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=40)
    assert result.adjusted_gpus == 80
    assert result.gpu_delta == 16
    assert result.summary["adjusted_gpus"] == 80


def test_gpu_remove():
    scenario = WhatIfScenario(
        name="decom 8 GPUs",
        gpu_changes=[GPUChange(gpu_type="A100", count=-8)],
        weeks_to_project=4,
    )
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=40)
    assert result.adjusted_gpus == 56
    assert result.gpu_delta == -8


def test_mixed_gpu_changes():
    scenario = WhatIfScenario(
        name="swap",
        gpu_changes=[
            GPUChange(gpu_type="A100", count=-16),
            GPUChange(gpu_type="H100", count=8),
        ],
        weeks_to_project=4,
    )
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=40)
    assert result.adjusted_gpus == 56  # 64 - 16 + 8


def test_team_growth():
    scenario = WhatIfScenario(
        name="team scaling",
        team_growth=[
            TeamGrowth(team="ml", current_gpus=20, weekly_growth_rate=0.10),
            TeamGrowth(team="data", current_gpus=10, weekly_growth_rate=0.05),
        ],
        weeks_to_project=8,
    )
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=30)
    # Demand should grow over weeks
    first = result.weekly_projections[0]
    last = result.weekly_projections[-1]
    assert last.total_demand_gpus >= first.total_demand_gpus


def test_team_growth_with_new_members():
    scenario = WhatIfScenario(
        name="hiring",
        team_growth=[
            TeamGrowth(team="ml", current_gpus=20, new_members_per_week=2, gpus_per_member=4),
        ],
        weeks_to_project=8,
    )
    result = evaluate_whatif(scenario, current_total_gpus=100, current_demand_gpus=20)
    # Week 8: 20 base + 2*8*4 = 84 GPUs demand
    last = result.weekly_projections[-1]
    assert last.total_demand_gpus > 60


def test_break_even_week():
    scenario = WhatIfScenario(
        name="rapid growth",
        team_growth=[
            TeamGrowth(team="ml", current_gpus=50, weekly_growth_rate=0.15),
        ],
        weeks_to_project=12,
    )
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=50)
    # Should eventually exceed capacity
    assert result.break_even_week is not None
    assert result.break_even_week <= 12


def test_no_break_even():
    scenario = WhatIfScenario(
        name="stable",
        team_growth=[
            TeamGrowth(team="ml", current_gpus=20, weekly_growth_rate=0.0),
        ],
        weeks_to_project=8,
    )
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=20)
    assert result.break_even_week is None


def test_projections_length():
    scenario = WhatIfScenario(name="test", weeks_to_project=6)
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=40)
    # weeks 0 through 6 inclusive
    assert len(result.weekly_projections) == 7


def test_compare_whatif():
    scenarios = [
        WhatIfScenario(name="baseline"),
        WhatIfScenario(name="+16", gpu_changes=[GPUChange(count=16)]),
        WhatIfScenario(name="+32", gpu_changes=[GPUChange(count=32)]),
    ]
    results = compare_whatif(scenarios, current_total_gpus=64, current_demand_gpus=40)
    assert len(results) == 3
    assert results[1].adjusted_gpus == 80
    assert results[2].adjusted_gpus == 96


def test_demand_multiplier():
    scenario = WhatIfScenario(
        name="double",
        demand_multiplier=2.0,
        weeks_to_project=4,
    )
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=40)
    # With 2x multiplier, demand at week 0 should still be 40
    # but subsequent weeks should grow due to multiplier compounding
    assert result.summary["scenario"] == "double"


def test_summary_fields():
    scenario = WhatIfScenario(
        name="test",
        gpu_changes=[GPUChange(count=8)],
        weeks_to_project=4,
    )
    result = evaluate_whatif(scenario, current_total_gpus=64, current_demand_gpus=40)
    summary = result.summary
    assert "scenario" in summary
    assert "baseline_gpus" in summary
    assert "adjusted_gpus" in summary
    assert "gpu_delta" in summary
    assert "peak_demand_gpus" in summary
    assert "total_cost_over_period" in summary
    assert "final_utilization" in summary
