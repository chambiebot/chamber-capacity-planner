"""What-if scenario API v2 — add/remove GPUs, team growth projections.

Builds on the existing scenario_modeler with richer scenario definitions
and multi-week growth projections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from chamber_capacity.budget_planner import HOURS_PER_MONTH, GPU_HOURLY_COSTS, TeamRequest, plan_budget
from chamber_capacity.reservation_optimizer import (
    GPUPricing,
    SLARequirements,
    optimize_reservation_mix,
)


@dataclass
class GPUChange:
    """A GPU add/remove operation."""

    gpu_type: str = "H100"
    count: int = 0  # positive = add, negative = remove
    hourly_cost: float | None = None  # override default pricing


@dataclass
class TeamGrowth:
    """Model a team's growth over time."""

    team: str
    current_gpus: int
    weekly_growth_rate: float = 0.0  # e.g. 0.10 = 10%/week
    new_members_per_week: int = 0  # absolute headcount adds
    gpus_per_member: float = 2.0  # GPUs needed per new member


@dataclass
class WhatIfScenario:
    """Rich what-if scenario with GPU changes and team growth."""

    name: str
    description: str = ""
    gpu_changes: list[GPUChange] = field(default_factory=list)
    team_growth: list[TeamGrowth] = field(default_factory=list)
    demand_multiplier: float = 1.0
    weeks_to_project: int = 12
    pricing: GPUPricing | None = None
    sla: SLARequirements | None = None


@dataclass
class WeekProjection:
    """Projected state for a single week."""

    week: int
    total_gpus: int
    total_demand_gpus: int
    headroom: int  # total - demand
    monthly_cost: float
    utilization: float  # demand / total


@dataclass
class WhatIfResult:
    """Result of evaluating a what-if scenario."""

    scenario_name: str
    baseline_gpus: int
    adjusted_gpus: int
    gpu_delta: int
    weekly_projections: list[WeekProjection]
    peak_demand_week: int
    peak_demand_gpus: int
    break_even_week: int | None  # week when demand exceeds supply, or None
    total_cost_over_period: float
    summary: dict[str, Any] = field(default_factory=dict)


def _compute_gpu_delta(changes: list[GPUChange]) -> int:
    return sum(c.count for c in changes)


def _compute_added_cost_hourly(changes: list[GPUChange]) -> float:
    total = 0.0
    for c in changes:
        hourly = c.hourly_cost if c.hourly_cost is not None else GPU_HOURLY_COSTS.get(c.gpu_type, 3.0)
        total += c.count * hourly
    return total


def _project_team_demand(growth: list[TeamGrowth], week: int) -> int:
    """Project total team demand at a given week."""
    total = 0
    for tg in growth:
        # Compound growth
        base = tg.current_gpus * ((1 + tg.weekly_growth_rate) ** week)
        # Plus new member adds
        new_member_gpus = tg.new_members_per_week * week * tg.gpus_per_member
        total += int(base + new_member_gpus)
    return total


def evaluate_whatif(
    scenario: WhatIfScenario,
    current_total_gpus: int,
    current_demand_gpus: int,
) -> WhatIfResult:
    """Evaluate a what-if scenario with weekly projections."""
    gpu_delta = _compute_gpu_delta(scenario.gpu_changes)
    adjusted_gpus = current_total_gpus + gpu_delta
    added_hourly = _compute_added_cost_hourly(scenario.gpu_changes)

    pricing = scenario.pricing or GPUPricing()
    sla = scenario.sla or SLARequirements()

    projections: list[WeekProjection] = []
    peak_demand = 0
    peak_week = 0
    break_even_week: int | None = None
    total_cost = 0.0

    for week in range(scenario.weeks_to_project + 1):
        # Demand from team growth
        if scenario.team_growth:
            demand = _project_team_demand(scenario.team_growth, week)
        else:
            demand = int(current_demand_gpus * (scenario.demand_multiplier ** max(1, week)))
            if scenario.demand_multiplier == 1.0:
                demand = current_demand_gpus

        # Compute reservation cost for this week's demand
        mix = optimize_reservation_mix(demand, int(demand * 0.7), pricing, sla)
        weekly_cost = mix.total_monthly_cost / 4.33  # approximate weeks/month

        # Add infra cost from GPU changes
        infra_weekly = added_hourly * 168  # hours/week
        weekly_cost += infra_weekly

        headroom = adjusted_gpus - demand
        utilization = demand / adjusted_gpus if adjusted_gpus > 0 else 0.0

        projections.append(WeekProjection(
            week=week,
            total_gpus=adjusted_gpus,
            total_demand_gpus=demand,
            headroom=headroom,
            monthly_cost=mix.total_monthly_cost,
            utilization=min(1.0, utilization),
        ))

        total_cost += weekly_cost

        if demand > peak_demand:
            peak_demand = demand
            peak_week = week

        if break_even_week is None and demand > adjusted_gpus:
            break_even_week = week

    summary = {
        "scenario": scenario.name,
        "baseline_gpus": current_total_gpus,
        "adjusted_gpus": adjusted_gpus,
        "gpu_delta": gpu_delta,
        "weeks_projected": scenario.weeks_to_project,
        "peak_demand_gpus": peak_demand,
        "peak_demand_week": peak_week,
        "break_even_week": break_even_week,
        "total_cost_over_period": round(total_cost, 2),
        "final_utilization": round(projections[-1].utilization, 3) if projections else 0,
        "final_headroom": projections[-1].headroom if projections else 0,
    }

    return WhatIfResult(
        scenario_name=scenario.name,
        baseline_gpus=current_total_gpus,
        adjusted_gpus=adjusted_gpus,
        gpu_delta=gpu_delta,
        weekly_projections=projections,
        peak_demand_week=peak_week,
        peak_demand_gpus=peak_demand,
        break_even_week=break_even_week,
        total_cost_over_period=round(total_cost, 2),
        summary=summary,
    )


def compare_whatif(
    scenarios: list[WhatIfScenario],
    current_total_gpus: int,
    current_demand_gpus: int,
) -> list[WhatIfResult]:
    """Evaluate multiple what-if scenarios for side-by-side comparison."""
    return [
        evaluate_whatif(s, current_total_gpus, current_demand_gpus)
        for s in scenarios
    ]
