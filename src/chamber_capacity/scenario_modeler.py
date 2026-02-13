"""What-if scenario analysis for GPU capacity planning.

Model changes like adding GPUs, teams scaling up, pricing changes, etc.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from chamber_capacity.budget_planner import BudgetPlan, TeamRequest, plan_budget
from chamber_capacity.queue_simulator import Job, SimulationResult, simulate_queue
from chamber_capacity.reservation_optimizer import (
    GPUPricing,
    ReservationMix,
    SLARequirements,
    optimize_reservation_mix,
)


@dataclass
class Scenario:
    """A what-if scenario definition."""

    name: str
    description: str
    gpu_delta: int = 0            # add/remove GPUs
    demand_multiplier: float = 1.0  # scale demand (e.g., 2.0 = double)
    pricing: GPUPricing | None = None
    sla: SLARequirements | None = None
    budget_delta: float = 0.0     # change in monthly budget


@dataclass
class ScenarioResult:
    """Result of evaluating a scenario."""

    scenario: Scenario
    reservation_mix: ReservationMix | None = None
    queue_result: SimulationResult | None = None
    budget_plan: BudgetPlan | None = None
    summary: dict[str, Any] = field(default_factory=dict)


def evaluate_scenario(
    scenario: Scenario,
    baseline_peak_gpus: int,
    baseline_avg_gpus: int,
    jobs: list[Job] | None = None,
    current_total_gpus: int = 0,
    monthly_budget: float = 0.0,
    team_requests: list[TeamRequest] | None = None,
) -> ScenarioResult:
    """Evaluate a single what-if scenario against baseline."""
    result = ScenarioResult(scenario=scenario)

    # Adjust demand
    adj_peak = int(baseline_peak_gpus * scenario.demand_multiplier)
    adj_avg = int(baseline_avg_gpus * scenario.demand_multiplier)

    # Reservation optimization
    pricing = scenario.pricing or GPUPricing()
    sla = scenario.sla or SLARequirements()
    result.reservation_mix = optimize_reservation_mix(adj_peak, adj_avg, pricing, sla)

    # Queue simulation (if jobs provided)
    if jobs:
        adj_gpus = current_total_gpus + scenario.gpu_delta
        if adj_gpus > 0:
            # Scale job count with demand multiplier
            if scenario.demand_multiplier != 1.0:
                import random
                rng = random.Random(42)
                extra = int(len(jobs) * (scenario.demand_multiplier - 1))
                if extra > 0:
                    extra_jobs = [
                        Job(
                            job_id=f"scenario-{j.job_id}",
                            submit_time=j.submit_time + rng.uniform(-1, 1),
                            gpu_count=j.gpu_count,
                            duration_hours=j.duration_hours,
                            priority=j.priority,
                            team=j.team,
                        )
                        for j in rng.choices(jobs, k=extra)
                    ]
                    sim_jobs = jobs + extra_jobs
                else:
                    sim_jobs = jobs
            else:
                sim_jobs = jobs
            result.queue_result = simulate_queue(sim_jobs, adj_gpus, seed=42)

    # Budget planning (if budget provided)
    if monthly_budget > 0 and team_requests:
        adj_budget = monthly_budget + scenario.budget_delta
        result.budget_plan = plan_budget(adj_budget, team_requests)

    # Build summary
    summary: dict[str, Any] = {"scenario": scenario.name}
    if result.reservation_mix:
        summary["monthly_cost"] = result.reservation_mix.total_monthly_cost
        summary["total_gpus"] = result.reservation_mix.total_gpus
        summary["availability"] = result.reservation_mix.effective_availability
    if result.queue_result:
        summary["avg_wait_hours"] = round(result.queue_result.avg_wait_time, 2)
        summary["p95_wait_hours"] = round(result.queue_result.p95_wait_time, 2)
        summary["utilization"] = round(result.queue_result.avg_utilization, 3)
    if result.budget_plan:
        summary["budget_spent"] = result.budget_plan.total_spent
        summary["budget_remaining"] = result.budget_plan.remaining_budget

    result.summary = summary
    return result


def compare_scenarios(
    scenarios: list[Scenario],
    baseline_peak_gpus: int,
    baseline_avg_gpus: int,
    jobs: list[Job] | None = None,
    current_total_gpus: int = 0,
    monthly_budget: float = 0.0,
    team_requests: list[TeamRequest] | None = None,
) -> list[ScenarioResult]:
    """Evaluate multiple scenarios for comparison."""
    return [
        evaluate_scenario(
            scenario=s,
            baseline_peak_gpus=baseline_peak_gpus,
            baseline_avg_gpus=baseline_avg_gpus,
            jobs=jobs,
            current_total_gpus=current_total_gpus,
            monthly_budget=monthly_budget,
            team_requests=team_requests,
        )
        for s in scenarios
    ]


# Pre-built common scenarios
COMMON_SCENARIOS = {
    "add_16_h100s": Scenario(
        name="Add 16 H100s",
        description="What if we add 16 H100 GPUs to the cluster?",
        gpu_delta=16,
    ),
    "double_demand": Scenario(
        name="Double Demand",
        description="What if GPU demand doubles (e.g., new team onboarding)?",
        demand_multiplier=2.0,
    ),
    "spot_price_spike": Scenario(
        name="Spot Price Spike",
        description="What if spot prices increase to near on-demand?",
        pricing=GPUPricing(spot_hourly=2.50, spot_availability=0.5),
    ),
    "tighter_sla": Scenario(
        name="Tighter SLA",
        description="What if we need 99.9% availability?",
        sla=SLARequirements(min_availability=0.999, max_queue_wait_hours=0.25),
    ),
    "budget_cut_20pct": Scenario(
        name="20% Budget Cut",
        description="What if monthly budget is cut by 20%?",
        budget_delta=-0.2,  # handled as multiplier in evaluate
    ),
}
