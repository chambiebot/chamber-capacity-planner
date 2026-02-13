"""Given a monthly budget, recommend GPU allocation across teams.

Proportional allocation with priority weighting and minimum guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TeamRequest:
    """A team's GPU budget request."""

    team: str
    requested_gpus: int
    priority: int = 1        # 1-5, higher = more important
    min_gpus: int = 0        # guaranteed minimum
    gpu_type: str = "H100"


@dataclass
class TeamAllocation:
    """Resulting allocation for a team."""

    team: str
    allocated_gpus: int
    monthly_cost: float
    utilization_target: float  # recommended target
    gpu_type: str


@dataclass
class BudgetPlan:
    """Complete budget plan across all teams."""

    total_budget: float
    total_spent: float
    remaining_budget: float
    allocations: list[TeamAllocation]
    warnings: list[str] = field(default_factory=list)


GPU_HOURLY_COSTS: dict[str, float] = {
    "H100": 3.00,
    "A100": 2.00,
    "L40S": 1.50,
    "T4": 0.50,
}

HOURS_PER_MONTH = 730


def plan_budget(
    monthly_budget: float,
    team_requests: list[TeamRequest],
    cost_overrides: dict[str, float] | None = None,
) -> BudgetPlan:
    """Allocate GPUs across teams within budget.

    Algorithm:
    1. Satisfy minimum guarantees first.
    2. Distribute remaining budget proportional to priority-weighted requests.
    """
    if not team_requests:
        return BudgetPlan(monthly_budget, 0, monthly_budget, [])

    costs = dict(GPU_HOURLY_COSTS)
    if cost_overrides:
        costs.update(cost_overrides)

    warnings: list[str] = []
    allocations: list[TeamAllocation] = []

    # Phase 1: minimums
    remaining = monthly_budget
    min_allocs: dict[str, int] = {}
    for req in team_requests:
        hourly = costs.get(req.gpu_type, 3.0)
        min_cost = req.min_gpus * hourly * HOURS_PER_MONTH
        if min_cost > remaining:
            actual_min = int(remaining / (hourly * HOURS_PER_MONTH))
            warnings.append(f"{req.team}: can only guarantee {actual_min}/{req.min_gpus} min GPUs")
            min_allocs[req.team] = actual_min
            remaining -= actual_min * hourly * HOURS_PER_MONTH
        else:
            min_allocs[req.team] = req.min_gpus
            remaining -= min_cost

    # Phase 2: proportional distribution of remaining budget by priority-weighted demand
    extra_requests = []
    for req in team_requests:
        extra = max(0, req.requested_gpus - min_allocs[req.team])
        if extra > 0:
            extra_requests.append((req, extra))

    total_weighted = sum(extra * req.priority for req, extra in extra_requests)

    for req in team_requests:
        base = min_allocs[req.team]
        hourly = costs.get(req.gpu_type, 3.0)
        monthly_per_gpu = hourly * HOURS_PER_MONTH

        extra_wanted = max(0, req.requested_gpus - base)
        if extra_wanted > 0 and total_weighted > 0:
            share = (extra_wanted * req.priority) / total_weighted
            extra_budget = remaining * share
            extra_gpus = min(extra_wanted, int(extra_budget / monthly_per_gpu))
        else:
            extra_gpus = 0

        total_gpus = base + extra_gpus
        cost = total_gpus * monthly_per_gpu

        # Higher utilization target for constrained teams
        util_target = 0.85 if total_gpus >= req.requested_gpus else 0.95

        allocations.append(TeamAllocation(
            team=req.team,
            allocated_gpus=total_gpus,
            monthly_cost=cost,
            utilization_target=util_target,
            gpu_type=req.gpu_type,
        ))

    total_spent = sum(a.monthly_cost for a in allocations)
    return BudgetPlan(
        total_budget=monthly_budget,
        total_spent=total_spent,
        remaining_budget=monthly_budget - total_spent,
        allocations=allocations,
        warnings=warnings,
    )


def suggest_gpu_type(budget_per_gpu_month: float) -> str:
    """Suggest the best GPU type for a given per-GPU monthly budget."""
    for gpu_type, hourly in sorted(GPU_HOURLY_COSTS.items(), key=lambda x: -x[1]):
        if hourly * HOURS_PER_MONTH <= budget_per_gpu_month:
            return gpu_type
    return "T4"
