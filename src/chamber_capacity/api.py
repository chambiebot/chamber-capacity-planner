"""FastAPI endpoints for Chamber Capacity Planner."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chamber_capacity.budget_planner import BudgetPlan, TeamRequest, plan_budget
from chamber_capacity.demand_forecaster import DemandForecaster, DemandRecord, ForecastResult
from chamber_capacity.heatmap import (
    DemandHeatmap,
    HeatmapRecord,
    generate_heatmap,
    generate_heatmap_by_team,
    heatmap_from_timestamps,
)
from chamber_capacity.monte_carlo import (
    MonteCarloConfig,
    MonteCarloResult,
    optimize_with_monte_carlo,
    run_monte_carlo,
)
from chamber_capacity.queue_simulator import Job, SimulationResult, generate_synthetic_jobs, simulate_queue
from chamber_capacity.reservation_optimizer import (
    GPUPricing,
    ReservationMix,
    SLARequirements,
    compare_scenarios as compare_reservation_scenarios,
    optimize_reservation_mix,
)
from chamber_capacity.scenario_modeler import Scenario, ScenarioResult, evaluate_scenario
from chamber_capacity.whatif import (
    GPUChange,
    TeamGrowth,
    WhatIfScenario,
    compare_whatif,
    evaluate_whatif,
)

app = FastAPI(
    title="Chamber Capacity Planner",
    description="GPU capacity planning API for enterprise AI teams",
    version="0.2.0",
)


# --- Request / Response models ------------------------------------------------

class ForecastRequest(BaseModel):
    history: list[dict] = Field(..., description="List of {timestamp_hours, gpu_hours_used, team}")
    future_timestamps: list[float] = Field(..., description="Hours to forecast")
    weekly_growth_rate: float = Field(0.0, description="Weekly growth rate (0.05 = 5%)")


class ReservationRequest(BaseModel):
    peak_demand_gpus: int
    avg_demand_gpus: int
    reserved_hourly: float = 1.50
    on_demand_hourly: float = 3.00
    spot_hourly: float = 0.90
    spot_availability: float = 0.70
    min_availability: float = 0.99


class QueueSimRequest(BaseModel):
    total_gpus: int
    jobs: list[dict] | None = None
    num_synthetic_jobs: int = 100
    seed: int = 42


class BudgetRequest(BaseModel):
    monthly_budget: float
    team_requests: list[dict] = Field(..., description="List of {team, requested_gpus, priority, min_gpus, gpu_type}")


class ScenarioRequest(BaseModel):
    name: str = "custom"
    description: str = ""
    gpu_delta: int = 0
    demand_multiplier: float = 1.0
    baseline_peak_gpus: int = 64
    baseline_avg_gpus: int = 40
    current_total_gpus: int = 64


class WhatIfRequest(BaseModel):
    name: str = "custom"
    description: str = ""
    gpu_changes: list[dict] = Field(default_factory=list, description="List of {gpu_type, count, hourly_cost?}")
    team_growth: list[dict] = Field(default_factory=list, description="List of {team, current_gpus, weekly_growth_rate, new_members_per_week, gpus_per_member}")
    demand_multiplier: float = 1.0
    weeks_to_project: int = 12
    current_total_gpus: int = 64
    current_demand_gpus: int = 40


class WhatIfCompareRequest(BaseModel):
    scenarios: list[WhatIfRequest]
    current_total_gpus: int = 64
    current_demand_gpus: int = 40


class MonteCarloRequest(BaseModel):
    peak_demand_gpus: int
    avg_demand_gpus: int
    reserved_gpus: int | None = None
    on_demand_gpus: int | None = None
    spot_gpus: int | None = None
    reserved_hourly: float = 1.50
    on_demand_hourly: float = 3.00
    spot_hourly: float = 0.90
    spot_availability: float = 0.70
    min_availability: float = 0.99
    num_simulations: int = 1000
    spot_availability_std: float = 0.15
    spot_price_std: float = 0.30
    seed: int = 42


class HeatmapRequest(BaseModel):
    records: list[dict] | None = Field(None, description="List of {hour_of_day, day_of_week, gpu_hours, team?}")
    timestamps_hours: list[float] | None = Field(None, description="Raw timestamps (hours since epoch)")
    gpu_hours: list[float] | None = Field(None, description="GPU hours at each timestamp")
    teams: list[str] | None = None
    epoch_offset_hours: float = 0.0
    by_team: bool = False


# --- Endpoints ----------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "service": "chamber-capacity-planner", "version": "0.2.0"}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    records = [DemandRecord(**r) for r in req.history]
    if len(records) < 2:
        raise HTTPException(400, "Need at least 2 historical records")

    forecaster = DemandForecaster(history=records)
    forecaster.fit()

    if req.weekly_growth_rate > 0:
        results = forecaster.predict_with_growth(req.future_timestamps, req.weekly_growth_rate)
    else:
        results = forecaster.predict(req.future_timestamps)

    return {"forecasts": [
        {
            "timestamp_hours": r.timestamp_hours,
            "predicted_gpu_hours": round(r.predicted_gpu_hours, 2),
            "lower_bound": round(r.lower_bound, 2),
            "upper_bound": round(r.upper_bound, 2),
        }
        for r in results
    ]}


@app.post("/optimize-reservations")
def optimize_reservations(req: ReservationRequest):
    pricing = GPUPricing(
        reserved_hourly=req.reserved_hourly,
        on_demand_hourly=req.on_demand_hourly,
        spot_hourly=req.spot_hourly,
        spot_availability=req.spot_availability,
    )
    sla = SLARequirements(min_availability=req.min_availability)
    mix = optimize_reservation_mix(req.peak_demand_gpus, req.avg_demand_gpus, pricing, sla)
    return {
        "reserved_gpus": mix.reserved_gpus,
        "on_demand_gpus": mix.on_demand_gpus,
        "spot_gpus": mix.spot_gpus,
        "total_gpus": mix.total_gpus,
        "total_monthly_cost": round(mix.total_monthly_cost, 2),
        "effective_availability": round(mix.effective_availability, 4),
    }


@app.post("/compare-reservations")
def compare_reservations(req: ReservationRequest):
    pricing = GPUPricing(
        reserved_hourly=req.reserved_hourly,
        on_demand_hourly=req.on_demand_hourly,
        spot_hourly=req.spot_hourly,
        spot_availability=req.spot_availability,
    )
    scenarios = compare_reservation_scenarios(req.peak_demand_gpus, req.avg_demand_gpus, pricing)
    return {
        name: {
            "reserved_gpus": mix.reserved_gpus,
            "on_demand_gpus": mix.on_demand_gpus,
            "spot_gpus": mix.spot_gpus,
            "total_monthly_cost": round(mix.total_monthly_cost, 2),
            "effective_availability": round(mix.effective_availability, 4),
        }
        for name, mix in scenarios.items()
    }


@app.post("/simulate-queue")
def simulate_queue_endpoint(req: QueueSimRequest):
    if req.jobs:
        jobs = [Job(**j) for j in req.jobs]
    else:
        jobs = generate_synthetic_jobs(num_jobs=req.num_synthetic_jobs, seed=req.seed)

    result = simulate_queue(jobs, req.total_gpus, seed=req.seed)
    return {
        "total_jobs": result.total_jobs,
        "completed_jobs": result.completed_jobs,
        "avg_wait_time": round(result.avg_wait_time, 3),
        "p50_wait_time": round(result.p50_wait_time, 3),
        "p95_wait_time": round(result.p95_wait_time, 3),
        "p99_wait_time": round(result.p99_wait_time, 3),
        "max_wait_time": round(result.max_wait_time, 3),
        "avg_utilization": round(result.avg_utilization, 4),
    }


@app.post("/plan-budget")
def plan_budget_endpoint(req: BudgetRequest):
    requests = [TeamRequest(**r) for r in req.team_requests]
    plan = plan_budget(req.monthly_budget, requests)
    return {
        "total_budget": plan.total_budget,
        "total_spent": round(plan.total_spent, 2),
        "remaining_budget": round(plan.remaining_budget, 2),
        "allocations": [
            {
                "team": a.team,
                "allocated_gpus": a.allocated_gpus,
                "monthly_cost": round(a.monthly_cost, 2),
                "utilization_target": a.utilization_target,
                "gpu_type": a.gpu_type,
            }
            for a in plan.allocations
        ],
        "warnings": plan.warnings,
    }


@app.post("/scenario")
def run_scenario(req: ScenarioRequest):
    scenario = Scenario(
        name=req.name,
        description=req.description,
        gpu_delta=req.gpu_delta,
        demand_multiplier=req.demand_multiplier,
    )
    result = evaluate_scenario(
        scenario=scenario,
        baseline_peak_gpus=req.baseline_peak_gpus,
        baseline_avg_gpus=req.baseline_avg_gpus,
        current_total_gpus=req.current_total_gpus,
    )
    return result.summary


# --- v2 Endpoints -------------------------------------------------------------

@app.post("/whatif")
def whatif(req: WhatIfRequest):
    """What-if scenario with GPU changes and team growth projections."""
    scenario = WhatIfScenario(
        name=req.name,
        description=req.description,
        gpu_changes=[GPUChange(**c) for c in req.gpu_changes],
        team_growth=[TeamGrowth(**t) for t in req.team_growth],
        demand_multiplier=req.demand_multiplier,
        weeks_to_project=req.weeks_to_project,
    )
    result = evaluate_whatif(scenario, req.current_total_gpus, req.current_demand_gpus)
    return {
        "summary": result.summary,
        "projections": [
            {
                "week": p.week,
                "total_gpus": p.total_gpus,
                "demand_gpus": p.total_demand_gpus,
                "headroom": p.headroom,
                "monthly_cost": round(p.monthly_cost, 2),
                "utilization": round(p.utilization, 3),
            }
            for p in result.weekly_projections
        ],
    }


@app.post("/whatif/compare")
def whatif_compare(req: WhatIfCompareRequest):
    """Compare multiple what-if scenarios side by side."""
    scenarios = [
        WhatIfScenario(
            name=s.name,
            description=s.description,
            gpu_changes=[GPUChange(**c) for c in s.gpu_changes],
            team_growth=[TeamGrowth(**t) for t in s.team_growth],
            demand_multiplier=s.demand_multiplier,
            weeks_to_project=s.weeks_to_project,
        )
        for s in req.scenarios
    ]
    results = compare_whatif(scenarios, req.current_total_gpus, req.current_demand_gpus)
    return {
        "scenarios": [r.summary for r in results],
    }


@app.post("/monte-carlo")
def monte_carlo(req: MonteCarloRequest):
    """Run Monte Carlo simulation for reservation vs spot optimization."""
    pricing = GPUPricing(
        reserved_hourly=req.reserved_hourly,
        on_demand_hourly=req.on_demand_hourly,
        spot_hourly=req.spot_hourly,
        spot_availability=req.spot_availability,
    )
    sla = SLARequirements(min_availability=req.min_availability)
    mc_config = MonteCarloConfig(
        num_simulations=req.num_simulations,
        spot_availability_mean=req.spot_availability,
        spot_availability_std=req.spot_availability_std,
        spot_price_mean=req.spot_hourly,
        spot_price_std=req.spot_price_std,
        seed=req.seed,
    )

    if req.reserved_gpus is not None and req.on_demand_gpus is not None and req.spot_gpus is not None:
        # Run MC on a specific mix
        result = run_monte_carlo(
            peak_demand_gpus=req.peak_demand_gpus,
            avg_demand_gpus=req.avg_demand_gpus,
            reserved_gpus=req.reserved_gpus,
            on_demand_gpus=req.on_demand_gpus,
            spot_gpus=req.spot_gpus,
            pricing=pricing,
            sla=sla,
            config=mc_config,
        )
    else:
        # Optimize using MC
        result = optimize_with_monte_carlo(
            peak_demand_gpus=req.peak_demand_gpus,
            avg_demand_gpus=req.avg_demand_gpus,
            pricing=pricing,
            sla=sla,
            config=mc_config,
        )

    return result.summary


@app.post("/heatmap")
def heatmap(req: HeatmapRequest):
    """Generate demand heatmap (time-of-day x day-of-week)."""
    if req.records:
        heatmap_records = [HeatmapRecord(**r) for r in req.records]
    elif req.timestamps_hours and req.gpu_hours:
        if len(req.timestamps_hours) != len(req.gpu_hours):
            raise HTTPException(400, "timestamps_hours and gpu_hours must have same length")
        heatmap_records = heatmap_from_timestamps(
            req.timestamps_hours, req.gpu_hours, req.teams, req.epoch_offset_hours,
        )
    else:
        raise HTTPException(400, "Provide either 'records' or 'timestamps_hours'+'gpu_hours'")

    if req.by_team:
        team_heatmaps = generate_heatmap_by_team(heatmap_records)
        return {
            team: _heatmap_response(hm) for team, hm in team_heatmaps.items()
        }

    hm = generate_heatmap(heatmap_records)
    return _heatmap_response(hm)


def _heatmap_response(hm: DemandHeatmap) -> dict:
    return {
        "matrix": hm.matrix,
        "peak": {
            "hour": hm.peak_hour,
            "day": hm.day_labels[hm.peak_day],
            "value": hm.peak_value,
            "window": hm.peak_window,
        },
        "trough": {
            "hour": hm.trough_hour,
            "day": hm.day_labels[hm.trough_day],
            "value": hm.trough_value,
            "window": hm.trough_window,
        },
        "total_avg": hm.total_avg,
        "peak_to_trough_ratio": hm.peak_to_trough_ratio,
    }
