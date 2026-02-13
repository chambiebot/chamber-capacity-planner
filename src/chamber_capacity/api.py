"""FastAPI endpoints for Chamber Capacity Planner."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chamber_capacity.budget_planner import BudgetPlan, TeamRequest, plan_budget
from chamber_capacity.demand_forecaster import DemandForecaster, DemandRecord, ForecastResult
from chamber_capacity.queue_simulator import Job, SimulationResult, generate_synthetic_jobs, simulate_queue
from chamber_capacity.reservation_optimizer import (
    GPUPricing,
    ReservationMix,
    SLARequirements,
    compare_scenarios as compare_reservation_scenarios,
    optimize_reservation_mix,
)
from chamber_capacity.scenario_modeler import Scenario, ScenarioResult, evaluate_scenario

app = FastAPI(
    title="Chamber Capacity Planner",
    description="GPU capacity planning API for enterprise AI teams",
    version="0.1.0",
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


# --- Endpoints ----------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "service": "chamber-capacity-planner"}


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
