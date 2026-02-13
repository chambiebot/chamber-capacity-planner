"""Typer CLI for Chamber Capacity Planner."""

from __future__ import annotations

import json
import sys

import typer

app = typer.Typer(name="chamber-capacity", help="GPU capacity planning CLI for Chamber")


@app.command()
def forecast(
    data_file: str = typer.Option(..., "--data", "-d", help="JSON file with historical records"),
    hours_ahead: int = typer.Option(168, "--hours", "-h", help="Hours to forecast ahead"),
    growth_rate: float = typer.Option(0.0, "--growth", "-g", help="Weekly growth rate"),
):
    """Forecast GPU demand from historical data."""
    from chamber_capacity.demand_forecaster import DemandForecaster, DemandRecord

    with open(data_file) as f:
        raw = json.load(f)

    records = [DemandRecord(**r) for r in raw]
    forecaster = DemandForecaster(history=records)
    forecaster.fit()

    last_t = max(r.timestamp_hours for r in records)
    future = [last_t + i * 24 for i in range(1, hours_ahead // 24 + 1)]

    if growth_rate > 0:
        results = forecaster.predict_with_growth(future, growth_rate)
    else:
        results = forecaster.predict(future)

    typer.echo(json.dumps([
        {"t": r.timestamp_hours, "gpu_hours": round(r.predicted_gpu_hours, 1),
         "lower": round(r.lower_bound, 1), "upper": round(r.upper_bound, 1)}
        for r in results
    ], indent=2))


@app.command()
def optimize(
    peak: int = typer.Option(..., "--peak", "-p", help="Peak GPU demand"),
    avg: int = typer.Option(..., "--avg", "-a", help="Average GPU demand"),
    sla: float = typer.Option(0.99, "--sla", help="Minimum availability SLA"),
):
    """Optimize reserved/on-demand/spot GPU mix."""
    from chamber_capacity.reservation_optimizer import (
        SLARequirements,
        optimize_reservation_mix,
    )

    mix = optimize_reservation_mix(peak, avg, sla=SLARequirements(min_availability=sla))
    typer.echo(json.dumps({
        "reserved": mix.reserved_gpus,
        "on_demand": mix.on_demand_gpus,
        "spot": mix.spot_gpus,
        "total": mix.total_gpus,
        "monthly_cost": round(mix.total_monthly_cost, 2),
        "availability": round(mix.effective_availability, 4),
    }, indent=2))


@app.command()
def simulate(
    gpus: int = typer.Option(..., "--gpus", "-g", help="Total available GPUs"),
    jobs: int = typer.Option(100, "--jobs", "-j", help="Number of synthetic jobs"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
):
    """Simulate job queue and report wait times."""
    from chamber_capacity.queue_simulator import generate_synthetic_jobs, simulate_queue

    job_list = generate_synthetic_jobs(num_jobs=jobs, seed=seed)
    result = simulate_queue(job_list, gpus, seed=seed)
    typer.echo(json.dumps({
        "total_jobs": result.total_jobs,
        "completed": result.completed_jobs,
        "avg_wait": round(result.avg_wait_time, 2),
        "p95_wait": round(result.p95_wait_time, 2),
        "utilization": round(result.avg_utilization, 3),
    }, indent=2))


@app.command()
def budget(
    total: float = typer.Option(..., "--budget", "-b", help="Monthly budget in $"),
    requests_file: str = typer.Option(..., "--requests", "-r", help="JSON file with team requests"),
):
    """Plan GPU budget allocation across teams."""
    from chamber_capacity.budget_planner import TeamRequest, plan_budget

    with open(requests_file) as f:
        raw = json.load(f)

    reqs = [TeamRequest(**r) for r in raw]
    plan = plan_budget(total, reqs)

    typer.echo(json.dumps({
        "total_budget": plan.total_budget,
        "spent": round(plan.total_spent, 2),
        "remaining": round(plan.remaining_budget, 2),
        "allocations": [
            {"team": a.team, "gpus": a.allocated_gpus, "cost": round(a.monthly_cost, 2)}
            for a in plan.allocations
        ],
        "warnings": plan.warnings,
    }, indent=2))


@app.command()
def scenario(
    name: str = typer.Option("custom", "--name", "-n"),
    gpu_delta: int = typer.Option(0, "--gpu-delta", help="GPUs to add/remove"),
    demand_mult: float = typer.Option(1.0, "--demand-mult", help="Demand multiplier"),
    peak: int = typer.Option(64, "--peak", help="Baseline peak GPUs"),
    avg: int = typer.Option(40, "--avg", help="Baseline avg GPUs"),
    current: int = typer.Option(64, "--current", help="Current total GPUs"),
):
    """Run a what-if scenario analysis."""
    from chamber_capacity.scenario_modeler import Scenario, evaluate_scenario

    s = Scenario(name=name, description="CLI scenario", gpu_delta=gpu_delta, demand_multiplier=demand_mult)
    result = evaluate_scenario(s, peak, avg, current_total_gpus=current)
    typer.echo(json.dumps(result.summary, indent=2))


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
):
    """Start the API server."""
    import uvicorn
    from chamber_capacity.api import app as api_app
    uvicorn.run(api_app, host=host, port=port)


if __name__ == "__main__":
    app()
