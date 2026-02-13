# Chamber Capacity Planner

GPU capacity planning tool for enterprise AI teams. Built by [Chamber](https://usechamber.io) (YC W26).

## Modules

| Module | Description |
|--------|-------------|
| `demand_forecaster` | Predict future GPU demand using linear regression + weekly seasonality + team growth |
| `reservation_optimizer` | Optimize reserved/on-demand/spot GPU mix to minimize cost while meeting SLAs |
| `queue_simulator` | Discrete-event simulation of GPU job queues — predict wait times |
| `budget_planner` | Allocate GPUs across teams within a monthly budget |
| `scenario_modeler` | "What if" analysis: add GPUs, scale demand, change pricing, etc. |

## Quick Start

```bash
pip install -e ".[dev]"
```

### CLI

```bash
# Optimize reservation mix
chamber-capacity optimize --peak 64 --avg 40 --sla 0.99

# Simulate job queue
chamber-capacity simulate --gpus 32 --jobs 200

# Run what-if scenario
chamber-capacity scenario --gpu-delta 16 --peak 64 --current 64

# Start API server
chamber-capacity serve --port 8000
```

### API

```bash
# Health check
curl localhost:8000/health

# Optimize reservations
curl -X POST localhost:8000/optimize-reservations \
  -H "Content-Type: application/json" \
  -d '{"peak_demand_gpus": 64, "avg_demand_gpus": 40}'

# Simulate queue
curl -X POST localhost:8000/simulate-queue \
  -H "Content-Type: application/json" \
  -d '{"total_gpus": 32, "num_synthetic_jobs": 200}'

# Plan budget
curl -X POST localhost:8000/plan-budget \
  -H "Content-Type: application/json" \
  -d '{"monthly_budget": 100000, "team_requests": [{"team": "ml", "requested_gpus": 16, "priority": 3, "min_gpus": 4, "gpu_type": "H100"}]}'
```

## Tests

```bash
pytest tests/ -v
```

## Architecture

- **Demand Forecaster**: sklearn LinearRegression with engineered features (trend + weekly/daily Fourier terms). Supports per-team forecasting and compounding growth.
- **Reservation Optimizer**: scipy linprog to minimize cost subject to availability constraints. Considers spot preemption probability.
- **Queue Simulator**: Priority-aware discrete-event simulation (M/G/c queue model). Computes wait time percentiles and utilization.
- **Budget Planner**: Two-phase allocation — guarantee minimums first, then distribute remaining budget proportional to priority-weighted demand.
- **Scenario Modeler**: Composable what-if engine that chains forecaster, optimizer, and simulator to evaluate capacity changes.
