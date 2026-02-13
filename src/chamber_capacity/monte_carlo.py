"""Monte Carlo simulation for reservation vs spot GPU optimization.

Simulates stochastic spot availability and pricing to produce cost/availability
distributions rather than single-point estimates.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from chamber_capacity.reservation_optimizer import GPUPricing, ReservationMix, SLARequirements


@dataclass
class MonteCarloConfig:
    """Configuration for Monte Carlo simulation."""

    num_simulations: int = 1000
    time_horizon_hours: int = 730  # 1 month
    spot_availability_mean: float = 0.70
    spot_availability_std: float = 0.15
    spot_price_mean: float = 0.90
    spot_price_std: float = 0.30
    demand_noise_std: float = 0.10  # fraction of demand
    seed: int = 42


@dataclass
class TrialResult:
    """Result of a single Monte Carlo trial."""

    total_cost: float
    effective_availability: float
    spot_interruptions: int
    unmet_demand_hours: float


@dataclass
class MonteCarloResult:
    """Aggregate Monte Carlo simulation results."""

    num_simulations: int
    # Cost distribution
    cost_mean: float
    cost_std: float
    cost_p5: float
    cost_p25: float
    cost_p50: float
    cost_p75: float
    cost_p95: float
    # Availability distribution
    availability_mean: float
    availability_p5: float
    availability_p50: float
    availability_p95: float
    # Risk metrics
    prob_sla_breach: float  # probability of missing SLA
    avg_spot_interruptions: float
    avg_unmet_demand_hours: float
    # Optimal mix recommendation
    recommended_reserved: int
    recommended_on_demand: int
    recommended_spot: int
    summary: dict = field(default_factory=dict)


def run_monte_carlo(
    peak_demand_gpus: int,
    avg_demand_gpus: int,
    reserved_gpus: int,
    on_demand_gpus: int,
    spot_gpus: int,
    pricing: GPUPricing | None = None,
    sla: SLARequirements | None = None,
    config: MonteCarloConfig | None = None,
) -> MonteCarloResult:
    """Run Monte Carlo simulation for a given GPU mix.

    Simulates spot availability fluctuations, demand noise, and spot price
    changes over the time horizon to produce cost and availability distributions.
    """
    pricing = pricing or GPUPricing()
    sla = sla or SLARequirements()
    config = config or MonteCarloConfig()

    rng = np.random.default_rng(config.seed)

    hours = config.time_horizon_hours
    trials: list[TrialResult] = []

    for _ in range(config.num_simulations):
        # Sample spot availability for this trial (clamp 0-1)
        trial_spot_avail = float(np.clip(
            rng.normal(config.spot_availability_mean, config.spot_availability_std),
            0.0, 1.0,
        ))

        # Sample spot price for this trial
        trial_spot_price = float(max(0.01, rng.normal(config.spot_price_mean, config.spot_price_std)))

        # Sample demand noise
        demand_noise = float(rng.normal(1.0, config.demand_noise_std))
        trial_demand = max(1, int(avg_demand_gpus * demand_noise))

        # Simulate hour-by-hour (simplified: sample spot availability per block)
        # We use 24-hour blocks for efficiency
        num_blocks = max(1, hours // 24)
        block_hours = hours / num_blocks

        total_cost = 0.0
        spot_interruptions = 0
        unmet_hours = 0.0
        met_hours = 0.0

        for _ in range(num_blocks):
            # Spot available this block?
            spot_available = rng.random() < trial_spot_avail
            actual_spot = spot_gpus if spot_available else 0

            if not spot_available and spot_gpus > 0:
                spot_interruptions += 1

            # Total available GPUs
            available = reserved_gpus + on_demand_gpus + actual_spot

            # Demand for this block (with some variance)
            block_demand = max(1, int(trial_demand * (1 + 0.05 * rng.standard_normal())))

            if available >= block_demand:
                met_hours += block_hours
            else:
                unmet = block_demand - available
                unmet_hours += unmet * block_hours / block_demand
                met_hours += (block_demand - unmet) * block_hours / block_demand

            # Cost for this block
            block_cost = (
                reserved_gpus * pricing.reserved_hourly * block_hours
                + on_demand_gpus * pricing.on_demand_hourly * block_hours
                + actual_spot * trial_spot_price * block_hours
            )
            total_cost += block_cost

        total_hours = num_blocks * block_hours
        eff_avail = met_hours / total_hours if total_hours > 0 else 1.0

        trials.append(TrialResult(
            total_cost=total_cost,
            effective_availability=eff_avail,
            spot_interruptions=spot_interruptions,
            unmet_demand_hours=unmet_hours,
        ))

    # Aggregate results
    costs = np.array([t.total_cost for t in trials])
    avails = np.array([t.effective_availability for t in trials])
    interrupts = np.array([t.spot_interruptions for t in trials])
    unmet = np.array([t.unmet_demand_hours for t in trials])

    sla_breaches = int(np.sum(avails < sla.min_availability))
    prob_breach = sla_breaches / config.num_simulations

    result = MonteCarloResult(
        num_simulations=config.num_simulations,
        cost_mean=float(np.mean(costs)),
        cost_std=float(np.std(costs)),
        cost_p5=float(np.percentile(costs, 5)),
        cost_p25=float(np.percentile(costs, 25)),
        cost_p50=float(np.percentile(costs, 50)),
        cost_p75=float(np.percentile(costs, 75)),
        cost_p95=float(np.percentile(costs, 95)),
        availability_mean=float(np.mean(avails)),
        availability_p5=float(np.percentile(avails, 5)),
        availability_p50=float(np.percentile(avails, 50)),
        availability_p95=float(np.percentile(avails, 95)),
        prob_sla_breach=prob_breach,
        avg_spot_interruptions=float(np.mean(interrupts)),
        avg_unmet_demand_hours=float(np.mean(unmet)),
        recommended_reserved=reserved_gpus,
        recommended_on_demand=on_demand_gpus,
        recommended_spot=spot_gpus,
    )

    result.summary = {
        "num_simulations": config.num_simulations,
        "cost_mean": round(result.cost_mean, 2),
        "cost_p50": round(result.cost_p50, 2),
        "cost_p95": round(result.cost_p95, 2),
        "availability_mean": round(result.availability_mean, 4),
        "availability_p5": round(result.availability_p5, 4),
        "prob_sla_breach": round(result.prob_sla_breach, 4),
        "avg_spot_interruptions": round(result.avg_spot_interruptions, 1),
        "recommended_mix": {
            "reserved": reserved_gpus,
            "on_demand": on_demand_gpus,
            "spot": spot_gpus,
        },
    }

    return result


def optimize_with_monte_carlo(
    peak_demand_gpus: int,
    avg_demand_gpus: int,
    pricing: GPUPricing | None = None,
    sla: SLARequirements | None = None,
    config: MonteCarloConfig | None = None,
) -> MonteCarloResult:
    """Find optimal GPU mix using Monte Carlo simulation.

    Tests multiple candidate mixes and selects the one with lowest expected cost
    that meets the SLA target with high probability.
    """
    from chamber_capacity.reservation_optimizer import optimize_reservation_mix

    pricing = pricing or GPUPricing()
    sla = sla or SLARequirements()
    config = config or MonteCarloConfig()

    # Start from the LP-optimal solution
    base_mix = optimize_reservation_mix(peak_demand_gpus, avg_demand_gpus, pricing, sla)

    # Generate candidate mixes around the LP solution
    candidates: list[tuple[int, int, int]] = [
        (base_mix.reserved_gpus, base_mix.on_demand_gpus, base_mix.spot_gpus),
    ]

    # Variations: shift GPUs between categories
    for shift in [2, 4, 8]:
        r, d, s = base_mix.reserved_gpus, base_mix.on_demand_gpus, base_mix.spot_gpus
        # More reserved, less spot
        candidates.append((min(r + shift, peak_demand_gpus), d, max(0, s - shift)))
        # More spot, less reserved
        candidates.append((max(0, r - shift), d, s + shift))
        # More on-demand, less spot
        candidates.append((r, d + shift, max(0, s - shift)))
        # Less on-demand, more spot
        candidates.append((r, max(0, d - shift), s + shift))

    # Use fewer simulations for candidate screening
    screen_config = MonteCarloConfig(
        num_simulations=max(100, config.num_simulations // 5),
        time_horizon_hours=config.time_horizon_hours,
        spot_availability_mean=config.spot_availability_mean,
        spot_availability_std=config.spot_availability_std,
        spot_price_mean=config.spot_price_mean,
        spot_price_std=config.spot_price_std,
        demand_noise_std=config.demand_noise_std,
        seed=config.seed,
    )

    best_result: MonteCarloResult | None = None
    best_cost = float("inf")

    for r, d, s in candidates:
        if r < 0 or d < 0 or s < 0:
            continue
        if r + d + s < peak_demand_gpus:
            continue

        mc = run_monte_carlo(
            peak_demand_gpus=peak_demand_gpus,
            avg_demand_gpus=avg_demand_gpus,
            reserved_gpus=r,
            on_demand_gpus=d,
            spot_gpus=s,
            pricing=pricing,
            sla=sla,
            config=screen_config,
        )

        # Only consider mixes that meet SLA with >=90% probability
        if mc.prob_sla_breach <= 0.10 and mc.cost_mean < best_cost:
            best_cost = mc.cost_mean
            best_result = mc

    if best_result is None:
        # Fallback: just use LP solution
        best_result = run_monte_carlo(
            peak_demand_gpus=peak_demand_gpus,
            avg_demand_gpus=avg_demand_gpus,
            reserved_gpus=base_mix.reserved_gpus,
            on_demand_gpus=base_mix.on_demand_gpus,
            spot_gpus=base_mix.spot_gpus,
            pricing=pricing,
            sla=sla,
            config=config,
        )

    # Re-run winner with full simulation count
    final = run_monte_carlo(
        peak_demand_gpus=peak_demand_gpus,
        avg_demand_gpus=avg_demand_gpus,
        reserved_gpus=best_result.recommended_reserved,
        on_demand_gpus=best_result.recommended_on_demand,
        spot_gpus=best_result.recommended_spot,
        pricing=pricing,
        sla=sla,
        config=config,
    )

    return final
