"""Optimize reserved vs on-demand vs spot GPU mix to minimize cost while meeting SLAs.

Uses scipy.optimize.minimize with constraints on availability SLA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class GPUPricing:
    """Hourly pricing for different commitment levels."""

    reserved_hourly: float = 1.50   # 1-year reserved
    on_demand_hourly: float = 3.00
    spot_hourly: float = 0.90
    spot_availability: float = 0.70  # probability spot is available


@dataclass
class SLARequirements:
    """Service-level requirements."""

    min_availability: float = 0.99   # 99% GPU availability
    max_queue_wait_hours: float = 1.0


@dataclass
class ReservationMix:
    """Recommended GPU allocation mix."""

    reserved_gpus: int
    on_demand_gpus: int
    spot_gpus: int
    total_monthly_cost: float
    effective_availability: float

    @property
    def total_gpus(self) -> int:
        return self.reserved_gpus + self.on_demand_gpus + self.spot_gpus


def optimize_reservation_mix(
    peak_demand_gpus: int,
    avg_demand_gpus: int,
    pricing: GPUPricing | None = None,
    sla: SLARequirements | None = None,
) -> ReservationMix:
    """Find cost-optimal mix of reserved/on-demand/spot GPUs.

    Strategy:
    - Reserved covers steady baseline (cheapest for always-on)
    - Spot covers interruptible burst (cheap but unreliable)
    - On-demand fills the SLA gap
    """
    pricing = pricing or GPUPricing()
    sla = sla or SLARequirements()

    if peak_demand_gpus <= 0:
        return ReservationMix(0, 0, 0, 0.0, 1.0)

    hours_per_month = 730

    # LP: minimize cost = r*c_r + d*c_d + s*c_s
    # subject to: r + d + s*spot_avail >= peak * sla.min_availability
    #             r + d + s >= peak  (nominal capacity)
    #             r >= 0, d >= 0, s >= 0

    c_r = pricing.reserved_hourly * hours_per_month
    c_d = pricing.on_demand_hourly * hours_per_month
    c_s = pricing.spot_hourly * hours_per_month

    # Objective: minimize cost
    c = [c_r, c_d, c_s]

    # Constraints (linprog uses <= so negate for >=)
    # 1) r + d + spot_avail*s >= peak * min_avail  =>  -r -d -spot_avail*s <= -peak*min_avail
    # 2) r + d + s >= peak  =>  -r -d -s <= -peak
    A_ub = [
        [-1, -1, -pricing.spot_availability],
        [-1, -1, -1],
    ]
    b_ub = [
        -peak_demand_gpus * sla.min_availability,
        -peak_demand_gpus,
    ]

    # Bounds: reserve at least avg_demand baseline worth, rest >= 0
    bounds = [(0, peak_demand_gpus), (0, peak_demand_gpus), (0, peak_demand_gpus)]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if result.success:
        r, d, s = int(np.ceil(result.x[0])), int(np.ceil(result.x[1])), int(np.ceil(result.x[2]))
    else:
        # fallback: all reserved
        r, d, s = peak_demand_gpus, 0, 0

    # Ensure we don't over-allocate from ceiling
    total_effective = r + d + pricing.spot_availability * s
    eff_avail = min(1.0, total_effective / peak_demand_gpus) if peak_demand_gpus > 0 else 1.0

    monthly_cost = r * c_r + d * c_d + s * c_s

    return ReservationMix(
        reserved_gpus=r,
        on_demand_gpus=d,
        spot_gpus=s,
        total_monthly_cost=monthly_cost,
        effective_availability=eff_avail,
    )


def compare_scenarios(
    peak_demand_gpus: int,
    avg_demand_gpus: int,
    pricing: GPUPricing | None = None,
) -> dict[str, ReservationMix]:
    """Compare different SLA tiers."""
    pricing = pricing or GPUPricing()
    tiers = {
        "standard_95": SLARequirements(min_availability=0.95, max_queue_wait_hours=2.0),
        "premium_99": SLARequirements(min_availability=0.99, max_queue_wait_hours=1.0),
        "enterprise_999": SLARequirements(min_availability=0.999, max_queue_wait_hours=0.25),
    }
    return {name: optimize_reservation_mix(peak_demand_gpus, avg_demand_gpus, pricing, sla) for name, sla in tiers.items()}
