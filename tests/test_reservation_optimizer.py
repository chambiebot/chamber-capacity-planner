"""Tests for reservation_optimizer module."""

from chamber_capacity.reservation_optimizer import (
    GPUPricing,
    SLARequirements,
    compare_scenarios,
    optimize_reservation_mix,
)


def test_basic_optimization():
    mix = optimize_reservation_mix(64, 40)
    assert mix.total_gpus >= 64
    assert mix.reserved_gpus >= 0
    assert mix.on_demand_gpus >= 0
    assert mix.spot_gpus >= 0
    assert mix.total_monthly_cost > 0
    assert mix.effective_availability >= 0.99


def test_zero_demand():
    mix = optimize_reservation_mix(0, 0)
    assert mix.total_gpus == 0
    assert mix.total_monthly_cost == 0


def test_spot_heavy_when_cheap():
    pricing = GPUPricing(reserved_hourly=3.0, on_demand_hourly=5.0, spot_hourly=0.10, spot_availability=0.9)
    mix = optimize_reservation_mix(32, 20, pricing)
    # Should favor spot given the extreme price advantage
    assert mix.spot_gpus > 0
    assert mix.total_monthly_cost > 0


def test_higher_sla_costs_more():
    low = optimize_reservation_mix(64, 40, sla=SLARequirements(min_availability=0.90))
    high = optimize_reservation_mix(64, 40, sla=SLARequirements(min_availability=0.999))
    assert high.total_monthly_cost >= low.total_monthly_cost


def test_compare_scenarios():
    results = compare_scenarios(64, 40)
    assert "standard_95" in results
    assert "premium_99" in results
    assert "enterprise_999" in results
    # Enterprise should cost >= standard
    assert results["enterprise_999"].total_monthly_cost >= results["standard_95"].total_monthly_cost


def test_all_reserved_fallback():
    """With spot unavailable, should still produce valid result."""
    pricing = GPUPricing(spot_availability=0.0, spot_hourly=100.0)
    mix = optimize_reservation_mix(16, 10, pricing)
    assert mix.total_gpus >= 16
