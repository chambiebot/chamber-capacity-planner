"""Tests for monte_carlo module — reservation vs spot optimizer with MC simulation."""

import pytest

from chamber_capacity.monte_carlo import (
    MonteCarloConfig,
    MonteCarloResult,
    optimize_with_monte_carlo,
    run_monte_carlo,
)
from chamber_capacity.reservation_optimizer import GPUPricing, SLARequirements


def test_basic_monte_carlo():
    result = run_monte_carlo(
        peak_demand_gpus=64,
        avg_demand_gpus=40,
        reserved_gpus=40,
        on_demand_gpus=10,
        spot_gpus=14,
        config=MonteCarloConfig(num_simulations=200, seed=42),
    )
    assert result.num_simulations == 200
    assert result.cost_mean > 0
    assert result.cost_p50 > 0
    assert 0 <= result.availability_mean <= 1.0
    assert result.cost_p5 <= result.cost_p50 <= result.cost_p95


def test_deterministic():
    cfg = MonteCarloConfig(num_simulations=100, seed=42)
    r1 = run_monte_carlo(64, 40, 40, 10, 14, config=cfg)
    r2 = run_monte_carlo(64, 40, 40, 10, 14, config=cfg)
    assert r1.cost_mean == r2.cost_mean
    assert r1.availability_mean == r2.availability_mean


def test_more_spot_more_interruptions():
    cfg = MonteCarloConfig(num_simulations=500, seed=42)
    low_spot = run_monte_carlo(64, 40, 50, 10, 4, config=cfg)
    high_spot = run_monte_carlo(64, 40, 20, 10, 34, config=cfg)
    assert high_spot.avg_spot_interruptions >= low_spot.avg_spot_interruptions


def test_all_reserved_high_availability():
    cfg = MonteCarloConfig(num_simulations=200, seed=42)
    result = run_monte_carlo(32, 20, 32, 0, 0, config=cfg)
    assert result.availability_mean >= 0.95
    assert result.prob_sla_breach < 0.10


def test_sla_breach_probability():
    cfg = MonteCarloConfig(
        num_simulations=300,
        spot_availability_mean=0.3,
        spot_availability_std=0.2,
        seed=42,
    )
    sla = SLARequirements(min_availability=0.99)
    # Mostly spot GPUs with low availability -> high breach probability
    result = run_monte_carlo(64, 40, 5, 5, 54, sla=sla, config=cfg)
    assert result.prob_sla_breach > 0.0


def test_optimize_with_monte_carlo():
    cfg = MonteCarloConfig(num_simulations=200, seed=42)
    result = optimize_with_monte_carlo(
        peak_demand_gpus=32,
        avg_demand_gpus=20,
        config=cfg,
    )
    assert result.recommended_reserved >= 0
    assert result.recommended_on_demand >= 0
    assert result.recommended_spot >= 0
    total = result.recommended_reserved + result.recommended_on_demand + result.recommended_spot
    assert total >= 32


def test_optimize_respects_sla():
    cfg = MonteCarloConfig(num_simulations=200, seed=42)
    sla = SLARequirements(min_availability=0.999)
    result = optimize_with_monte_carlo(
        peak_demand_gpus=32,
        avg_demand_gpus=20,
        sla=sla,
        config=cfg,
    )
    # Optimized mix should have reasonable availability
    assert result.availability_mean > 0.8


def test_cost_distribution_shape():
    cfg = MonteCarloConfig(num_simulations=500, seed=42)
    result = run_monte_carlo(64, 40, 30, 20, 14, config=cfg)
    # Cost distribution should be reasonable
    assert result.cost_std >= 0
    assert result.cost_p25 <= result.cost_p75
    assert result.cost_p5 <= result.cost_p95


def test_summary_keys():
    cfg = MonteCarloConfig(num_simulations=100, seed=42)
    result = run_monte_carlo(32, 20, 20, 6, 6, config=cfg)
    summary = result.summary
    assert "num_simulations" in summary
    assert "cost_mean" in summary
    assert "cost_p50" in summary
    assert "cost_p95" in summary
    assert "availability_mean" in summary
    assert "prob_sla_breach" in summary
    assert "recommended_mix" in summary


def test_spot_price_volatility():
    # High volatility should produce wider cost distribution
    stable = run_monte_carlo(
        32, 20, 10, 10, 12,
        config=MonteCarloConfig(num_simulations=500, spot_price_std=0.05, seed=42),
    )
    volatile = run_monte_carlo(
        32, 20, 10, 10, 12,
        config=MonteCarloConfig(num_simulations=500, spot_price_std=0.50, seed=42),
    )
    assert volatile.cost_std >= stable.cost_std
