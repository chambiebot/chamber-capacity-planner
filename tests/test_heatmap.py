"""Tests for heatmap module — demand heatmap generator."""

import math

from chamber_capacity.heatmap import (
    DemandHeatmap,
    HeatmapRecord,
    generate_heatmap,
    generate_heatmap_by_team,
    heatmap_from_timestamps,
)


def _make_records(n=500):
    """Generate synthetic heatmap records with weekday/business-hours peak pattern."""
    records = []
    for i in range(n):
        hour = i % 24
        day = (i // 24) % 7
        # Business hours (9-17) on weekdays are busier
        is_business = 9 <= hour <= 17 and day < 5
        gpu_hours = 80.0 if is_business else 20.0
        # Add some noise
        gpu_hours += (i % 7) * 2
        records.append(HeatmapRecord(hour_of_day=hour, day_of_week=day, gpu_hours=gpu_hours))
    return records


def test_basic_heatmap():
    records = _make_records()
    hm = generate_heatmap(records)
    assert len(hm.matrix) == 7
    assert all(len(row) == 24 for row in hm.matrix)
    assert hm.peak_value >= hm.trough_value
    assert hm.total_avg > 0


def test_peak_during_business_hours():
    records = _make_records()
    hm = generate_heatmap(records)
    # Peak should be during business hours on a weekday
    assert 9 <= hm.peak_hour <= 17
    assert hm.peak_day < 5  # weekday


def test_trough_outside_business():
    records = _make_records()
    hm = generate_heatmap(records)
    # Trough should be outside business hours or on weekend
    is_off_hours = hm.trough_hour < 9 or hm.trough_hour > 17
    is_weekend = hm.trough_day >= 5
    assert is_off_hours or is_weekend


def test_peak_to_trough_ratio():
    records = _make_records()
    hm = generate_heatmap(records)
    assert hm.peak_to_trough_ratio > 1.0


def test_empty_records():
    hm = generate_heatmap([])
    assert hm.peak_value == 0.0
    assert hm.trough_value == 0.0
    assert hm.total_avg == 0.0


def test_single_record():
    records = [HeatmapRecord(hour_of_day=10, day_of_week=2, gpu_hours=50.0)]
    hm = generate_heatmap(records)
    assert hm.peak_hour == 10
    assert hm.peak_day == 2
    assert hm.peak_value == 50.0


def test_heatmap_by_team():
    records = []
    for i in range(200):
        hour = i % 24
        day = (i // 24) % 7
        records.append(HeatmapRecord(hour_of_day=hour, day_of_week=day, gpu_hours=50.0, team="ml"))
        records.append(HeatmapRecord(hour_of_day=hour, day_of_week=day, gpu_hours=30.0, team="data"))

    team_heatmaps = generate_heatmap_by_team(records)
    assert "ml" in team_heatmaps
    assert "data" in team_heatmaps
    assert team_heatmaps["ml"].peak_value >= team_heatmaps["data"].peak_value


def test_heatmap_from_timestamps():
    # Generate 7 days of data at 1-hour intervals
    timestamps = [float(i) for i in range(168)]  # 7 days * 24 hours
    gpu_hours = [50 + 30 * math.sin(2 * math.pi * t / 24) for t in timestamps]

    records = heatmap_from_timestamps(timestamps, gpu_hours)
    assert len(records) == 168

    hm = generate_heatmap(records)
    assert hm.total_avg > 0
    assert len(hm.matrix) == 7


def test_heatmap_from_timestamps_with_teams():
    timestamps = [float(i) for i in range(48)]
    gpu_hours = [40.0] * 48
    teams = ["ml" if i % 2 == 0 else "data" for i in range(48)]

    records = heatmap_from_timestamps(timestamps, gpu_hours, teams)
    assert len(records) == 48

    team_hm = generate_heatmap_by_team(records)
    assert "ml" in team_hm
    assert "data" in team_hm


def test_heatmap_from_timestamps_with_offset():
    # offset=48 means t=0 starts at Wednesday 00:00
    timestamps = [float(i) for i in range(24)]
    gpu_hours = [100.0] * 24

    records = heatmap_from_timestamps(timestamps, gpu_hours, epoch_offset_hours=48.0)
    # All records should be day_of_week=2 (Wednesday, since 48/24=2)
    for r in records:
        assert r.day_of_week == 2


def test_peak_window_format():
    records = [HeatmapRecord(hour_of_day=14, day_of_week=1, gpu_hours=100.0)]
    hm = generate_heatmap(records)
    assert hm.peak_window == "Tuesday 14:00"


def test_matrix_values_non_negative():
    records = _make_records()
    hm = generate_heatmap(records)
    for row in hm.matrix:
        for val in row:
            assert val >= 0
