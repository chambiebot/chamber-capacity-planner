"""Demand heatmap generator — time-of-day x day-of-week usage patterns.

Generates heatmaps from historical demand records to identify peak usage
windows for capacity planning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class HeatmapRecord:
    """A single usage record with day-of-week and hour-of-day."""

    hour_of_day: int  # 0-23
    day_of_week: int  # 0=Monday, 6=Sunday
    gpu_hours: float
    team: str = "all"


@dataclass
class DemandHeatmap:
    """Heatmap of GPU demand by hour-of-day x day-of-week."""

    # 7 rows (days) x 24 cols (hours)
    matrix: list[list[float]]  # [day][hour] = avg gpu_hours
    peak_hour: int
    peak_day: int
    peak_value: float
    trough_hour: int
    trough_day: int
    trough_value: float
    total_avg: float
    peak_to_trough_ratio: float
    day_labels: list[str] = field(default_factory=lambda: [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ])

    @property
    def peak_window(self) -> str:
        return f"{self.day_labels[self.peak_day]} {self.peak_hour:02d}:00"

    @property
    def trough_window(self) -> str:
        return f"{self.day_labels[self.trough_day]} {self.trough_hour:02d}:00"


def generate_heatmap(records: list[HeatmapRecord]) -> DemandHeatmap:
    """Generate a demand heatmap from usage records.

    Args:
        records: List of HeatmapRecord with hour_of_day, day_of_week, gpu_hours.

    Returns:
        DemandHeatmap with the 7x24 matrix and peak/trough analysis.
    """
    if not records:
        matrix = [[0.0] * 24 for _ in range(7)]
        return DemandHeatmap(
            matrix=matrix,
            peak_hour=0, peak_day=0, peak_value=0.0,
            trough_hour=0, trough_day=0, trough_value=0.0,
            total_avg=0.0,
            peak_to_trough_ratio=1.0,
        )

    # Accumulate sums and counts
    sums = np.zeros((7, 24))
    counts = np.zeros((7, 24))

    for r in records:
        day = r.day_of_week % 7
        hour = r.hour_of_day % 24
        sums[day, hour] += r.gpu_hours
        counts[day, hour] += 1

    # Average (avoid division by zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        avg = np.where(counts > 0, sums / counts, 0.0)

    matrix = avg.tolist()
    total_avg = float(np.mean(avg[counts > 0])) if np.any(counts > 0) else 0.0

    # Find peak
    peak_idx = np.unravel_index(np.argmax(avg), avg.shape)
    peak_day, peak_hour = int(peak_idx[0]), int(peak_idx[1])
    peak_value = float(avg[peak_day, peak_hour])

    # Find trough (among cells that have data)
    if np.any(counts > 0):
        masked = np.where(counts > 0, avg, np.inf)
        trough_idx = np.unravel_index(np.argmin(masked), masked.shape)
        trough_day, trough_hour = int(trough_idx[0]), int(trough_idx[1])
        trough_value = float(avg[trough_day, trough_hour])
    else:
        trough_day, trough_hour, trough_value = 0, 0, 0.0

    ratio = peak_value / trough_value if trough_value > 0 else 1.0

    return DemandHeatmap(
        matrix=matrix,
        peak_hour=peak_hour,
        peak_day=peak_day,
        peak_value=round(peak_value, 2),
        trough_hour=trough_hour,
        trough_day=trough_day,
        trough_value=round(trough_value, 2),
        total_avg=round(total_avg, 2),
        peak_to_trough_ratio=round(ratio, 2),
    )


def generate_heatmap_by_team(records: list[HeatmapRecord]) -> dict[str, DemandHeatmap]:
    """Generate per-team heatmaps."""
    by_team: dict[str, list[HeatmapRecord]] = {}
    for r in records:
        by_team.setdefault(r.team, []).append(r)

    return {team: generate_heatmap(recs) for team, recs in by_team.items()}


def heatmap_from_timestamps(
    timestamps_hours: list[float],
    gpu_hours: list[float],
    teams: list[str] | None = None,
    epoch_offset_hours: float = 0.0,
) -> list[HeatmapRecord]:
    """Convert raw timestamp data into HeatmapRecords.

    Args:
        timestamps_hours: Hours since epoch/start.
        gpu_hours: GPU hours used at each timestamp.
        teams: Optional team labels per record.
        epoch_offset_hours: Offset to align timestamps to real clock
            (e.g., if t=0 is Monday 00:00, offset=0).

    Returns:
        List of HeatmapRecord ready for generate_heatmap().
    """
    records = []
    for i, (t, g) in enumerate(zip(timestamps_hours, gpu_hours)):
        # Convert timestamp to hour-of-day and day-of-week
        total_hours = t + epoch_offset_hours
        hour_of_day = int(total_hours % 24)
        day_of_week = int((total_hours // 24) % 7)
        team = teams[i] if teams else "all"
        records.append(HeatmapRecord(
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
            gpu_hours=g,
            team=team,
        ))
    return records
