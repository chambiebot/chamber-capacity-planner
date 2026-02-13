"""Simulate GPU job queue with different allocations to predict wait times.

Discrete-event simulation of an M/G/c queue (multiple GPU servers).
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field


@dataclass
class Job:
    """A GPU job to be scheduled."""

    job_id: str
    submit_time: float  # hours
    gpu_count: int = 1
    duration_hours: float = 1.0
    priority: int = 0  # higher = more important
    team: str = "default"


@dataclass
class JobResult:
    """Result of a completed job."""

    job_id: str
    submit_time: float
    start_time: float
    end_time: float
    wait_time: float
    team: str


@dataclass
class SimulationResult:
    """Aggregate simulation results."""

    total_jobs: int
    completed_jobs: int
    avg_wait_time: float
    p50_wait_time: float
    p95_wait_time: float
    p99_wait_time: float
    max_wait_time: float
    avg_utilization: float
    jobs: list[JobResult] = field(default_factory=list)


def simulate_queue(
    jobs: list[Job],
    total_gpus: int,
    preemption: bool = False,
    seed: int | None = None,
) -> SimulationResult:
    """Run discrete-event queue simulation.

    Args:
        jobs: List of jobs to schedule.
        total_gpus: Total available GPUs.
        preemption: Whether higher-priority jobs can preempt lower ones.
        seed: Random seed for reproducibility.
    """
    if seed is not None:
        random.seed(seed)

    if total_gpus <= 0:
        raise ValueError("total_gpus must be positive")

    if not jobs:
        return SimulationResult(0, 0, 0, 0, 0, 0, 0, 0)

    # Sort by submit time, then by priority (descending)
    sorted_jobs = sorted(jobs, key=lambda j: (j.submit_time, -j.priority))

    available_gpus = total_gpus
    # (end_time, gpu_count) — min-heap of when GPUs free up
    gpu_releases: list[tuple[float, int]] = []
    completed: list[JobResult] = []
    waiting: list[Job] = []

    sim_start = sorted_jobs[0].submit_time
    sim_end = sim_start
    gpu_busy_hours = 0.0

    job_iter = iter(sorted_jobs)
    next_job = next(job_iter, None)

    current_time = sim_start

    while next_job is not None or waiting or gpu_releases:
        # Advance time to next event
        candidates = []
        if next_job is not None:
            candidates.append(next_job.submit_time)
        if gpu_releases:
            candidates.append(gpu_releases[0][0])

        if not candidates:
            break

        current_time = min(candidates)

        # Free GPUs that are done
        while gpu_releases and gpu_releases[0][0] <= current_time:
            _, freed = heapq.heappop(gpu_releases)
            available_gpus += freed

        # Enqueue newly arrived jobs
        while next_job is not None and next_job.submit_time <= current_time:
            waiting.append(next_job)
            next_job = next(job_iter, None)

        # Sort waiting by priority desc
        waiting.sort(key=lambda j: -j.priority)

        # Schedule what we can
        still_waiting = []
        for job in waiting:
            if job.gpu_count <= available_gpus:
                start = current_time
                end = start + job.duration_hours
                available_gpus -= job.gpu_count
                heapq.heappush(gpu_releases, (end, job.gpu_count))
                gpu_busy_hours += job.gpu_count * job.duration_hours
                completed.append(JobResult(
                    job_id=job.job_id,
                    submit_time=job.submit_time,
                    start_time=start,
                    end_time=end,
                    wait_time=start - job.submit_time,
                    team=job.team,
                ))
                sim_end = max(sim_end, end)
            else:
                still_waiting.append(job)
        waiting = still_waiting

    # Compute stats
    wait_times = sorted([j.wait_time for j in completed])
    n = len(wait_times)

    if n == 0:
        return SimulationResult(len(jobs), 0, 0, 0, 0, 0, 0, 0)

    total_sim_hours = max(sim_end - sim_start, 0.001)
    utilization = gpu_busy_hours / (total_gpus * total_sim_hours)

    return SimulationResult(
        total_jobs=len(jobs),
        completed_jobs=n,
        avg_wait_time=sum(wait_times) / n,
        p50_wait_time=wait_times[n // 2],
        p95_wait_time=wait_times[int(n * 0.95)],
        p99_wait_time=wait_times[int(n * 0.99)],
        max_wait_time=wait_times[-1],
        avg_utilization=min(1.0, utilization),
        jobs=completed,
    )


def generate_synthetic_jobs(
    num_jobs: int = 100,
    num_teams: int = 3,
    time_span_hours: float = 168,  # 1 week
    seed: int = 42,
) -> list[Job]:
    """Generate synthetic GPU jobs for testing."""
    rng = random.Random(seed)
    teams = [f"team-{i}" for i in range(num_teams)]
    jobs = []
    for i in range(num_jobs):
        jobs.append(Job(
            job_id=f"job-{i:04d}",
            submit_time=rng.uniform(0, time_span_hours),
            gpu_count=rng.choice([1, 1, 1, 2, 4, 8]),
            duration_hours=rng.expovariate(1 / 4),  # mean 4 hours
            priority=rng.randint(0, 5),
            team=rng.choice(teams),
        ))
    return jobs
