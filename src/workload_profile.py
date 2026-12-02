"""
workload_profile.py — what the jobs cost.

A JobProfile is a *type* of job (e.g. "run the object detector on one image").
It carries the four numbers the scheduler cares about:

    power_w       how hard the processor pulls while the job runs
    runtime_min   how long it runs
    priority      1 = most important
    deadline_min  how long after arrival the result is still useful

and one derived number, the only one the battery actually feels:

    energy_wh = power_w * runtime_min / 60

The SYNTHETIC profiles below are placeholders. Phase 2 replaces them with
numbers you measure yourself on a Raspberry Pi with an INA226 power monitor
(see measure/). Keep both sets so you can compare.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JobProfile:
    name: str
    power_w: float
    runtime_min: int
    priority: int
    deadline_min: int
    value: float  # how much finishing one is worth, for scoring

    @property
    def energy_wh(self) -> float:
        return self.power_w * self.runtime_min / 60.0


# Notional numbers. Not measurements. Power is the compute board's draw while
# running; the board is assumed power-gated (0 W) when idle.
SYNTHETIC_PROFILES: list[JobProfile] = [
    JobProfile("anomaly_check", power_w=3.0, runtime_min=2, priority=1, deadline_min=15, value=10.0),
    JobProfile("image_detect", power_w=4.0, runtime_min=6, priority=2, deadline_min=60, value=3.0),
    JobProfile("batch_compress", power_w=5.0, runtime_min=25, priority=3, deadline_min=300, value=1.0),
]

# Probability that an arriving job is each type (same order as the profiles).
DEFAULT_MIX: list[float] = [0.50, 0.35, 0.15]
HEAVY_MIX: list[float] = [0.30, 0.30, 0.40]


# Phase 2, measured: SmolLM2-135M (Q4_K_M) through Ollama on an RTX 5070 Ti Laptop
# GPU, on battery (GPU capped at 40 W), read from the GPU's hardware energy counter.
# That counter later failed (see flatsat/meters.py). A 2026-11-30 recalibration with the
# power sensor reads about 15 % lower; the gap is unresolved (README, Phase 2).
# Five 12 s runs per class, spread about 1 %. Raw rows: measure/results_gpu.csv.
# Power is the GPU's total draw while the job runs, so idle is already inside it.
# Runtime, priority, deadline and value are mission choices, kept from above.
MEASURED_PROFILES: list[JobProfile] = [
    JobProfile("telemetry_triage", power_w=29.1, runtime_min=2, priority=1, deadline_min=15, value=10.0),
    JobProfile("user_inference", power_w=30.6, runtime_min=6, priority=2, deadline_min=60, value=3.0),
    JobProfile("batch_summary", power_w=31.0, runtime_min=25, priority=3, deadline_min=300, value=1.0),
]
MEASURED_IDLE_W = 14.9  # model loaded, nothing running
MEASURED_TOKENS_PER_S = 280.0  # sustained, all three classes


def mean_energy_per_job_wh(profiles: list[JobProfile], mix: list[float]) -> float:
    return sum(p.energy_wh * w for p, w in zip(profiles, mix))


def mean_runtime_min(profiles: list[JobProfile], mix: list[float]) -> float:
    return sum(p.runtime_min * w for p, w in zip(profiles, mix))


def mean_running_power_w(profiles: list[JobProfile], mix: list[float]) -> float:
    """
    Average power while a job is running. Weighted by runtime, not by how often
    each class arrives: a 25 minute batch job spends far more time on the
    processor than a 2 minute triage job, so its power counts for more.
    """
    return sum(p.power_w * p.runtime_min * w for p, w in zip(profiles, mix)) / mean_runtime_min(profiles, mix)
