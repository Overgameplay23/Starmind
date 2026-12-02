"""
scheduler.py — the decisions.

The simulator steps time forward one minute at a time. Each step:

    1. New jobs arrive and join the queue.
    2. Jobs that can no longer finish before their deadline are dropped (missed).
    3. If the processor is idle, the POLICY picks a job to start (or nothing).
    4. The power system protects itself: if running compute would push the
       battery below its floor, the compute load is shed (job paused). If a
       thermal model is on, an over-temperature chip is throttled the same way.
    5. The battery absorbs net power = solar - bus - compute, and the radiator
       absorbs the heat.

Only step 3 differs between policies. Everything else is shared, so the
comparison is fair: same orbit, same physics, same job arrivals.

The Spacecraft class holds those five steps. simulate() runs it in a loop as
fast as the CPU allows. flatsat/ runs the same class from a real clock with a
real GPU as the payload, so the flight code and the simulator can't drift apart.

Policies
--------
greedy         start the most important job the moment the processor is free
sunlight_only  compute only while the array is producing
threshold      priority-1 jobs anytime; others in sunlight, or in eclipse if
               state of charge >= a fixed threshold (the classic heuristic)
predictive     look one orbit ahead: start a job only if the *projected*
               battery never dips below floor + margin. No magic threshold;
               the orbit is predictable, so we calculate instead of guess.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .orbit_power import (
    Battery,
    OrbitPowerConfig,
    project_energy,
    solar_input_w,
    sunlight_mask,
)
from .thermal import Radiator, environment_heat_w, project_radiator
from .workload_profile import DEFAULT_MIX, SYNTHETIC_PROFILES, JobProfile

MINUTES_PER_WEEK = 7 * 24 * 60


# ----------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Arrival:
    job_id: int
    arrival_min: float
    profile: JobProfile

    @property
    def deadline_min(self) -> float:
        return self.arrival_min + self.profile.deadline_min


@dataclass
class Job:
    arrival: Arrival
    remaining_min: float
    start_min: float | None = None
    finish_min: float | None = None

    @property
    def profile(self) -> JobProfile:
        return self.arrival.profile

    @property
    def deadline_min(self) -> float:
        return self.arrival.deadline_min

    def sort_key(self):
        # Most important first, then earliest deadline first (EDF).
        return (self.profile.priority, self.deadline_min, self.arrival.job_id)


def make_job_stream(
    duration_min: float = MINUTES_PER_WEEK,
    seed: int = 0,
    rate_per_min: float = 0.08,
    profiles: list[JobProfile] = SYNTHETIC_PROFILES,
    mix: list[float] = DEFAULT_MIX,
    dt_min: float = 1.0,
) -> list[Arrival]:
    """
    Poisson arrivals: each minute, the number of new jobs is Poisson(rate * dt).
    The same seed gives the same stream, so every policy faces identical work.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(duration_min / dt_min)
    counts = rng.poisson(rate_per_min * dt_min, size=n_steps)
    total = int(counts.sum())
    types = rng.choice(len(profiles), size=total, p=np.asarray(mix) / sum(mix))
    arrivals, k = [], 0
    for step, c in enumerate(counts):
        for _ in range(c):
            arrivals.append(Arrival(k, step * dt_min, profiles[types[k]]))
            k += 1
    return arrivals


# ----------------------------------------------------------------------
# Policies
# ----------------------------------------------------------------------
@dataclass
class Context:
    """What a policy is allowed to see when it decides."""

    step: int
    t_min: float
    cfg: OrbitPowerConfig
    energy_wh: float
    in_sun: bool
    queue: list[Job]  # already sorted by Job.sort_key
    solar_w: np.ndarray  # full precomputed array output (the orbit is predictable)
    temp_rad_c: float | None = None  # None when the thermal model is off
    environment_w: np.ndarray | None = None  # external heating, also predictable

    @property
    def soc(self) -> float:
        return self.energy_wh / self.cfg.battery_capacity_wh


Policy = Callable[[Context], "Job | None"]


def greedy() -> Policy:
    def choose(ctx: Context):
        return ctx.queue[0] if ctx.queue else None

    choose.__name__ = "greedy"
    return choose


def sunlight_only() -> Policy:
    def choose(ctx: Context):
        return ctx.queue[0] if (ctx.queue and ctx.in_sun) else None

    choose.__name__ = "sunlight_only"
    return choose


def threshold(eclipse_soc_threshold: float = 0.55) -> Policy:
    def choose(ctx: Context):
        if not ctx.queue or ctx.soc <= ctx.cfg.floor_soc:
            return None
        job = ctx.queue[0]
        if job.profile.priority == 1 or ctx.in_sun or ctx.soc >= eclipse_soc_threshold:
            return job
        return None

    choose.__name__ = f"threshold_{int(eclipse_soc_threshold * 100)}"
    return choose


def predictive(
    margin_wh: float = 0.5,
    priority1_margin_wh: float = 0.0,
    thermal_margin_c: float | None = None,
    priority1_thermal_margin_c: float = 0.0,
    heat_ceilings_c: dict[int, float] | None = None,
) -> Policy:
    """
    Admission test, for each candidate job in priority order:

        project the battery one orbit ahead assuming
            load = bus + (this job for its runtime)
        admit if  min(projected energy) >= floor + margin

    Priority-1 jobs use a smaller margin (default 0), so important work only
    waits when it would genuinely break the floor. If the head of the queue
    doesn't fit, a smaller job behind it may (this is called backfilling).

    With thermal_margin_c set, a job must also keep the chip below its limit
    minus that margin for the whole run. The margin does what the energy margin
    does: low-priority work stops early, so headroom is left for priority-1 jobs.
    This one turns out to lose work; see results/thermal.md.

    With heat_ceilings_c set (priority -> degrees below the chip limit), each
    priority has its own temperature ceiling instead. A job may run while the chip
    is under its ceiling and steps aside as soon as it isn't, keeping its progress.
    Heat recovers in minutes, so a short pause costs far less than a refusal.
    """

    def too_hot(ctx: Context, job: Job) -> bool:
        tc, p = ctx.cfg.thermal, job.profile
        ceiling = tc.chip_limit_c - heat_ceilings_c[p.priority]
        return ctx.temp_rad_c + tc.chip_k_per_w * p.power_w > ceiling

    def choose(ctx: Context):
        if not ctx.queue:
            return None
        cfg = ctx.cfg
        steps_per_orbit = int(math.ceil(cfg.period_min / cfg.dt_min))
        watch_heat = thermal_margin_c is not None and cfg.thermal is not None
        verdict: dict[tuple, bool] = {}  # jobs of the same type share one projection
        for job in ctx.queue:
            if heat_ceilings_c is not None and too_hot(ctx, job):
                continue
            p = job.profile
            margin = priority1_margin_wh if p.priority == 1 else margin_wh
            heat_margin = priority1_thermal_margin_c if p.priority == 1 else thermal_margin_c
            key = (p.power_w, job.remaining_min, margin, heat_margin)
            if key not in verdict:
                run_steps = int(math.ceil(job.remaining_min / cfg.dt_min))
                horizon = steps_per_orbit + run_steps
                solar = ctx.solar_w[ctx.step : ctx.step + horizon]
                load = np.full(len(solar), cfg.bus_load_w + cfg.payload_idle_w)
                load[:run_steps] = cfg.bus_load_w + p.power_w
                traj = project_energy(ctx.energy_wh, solar - load, cfg)
                fits = traj.min() >= cfg.floor_wh + margin
                if fits and watch_heat:
                    tc = cfg.thermal
                    env = ctx.environment_w[ctx.step : ctx.step + run_steps]
                    temps = project_radiator(ctx.temp_rad_c, load[:run_steps], env, tc, cfg.dt_min * 60.0)
                    fits = temps.max() + tc.chip_k_per_w * p.power_w <= tc.chip_limit_c - heat_margin
                verdict[key] = fits
            if verdict[key]:
                return job
        return None

    suffix = "" if thermal_margin_c is None else f"_t{thermal_margin_c:g}"
    if heat_ceilings_c is not None:
        suffix = "_tiered"
        choose.yields = too_hot
    choose.__name__ = f"predictive_m{margin_wh:g}{suffix}"
    return choose


def default_policies() -> list[Policy]:
    return [greedy(), sunlight_only(), threshold(0.55), predictive(0.5)]


# ----------------------------------------------------------------------
# Simulator
# ----------------------------------------------------------------------
@dataclass
class SimResult:
    policy: str
    arrived: int
    completed: int
    missed: int
    missed_by_priority: dict[int, int]
    value_fraction: float  # value of finished work / value of all work that arrived
    preemptions: int
    min_soc: float
    load_shed_min: float  # minutes compute was paused by battery protection
    brownout_min: float  # minutes the BUS could not be served (battery empty)
    wasted_solar_wh: float  # sunlight dumped: battery full, or more than the charge-rate limit allows
    compute_energy_wh: float
    mean_dod: float  # average per-orbit depth of discharge
    max_dod: float
    battery_life_years: float
    t_min: np.ndarray = field(repr=False)
    soc: np.ndarray = field(repr=False)
    in_sun: np.ndarray = field(repr=False)
    compute_w: np.ndarray = field(repr=False)
    queue_len: np.ndarray = field(repr=False)
    thermal_throttle_min: float = 0.0  # minutes compute was paused by over-temperature
    max_chip_c: float = float("nan")
    temp_rad_c: np.ndarray | None = field(default=None, repr=False)
    temp_chip_c: np.ndarray | None = field(default=None, repr=False)


class Spacecraft:
    """
    One spacecraft, advanced one step at a time.

      begin_step()   steps 1-4: decides which job runs this step, returns it
      finish_step()  step 5: books what happened to the battery, heat and job

    Between the two calls the job "runs". In simulate() that takes no time and
    costs exactly what the profile says. In flatsat/ a real GPU does the work for
    one tick of a real clock, and finish_step() gets what the hardware measured.
    """

    def __init__(
        self,
        cfg: OrbitPowerConfig,
        arrivals: list[Arrival],
        policy: Policy,
        duration_min: float = MINUTES_PER_WEEK,
        hardware_load_shedding: bool = True,
    ):
        self.cfg, self.arrivals, self.policy = cfg, arrivals, policy
        self.hardware_load_shedding = hardware_load_shedding
        self.dt = cfg.dt_min
        self.dt_h = self.dt / 60.0
        self.n = int(duration_min / self.dt)
        self.steps_per_orbit = int(math.ceil(cfg.period_min / self.dt))

        # Precompute the environment, plus one extra orbit for look-ahead.
        t_all = np.arange(self.n + 2 * self.steps_per_orbit + 1000) * self.dt
        self.solar_all = solar_input_w(t_all, cfg)
        self.sun_all = sunlight_mask(t_all, cfg)
        self.environment_all = environment_heat_w(t_all, cfg) if cfg.thermal else None

        self.batt = Battery(cfg)
        self.radiator = Radiator(cfg.thermal) if cfg.thermal else None
        self.queue: list[Job] = []
        self.running: Job | None = None
        self.next_arrival = 0
        self.completed = self.missed = self.preemptions = 0
        self.missed_by_p: dict[int, int] = {}
        self.value_done = 0.0
        self.shed_min = self.throttle_min = self.brownout_min = self.wasted = self.compute_e = 0.0
        self.max_chip_c = float("nan")

        self.i = 0
        self.solar_w = 0.0
        self.compute_w = 0.0  # what the payload is drawing this step
        self.job_active = False
        self.soc_tr = np.empty(self.n)
        self.comp_tr = np.zeros(self.n)
        self.q_tr = np.empty(self.n, dtype=int)
        self.rad_tr = np.empty(self.n)
        self.chip_tr = np.empty(self.n)

    @property
    def done(self) -> bool:
        return self.i >= self.n

    def _miss(self, job: Job) -> None:
        self.missed += 1
        pr = job.profile.priority
        self.missed_by_p[pr] = self.missed_by_p.get(pr, 0) + 1

    def begin_step(self) -> Job | None:
        cfg, dt, t = self.cfg, self.dt, self.i * self.dt

        # 1. arrivals
        added = False
        while self.next_arrival < len(self.arrivals) and self.arrivals[self.next_arrival].arrival_min <= t:
            a = self.arrivals[self.next_arrival]
            self.queue.append(Job(a, remaining_min=a.profile.runtime_min))
            self.next_arrival += 1
            added = True
        if added:
            self.queue.sort(key=Job.sort_key)

        # 2. drop jobs that can no longer make their deadline
        kept = []
        for job in self.queue:
            if t + job.remaining_min > job.deadline_min:
                self._miss(job)
            else:
                kept.append(job)
        self.queue = kept
        if self.running is not None and t + self.running.remaining_min > self.running.deadline_min:
            self._miss(self.running)  # abort: finishing late is worthless and costs energy
            self.running = None

        # 3. preemption: a more important job waiting pushes the running one
        #    back into the queue (it keeps its progress). Then the policy decides.
        if self.running is not None and self.queue and self.queue[0].profile.priority < self.running.profile.priority:
            self.queue.append(self.running)
            self.queue.sort(key=Job.sort_key)
            self.running = None
            self.preemptions += 1

        #    policy decision. A policy with a yields() rule may pause the running
        #    job first; it keeps its progress, like any preempted job.
        ctx = Context(
            self.i, t, cfg, self.batt.energy_wh, bool(self.sun_all[self.i]), self.queue, self.solar_all,
            self.radiator.temp_c if self.radiator else None, self.environment_all,
        )
        yields = getattr(self.policy, "yields", None)
        if self.running is not None and yields is not None and yields(ctx, self.running):
            self.queue.append(self.running)
            self.queue.sort(key=Job.sort_key)
            self.running = None
        if self.running is None and self.queue:
            choice = self.policy(ctx)
            if choice is not None:
                self.queue.remove(choice)
                self.running = choice
                self.running.start_min = t

        # 4. protection (independent of the policy, like a real EPS): pause
        #    compute if the battery is below its floor, or if this step of
        #    compute would push it below. Below the floor, every watt of sunlight
        #    goes to recharging. An over-temperature chip is paused the same way.
        self.solar_w = float(self.solar_all[self.i])
        compute = self.running.profile.power_w if self.running is not None else 0.0
        if compute > 0 and self.hardware_load_shedding:
            net = self.solar_w - cfg.bus_load_w - compute
            after = self.batt.energy_wh + min(net, 0.0) * self.dt_h / cfg.discharge_efficiency
            if self.batt.energy_wh < cfg.floor_wh or after < cfg.floor_wh:
                compute = 0.0
                self.shed_min += dt
        if compute > 0 and self.radiator and self.radiator.chip_c(compute) > cfg.thermal.chip_limit_c:
            compute = 0.0
            self.throttle_min += dt
        self.job_active = compute > 0
        self.compute_w = compute if self.job_active else cfg.payload_idle_w
        return self.running if self.job_active else None

    def finish_step(self, measured_payload_w: float | None = None, progress_min: float | None = None) -> None:
        """measured_payload_w and progress_min default to what the profile promised."""
        cfg, dt = self.cfg, self.dt
        if measured_payload_w is not None:
            self.compute_w = measured_payload_w
        compute = self.compute_w

        # 5. battery and heat
        res = self.batt.step(self.solar_w - cfg.bus_load_w - compute, self.dt_h)
        self.wasted += res.wasted_wh
        if res.unserved_wh > 1e-12:
            self.brownout_min += dt
        self.compute_e += compute * self.dt_h
        if self.radiator:
            self.radiator.step(cfg.bus_load_w + compute, float(self.environment_all[self.i]), dt * 60.0)
            chip = self.radiator.chip_c(compute)
            self.max_chip_c = chip if math.isnan(self.max_chip_c) else max(self.max_chip_c, chip)
            self.rad_tr[self.i], self.chip_tr[self.i] = self.radiator.temp_c, chip

        # progress the running job
        if self.running is not None and self.job_active:
            self.running.remaining_min -= dt if progress_min is None else progress_min
            if self.running.remaining_min <= 1e-9:
                self.running.finish_min = (self.i + 1) * dt
                self.completed += 1
                self.value_done += self.running.profile.value
                self.running = None

        self.soc_tr[self.i] = self.batt.soc
        self.comp_tr[self.i] = compute
        self.q_tr[self.i] = len(self.queue) + (self.running is not None)
        self.i += 1

    def result(self) -> SimResult:
        cfg, dt, n = self.cfg, self.dt, self.i
        soc = self.soc_tr[:n]

        # Per-orbit depth of discharge -> notional battery life
        dods = []
        for k in range(n // self.steps_per_orbit):
            window = soc[k * self.steps_per_orbit : (k + 1) * self.steps_per_orbit]
            dods.append(float(window.max() - window.min()))
        dods = np.array(dods) if dods else np.array([0.0])

        arrived = [a for a in self.arrivals if a.arrival_min < n * dt]
        total_value = sum(a.profile.value for a in arrived)
        return SimResult(
            policy=self.policy.__name__,
            arrived=len(arrived),
            completed=self.completed,
            missed=self.missed,
            missed_by_priority=dict(sorted(self.missed_by_p.items())),
            value_fraction=self.value_done / total_value if total_value else 1.0,
            preemptions=self.preemptions,
            min_soc=float(soc.min()) if n else self.batt.soc,  # n is 0 if a flight is stopped at once
            load_shed_min=self.shed_min,
            brownout_min=self.brownout_min,
            wasted_solar_wh=self.wasted,
            compute_energy_wh=self.compute_e,
            mean_dod=float(dods.mean()),
            max_dod=float(dods.max()),
            battery_life_years=battery_life_years(dods, cfg.period_min),
            t_min=np.arange(n) * dt,
            soc=soc,
            in_sun=self.sun_all[:n],
            compute_w=self.comp_tr[:n],
            queue_len=self.q_tr[:n],
            thermal_throttle_min=self.throttle_min,
            max_chip_c=self.max_chip_c,
            temp_rad_c=self.rad_tr[:n] if self.radiator else None,
            temp_chip_c=self.chip_tr[:n] if self.radiator else None,
        )


def simulate(
    cfg: OrbitPowerConfig,
    arrivals: list[Arrival],
    policy: Policy,
    duration_min: float = MINUTES_PER_WEEK,
    hardware_load_shedding: bool = True,
) -> SimResult:
    craft = Spacecraft(cfg, arrivals, policy, duration_min, hardware_load_shedding)
    while not craft.done:
        craft.begin_step()
        craft.finish_step()
    return craft.result()


# ----------------------------------------------------------------------
# Battery wear (notional)
# ----------------------------------------------------------------------
def cycles_to_failure(dod: float, n_ref: float = 30000.0, dod_ref: float = 0.25, k: float = 1.5) -> float:
    """
    Notional cycle-life curve: N(DoD) = n_ref * (dod_ref / DoD)^k.
    Shallower cycles -> many more of them. These constants are placeholders;
    replace them with the curve from your battery cell's datasheet.
    """
    return n_ref * (dod_ref / max(dod, 0.01)) ** k


def battery_life_years(dods: np.ndarray, period_min: float) -> float:
    """Miner's rule: each orbit uses up 1/N(DoD) of the battery's life."""
    damage_per_orbit = float(np.mean([1.0 / cycles_to_failure(d) for d in dods]))
    orbits_per_year = 365.25 * 24 * 60 / period_min
    return 1.0 / (damage_per_orbit * orbits_per_year)
