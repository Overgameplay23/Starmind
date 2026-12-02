"""
flight.py — the flight loop: real hardware, simulated space.

Phase 3 of the roadmap. A spacecraft on a bench (a "FlatSat") runs its real
computer while everything it can't have on a desk is simulated around it:

    real       the payload's work, the watts it draws, how fast it really goes
    simulated  the orbit, the Sun, the battery, the radiator

Each tick is one simulated minute, played back in 1/speed of a real minute:

    1. Spacecraft.begin_step() decides what may run (the same scheduler as the
       simulator, including load shedding and thermal throttling).
    2. The payload does real work on that job for the length of the tick.
    3. The meter says how many joules that really took, and the payload says how
       much work really got done.
    4. Spacecraft.finish_step() books those real numbers into the simulated battery
       and radiator. A slow GPU delays jobs. A hungry GPU drains the battery.

Time compression, stated plainly: at 60x, one real second of GPU work stands for
one minute of orbit. The watts are real and the clock is fast, so a tick's real
power is booked as if it had been drawn for the whole simulated minute. A job
that "takes 6 minutes" is 6 real seconds of inference.

Compression has a limit. At 60x the idle ticks measured 17.7 W, near the settled
14.9 W. At 120x they measured 22-32 W, as much as a running job, which cooks the
simulated radiator and stalls the jobs. One likely cause: after work stops, a GPU
holds a high power state for a few real seconds, and that doesn't speed up with the
clock. But the 120x flights were metered with the energy counter that later failed
(see meters.py) and contain readings the hardware can't produce, so the cause isn't
settled. Until 120x is flown again with the power sensor, 60x is the fastest speed
with a valid flight; see MAX_HONEST_SPEED.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from src.orbit_power import OrbitPowerConfig, orbit_angle_deg
from src.scheduler import Arrival, Policy, SimResult, Spacecraft
from src.thermal import sustainable_duty

from .meters import check_power
from .payload import Payload

MAX_HONEST_SPEED = 60.0  # the fastest speed with a valid flight on the RTX 5070 Ti; see the module docstring


@dataclass
class Telemetry:
    """Everything the ground sees. Thread-safe: the dashboard reads while the loop writes."""

    meta: dict
    path: Path | None = None

    def __post_init__(self):
        self.ticks: list[dict] = []
        self.text = ""
        self.finished = False
        self._lock = threading.Lock()
        self._file = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("w", encoding="utf-8")
            self._write({"meta": self.meta})

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def push(self, tick: dict, text: str) -> None:
        with self._lock:
            self.ticks.append(tick)
            self.text = (self.text + text)[-6000:]
        if self._file is not None:
            self._write({**tick, "text": text})

    def since(self, index: int) -> dict:
        with self._lock:
            return {"ticks": self.ticks[index:], "text": self.text, "finished": self.finished}

    def finish(self, summary: dict) -> None:
        with self._lock:
            self.finished = True
            self.meta["summary"] = summary
        if self._file is not None:
            self._write({"summary": summary})
            self._file.close()


def status_line(craft: Spacecraft) -> str:
    """Live telemetry in words, so the triage job reads the actual spacecraft."""
    light = "sunlight" if craft.sun_all[craft.i] else "eclipse"
    heat = f"radiator {craft.radiator.temp_c:.0f} C, " if craft.radiator else ""
    return f"battery {craft.batt.soc * 100:.0f} percent, {heat}{light}, {len(craft.queue)} jobs queued"


def summarize(result: SimResult, tokens: int, payload_j: float, wall_s: float) -> dict:
    return {
        "policy": result.policy,
        "arrived": result.arrived,
        "completed": result.completed,
        "missed": result.missed,
        "priority1_missed": result.missed_by_priority.get(1, 0),
        "value_fraction": round(result.value_fraction, 4),
        "preemptions": result.preemptions,
        "min_soc": round(result.min_soc, 4),
        "load_shed_min": result.load_shed_min,
        "thermal_throttle_min": result.thermal_throttle_min,
        "max_chip_c": round(result.max_chip_c, 2),
        "wasted_solar_wh": round(result.wasted_solar_wh, 3),
        "work_units": tokens,
        "real_payload_joules": round(payload_j, 1),
        "real_wall_seconds": round(wall_s, 1),
        "joules_per_unit": round(payload_j / tokens, 4) if tokens else None,
    }


def run_flight(
    cfg: OrbitPowerConfig,
    arrivals: list[Arrival],
    policy: Policy,
    payload: Payload,
    meter,
    telemetry: Telemetry,
    duration_min: float,
    speed: float = 60.0,
    stop: threading.Event | None = None,
) -> tuple[SimResult, dict]:
    """
    Runs one mission in real time. With meter=None the payload's power comes from
    the job profiles, which is the check that this loop matches simulate().
    """
    stop = stop or threading.Event()
    craft = Spacecraft(cfg, arrivals, policy, duration_min)
    tick_s = cfg.dt_min * 60.0 / speed
    if meter and speed > MAX_HONEST_SPEED:
        print(f"warning: {speed:g}x is above the fastest speed with a valid flight ({MAX_HONEST_SPEED:g}x); idle power read high at 120x")
    units_per_min = payload.nominal_rate(tick_s) * tick_s / cfg.dt_min  # work one simulated minute should hold
    total_units = 0
    payload.start()

    started = time.perf_counter()
    next_tick = started
    meter_start = meter.joules() if meter else 0.0
    last_j, last_t = meter_start, started
    try:
        while not craft.done and not stop.is_set():
            i = craft.i
            job = craft.begin_step()
            payload.assign(job.arrival.job_id if job else None, job.profile.name if job else None, status_line(craft))

            next_tick += tick_s
            time.sleep(max(0.0, next_tick - time.perf_counter()))

            now = time.perf_counter()
            measured_w = None
            if meter:
                joules = meter.joules()
                measured_w = check_power(meter, (joules - last_j) / (now - last_t), f"on tick {i}")
                last_j = joules
            last_t = now

            units = payload.take_units()
            total_units += units
            progress = units / units_per_min if job else None
            protected = craft.running is not None and job is None
            name = job.profile.name if job else None
            craft.finish_step(measured_w, progress)

            tick = {
                "i": i,
                "t_min": round(i * cfg.dt_min, 2),
                "orbit": round(i * cfg.dt_min / cfg.period_min, 3),
                "theta_deg": round(float(orbit_angle_deg(i * cfg.dt_min, cfg)), 1),
                "sun": bool(craft.sun_all[i]),
                "solar_w": round(craft.solar_w, 2),
                "payload_w": round(craft.compute_w, 2),
                "soc": round(craft.batt.soc, 4),
                "rad_c": round(craft.radiator.temp_c, 2) if craft.radiator else None,
                "chip_c": round(float(craft.chip_tr[i]), 2) if craft.radiator else None,
                "job": name,
                "held": protected,
                "units": units,
                "queue": int(craft.q_tr[i]),
                "done": craft.completed,
                "missed": craft.missed,
                "p1_missed": craft.missed_by_p.get(1, 0),
                "throttle_min": craft.throttle_min,
                "shed_min": craft.shed_min,
                **(meter.snapshot() if meter else {}),
            }
            telemetry.push(tick, payload.take_text())
    finally:
        payload.stop()

    wall_s = time.perf_counter() - started
    payload_j = (meter.joules() - meter_start) if meter else 0.0
    result = craft.result()
    summary = summarize(result, total_units, payload_j, wall_s)
    telemetry.finish(summary)
    return result, summary


def mission_meta(cfg: OrbitPowerConfig, policy_name: str, speed: float, duration_min: float, payload: Payload, meter, active_w: float, seed: int) -> dict:
    tc = cfg.thermal
    return {
        "mission": "Starmind Mini",
        "policy": policy_name,
        "speed": speed,
        "duration_min": duration_min,
        "seed": seed,
        "period_min": round(cfg.period_min, 3),
        "eclipse_min": round(cfg.eclipse_min, 3),
        "altitude_km": cfg.altitude_km,
        "beta_deg": cfg.beta_deg,
        "array_peak_w": cfg.array_peak_w,
        "bus_w": cfg.bus_load_w,
        "battery_wh": cfg.battery_capacity_wh,
        "floor_soc": round(cfg.floor_soc, 3),
        "chip_limit_c": tc.chip_limit_c if tc else None,
        "radiator_m2": tc.radiator_area_m2 if tc else None,
        "sustainable_duty": round(sustainable_duty(cfg, active_w), 3) if tc else None,
        "payload": type(payload).__name__,
        "unit": getattr(payload, "unit", "units"),
        "hardware": meter.conditions() if meter else {"device": "simulated meter"},
    }
