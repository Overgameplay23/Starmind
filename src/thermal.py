"""
thermal.py — the other half of the budget: getting rid of the heat.

On a desk, a fan moves heat into the air. In orbit there is no air. The only way
out is radiation, and radiation is weak near room temperature:

    Q_out = emissivity * sigma * area * T^4     (T in kelvin)

A one-sided panel at 60 C sheds about 590 W per square metre. Every watt the
computer draws ends up as heat, so a radiator limits compute exactly the way a
battery does. The flight programs are hitting this first: Starcloud-1 reportedly
could not hold its H100 at full power, and Suncatcher runs one TPU at a time.

The model is one thermal mass plus a fixed temperature rise to the chip:

    C dT_rad/dt = P_electrical + Q_environment(t) - emissivity sigma A T_rad^4
    T_chip      = T_rad + R_chip * P_payload

T_chip is algebraic because a heat spreader settles in tens of seconds, much
faster than the one-minute simulation step. The radiator and structure take
tens of minutes, and that thermal mass is what makes short bursts possible:
you can compute above the sustainable rate until the radiator catches up.

Conventions match orbit_power.py: time in minutes at the interface, temperatures
in Celsius, power in watts. The integration itself is in seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .orbit_power import OrbitPowerConfig, orbit_angle_deg, sunlight_mask

STEFAN_BOLTZMANN = 5.670374e-8  # W / m^2 / K^4
SOLAR_CONSTANT_W_M2 = 1361.0
EARTH_IR_W_M2 = 237.0  # Earth's own infrared glow, orbit average
EARTH_ALBEDO = 0.30  # fraction of sunlight Earth reflects
ZERO_C_IN_K = 273.15


@dataclass
class ThermalConfig:
    radiator_area_m2: float = 0.07
    emissivity: float = 0.85  # white paint or optical solar reflector
    absorptivity: float = 0.20  # same coating: reflects most sunlight
    # How much of the sky the radiator sees as Sun and Earth. A radiator is
    # mounted to dodge the Sun, but a small spacecraft can't dodge it completely.
    sun_view: float = 0.15
    earth_view: float = 0.30
    heat_capacity_j_per_k: float = 900.0  # 1 kg of aluminium: panel, heat pipes, spreader
    chip_k_per_w: float = 0.8  # chip rise above radiator per payload watt
    chip_limit_c: float = 85.0  # hardware throttles above this
    initial_c: float = 20.0

    @property
    def radiating_w_per_k4(self) -> float:
        return self.emissivity * STEFAN_BOLTZMANN * self.radiator_area_m2


def radiated_w(temp_c: float, tc: ThermalConfig) -> float:
    return tc.radiating_w_per_k4 * (temp_c + ZERO_C_IN_K) ** 4


def steady_state_c(heat_w: float, tc: ThermalConfig) -> float:
    """Radiator temperature where heat out equals a constant heat in."""
    return (heat_w / tc.radiating_w_per_k4) ** 0.25 - ZERO_C_IN_K


def radiator_area_m2(heat_w: float, temp_c: float, emissivity: float = 0.85, sides: int = 1) -> float:
    """Area needed to reject heat_w at temp_c, ignoring environmental heating."""
    return heat_w / (sides * emissivity * STEFAN_BOLTZMANN * (temp_c + ZERO_C_IN_K) ** 4)


def sustainable_duty(cfg: OrbitPowerConfig, active_w: float) -> float:
    """
    Fraction of the time the payload can run at active_w, indefinitely, with the
    radiator held at the temperature that puts a running chip on its limit. The
    thermal twin of "the budget must close": a scheduler can only choose what fills
    this. It's a steady-state estimate, so a cold start briefly beats it.
    """
    tc = cfg.thermal
    n = int(round(cfg.period_min / cfg.dt_min))
    env = float(environment_heat_w(np.arange(n) * cfg.dt_min, cfg).mean())
    limit_rad_c = tc.chip_limit_c - tc.chip_k_per_w * active_w
    room_w = radiated_w(limit_rad_c, tc) - env - cfg.bus_load_w - cfg.payload_idle_w
    return float(np.clip(room_w / (active_w - cfg.payload_idle_w), 0.0, 1.0))


def environment_heat_w(t_min, cfg: OrbitPowerConfig) -> np.ndarray:
    """
    Heat the radiator absorbs from outside, at each time:
      direct sun   sunlit only
      albedo       sunlight bounced off Earth, strongest at local noon
      Earth IR     always on, including eclipse
    """
    tc = cfg.thermal
    sun = sunlight_mask(t_min, cfg)
    theta = np.radians(orbit_angle_deg(t_min, cfg))
    cos_sun = np.cos(theta) * math.cos(math.radians(cfg.beta_deg))
    direct = tc.absorptivity * SOLAR_CONSTANT_W_M2 * tc.sun_view
    albedo = tc.absorptivity * SOLAR_CONSTANT_W_M2 * EARTH_ALBEDO * tc.earth_view * np.clip(cos_sun, 0.0, None)
    earth_ir = tc.emissivity * EARTH_IR_W_M2 * tc.earth_view
    return tc.radiator_area_m2 * (earth_ir + np.where(sun, direct + albedo, 0.0))


class Radiator:
    """The one thermal state in the model. Forward Euler is stable here because
    the radiator's time constant (about 35 minutes) is far longer than the step."""

    def __init__(self, tc: ThermalConfig):
        self.tc = tc
        self.temp_c = tc.initial_c

    def step(self, electrical_w: float, environment_w: float, dt_s: float) -> None:
        self.temp_c += dt_s * (electrical_w + environment_w - radiated_w(self.temp_c, self.tc)) / self.tc.heat_capacity_j_per_k

    def chip_c(self, payload_w: float) -> float:
        return self.temp_c + self.tc.chip_k_per_w * payload_w


def project_radiator(temp_c: float, electrical_w: np.ndarray, environment_w: np.ndarray, tc: ThermalConfig, dt_s: float) -> np.ndarray:
    """Look-ahead twin of Radiator.step, for the predictive scheduler."""
    k4, c = tc.radiating_w_per_k4, tc.heat_capacity_j_per_k
    out = np.empty(len(electrical_w))
    t = temp_c
    for i, (e, q) in enumerate(zip(electrical_w, environment_w)):
        t += dt_s * (e + q - k4 * (t + ZERO_C_IN_K) ** 4) / c
        out[i] = t
    return out
