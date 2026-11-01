"""
orbit_year.py — why orbital compute wants a sun-synchronous orbit.

orbit_power.py treats the beta angle as a fixed setting. Over a year it isn't. Two
things move it:

  * The Sun goes around the sky once a year.
  * Earth's equatorial bulge (the J2 term of its gravity) drags the orbit plane
    around. The rate depends on altitude and inclination:

        dRAAN/dt = -1.5 * J2 * (R / a)^2 * n * cos(i)

Pick the inclination so that rate equals the Sun's motion, 0.9856 deg/day, and the
orbit plane keeps a fixed angle to the Sun all year: a sun-synchronous orbit. Set
that plane along the day-night line (dawn-dusk) and the spacecraft rides the
terminator with beta near 90 deg. No eclipse for most of the year, so no battery
cycling and a steady heat load. That is why Starmind's reported orbit is SSO, and
why the rest of this repo's beta-0 case is the worst day, not the typical one.

Angles are in degrees, days since the March equinox, circular orbits only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .orbit_power import EARTH_MU_KM3_S2, EARTH_RADIUS_KM, eclipse_duration_min, orbit_period_min

J2 = 1.08263e-3
OBLIQUITY_DEG = 23.44
SUN_DEG_PER_DAY = 360.0 / 365.2422


def nodal_rate_deg_per_day(altitude_km: float, inclination_deg: float) -> float:
    a = EARTH_RADIUS_KM + altitude_km
    n_rad_s = math.sqrt(EARTH_MU_KM3_S2 / a**3)
    rate_rad_s = -1.5 * J2 * (EARTH_RADIUS_KM / a) ** 2 * n_rad_s * math.cos(math.radians(inclination_deg))
    return math.degrees(rate_rad_s) * 86400.0


def sun_sync_inclination_deg(altitude_km: float) -> float:
    """The inclination whose node drifts exactly as fast as the Sun moves."""
    a = EARTH_RADIUS_KM + altitude_km
    n_rad_s = math.sqrt(EARTH_MU_KM3_S2 / a**3)
    needed = math.radians(SUN_DEG_PER_DAY) / 86400.0
    return math.degrees(math.acos(-needed / (1.5 * J2 * (EARTH_RADIUS_KM / a) ** 2 * n_rad_s)))


@dataclass
class Orbit:
    name: str
    altitude_km: float
    inclination_deg: float
    raan0_deg: float  # orbit-plane angle at the March equinox, measured from the Sun


def beta_deg(orbit: Orbit, days) -> np.ndarray:
    """
    Sun's angle off the orbit plane: beta = 90 deg - angle(orbit normal, Sun).
    The Sun starts at the March equinox point; the node starts at raan0 and drifts.
    """
    days = np.asarray(days, dtype=float)
    sun_lon = np.radians(SUN_DEG_PER_DAY * days)
    eps = math.radians(OBLIQUITY_DEG)
    sun = np.stack([np.cos(sun_lon), np.sin(sun_lon) * math.cos(eps), np.sin(sun_lon) * math.sin(eps)])
    raan = np.radians(orbit.raan0_deg + nodal_rate_deg_per_day(orbit.altitude_km, orbit.inclination_deg) * days)
    inc = math.radians(orbit.inclination_deg)
    normal = np.stack([np.sin(inc) * np.sin(raan), -np.sin(inc) * np.cos(raan), np.full_like(raan, math.cos(inc))])
    return np.degrees(np.arcsin(np.clip(np.sum(normal * sun, axis=0), -1.0, 1.0)))


def eclipse_fraction(orbit: Orbit, days) -> np.ndarray:
    period = orbit_period_min(orbit.altitude_km)
    return np.array([eclipse_duration_min(orbit.altitude_km, abs(float(b))) / period for b in beta_deg(orbit, days)])


def dawn_dusk(altitude_km: float = 550.0) -> Orbit:
    """Sun-synchronous, with the orbit plane along the day-night line."""
    return Orbit("dawn-dusk sun-synchronous", altitude_km, sun_sync_inclination_deg(altitude_km), 90.0)


def noon_midnight(altitude_km: float = 550.0) -> Orbit:
    """Sun-synchronous, with the orbit plane pointed at the Sun: the worst choice."""
    return Orbit("noon-midnight sun-synchronous", altitude_km, sun_sync_inclination_deg(altitude_km), 0.0)


def starlink_like(altitude_km: float = 550.0) -> Orbit:
    return Orbit("53 deg inclined (Starlink-like)", altitude_km, 53.0, 0.0)
