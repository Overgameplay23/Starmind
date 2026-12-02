"""
missions.py — named spacecraft built from the same physics.

STARMIND MINI is a bench-scale stand-in for a Starmind AI1 satellite, sized around
the real GPU in measure/results_gpu.csv: 30 W of compute against AI1's reported
120-175 kW average, so roughly 1:5000 scale. Those AI1 figures come from secondary
reporting, not from SpaceX; see docs/STARMIND_MAPPING.md.

The spacecraft is deliberately tight, the way the flight programs are:
  * The orbit is 550 km at beta 0, the worst case for eclipse (35.6 min of 95.7).
  * The energy budget closes at about 57 % duty and the radiator holds about 66 %.
    The jobs ask for 75 %, so both limits are in play at once. The flight programs
    report the same squeeze: Starcloud-1 reportedly could not sustain full power,
    and Suncatcher runs one TPU at a time.
  * The GPU never reaches 0 W. Its measured idle draw is half its active power.

Every spacecraft number here except the GPU's is a design choice. Change them.
"""

from __future__ import annotations

from .orbit_power import OrbitPowerConfig
from .thermal import ThermalConfig
from .workload_profile import MEASURED_IDLE_W


def starmind_mini(**changes) -> OrbitPowerConfig:
    settings = dict(
        altitude_km=550.0,
        beta_deg=0.0,
        array_peak_w=56.0,
        bus_load_w=10.0,
        payload_idle_w=MEASURED_IDLE_W,
        battery_capacity_wh=100.0,
        max_charge_w=50.0,  # 0.5 C
        thermal=ThermalConfig(),
    )
    settings.update(changes)
    return OrbitPowerConfig(**settings)
