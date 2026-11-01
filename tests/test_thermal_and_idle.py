"""
Tests for the thermal model and idle power, pinned to hand calculations, and a
golden test that keeps the Phase 1 results exactly where they were.
"""

import numpy as np
import pytest

from src.missions import starmind_mini
from src.orbit_power import OrbitPowerConfig, orbit_energy_budget
from src.scheduler import Spacecraft, default_policies, greedy, make_job_stream, predictive, simulate
from src.thermal import (
    Radiator,
    ThermalConfig,
    environment_heat_w,
    project_radiator,
    radiated_w,
    radiator_area_m2,
    steady_state_c,
    sustainable_duty,
)
from src.workload_profile import JobProfile, MEASURED_PROFILES


# ---------- radiation physics ---------------------------------------------
def test_radiated_power_by_hand():
    # 0.85 * 5.670e-8 * 333.15^4 = 593.8 W/m^2, on 0.07 m^2 -> 41.6 W
    assert radiated_w(60.0, ThermalConfig()) == pytest.approx(41.6, abs=0.1)


def test_radiator_area_for_one_kilowatt_by_hand():
    # Two-sided panel at 27 C: 2 * 0.85 * 5.670e-8 * 300.15^4 = 781.8 W/m^2 -> 1.28 m^2
    assert radiator_area_m2(1000.0, 27.0, sides=2) == pytest.approx(1.28, abs=0.01)


def test_steady_state_inverts_radiation():
    tc = ThermalConfig()
    assert radiated_w(steady_state_c(35.0, tc), tc) == pytest.approx(35.0)


def test_radiator_settles_at_steady_state():
    tc = ThermalConfig(initial_c=0.0)
    rad = Radiator(tc)
    for _ in range(3000):
        rad.step(30.0, 0.0, 60.0)
    assert rad.temp_c == pytest.approx(steady_state_c(30.0, tc), abs=0.01)


def test_projection_matches_stepping():
    tc = ThermalConfig(initial_c=25.0)
    heat = np.random.default_rng(0).uniform(10, 50, 300)
    env = np.full(300, 5.0)
    rad = Radiator(tc)
    stepped = []
    for q in heat:
        rad.step(q, 5.0, 60.0)
        stepped.append(rad.temp_c)
    assert np.allclose(stepped, project_radiator(25.0, heat, env, tc, 60.0))


def test_chip_sits_above_radiator_by_r_times_p():
    rad = Radiator(ThermalConfig(initial_c=40.0, chip_k_per_w=0.8))
    assert rad.chip_c(30.0) == pytest.approx(64.0)


def test_eclipse_leaves_only_earth_ir():
    cfg = starmind_mini()
    tc = cfg.thermal
    expected = tc.radiator_area_m2 * tc.emissivity * 237.0 * tc.earth_view
    assert float(environment_heat_w(cfg.period_min / 2, cfg)) == pytest.approx(expected)


def test_sunlight_is_hotter_than_eclipse():
    cfg = starmind_mini()
    assert float(environment_heat_w(0.0, cfg)) > float(environment_heat_w(cfg.period_min / 2, cfg))


# ---------- the sustained limit --------------------------------------------
def test_sustainable_duty_balances_the_heat():
    cfg = starmind_mini()
    tc = cfg.thermal
    active = 30.0
    duty = sustainable_duty(cfg, active)
    env = float(environment_heat_w(np.arange(96) * 1.0, cfg).mean())
    heat = cfg.bus_load_w + cfg.payload_idle_w + duty * (active - cfg.payload_idle_w) + env
    assert radiated_w(tc.chip_limit_c - tc.chip_k_per_w * active, tc) == pytest.approx(heat, rel=0.01)


def test_flat_out_run_settles_at_the_sustainable_duty():
    # Run a job that never ends: thermal throttling alone should land on the analytic limit.
    cfg = starmind_mini(array_peak_w=200.0, battery_capacity_wh=500.0, max_charge_w=250.0)
    job = JobProfile("forever", power_w=30.0, runtime_min=100000, priority=1, deadline_min=200000, value=1.0)
    from src.scheduler import Arrival

    r = simulate(cfg, [Arrival(0, 0.0, job)], greedy(), duration_min=30000)
    running = r.compute_w[5000:] > cfg.payload_idle_w + 1e-9
    assert float(running.mean()) == pytest.approx(sustainable_duty(cfg, 30.0), abs=0.03)


# ---------- thermal protection in the scheduler ----------------------------
def test_hardware_throttle_holds_the_limit():
    cfg = starmind_mini(thermal=ThermalConfig(radiator_area_m2=0.045))
    r = simulate(cfg, make_job_stream(seed=1, rate_per_min=0.11, profiles=MEASURED_PROFILES), greedy())
    assert r.thermal_throttle_min > 0
    assert r.max_chip_c <= cfg.thermal.chip_limit_c + 1.5  # one minute of overshoot, then it pauses


def test_tiered_ceilings_protect_priority_one_without_hardware_throttle():
    cfg = starmind_mini()
    stream = make_job_stream(seed=2, rate_per_min=0.11, profiles=MEASURED_PROFILES)
    r = simulate(cfg, stream, predictive(4.0, heat_ceilings_c={1: 0, 2: 3, 3: 6}))
    assert r.thermal_throttle_min == 0
    assert r.missed_by_priority.get(1, 0) == 0


def test_a_yielded_job_keeps_its_progress():
    cfg = starmind_mini()
    r = simulate(cfg, make_job_stream(seed=2, rate_per_min=0.11, profiles=MEASURED_PROFILES),
                 predictive(4.0, heat_ceilings_c={1: 0, 2: 3, 3: 6}))
    assert r.completed + r.missed <= r.arrived


# ---------- idle power -----------------------------------------------------
def test_idle_power_comes_out_of_the_budget():
    base = orbit_energy_budget(OrbitPowerConfig())
    idle = orbit_energy_budget(OrbitPowerConfig(payload_idle_w=1.0))
    assert idle["idle_wh"] == pytest.approx(OrbitPowerConfig().period_min / 60)
    assert idle["margin_wh"] < base["margin_wh"] - idle["idle_wh"] * 0.9


def test_idle_power_drains_with_no_jobs_at_all():
    cfg = OrbitPowerConfig(payload_idle_w=3.0, thermal=None)
    n = int(cfg.period_min * 4)
    r = simulate(cfg, [], greedy(), duration_min=n)
    assert r.compute_energy_wh == pytest.approx(3.0 * n / 60)


# ---------- the refactor changed nothing -----------------------------------
GOLDEN = {  # (completed, missed), captured from the Phase 1 simulate() before Spacecraft existed
    "greedy": (1541, 65),
    "sunlight_only": (1410, 196),
    "threshold_55": (1574, 32),
    "predictive_m0.5": (1596, 10),
}


def test_phase_1_results_are_unchanged():
    arrivals = make_job_stream(seed=3, duration_min=20000)
    for p in default_policies():
        r = simulate(OrbitPowerConfig(), arrivals, p, duration_min=20000)
        assert (r.completed, r.missed) == GOLDEN[r.policy]


def test_measured_power_overrides_the_profile():
    cfg = starmind_mini(initial_soc=0.8)
    craft = Spacecraft(cfg, [], greedy(), duration_min=10)
    craft.begin_step()
    before = craft.batt.energy_wh
    craft.finish_step(measured_payload_w=20.0)
    expected = (cfg.array_peak_w - cfg.bus_load_w - 20.0) * cfg.charge_efficiency / 60
    assert craft.batt.energy_wh - before == pytest.approx(expected)
