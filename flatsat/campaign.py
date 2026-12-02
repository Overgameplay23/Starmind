"""
campaign.py — every policy flies the same mission on the real hardware.

The bench's version of results/baseline.md, and the check on the whole project:
each flight is compared tick by tick with what simulate() predicted for the same
job stream. If the simulator is trustworthy, the two should agree. Where they
don't, the hardware taught us something the model doesn't know yet.

    python -m flatsat.campaign                      # about 24 minutes of real GPU time, plugged in
    python -m flatsat.campaign --orbits 1 --policies tiered greedy   # a quick look

Outputs: results/flatsat_campaign.md, results/flatsat_sim_vs_real.png,
         results/flatsat/campaign_<policy>.jsonl (replay any of them with flatsat.export)
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.common import ECLIPSE, SURFACE, TEXT_2, color_for, style_axes
from src.orbit_power import orbit_energy_budget
from src.scheduler import make_job_stream, simulate
from src.workload_profile import DEFAULT_MIX, mean_running_power_w

from .flight import Telemetry, mission_meta, run_flight
from .meters import laptop_battery_low, make_meter
from .payload import make_payload
from .run import POLICIES, RESULTS, add_flight_args, make_mission, make_policy

OUT = Path(__file__).resolve().parent.parent / "results"


def main():
    ap = argparse.ArgumentParser()
    add_flight_args(ap)
    ap.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    ap.set_defaults(orbits=3.0, speed=60.0, soc0=0.45)
    args = ap.parse_args()

    cfg, profiles = make_mission(args.mission, args.soc0, args.beta)
    duration = args.orbits * cfg.period_min
    arrivals = make_job_stream(duration, seed=args.seed, rate_per_min=args.rate, profiles=profiles)
    active_w = mean_running_power_w(profiles, DEFAULT_MIX)
    meter = make_meter(args.meter, args.shunt)
    conditions = meter.conditions() if meter else {"device": "simulated meter"}
    print(f"{len(arrivals)} jobs over {args.orbits:g} orbits at {args.speed:g}x, {duration * 60 / args.speed:.0f} s per policy, {conditions}")

    runs, table = {}, []
    for name in args.policies:
        if laptop_battery_low():
            print(f"laptop battery is low, stopping before {name}. Plug in and rerun with --policies.")
            break
        policy = make_policy(name, cfg)
        payload = make_payload(args.payload, args.model)
        meta = mission_meta(cfg, policy.__name__, args.speed, duration, payload, meter, active_w, args.seed)
        telemetry = Telemetry(meta, RESULTS / f"campaign_{name}.jsonl")
        started = time.time()
        real, summary = run_flight(cfg, arrivals, policy, payload, meter, telemetry, duration, args.speed)
        sim = simulate(cfg, arrivals, policy, duration)
        n = min(len(real.soc), len(sim.soc))
        soc_error = float(np.sqrt(np.mean((real.soc[:n] - sim.soc[:n]) ** 2)))
        chip_error = float(np.sqrt(np.mean((real.temp_chip_c[:n] - sim.temp_chip_c[:n]) ** 2)))
        mean_real = float(np.mean(real.compute_w[:n]))
        mean_sim = float(np.mean(sim.compute_w[:n]))
        runs[name] = (real, sim)
        table.append({"name": name, "real": real, "sim": sim, "summary": summary, "soc_rms": soc_error, "chip_rms": chip_error,
                      "mean_real_w": mean_real, "mean_sim_w": mean_sim})
        print(f"{name:14s} done {real.completed}/{sim.completed} (sim)  missed {real.missed}/{sim.missed}  P1 missed {real.missed_by_priority.get(1, 0)}"
              f"  value {real.value_fraction:.1%}/{sim.value_fraction:.1%}  SoC RMS {soc_error:.2%}  chip RMS {chip_error:.1f} C"
              f"  payload {mean_real:.1f}/{mean_sim:.1f} W  {summary['joules_per_unit']} J/{payload.unit}  ({time.time() - started:.0f} s)", flush=True)
    if meter:
        meter.close()

    b = orbit_energy_budget(cfg, 0.0)
    lines = [
        "# FlatSat campaign: real GPU under a simulated orbit\n",
        f"{args.orbits:g} orbits at {args.speed:g}x on {conditions.get('device')}, payload {type(payload).__name__}, "
        f"{len(arrivals)} jobs (rate {args.rate}/min, seed {args.seed}), starting at {args.soc0:.0%} charge, "
        f"{'on AC' if conditions.get('on_ac_power') else 'on battery'}, GPU limit {conditions.get('enforced_power_limit_w', '?')} W. "
        f"Array {cfg.array_peak_w:g} W, {b['energy_in_wh']:.1f} Wh/orbit in.\n",
        "Each cell is **real flight / simulator prediction** for the same job stream. One job stream is one sample: use this to judge "
        "the simulator, and results/thermal.md (20 seeds) to compare policies.\n",
        "| policy | jobs done | missed | priority-1 missed | value done | min SoC | shed min | throttle min | payload W | tokens | J/token | SoC RMS gap | chip RMS gap |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table:
        real, sim, s = r["real"], r["sim"], r["summary"]
        lines.append(
            f"| {r['name']} | {real.completed} / {sim.completed} | {real.missed} / {sim.missed} | {real.missed_by_priority.get(1, 0)} / {sim.missed_by_priority.get(1, 0)} "
            f"| {real.value_fraction:.1%} / {sim.value_fraction:.1%} | {real.min_soc:.0%} / {sim.min_soc:.0%} | {real.load_shed_min:.0f} / {sim.load_shed_min:.0f} "
            f"| {real.thermal_throttle_min:.0f} / {sim.thermal_throttle_min:.0f} | {r['mean_real_w']:.1f} / {r['mean_sim_w']:.1f} | {s['work_units']:,} | {s['joules_per_unit']} "
            f"| {r['soc_rms']:.2%} | {r['chip_rms']:.1f} C |")
    (OUT / "flatsat_campaign.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), facecolor=SURFACE, sharex=True)
    for name, (real, sim) in runs.items():
        t = real.t_min
        color = color_for(make_policy(name, cfg).__name__)
        axes[0].plot(t, real.soc * 100, color=color, linewidth=2, label=f"{name}, real GPU")
        axes[0].plot(sim.t_min, sim.soc * 100, color=color, linewidth=1, linestyle=":")
        axes[1].plot(t, real.temp_chip_c, color=color, linewidth=2)
        axes[1].plot(sim.t_min, sim.temp_chip_c, color=color, linewidth=1, linestyle=":")
    sun = next(iter(runs.values()))[0].in_sun
    t = next(iter(runs.values()))[0].t_min
    for ax, top in zip(axes, (100, 100)):
        ax.fill_between(t, 0, top, where=~sun, color=ECLIPSE, alpha=0.6, linewidth=0)
    axes[0].axhline(cfg.floor_soc * 100, color=TEXT_2, linestyle="--", linewidth=1.2)
    if cfg.thermal:
        axes[1].axhline(cfg.thermal.chip_limit_c, color=TEXT_2, linestyle="--", linewidth=1.2)
    style_axes(axes[0], "Real GPU in a simulated orbit (solid) against the simulator's prediction (dotted)", "", "battery (%)")
    style_axes(axes[1], "", "mission time (minutes)", "chip in orbit (C)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(10, 95)
    axes[0].set_xlim(0, math.ceil(duration))
    axes[0].legend(fontsize=8, frameon=False, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "flatsat_sim_vs_real.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote results/flatsat_campaign.md and results/flatsat_sim_vs_real.png")


if __name__ == "__main__":
    main()
