"""
thermal_experiments.py — what a radiator does to the scheduling problem.

Runs on Starmind Mini (src/missions.py) with the job profiles measured on the real
GPU, so the power numbers here are measurements, not guesses.

  1. policies   every policy on the tight design, including two heat-aware ones
  2. ceiling    shrink the radiator: is there a limit no scheduler can beat?
  3. tiers      what does staying away from the chip limit cost?
  4. orbit      battery and chip temperature together, over six orbits
  5. burst      why flight programs run one chip at a time

Outputs: results/thermal.md, thermal_ceiling.png, thermal_orbit.png, thermal_burst.png
Run all:  python -m sim.thermal_experiments
Run one:  python -m sim.thermal_experiments --only burst
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.missions import starmind_mini
from src.scheduler import greedy, make_job_stream, predictive, simulate, sunlight_only, threshold
from src.thermal import Radiator, ThermalConfig, environment_heat_w, sustainable_duty
from src.workload_profile import DEFAULT_MIX, MEASURED_PROFILES, mean_running_power_w, mean_runtime_min

from .common import ECLIPSE, GRID, SURFACE, TEXT, TEXT_2, color_for, run_policies, style_axes

RESULTS = Path(__file__).resolve().parent.parent / "results"
RATE = 0.11  # jobs per minute: about 76 % duty, above what the radiator can hold
MARGIN_WH = 4.0  # the 0.5 Wh margin on a 12 Wh battery, scaled to 100 Wh
TIERS = {1: 0.0, 2: 3.0, 3: 6.0}  # degrees below the chip limit, by priority
ACTIVE_W = mean_running_power_w(MEASURED_PROFILES, DEFAULT_MIX)


def heat_policies():
    return [
        greedy(),
        sunlight_only(),
        threshold(0.55),
        predictive(MARGIN_WH),
        predictive(MARGIN_WH, thermal_margin_c=4.0),
        predictive(MARGIN_WH, heat_ceilings_c=TIERS),
    ]


def run(cfg, policies, seeds, rate=RATE):
    return run_policies(cfg, policies, seeds=seeds, rate=rate, profiles=MEASURED_PROFILES)


def table(results: dict) -> str:
    columns = [("completed", "jobs done", "{:.0f}"), ("missed", "missed", "{:.1f}"), ("p1_missed", "priority-1 missed", "{:.1f}"),
               ("value_fraction", "value done", "{:.1%}"), ("thermal_throttle_min", "hardware throttle (min)", "{:.0f}"),
               ("load_shed_min", "load-shed min", "{:.0f}"), ("max_chip_c", "peak chip (C)", "{:.1f}"), ("min_soc", "min SoC", "{:.0%}")]
    lines = ["| policy | " + " | ".join(c[1] for c in columns) + " |", "|---|" + "---|" * len(columns)]
    for name, m in results.items():
        cells = []
        for key, _, fmt in columns:
            mean, std = m[key]
            cells.append(fmt.format(mean) + (f" ± {std:.1f}" if key in ("missed", "p1_missed") and std > 0 else ""))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def policies_experiment(seeds: int) -> str:
    cfg = starmind_mini()
    duty = RATE * mean_runtime_min(MEASURED_PROFILES, DEFAULT_MIX)
    res = run(cfg, heat_policies(), seeds)
    return (f"### policies ({cfg.array_peak_w:g} W array, {cfg.thermal.radiator_area_m2:g} m² radiator, {RATE} jobs/min)\n\n"
            f"_demand {duty:.0%} duty, radiator holds {sustainable_duty(cfg, ACTIVE_W):.0%} duty_\n\n" + table(res))


def ceiling_experiment(seeds: int) -> str:
    """Compute delivered vs. radiator size, against the heat-balance estimate. Greedy
    matches predictive exactly here, because with the battery out of the way they
    make the same choices, so only one is plotted."""
    areas = [0.045, 0.05, 0.055, 0.06, 0.065, 0.07, 0.08, 0.09, 0.11]
    policies = [predictive(MARGIN_WH), predictive(MARGIN_WH, thermal_margin_c=4.0), predictive(MARGIN_WH, heat_ceilings_c=TIERS)]
    demand = RATE * mean_runtime_min(MEASURED_PROFILES, DEFAULT_MIX)
    streams = [make_job_stream(seed=s, rate_per_min=RATE, profiles=MEASURED_PROFILES) for s in range(seeds)]
    curves = {p.__name__: [] for p in policies}
    limit = []
    for area in areas:
        cfg = starmind_mini(array_peak_w=120.0, thermal=ThermalConfig(radiator_area_m2=area))  # power out of the way
        limit.append(sustainable_duty(cfg, ACTIVE_W))
        for p in policies:
            duties = []
            for stream in streams:
                r = simulate(cfg, stream, p)
                duties.append(float(np.mean(r.compute_w > cfg.payload_idle_w + 1e-9)))
            curves[p.__name__].append(float(np.mean(duties)))

    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    ax.axhline(demand * 100, color=GRID, linewidth=2)
    ax.text(areas[0], demand * 100 + 1.2, f"jobs ask for {demand:.0%}", color=TEXT_2, fontsize=9)
    ax.plot(areas, np.array(limit) * 100, color=TEXT, linewidth=2, linestyle="--", label="heat-balance limit (steady state)")
    labels = {"predictive_m4": "no heat awareness (greedy and predictive match)",
              "predictive_m4_t4": "predictive, refuses hot jobs", "predictive_m4_tiered": "predictive, priority ceilings"}
    for name, ys in curves.items():
        ax.plot(areas, np.array(ys) * 100, marker="o", markersize=5, linewidth=2, color=color_for(name), label=labels[name])
    style_axes(ax, "The radiator sets the ceiling: compute delivered vs. radiator area (battery taken out of the picture)",
               "radiator area (m²)", "share of time computing (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "thermal_ceiling.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    lines = ["### ceiling (array enlarged so only heat binds)\n", f"Jobs ask for {demand:.0%} duty.\n",
             "| radiator (m²) | heat-balance limit | " + " | ".join(labels[n] for n in curves) + " |", "|---|---|" + "---|" * len(curves)]
    for i, area in enumerate(areas):
        lines.append(f"| {area:g} | {limit[i]:.1%} | " + " | ".join(f"{curves[n][i]:.1%}" for n in curves) + " |")
    return "\n".join(lines) + "\n\nPlot: `results/thermal_ceiling.png`\n"


def tiers_experiment(seeds: int) -> str:
    """Move every ceiling further from the limit. Each degree of margin buys and costs what?"""
    sets = [{1: 0, 2: 2, 3: 4}, {1: 0, 2: 3, 3: 6}, {1: 0, 2: 5, 3: 10}, {1: 0, 2: 8, 3: 15}, {1: 5, 2: 10, 3: 15}]
    cfg = starmind_mini()
    lines = ["### tiers\n", "| ceilings below the limit (P1 / P2 / P3) | jobs done | missed | priority-1 missed | value done | peak chip (C) |", "|---|---|---|---|---|---|"]
    base = run(cfg, [predictive(MARGIN_WH)], seeds)["predictive_m4"]
    lines.append(f"| none (hardware throttle only) | {base['completed'][0]:.0f} | {base['missed'][0]:.1f} | {base['p1_missed'][0]:.1f} | {base['value_fraction'][0]:.1%} | {base['max_chip_c'][0]:.1f} |")
    for tiers in sets:
        m = run(cfg, [predictive(MARGIN_WH, heat_ceilings_c=tiers)], seeds)["predictive_m4_tiered"]
        lines.append(f"| {tiers[1]} / {tiers[2]} / {tiers[3]} C | {m['completed'][0]:.0f} | {m['missed'][0]:.1f} | {m['p1_missed'][0]:.1f} | {m['value_fraction'][0]:.1%} | {m['max_chip_c'][0]:.1f} |")
    return "\n".join(lines) + "\n"


def orbit_experiment(seeds: int) -> str:
    cfg = starmind_mini()
    tc = cfg.thermal
    arrivals = make_job_stream(seed=0, rate_per_min=RATE, profiles=MEASURED_PROFILES)
    start = 2 * 24 * 60  # skip the first days so the start-up charge has washed out
    n = int(6 * cfg.period_min)
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.8), facecolor=SURFACE, sharex=True)
    policies = [greedy(), predictive(MARGIN_WH), predictive(MARGIN_WH, heat_ceilings_c=TIERS)]
    for k, p in enumerate(policies):
        r = simulate(cfg, arrivals, p)
        t = r.t_min[start : start + n] - r.t_min[start]
        if k == 0:
            dark = ~r.in_sun[start : start + n]
            axes[0].fill_between(t, 0, 100, where=dark, color=ECLIPSE, alpha=0.6, linewidth=0, label="eclipse")
            axes[1].fill_between(t, 30, 70, where=dark, color=ECLIPSE, alpha=0.6, linewidth=0)
        axes[0].plot(t, r.soc[start : start + n] * 100, color=color_for(r.policy), linewidth=2, label=r.policy)
        axes[1].plot(t, r.temp_rad_c[start : start + n], color=color_for(r.policy), linewidth=2)
    axes[0].axhline(cfg.floor_soc * 100, color=TEXT_2, linestyle="--", linewidth=1.2)
    axes[0].text(t[-1], cfg.floor_soc * 100 + 1.5, "floor", color=TEXT_2, fontsize=9, ha="right")
    limit_rad_c = tc.chip_limit_c - tc.chip_k_per_w * ACTIVE_W
    axes[1].axhline(limit_rad_c, color=TEXT_2, linestyle="--", linewidth=1.2)
    axes[1].text(t[-1], limit_rad_c + 0.7, "radiator temperature that puts a running chip at its limit", color=TEXT_2, fontsize=9, ha="right")
    style_axes(axes[0], "Six orbits, same jobs: a few percent less compute keeps the battery near full", "", "battery (%)")
    style_axes(axes[1], "", "minutes", "radiator (C)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(30, 70)
    axes[0].legend(fontsize=8, frameon=False, ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "thermal_orbit.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return "### orbit\n\nPlot: `results/thermal_orbit.png`\n"


def minutes_to_limit(cfg, chips: int, start_c: float, horizon_min: int = 600) -> float:
    """Run `chips` GPUs flat out from start_c. How long until one hits its limit?"""
    tc = cfg.thermal
    rad = Radiator(ThermalConfig(**{**tc.__dict__, "initial_c": start_c}))
    env = environment_heat_w(np.arange(horizon_min) * 1.0, cfg)
    active = ACTIVE_W
    for minute in range(horizon_min):
        if rad.chip_c(active) > tc.chip_limit_c:
            return float(minute)
        rad.step(cfg.bus_load_w + active * chips, float(env[minute]), 60.0)
    return float("inf")


def burst_experiment(seeds: int) -> str:
    """
    Suncatcher carries four TPUs and reportedly runs one at a time for stretches
    of about 20 minutes. Same question on Starmind Mini: how long can N copies of
    the measured GPU run, sharing a radiator sized for less than one of them?
    """
    cfg = starmind_mini()
    starts = np.arange(10, 56, 1)
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    lines = ["### burst\n", "Minutes at full power before the chip limit, sharing one radiator:\n",
             "| GPUs running | from 20 C | from 40 C | sustainable? |", "|---|---|---|---|"]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    for chips, color in zip((1, 2, 3, 4), colors):
        ys = [minutes_to_limit(cfg, chips, float(s)) for s in starts]
        finite = [y if np.isfinite(y) else np.nan for y in ys]
        ax.plot(starts, finite, color=color, linewidth=2, label=f"{chips} GPU{'s' if chips > 1 else ''}")
        a, b = minutes_to_limit(cfg, chips, 20.0), minutes_to_limit(cfg, chips, 40.0)
        forever = not np.isfinite(minutes_to_limit(cfg, chips, cfg.thermal.chip_limit_c - cfg.thermal.chip_k_per_w * ACTIVE_W - 1.0))
        lines.append(f"| {chips} | {a:.0f} | {b:.0f} | {'yes' if forever else 'no'} |")
    style_axes(ax, "How long a burst lasts: thermal mass buys minutes, not sustained power", "radiator temperature at start (C)", "minutes until throttle")
    ax.set_ylim(0, 80)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "thermal_burst.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return "\n".join(lines) + "\n\nPlot: `results/thermal_burst.png`\n"


EXPERIMENTS = {
    "policies": policies_experiment,
    "ceiling": ceiling_experiment,
    "tiers": tiers_experiment,
    "orbit": orbit_experiment,
    "burst": burst_experiment,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--only", choices=list(EXPERIMENTS))
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    names = [args.only] if args.only else list(EXPERIMENTS)
    sections = []
    for name in names:
        print(f"running {name} ...", flush=True)
        sections.append(EXPERIMENTS[name](args.seeds))
        print(sections[-1], flush=True)
    out = RESULTS / ("thermal.md" if not args.only else f"thermal_{args.only}.md")
    out.write_text(f"# Thermal experiments (Starmind Mini, measured GPU profiles, {args.seeds} seeds)\n\n" + "\n".join(sections), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
