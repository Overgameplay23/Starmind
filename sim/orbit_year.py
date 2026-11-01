"""
orbit_year.py — one year of three orbits, and what each costs the spacecraft.

Output: results/orbit_year.png, results/orbit_year.md
Run:  python -m sim.orbit_year
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.orbit_power import orbit_period_min
from src.orbit_year import beta_deg, dawn_dusk, eclipse_fraction, noon_midnight, starlink_like, sun_sync_inclination_deg

from .common import SURFACE, style_axes

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    days = np.arange(0, 366)
    orbits = [dawn_dusk(), starlink_like(), noon_midnight()]
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    period = orbit_period_min(550.0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    lines = ["# One year at 550 km\n",
             f"Sun-synchronous inclination at 550 km: {sun_sync_inclination_deg(550.0):.2f} deg.\n",
             "| orbit | days with no eclipse | mean shadow per orbit | longest eclipse | sunlight income vs. always-lit |", "|---|---|---|---|---|"]
    for orbit, color in zip(orbits, colors):
        b = beta_deg(orbit, days)
        f = eclipse_fraction(orbit, days)
        axes[0].plot(days, np.abs(b), color=color, linewidth=2, label=orbit.name)
        axes[1].plot(days, f * period, color=color, linewidth=2)
        lines.append(f"| {orbit.name} | {100 * (f == 0).mean():.0f} % | {f.mean() * period:.1f} min | {f.max() * period:.1f} min | {100 * (1 - f.mean()):.0f} % |")
    style_axes(axes[0], "Sun's angle off the orbit plane", "days after the March equinox", "beta (deg, magnitude)")
    style_axes(axes[1], "Minutes of shadow in each orbit", "days after the March equinox", "eclipse (min)")
    axes[0].set_ylim(0, 92)
    axes[1].set_ylim(0, 40)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=9, frameon=False, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RESULTS / "orbit_year.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    text = "\n".join(lines) + "\n\nPlot: `results/orbit_year.png`\n"
    (RESULTS / "orbit_year.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
