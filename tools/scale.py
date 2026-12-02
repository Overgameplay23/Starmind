"""
scale.py — the same equations from a laptop GPU to a Starmind satellite.

Everything in this repo is a small version of a big problem, and the physics
doesn't care about size. Radiators and solar arrays both scale with area, so this
asks what a compute load needs, and sets the answer beside the reported hardware.

The compute figures are secondary reporting, not manufacturer specs. AI1 in
particular is quoted two ways (120 kW average at 150 kW peak, then 175 kW average
at 250 kW peak) and those figures are unconfirmed. Treat this as a sanity check on
public numbers, not a design. See docs/STARMIND_MAPPING.md for sources.

    python -m tools.scale
"""

from __future__ import annotations

from pathlib import Path

from src.orbit_year import dawn_dusk, eclipse_fraction, starlink_like
from src.thermal import SOLAR_CONSTANT_W_M2, radiator_area_m2

CELL_EFFICIENCY = 0.30  # space-grade multi-junction cell
PACKING = 0.85  # cells per unit of array area
BUS_FRACTION = 0.15  # everything that isn't compute, as a share of compute
RADIATOR_C = 60.0  # warm enough to be small, cool enough for a liquid loop to a GPU
ORBIT_C = "worst-case eclipse at 550 km"
ECLIPSE_HOURS = 35.6 / 60.0
PACK_WH_PER_KG = 200.0  # a realistic space battery pack
CHARGE_EFFICIENCY = DISCHARGE_EFFICIENCY = 0.95  # the same battery losses as src/orbit_power.py
USABLE_DOD = 0.7

CRAFT = [
    ("Starmind Mini (this repo)", 30.0),
    ("Suncatcher prototype (about 1 kW, reported)", 1_000.0),
    ("Starmind AI1, early figure (120 kW average, reported)", 120_000.0),
    ("Starmind AI1, later figure (175 kW average, reported)", 175_000.0),
]


def needs(compute_w: float) -> dict:
    total_w = compute_w * (1 + BUS_FRACTION)
    array_w_m2 = SOLAR_CONSTANT_W_M2 * CELL_EFFICIENCY * PACKING
    eclipse_wh = total_w * ECLIPSE_HOURS
    battery_kg = eclipse_wh / DISCHARGE_EFFICIENCY / USABLE_DOD / PACK_WH_PER_KG
    # Over one orbit the array must supply the sunlit load directly, plus the eclipse
    # load through the battery. Only the eclipse share pays the round-trip loss.
    sunlit_h = 95.65 / 60.0 - ECLIPSE_HOURS
    array_oversize = (sunlit_h + ECLIPSE_HOURS / (CHARGE_EFFICIENCY * DISCHARGE_EFFICIENCY)) / sunlit_h
    return {
        "total_w": total_w,
        "array_sso_m2": total_w / array_w_m2,
        "array_beta0_m2": total_w / array_w_m2 * array_oversize,
        "radiator_two_sided_m2": radiator_area_m2(total_w, RADIATOR_C, sides=2),
        "battery_kg_beta0": battery_kg,
    }


def main():
    lines = ["# From a laptop to Starmind: the same equations\n",
             f"Assumes {CELL_EFFICIENCY:.0%} cells at {PACKING:.0%} packing, bus power at {BUS_FRACTION:.0%} of compute, a two-sided radiator at "
             f"{RADIATOR_C:.0f} C with no environmental heating, and a {PACK_WH_PER_KG:.0f} Wh/kg battery used to {USABLE_DOD:.0%} depth. "
             "Compute figures for other craft are reported, not confirmed.\n",
             "| spacecraft | compute | array, dawn-dusk orbit | array, beta 0 orbit | radiator (two-sided) | battery to ride one eclipse |",
             "|---|---|---|---|---|---|"]
    for name, compute_w in CRAFT:
        n = needs(compute_w)
        lines.append(f"| {name} | {compute_w / 1000:g} kW | {n['array_sso_m2']:,.2f} m² | {n['array_beta0_m2']:,.2f} m² "
                     f"| {n['radiator_two_sided_m2']:,.2f} m² | {n['battery_kg_beta0']:,.1f} kg |")
    n = needs(175_000.0)
    lines += ["", f"**Cross-check against reporting.** A reported 70-75 m wingspan needs an array about {n['array_sso_m2'] / 75:.1f} m wide to carry the later figure in a "
              f"dawn-dusk orbit. A reported 30 m radiator needs to be about {n['radiator_two_sided_m2'] / 30:.1f} m wide at {RADIATOR_C:.0f} C. "
              "Neither is an obviously impossible number, which is all this can show.", "",
              "**What the orbit buys.** At 550 km:", ""]
    days = range(0, 365)
    for orbit in (dawn_dusk(), starlink_like()):
        f = eclipse_fraction(orbit, days)
        lines.append(f"- {orbit.name}: {100 * (f == 0).mean():.0f} % of days with no eclipse, mean {100 * f.mean():.1f} % of each orbit in shadow, worst {100 * f.max():.1f} %.")
    text = "\n".join(lines) + "\n"
    print(text)
    out = Path(__file__).resolve().parent.parent / "results" / "scale.md"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
