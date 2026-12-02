"""
run.py — fly one mission on the bench, with mission control in a browser.

Real LLM on the real GPU (the default, needs Ollama running):

    python -m flatsat.run

Other useful flights:

    python -m flatsat.run --policy greedy --rate 0.11     # watch it get in trouble
    python -m flatsat.run --speed 120 --orbits 6          # twice as fast, twice as long
    python -m flatsat.run --payload cpu --meter none      # no GPU, no Ollama
    python -m flatsat.run --mission pi_bench --payload cpu --meter ina226 --shunt 0.008   # the Pi 400

Open http://localhost:8765 while it flies. Ctrl-C ends the mission cleanly.
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser
from pathlib import Path

from src.missions import starmind_mini
from src.orbit_power import OrbitPowerConfig
from src.scheduler import Policy, greedy, make_job_stream, predictive, sunlight_only, threshold
from src.thermal import ThermalConfig
from src.workload_profile import DEFAULT_MIX, MEASURED_PROFILES, SYNTHETIC_PROFILES, mean_running_power_w

from .flight import Telemetry, mission_meta, run_flight
from .meters import make_meter
from .payload import DEFAULT_MODEL, make_payload
from .server import serve

RESULTS = Path(__file__).resolve().parent.parent / "results" / "flatsat"
HEAT_CEILINGS = {1: 0.0, 2: 3.0, 3: 6.0}


def make_policy(name: str, cfg: OrbitPowerConfig) -> Policy:
    margin = 0.04 * cfg.battery_capacity_wh  # the 0.5 Wh margin of a 12 Wh battery, scaled
    return {
        "greedy": greedy,
        "sunlight_only": sunlight_only,
        "threshold": lambda: threshold(0.55),
        "predictive": lambda: predictive(margin),
        "tiered": lambda: predictive(margin, heat_ceilings_c=HEAT_CEILINGS),
    }[name]()


POLICIES = ["greedy", "sunlight_only", "threshold", "predictive", "tiered"]


def make_mission(name: str, soc0: float, beta_deg: float):
    """Returns (spacecraft, job profiles) for a named mission."""
    if name == "pi_bench":  # the Phase 1 spacecraft, which fits a Raspberry Pi's few watts
        return OrbitPowerConfig(initial_soc=soc0, beta_deg=beta_deg, thermal=ThermalConfig(radiator_area_m2=0.012)), SYNTHETIC_PROFILES
    return starmind_mini(initial_soc=soc0, beta_deg=beta_deg), MEASURED_PROFILES


def add_flight_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--mission", choices=["starmind_mini", "pi_bench"], default="starmind_mini")
    ap.add_argument("--orbits", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=60.0, help="simulated seconds per real second")
    ap.add_argument("--rate", type=float, default=0.11, help="job arrivals per simulated minute")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--soc0", type=float, default=0.60, help="starting state of charge")
    ap.add_argument("--beta", type=float, default=0.0, help="beta angle in degrees; 0 = longest eclipse")
    ap.add_argument("--payload", choices=["ollama", "cpu", "dry"], default="ollama")
    ap.add_argument("--meter", choices=["nvml", "ina226", "ina219", "ina260", "fake", "none"], default="nvml")
    ap.add_argument("--shunt", type=float, default=0.008, help="INA226 shunt resistance in ohms")
    ap.add_argument("--model", default=DEFAULT_MODEL)


def main():
    ap = argparse.ArgumentParser()
    add_flight_args(ap)
    ap.add_argument("--policy", choices=POLICIES, default="tiered")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--exit-when-done", action="store_true")
    args = ap.parse_args()

    cfg, profiles = make_mission(args.mission, args.soc0, args.beta)
    policy = make_policy(args.policy, cfg)
    duration = args.orbits * cfg.period_min
    arrivals = make_job_stream(duration, seed=args.seed, rate_per_min=args.rate, profiles=profiles)
    active_w = mean_running_power_w(profiles, DEFAULT_MIX)

    payload, meter = make_payload(args.payload, args.model), make_meter(args.meter, args.shunt)
    meta = mission_meta(cfg, policy.__name__, args.speed, duration, payload, meter, active_w, args.seed)
    telemetry = Telemetry(meta, RESULTS / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.policy}.jsonl")
    server = serve(telemetry, args.port)

    url = f"http://localhost:{args.port}"
    print(f"mission control: {url}")
    print(f"{meta['mission']}, {policy.__name__}, {args.orbits:g} orbits at {args.speed:g}x "
          f"({duration * 60 / args.speed:.0f} s), {len(arrivals)} jobs, payload {meta['payload']}, meter {meta['hardware']['device']}")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    stop = threading.Event()
    try:
        _, summary = run_flight(cfg, arrivals, policy, payload, meter, telemetry, duration, args.speed, stop=stop)
    except KeyboardInterrupt:
        stop.set()
        raise
    print()
    for key, value in summary.items():
        print(f"  {key:22s} {value}")
    print(f"telemetry: {telemetry.path}")
    if meter:
        meter.close()
    if args.exit_when_done:
        server.shutdown()
        return
    print(f"mission control stays up at {url} until you press Ctrl-C")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
