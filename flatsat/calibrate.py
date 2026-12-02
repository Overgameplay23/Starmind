"""
calibrate.py — Phase 2 on a GPU: what does a token actually cost?

Runs the real job classes on the real payload and measures them with the GPU's
own power sensor. The protocol is the one in docs/HARDWARE_SETUP.md: same
every time, repeated, with idle power measured separately.

  1. Idle with the model unloaded (the GPU has nothing to do).
  2. Cold load: energy to load the model into GPU memory.
  3. Idle with the model loaded (this is the real "idle" for a compute node).
  4. Each job class, sustained for --seconds, repeated --repeats times.

Appends to measure/results_gpu.csv with the conditions (a laptop caps its GPU
lower on battery, so a number means nothing without them).

    python -m flatsat.calibrate
    python -m flatsat.calibrate --repeats 5 --seconds 15
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

from .meters import NvmlMeter, check_power
from .payload import DEFAULT_MODEL, PROMPTS, Generation, OllamaClient

OUT = Path(__file__).resolve().parent.parent / "measure" / "results_gpu.csv"
STATUS = "battery 62 percent, radiator 41 C, chip 58 C, sunlight, 3 jobs queued"


def idle_w(meter: NvmlMeter, seconds: float) -> float:
    e0, t0 = meter.joules(), time.perf_counter()
    time.sleep(seconds)
    return check_power(meter, (meter.joules() - e0) / (time.perf_counter() - t0), "at idle")


def append_rows(path: Path, rows: list[dict]) -> None:
    """Appends rows, widening the header if they bring a new column, so every row lines up."""
    old = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    fields = list(old[0]) if old else []
    fields += [key for key in rows[0] if key not in fields]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old + rows)


def sustained(meter: NvmlMeter, client: OllamaClient, job_class: str, seconds: float) -> dict:
    """Run one job class flat out, the way the flight payload does, and meter it."""
    tokens, turn, requests = 0, 0, 0
    temps = []
    e0, t0 = meter.joules(), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        options = PROMPTS[job_class]
        generation = Generation(client, options[turn % len(options)].format(status=STATUS), seed=turn)
        while not generation.finished and time.perf_counter() - t0 < seconds:
            tokens += sum(1 for _ in generation.step())
        turn += 1
        requests += 1
        temps.append(meter.snapshot()["real_temp_c"])
    dt = time.perf_counter() - t0
    joules = meter.joules() - e0
    check_power(meter, joules / dt, f"running {job_class}")
    return {"seconds": dt, "tokens": tokens, "requests": requests, "power_w": joules / dt, "tok_per_s": tokens / dt,
            "j_per_token": joules / tokens, "peak_temp_c": max(temps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--settle", type=float, default=8.0, help="seconds for the GPU to settle before idle readings")
    args = ap.parse_args()

    meter, client = NvmlMeter(), OllamaClient(args.model)
    cond = meter.conditions()
    print(f"{cond['device']}, limit {cond['enforced_power_limit_w']:.0f} W, on AC: {cond['on_ac_power']}")

    client.unload()
    time.sleep(args.settle)
    p_unloaded = idle_w(meter, 10)
    print(f"idle, model unloaded   {p_unloaded:6.2f} W")

    e0, t0 = meter.joules(), time.perf_counter()
    client.load()
    load_s, load_j = time.perf_counter() - t0, meter.joules() - e0
    check_power(meter, load_j / load_s, "while loading the model")
    print(f"cold load              {load_s:6.2f} s, {load_j:.1f} J")

    time.sleep(args.settle)
    p_loaded = idle_w(meter, 10)
    print(f"idle, model loaded     {p_loaded:6.2f} W")

    rows = []
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    for job_class in PROMPTS:
        for k in range(args.repeats):
            r = sustained(meter, client, job_class, args.seconds)
            print(f"{job_class:18s} run {k + 1}/{args.repeats}  {r['power_w']:5.1f} W  {r['tok_per_s']:6.1f} tok/s  "
                  f"{r['j_per_token']:.3f} J/token  {r['peak_temp_c']} C", flush=True)
            rows.append({"job_class": job_class, "run": k, **{key: round(val, 4) for key, val in r.items()},
                         "idle_unloaded_w": round(p_unloaded, 3), "idle_loaded_w": round(p_loaded, 3),
                         "load_s": round(load_s, 3), "load_j": round(load_j, 2), "model": args.model, **cond, "timestamp": stamp})

    append_rows(OUT, rows)

    print()
    print(f"{'class':18s} {'power W':>12s} {'tok/s':>12s} {'J/token':>14s}")
    for job_class in PROMPTS:
        sel = [r for r in rows if r["job_class"] == job_class]
        cell = lambda key: (statistics.mean(r[key] for r in sel), statistics.pstdev(r[key] for r in sel))
        p, t, j = cell("power_w"), cell("tok_per_s"), cell("j_per_token")
        print(f"{job_class:18s} {p[0]:6.2f} ± {p[1]:.2f} {t[0]:7.1f} ± {t[1]:.1f} {j[0]:7.3f} ± {j[1]:.3f}")
    gap = p_loaded - p_unloaded
    print(f"\nkeeping the model loaded costs {gap:.2f} W; a cold load costs {load_j:.1f} J over {load_s:.2f} s")
    if gap > 0:
        print(f"so unloading only pays off for gaps longer than {load_j / gap:.0f} s")
    print(f"appended to {OUT}")
    meter.close()


if __name__ == "__main__":
    main()
