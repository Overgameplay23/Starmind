"""
experiments.py — flip real bits in a real network and see what breaks.

  1. formats      same dose on float32, int8 and 4-bit weights
  2. bit_position which single bit of a float32 is the dangerous one?
  3. training     same dose during training vs. after it (the Suncatcher question)
  4. mitigation   what protection costs and what it buys, as damage builds up

Doses are bit error ratios, the fraction of stored bits flipped. They are not
converted to days in orbit: I could not find a reliable measured upset rate for
commodity memory in low Earth orbit, and made-up conversions would look like data.

Outputs: results/radiation.md and radiation_*.png
Run all:  python -m radiation.experiments
Run one:  python -m radiation.experiments --only formats
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.common import SURFACE, TEXT_2, style_axes

from .bitflip import flip_bits, flip_one_bit, majority
from .tinynet import BlockQuantized, Net, Quantized, load_digits_split, train

RESULTS = Path(__file__).resolve().parent.parent / "results"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # fixed categorical order
DOSES = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
N_MODELS = 5


def models():
    """Five independently trained nets, so no result rests on one lucky model."""
    x_train, x_test, y_train, y_test = load_digits_split()
    return [train(x_train, y_train, seed=s) for s in range(N_MODELS)], x_train, x_test, y_train, y_test


def formats_experiment(trials: int) -> str:
    nets, _, x, _, y = models()
    curves = {"float32": [], "int8, scales protected": [], "4-bit, scales protected": [], "int8, scales exposed (GGUF style)": []}
    blocks = [BlockQuantized(n) for n in nets]
    clean = {"float32": np.mean([n.accuracy(x, y) for n in nets]),
             "int8": np.mean([Quantized(n, 8).net().accuracy(x, y) for n in nets]),
             "4-bit": np.mean([Quantized(n, 4).net().accuracy(x, y) for n in nets]),
             "int8 with block scales": np.mean([b.decode(b.codes, b.scales).accuracy(x, y) for b in blocks])}
    rng = np.random.default_rng(1)
    for dose in DOSES:
        scores = {k: [] for k in curves}
        for net in nets:
            q8, q4, qb = Quantized(net, 8), Quantized(net, 4), BlockQuantized(net)
            for _ in range(trials):
                hit = net.copy()
                for w in hit.layers:
                    flip_bits(w, dose, rng)
                scores["float32"].append(hit.accuracy(x, y))
                codes = [c.copy() for c in q8.codes]
                for c in codes:
                    flip_bits(c, dose, rng)
                scores["int8, scales protected"].append(q8.decode(codes).accuracy(x, y))
                codes = [c.copy() for c in q4.codes]
                for c in codes:
                    flip_bits(c, dose, rng, bits_per_item=4)
                scores["4-bit, scales protected"].append(q4.decode(codes).accuracy(x, y))
                codes, block_scales = [c.copy() for c in qb.codes], [c.copy() for c in qb.scales]
                for arr in codes + block_scales:
                    flip_bits(arr, dose, rng)
                scores["int8, scales exposed (GGUF style)"].append(qb.decode(codes, block_scales).accuracy(x, y))
        for k in curves:
            curves[k].append(float(np.mean(scores[k])))

    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    for (k, ys), color in zip(curves.items(), SERIES):
        ax.plot(DOSES, np.array(ys) * 100, marker="o", markersize=5, linewidth=2, color=color, label=k)
    ax.axhline(10, color=TEXT_2, linestyle="--", linewidth=1.2)
    ax.text(DOSES[0], 12, "random guessing", color=TEXT_2, fontsize=9)
    ax.set_xscale("log")
    style_axes(ax, "Same radiation, different storage: integers survive, until a scale factor is exposed",
               "fraction of stored bits flipped", "test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "radiation_formats.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    lines = [f"### formats ({N_MODELS} models, {trials} trials each)\n", "Clean accuracy: " + ", ".join(f"{k} {v:.1%}" for k, v in clean.items()) + ".\n",
             "| bits flipped | " + " | ".join(curves) + " |", "|---|" + "---|" * len(curves)]
    for i, dose in enumerate(DOSES):
        lines.append(f"| {dose:g} | " + " | ".join(f"{curves[k][i]:.1%}" for k in curves) + " |")
    return "\n".join(lines) + "\n\nPlot: `results/radiation_formats.png`\n"


def bit_position_experiment(trials: int) -> str:
    nets, _, x, _, y = models()
    rng = np.random.default_rng(2)
    mean_acc, worst = [], []
    baseline = float(np.mean([n.accuracy(x, y) for n in nets]))
    for bit in range(32):
        scores = []
        for net in nets:
            total = sum(w.size for w in net.layers)
            for _ in range(trials):
                hit = net.copy()
                target = int(rng.integers(total))
                for w in hit.layers:
                    if target < w.size:
                        flip_one_bit(w, target, bit)
                        break
                    target -= w.size
                scores.append(hit.accuracy(x, y))
        mean_acc.append(float(np.mean(scores)))
        worst.append(float(np.min(scores)))

    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    bits = np.arange(32)
    lost = (baseline - np.array(mean_acc)) * 100
    ax.bar(bits, lost, color=SERIES[0], width=0.8)
    ax.annotate("bit 30, the top exponent bit:\na weight of 0.1 becomes about 3 × 10³⁷", (30, lost[30]), xytext=(-14, -6), textcoords="offset points",
                ha="right", va="top", fontsize=9, color=TEXT_2)
    style_axes(ax, "One flipped bit in one weight: almost all the damage comes from a single bit position",
               "which bit of the 32-bit float was flipped (31 = sign, 30-23 = exponent, 22-0 = mantissa)", "accuracy lost, mean (points)")
    fig.tight_layout()
    fig.savefig(RESULTS / "radiation_bits.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    exponent = (baseline - np.mean(mean_acc[23:31])) * 100
    mantissa = (baseline - np.mean(mean_acc[:23])) * 100
    top = int(np.argmin(mean_acc))
    return (f"### bit_position ({N_MODELS} models, {trials} single-bit trials per bit)\n\n"
            f"Clean accuracy {baseline:.1%}. Mean accuracy lost to one flip: exponent bits {exponent:.2f} points, "
            f"mantissa bits {mantissa:.3f} points, sign bit {(baseline - mean_acc[31]) * 100:.2f} points. "
            f"Worst bit: {top}, mean accuracy {mean_acc[top]:.1%}, single worst case {worst[top]:.1%}.\n\n"
            "Plot: `results/radiation_bits.png`\n")


def training_experiment(trials: int) -> str:
    """
    The same total dose, delivered two ways:
      after    train clean, then flip the weights once (a model serving inference)
      during   spread the dose over training, across weights and optimizer memory
    """
    x_train, x_test, y_train, y_test = load_digits_split()
    doses = [1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    steps = 40 * int(np.ceil(len(x_train) / 32))
    corruptions_per_net = 25  # one hit on bit 30 decides a trial, so "after" needs many
    after, during, during_guarded = [], [], []
    trained = [train(x_train, y_train, seed=seed) for seed in range(trials)]
    for dose in doses:
        a, b, c = [], [], []
        for seed in range(trials):
            rng = np.random.default_rng(100 + seed)
            for _ in range(corruptions_per_net):
                hit = trained[seed].copy()
                for w in hit.layers:
                    flip_bits(w, dose, rng)
                a.append(hit.accuracy(x_test, y_test))

            def strike(state, guard=False):
                for arr in state:
                    flip_bits(arr, dose / steps, rng)
                    if guard:  # a cheap sanity check: wipe impossible values each step
                        arr[~np.isfinite(arr)] = 0.0
                        np.clip(arr, -8.0, 8.0, out=arr)

            b.append(train(x_train, y_train, seed=seed, on_step=strike).accuracy(x_test, y_test))
            c.append(train(x_train, y_train, seed=seed, on_step=lambda s: strike(s, True)).accuracy(x_test, y_test))
        after.append(float(np.mean(a)))
        during.append(float(np.mean(b)))
        during_guarded.append(float(np.mean(c)))

    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    for ys, label, color in ((after, "dose lands after training (inference)", SERIES[0]), (during, "dose lands during training", SERIES[1]),
                             (during_guarded, "during training, with a range check each step", SERIES[2])):
        ax.plot(doses, np.array(ys) * 100, marker="o", markersize=5, linewidth=2, color=color, label=label)
    ax.axhline(10, color=TEXT_2, linestyle="--", linewidth=1.2)
    ax.text(doses[0], 12, "random guessing", color=TEXT_2, fontsize=9)
    ax.set_xscale("log")
    style_axes(ax, "Same dose, inference vs. training (float32)", "fraction of stored bits flipped, total", "final test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9, frameon=False, loc="center left")
    fig.tight_layout()
    fig.savefig(RESULTS / "radiation_training.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    lines = [f"### training ({trials} seeds, {steps} training steps, {trials * corruptions_per_net} corruptions per dose for the inference column)\n",
             "| bits flipped, total | after training | during training | during, with range check |", "|---|---|---|---|"]
    for i, dose in enumerate(doses):
        lines.append(f"| {dose:g} | {after[i]:.1%} | {during[i]:.1%} | {during_guarded[i]:.1%} |")
    return "\n".join(lines) + "\n\nPlot: `results/radiation_training.png`\n"


def clamp(net: Net, bounds) -> Net:
    """Range check: anything outside what the model held at load time is impossible."""
    fixed = []
    for w, (lo, hi) in zip(net.layers, bounds):
        safe = np.nan_to_num(w, nan=0.0, posinf=hi, neginf=lo)
        fixed.append(np.clip(safe, lo, hi))
    return Net(fixed)


def mitigation_experiment(trials: int) -> str:
    """
    Damage builds up: each step adds a little dose, and nothing repairs it unless a
    mitigation does. Scrubbing reloads clean weights from protected storage, the way
    flight computers refresh memory from flash.
    """
    nets, _, x, _, y = models()
    step_dose, steps, scrub_every = 3e-6, 40, 10
    names = ["no protection", "range check", "scrub every 10 steps", "triple copies, vote", "range check + scrub"]
    curves = {n: np.zeros(steps + 1) for n in names}
    rng = np.random.default_rng(3)
    runs = 0
    for net in nets:
        bounds = [(float(w.min()), float(w.max())) for w in net.layers]
        for _ in range(trials):
            runs += 1
            state = {"plain": net.copy(), "scrub": net.copy(), "both": net.copy()}
            triple = [net.copy(), net.copy(), net.copy()]
            for t in range(steps + 1):
                if t:
                    for key in state:
                        for w in state[key].layers:
                            flip_bits(w, step_dose, rng)
                    for copy in triple:
                        for w in copy.layers:
                            flip_bits(w, step_dose, rng)
                    if t % scrub_every == 0:
                        state["scrub"], state["both"] = net.copy(), net.copy()
                voted = Net([majority(a, b, c) for a, b, c in zip(*(n.layers for n in triple))])
                curves["no protection"][t] += state["plain"].accuracy(x, y)
                curves["range check"][t] += clamp(state["plain"], bounds).accuracy(x, y)
                curves["scrub every 10 steps"][t] += state["scrub"].accuracy(x, y)
                curves["triple copies, vote"][t] += voted.accuracy(x, y)
                curves["range check + scrub"][t] += clamp(state["both"], bounds).accuracy(x, y)
    for n in names:
        curves[n] /= runs

    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    dose_axis = np.arange(steps + 1) * step_dose
    for name, label, color in (("no protection", "no protection", SERIES[0]), ("scrub every 10 steps", "scrub every 10 steps", SERIES[2]),
                               ("range check", "range check (triple copies land on the same line)", SERIES[1])):
        ax.plot(dose_axis, curves[name] * 100, linewidth=2, color=color, label=label)
    style_axes(ax, "Protecting a model as damage builds up", "bits flipped so far, if nothing repaired them", "test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "radiation_mitigation.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    costs = {"no protection": "none", "range check": "a comparison per weight read", "scrub every 10 steps": "one model reload per period",
             "triple copies, vote": "3× the memory", "range check + scrub": "both of the cheap ones"}
    lines = [f"### mitigation ({runs} runs, {step_dose:g} of bits flipped per step, {steps} steps)\n",
             "| protection | accuracy at the end | lowest along the way | mean | cost |", "|---|---|---|---|---|"]
    for n in names:
        lines.append(f"| {n} | {curves[n][-1]:.1%} | {curves[n].min():.1%} | {curves[n].mean():.1%} | {costs[n]} |")
    return "\n".join(lines) + "\n\nPlot: `results/radiation_mitigation.png`\n"


EXPERIMENTS = {
    "formats": (formats_experiment, 40),
    "bit_position": (bit_position_experiment, 40),
    "training": (training_experiment, 16),
    "mitigation": (mitigation_experiment, 12),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(EXPERIMENTS))
    ap.add_argument("--trials", type=int, default=None, help="override each experiment's trial count")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    names = [args.only] if args.only else list(EXPERIMENTS)
    sections = []
    for name in names:
        run, trials = EXPERIMENTS[name]
        print(f"running {name} ...", flush=True)
        sections.append(run(args.trials or trials))
        print(sections[-1], flush=True)
    out = RESULTS / ("radiation.md" if not args.only else f"radiation_{args.only}.md")
    out.write_text("# Radiation experiments: real bit flips in a real network\n\n" + "\n".join(sections), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
