"""
llm_bitflip.py — irradiate a real LLM.

Takes the actual GGUF weights file, flips random bits in the tensor data only
(never the header, so the file still loads), and asks the damaged model the same
questions as the clean one, on the same GPU, with the same seed.

Everything happens on a private Ollama server (its own port and its own model
folder in the temp directory). The original model file is only ever read, and the
normal Ollama library is not touched.

    python -m radiation.llm_bitflip
    python -m radiation.llm_bitflip --seeds 5

Output: results/radiation_llm.md, results/radiation_llm.png
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flatsat.payload import CHATML, DEFAULT_MODEL, OllamaClient
from sim.common import SURFACE, TEXT_2, style_axes

from .bitflip import flip_bits

RESULTS = Path(__file__).resolve().parent.parent / "results"
PORT = 11555
DOSES = [1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
ARM_DOSES = [1e-6, 1e-5, 1e-4]

QUESTIONS = [
    ("What is the capital of France?", ("paris",)),
    ("What planet is known as the Red Planet?", ("mars",)),
    ("What is the largest ocean on Earth?", ("pacific",)),
    ("Who wrote Romeo and Juliet?", ("shakespeare",)),
    ("What gas do plants absorb from the air?", ("carbon", "co2")),
    ("What color do you get by mixing blue and yellow?", ("green",)),
    ("What is the chemical formula of water?", ("h2o", "h₂o")),
    ("What is the boiling point of water in Celsius?", ("100",)),
    ("How many continents are there?", ("seven", "7")),
    ("What is 2 plus 2?", ("4", "four")),
    ("What is the closest star to Earth?", ("sun",)),
    ("What is the tallest mountain on Earth?", ("everest",)),
]

GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K"}
# Two simple block formats: a 16-bit float scale, then the integer codes for 32 weights.
SCALED_BLOCKS = {"Q5_0": 22, "Q8_0": 34}  # bytes per block
SCALE_BYTES = 2


class Reader:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, fmt: str):
        value = struct.unpack_from("<" + fmt, self.data, self.at)[0]
        self.at += struct.calcsize("<" + fmt)
        return value

    def string(self) -> str:
        length = self.take("Q")
        text = self.data[self.at : self.at + length].decode("utf-8", "replace")
        self.at += length
        return text

    def skip_value(self, kind: int):
        """Reads past one metadata value. Returns it only if it is a plain number."""
        if kind == 8:
            self.string()
        elif kind == 9:
            inner, count = self.take("I"), self.take("Q")
            if inner in GGUF_SIZES:
                self.at += GGUF_SIZES[inner] * count
            else:
                for _ in range(count):
                    self.skip_value(inner)
        else:
            start = self.at
            self.at += GGUF_SIZES[kind]
            return int.from_bytes(self.data[start : self.at], "little") if kind in (4, 10) else None
        return None


def gguf_tensor_data(path: Path) -> dict:
    """Finds where the weights start in a GGUF file, and what they're stored as."""
    with path.open("rb") as f:
        head = f.read(32 * 1024 * 1024)  # metadata lives at the front; the tokenizer can be large
    r = Reader(head)
    if head[:4] != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file")
    r.at = 4
    version, n_tensors, n_kv = r.take("I"), r.take("Q"), r.take("Q")
    alignment = 32
    for _ in range(n_kv):
        key, kind = r.string(), r.take("I")
        value = r.skip_value(kind)
        if key == "general.alignment" and value:
            alignment = value
    tensors = []
    for _ in range(n_tensors):
        r.string()
        dims = r.take("I")
        elements = 1
        for _ in range(dims):
            elements *= r.take("Q")
        kind = r.take("I")
        tensors.append({"type": GGML_TYPES.get(kind, f"type{kind}"), "elements": elements, "start": r.take("Q")})
    offset = (r.at + alignment - 1) // alignment * alignment
    total = path.stat().st_size - offset
    tensors.sort(key=lambda t: t["start"])
    for t, next_t in zip(tensors, tensors[1:] + [{"start": total}]):
        t["end"] = next_t["start"]  # includes alignment padding
    types: dict[str, dict] = {}
    for t in tensors:
        entry = types.setdefault(t["type"], {"tensors": 0, "bytes": 0})
        entry["tensors"] += 1
        entry["bytes"] += t["end"] - t["start"]
    return {"version": version, "tensors": n_tensors, "offset": offset, "bytes": total, "types": types, "layout": tensors}


def block_masks(info: dict) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks over the weight bytes: (scale factors, integer codes) of the simple block formats."""
    scales, codes = np.zeros(info["bytes"], bool), np.zeros(info["bytes"], bool)
    for t in info["layout"]:
        block = SCALED_BLOCKS.get(t["type"])
        if block is None:
            continue
        used = (t["elements"] + 31) // 32 * block
        if used > t["end"] - t["start"]:
            raise ValueError(f"block layout doesn't fit a {t['type']} tensor; has the format changed?")
        codes[t["start"] : t["start"] + used] = True
        for b in range(t["start"], t["start"] + used, block):
            scales[b : b + SCALE_BYTES] = True
            codes[b : b + SCALE_BYTES] = False
    return scales, codes


def corrupt_copy(src: Path, dst: Path, offset: int, ber: float, rng: np.random.Generator, only: np.ndarray | None = None) -> int:
    """Copies a GGUF, flipping bits at rate ber in the tensor data, or only in the bytes of a mask."""
    data = np.fromfile(src, dtype=np.uint8)
    weights = data[offset:]
    if only is None:
        flips = flip_bits(weights, ber, rng)
    else:
        chosen = weights[only]
        flips = flip_bits(chosen, ber, rng)
        weights[only] = chosen
    data.tofile(dst)
    return flips


def ollama_exe() -> str:
    found = shutil.which("ollama")
    if found:
        return found
    fallback = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if fallback.exists():
        return str(fallback)
    raise SystemExit("can't find ollama on PATH")


def model_blob(model: str) -> Path:
    """Asks the normal Ollama install where the weights file for a model is."""
    home = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models"))
    name, _, tag = model.partition(":")
    parts = name.split("/")
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", *parts]
    elif len(parts) == 2:
        parts = ["registry.ollama.ai", *parts]
    manifest = json.loads((home / "manifests" / Path(*parts) / (tag or "latest")).read_text())
    digest = next(layer["digest"] for layer in manifest["layers"] if layer["mediaType"].endswith(".model"))
    return home / "blobs" / digest.replace(":", "-")


class PrivateOllama:
    """A throwaway Ollama server, so the experiment leaves no trace in the real library."""

    def __enter__(self):
        self.folder = Path(tempfile.mkdtemp(prefix="starmind_rad_"))
        self.env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{PORT}", "OLLAMA_MODELS": str(self.folder / "models")}
        self.exe = ollama_exe()
        self.proc = subprocess.Popen([self.exe, "serve"], env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/version", timeout=1)
                return self
            except OSError:
                time.sleep(0.2)
        raise SystemExit("private ollama server did not start")

    def __exit__(self, *exc):
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True)
        else:
            self.proc.terminate()
        self.proc.wait(timeout=15)
        shutil.rmtree(self.folder, ignore_errors=True)

    def install(self, name: str, gguf: Path) -> None:
        modelfile = gguf.with_suffix(".Modelfile")
        modelfile.write_text(f"FROM {gguf.name}\n", encoding="utf-8")
        subprocess.run([self.exe, "create", name, "-f", str(modelfile)], env=self.env, check=True, capture_output=True, cwd=gguf.parent, timeout=180)

    def remove(self, name: str) -> None:
        subprocess.run([self.exe, "rm", name], env=self.env, capture_output=True, timeout=60)


def ask_all(client: OllamaClient, tokens: int) -> list[str] | None:
    """The same questions, deterministically. None means the model wouldn't run."""
    answers = []
    try:
        for question, _ in QUESTIONS:
            chunks = client.stream(CHATML.format(question), num_predict=tokens, seed=0, temperature=0.0, timeout=60.0)
            answers.append("".join(chunk.get("response", "") for chunk in chunks))
    except (RuntimeError, OSError):
        return None
    return answers


def score(answers: list[str] | None, clean: list[str]) -> dict:
    """
    Facts correct is the main measure. Word-for-word comparison doesn't work here:
    even a clean model at temperature 0 rewords its answers between runs, because
    GPU floating point differs slightly between cached and fresh evaluation and
    nearly tied tokens swap. Similarity only means something next to the control.
    """
    if answers is None:
        return {"crashed": 1.0, "similarity": 0.0, "correct": 0.0}
    hits = [any(k in a.lower() for k in keys) for a, (_, keys) in zip(answers, QUESTIONS)]
    return {
        "crashed": 0.0,
        "similarity": float(np.mean([difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(answers, clean)])),
        "correct": float(np.mean(hits)),
    }


def run_dose(server, work, source, offset, dose, seed, clean, tokens, rng, only=None):
    """One corrupted copy of the model: install it, question it, remove it."""
    name = f"rad{seed}"
    damaged = work / f"{name}.gguf"
    flips = corrupt_copy(source, damaged, offset, dose, rng, only)
    server.install(name, damaged)
    client = OllamaClient(name, port=PORT, keep_alive="60s")
    answers = ask_all(client, tokens)
    try:
        client.unload()
    except OSError:
        pass
    server.remove(name)
    damaged.unlink(missing_ok=True)
    return {"dose": dose, "seed": seed, "flips": flips, **score(answers, clean)}, answers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--controls", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=40)
    args = ap.parse_args()

    source = model_blob(args.model)
    info = gguf_tensor_data(source)
    n_bits = info["bytes"] * 8
    print(f"{source.name[:19]}...: GGUF v{info['version']}, {info['tensors']} tensors, "
          f"weights start at byte {info['offset']:,}, {n_bits:,} bits of weights")

    scales, codes = block_masks(info)
    rows, arms, samples = [], {"scale factors only": [], "integer codes only": []}, {}
    with PrivateOllama() as server:
        work = server.folder / "work"
        work.mkdir()
        clean_file = work / "clean.gguf"
        shutil.copyfile(source, clean_file)
        server.install("clean", clean_file)
        client = OllamaClient("clean", port=PORT, keep_alive="5m")
        clean = ask_all(client, args.tokens)
        controls = [score(ask_all(client, args.tokens), clean) for _ in range(args.controls)]
        client.unload()
        server.remove("clean")
        floor = float(np.mean([c["similarity"] for c in controls]))
        base = float(np.mean([c["correct"] for c in controls]))
        print(f"control: clean model, {args.controls} reruns: {base:.0%} of facts correct, similarity to itself {floor:.0%}", flush=True)

        rng = np.random.default_rng(0)
        for dose in DOSES:
            for seed in range(args.seeds):
                row, answers = run_dose(server, work, source, info["offset"], dose, seed, clean, args.tokens, rng)
                rows.append(row)
                if seed == 0 and answers is not None:
                    samples[dose] = answers[0]
                print(f"all weights  dose {dose:g}  seed {seed}  {row['flips']:>8,} flips  correct {row['correct']:.0%}  "
                      f"similar {row['similarity']:.0%}{'  CRASHED' if row['crashed'] else ''}", flush=True)

        for arm, mask in (("scale factors only", scales), ("integer codes only", codes)):
            for dose in ARM_DOSES:
                for seed in range(args.seeds):
                    row, _ = run_dose(server, work, source, info["offset"], dose, seed, clean, args.tokens, rng, mask)
                    arms[arm].append(row)
                    print(f"{arm}  dose {dose:g}  seed {seed}  {row['flips']:>8,} flips  correct {row['correct']:.0%}"
                          f"{'  CRASHED' if row['crashed'] else ''}", flush=True)

    def mean(selection, key):
        return float(np.mean([r[key] for r in selection]))

    described = ", ".join(f"{k}: {v['tensors']} tensors, {v['bytes'] / 1e6:.1f} MB" for k, v in sorted(info["types"].items(), key=lambda kv: -kv[1]["bytes"]))
    lines = ["# Radiation experiment: real bit flips in a real LLM\n",
             f"SmolLM2-135M, Q4_K_M, {n_bits / 1e6:.0f} million bits of weights ({described}). "
             f"{len(QUESTIONS)} questions, {args.tokens} tokens each, temperature 0, fixed seed, {args.seeds} independent corruptions per dose, real GPU.\n",
             f"Control: {args.controls} reruns of the clean model got {base:.0%} of the facts right, with {floor:.0%} similarity to its own first answers. "
             "That is the noise floor: the clean model rewords itself, so similarity near that level means no change.\n",
             "| bits flipped | flips in the file | facts correct | text similarity to clean | would not run |", "|---|---|---|---|---|",
             f"| control | 0 | {base:.0%} | {floor:.0%} | 0 |"]
    table = {}
    for dose in DOSES:
        sel = [r for r in rows if r["dose"] == dose]
        table[dose] = {k: mean(sel, k) for k in ("similarity", "correct")}
        lines.append(f"| {dose:g} | {np.mean([r['flips'] for r in sel]):,.0f} | {table[dose]['correct']:.0%} | {table[dose]['similarity']:.0%} "
                     f"| {sum(r['crashed'] for r in sel):.0f} of {len(sel)} |")

    lines += ["\n## Where the weakness is\n",
              "The two simple block formats in this file store a 16-bit float scale, then integer codes, for every 32 weights: "
              f"{int(scales.sum()) / 1e6:.2f} MB of scales and {int(codes.sum()) / 1e6:.1f} MB of codes. Flipping each at the same rate:\n",
              "| bits flipped | scale factors only: facts correct (flips) | integer codes only: facts correct (flips) |", "|---|---|---|"]
    for dose in ARM_DOSES:
        cells = []
        for arm in arms:
            sel = [r for r in arms[arm] if r["dose"] == dose]
            cells.append(f"{mean(sel, 'correct'):.0%} ({mean(sel, 'flips'):,.0f})")
        lines.append(f"| {dose:g} | {cells[0]} | {cells[1]} |")

    lines += ["\n## What the damaged model says\n", f'Asked "{QUESTIONS[0][0]}"\n', "| dose | answer |", "|---|---|",
              f"| clean | {clean[0].strip()[:150]!r} |"]
    for dose, text in samples.items():
        lines.append(f"| {dose:g} | {text.strip()[:150]!r} |")
    (RESULTS / "radiation_llm.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    ax.axhline(base * 100, color=TEXT_2, linestyle="--", linewidth=1.2)
    ax.text(ARM_DOSES[-1], base * 100 + 2, "clean model", color=TEXT_2, fontsize=9, ha="right")
    ax.plot(DOSES, [table[d]["correct"] * 100 for d in DOSES], marker="o", markersize=5, linewidth=2, color="#2a78d6", label="all weights")
    for (arm, sel), color in zip(arms.items(), ("#eb6834", "#1baf7a")):
        ax.plot(ARM_DOSES, [mean([r for r in sel if r["dose"] == d], "correct") * 100 for d in ARM_DOSES],
                marker="o", markersize=5, linewidth=2, color=color, label=arm)
    ax.set_xscale("log")
    style_axes(ax, "A real LLM under radiation: SmolLM2 Q4_K_M, real bit flips, real GPU", "fraction of those bits flipped", "facts correct (%)")
    ax.set_ylim(-3, 100)  # the scale-factor line sits on zero, so keep it off the axis
    ax.legend(fontsize=9, frameon=False, loc="center left")
    fig.tight_layout()
    fig.savefig(RESULTS / "radiation_llm.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("wrote results/radiation_llm.md and results/radiation_llm.png")


if __name__ == "__main__":
    main()
