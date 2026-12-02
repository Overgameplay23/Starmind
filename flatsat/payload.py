"""
payload.py — the compute payload: the thing doing real work.

The flight loop tells a payload which job to work on, once per tick, and asks how
much work got done. It runs in its own thread, like a separate processor.

  OllamaPayload  real LLM inference through a local Ollama server. Work = tokens.
  CpuPayload     stacked matrix multiplies, numpy only. Runs on a Raspberry Pi with
                 nothing else installed. Work = multiplies.
  DryPayload     no work at all, for tests and for checking the loop.

A job's size is set in work units from a calibrated rate, not in seconds. If the
hardware slows down, the job really does take longer, and the scheduler feels it.

Pausing happens between short quanta of work, never in the middle of one. Beyond
being how real flight software behaves, this one is forced on us: cancelling an
Ollama generation mid-stream can leave the server hanging on every later request
(seen on 0.40.13). A paused job keeps its text and picks up where it stopped.

If the worker dies (Ollama stopped, an error partway through a reply), the next
take_units() raises PayloadFault. A run stops instead of flying on with a payload
that silently does nothing.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from typing import Iterator

import numpy as np

from src.workload_profile import MEASURED_TOKENS_PER_S

DEFAULT_MODEL = "hf.co/mradermacher/SmolLM2-135M-Instruct-GGUF:Q4_K_M"
CHATML = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"  # this model's prompt format
QUANTUM_TOKENS = 24  # about 0.1 s of work on the RTX 5070 Ti: the longest a pause waits

# Real prompts for each job class. {status} is the spacecraft's live telemetry.
PROMPTS = {
    "telemetry_triage": [
        "You are the flight computer on a small satellite. Telemetry: {status}. "
        "In one sentence, say whether the spacecraft is healthy and what to watch.",
    ],
    "user_inference": [
        "Write a haiku about being a satellite in orbit.",
        "Explain in two sentences why satellites need batteries.",
        "A user on Earth asks: why is the sky dark in space? Answer briefly.",
        "Give three short tips for saving energy on a spacecraft.",
        "What is an eclipse? Answer in two sentences.",
    ],
    "batch_summary": [
        "Write a detailed summary of how solar panels turn sunlight into electricity.",
        "Write a detailed explanation of how a radiator cools a spacecraft in a vacuum.",
        "Describe in detail how a satellite stays in orbit around the Earth.",
    ],
}


class OllamaClient:
    def __init__(self, model: str = DEFAULT_MODEL, host: str = "127.0.0.1", port: int = 11434, keep_alive: str = "30m"):
        self.model, self.host, self.port, self.keep_alive = model, host, port, keep_alive

    def _post(self, path: str, body: dict, timeout: float):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        return conn, conn.getresponse()

    def stream(self, raw_prompt: str, num_predict: int = QUANTUM_TOKENS, seed: int = 0, temperature: float = 0.7, timeout: float = 120.0) -> Iterator[dict]:
        """Yields Ollama's JSON chunks. Always read this to the end; see the module docstring."""
        body = {"model": self.model, "prompt": raw_prompt, "raw": True, "stream": True, "keep_alive": self.keep_alive,
                "options": {"num_predict": num_predict, "seed": seed, "temperature": temperature}}
        conn, resp = self._post("/api/generate", body, timeout)
        try:
            if resp.status != 200:
                raise RuntimeError(f"ollama returned {resp.status}: {resp.read()[:200]!r}")
            for line in resp:
                if line.strip():
                    chunk = json.loads(line)
                    if "error" in chunk:  # once streaming has started, a failure arrives as a line, not a status
                        raise RuntimeError(f"ollama failed partway through a reply: {chunk['error']}")
                    yield chunk
        finally:
            conn.close()

    def load(self) -> None:
        """Load the model into GPU memory without generating anything."""
        conn, resp = self._post("/api/generate", {"model": self.model, "keep_alive": self.keep_alive}, 180.0)
        resp.read()
        conn.close()

    def unload(self) -> None:
        conn, resp = self._post("/api/generate", {"model": self.model, "keep_alive": 0}, 60.0)
        resp.read()
        conn.close()


class Generation:
    """One reply, produced a quantum at a time so it can pause between quanta."""

    def __init__(self, client: OllamaClient, prompt: str, seed: int = 0, max_tokens: int = 400):
        self.client, self.seed, self.max_tokens = client, seed, max_tokens
        self.raw = CHATML.format(prompt)
        self.tokens = 0
        self.finished = False

    def step(self) -> Iterator[str]:
        """Yields the next quantum of text, one token at a time."""
        for chunk in self.client.stream(self.raw, seed=self.seed + self.tokens):
            text = chunk.get("response", "")
            if text:
                self.raw += text
                self.tokens += 1
                yield text
            if chunk.get("done") and chunk.get("done_reason") == "stop":
                self.finished = True
        if self.tokens >= self.max_tokens:
            self.finished = True


class PayloadFault(RuntimeError):
    """The payload's worker died."""


class Payload:
    """Worker-thread plumbing shared by the real payloads."""

    def __init__(self):
        self._want: tuple | None = None  # (job_id, job_class) to work on, or None
        self._units = 0
        self._text: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.status = ""
        self.error: Exception | None = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._want = None
        self._stop.set()
        self._thread.join(timeout=10)

    def assign(self, job_id: int | None, job_class: str | None, status: str = "") -> None:
        """Called every tick. Changing the job (or None) pauses the current work."""
        self.status = status
        self._want = None if job_id is None else (job_id, job_class)

    def nominal_rate(self, tick_s: float) -> float:
        """Work units per real second a healthy payload should manage."""
        raise NotImplementedError

    def take_units(self) -> int:
        if self.error is not None:
            raise PayloadFault(f"{type(self).__name__} stopped working: {self.error!r}") from self.error
        with self._lock:
            units, self._units = self._units, 0
        return units

    def take_text(self) -> str:
        with self._lock:
            text, self._text = "".join(self._text), []
        return text

    def _record(self, units: int, text: str = "") -> None:
        with self._lock:
            self._units += units
            if text:
                self._text.append(text)

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                want = self._want
                if want is None:
                    time.sleep(0.005)
                else:
                    self._work(want)
        except Exception as exc:  # a dead worker would otherwise look like a payload with no work to do
            self.error = exc

    def _work(self, want: tuple) -> None:
        raise NotImplementedError


class OllamaPayload(Payload):
    unit = "tokens"

    def __init__(self, client: OllamaClient | None = None):
        super().__init__()
        self.client = client or OllamaClient()
        self._turn: dict[str, int] = {}
        self._active: dict[int, Generation] = {}

    def start(self) -> None:
        self.client.load()
        super().start()

    def nominal_rate(self, tick_s: float) -> float:
        return MEASURED_TOKENS_PER_S

    def _next_generation(self, job_class: str) -> Generation:
        options = PROMPTS[job_class]
        turn = self._turn.get(job_class, 0)
        self._turn[job_class] = turn + 1
        self._record(0, f"\n\n[{job_class}] ")
        return Generation(self.client, options[turn % len(options)].format(status=self.status), seed=turn)

    def _work(self, want: tuple) -> None:
        job_id, job_class = want
        generation = self._active.get(job_id) or self._next_generation(job_class)
        self._active = {job_id: generation} | {k: v for k, v in self._active.items() if k != job_id}
        for token in generation.step():
            self._record(1, token)
        if generation.finished:  # the job still has work left, so ask the next question
            self._active.pop(job_id)


class CpuPayload(Payload):
    """The same arithmetic as measure/bench_infer.py --model matmul."""

    unit = "multiplies"

    def __init__(self, size: int = 256):
        super().__init__()
        rng = np.random.default_rng(0)
        self.x = rng.standard_normal((size, size), dtype=np.float32)
        self.weights = [rng.standard_normal((size, size), dtype=np.float32) for _ in range(4)]

    def _multiply(self) -> None:
        h = self.x
        for w in self.weights:
            h = np.maximum(h @ w, 0.0)

    def nominal_rate(self, tick_s: float) -> float:
        t0, runs = time.perf_counter(), 0
        while time.perf_counter() - t0 < 0.25:
            self._multiply()
            runs += 1
        return runs / (time.perf_counter() - t0)

    def _work(self, want: tuple) -> None:
        self._multiply()
        self._record(1)


class DryPayload(Payload):
    """Reports exactly the nominal rate, so a run should match simulate() closely."""

    unit = "ticks"

    def __init__(self, units_per_tick: int = 1):
        super().__init__()
        self.units_per_tick = units_per_tick

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def nominal_rate(self, tick_s: float) -> float:
        return self.units_per_tick / tick_s

    def assign(self, job_id, job_class, status: str = "") -> None:
        self.status = status
        if job_id is not None:
            self._record(self.units_per_tick)

    def _work(self, want: tuple) -> None:
        pass


def make_payload(name: str, model: str = DEFAULT_MODEL) -> Payload:
    if name == "ollama":
        return OllamaPayload(OllamaClient(model))
    if name == "cpu":
        return CpuPayload()
    return DryPayload()
