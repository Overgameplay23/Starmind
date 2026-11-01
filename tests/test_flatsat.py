"""
Tests for the flight software, no GPU or Ollama needed. The important one is the
first: with a perfect payload, flying in real time must equal simulating.
"""

import json
import threading
import time
import urllib.request

import numpy as np
import pytest

from flatsat.export import SLOT, load_flight, replay_html
from flatsat.flight import Telemetry, run_flight, status_line
from flatsat.meters import SensorMeter
from flatsat.payload import CHATML, CpuPayload, DryPayload, Generation
from flatsat.server import DASHBOARD, serve
from src.missions import starmind_mini
from src.scheduler import Spacecraft, greedy, make_job_stream, predictive, simulate
from src.workload_profile import MEASURED_PROFILES

FAST = 1e7  # effectively no real waiting


def mission(soc0=0.6, orbits=3):
    cfg = starmind_mini(initial_soc=soc0)
    duration = orbits * cfg.period_min
    return cfg, duration, make_job_stream(duration, seed=0, rate_per_min=0.11, profiles=MEASURED_PROFILES)


@pytest.mark.parametrize("policy", [greedy(), predictive(4.0), predictive(4.0, heat_ceilings_c={1: 0, 2: 3, 3: 6})], ids=lambda p: p.__name__)
def test_a_perfect_flight_equals_the_simulator(policy):
    cfg, duration, arrivals = mission()
    real, _ = run_flight(cfg, arrivals, policy, DryPayload(), None, Telemetry({}), duration, FAST)
    sim = simulate(cfg, arrivals, policy, duration)
    assert (real.completed, real.missed) == (sim.completed, sim.missed)
    assert np.allclose(real.soc, sim.soc)
    assert np.allclose(real.temp_chip_c, sim.temp_chip_c)


class FixedMeter:
    """Pretends the hardware drew a fixed power, whatever the job."""

    def __init__(self, watts):
        self.watts = watts

    def joules(self):
        return self.watts * time.perf_counter()

    def snapshot(self):
        return {"real_temp_c": 50}


def test_a_hungrier_gpu_drains_the_battery_faster():
    cfg, duration, arrivals = mission()
    cool, _ = run_flight(cfg, arrivals, greedy(), DryPayload(), None, Telemetry({}), duration, FAST)
    hot, _ = run_flight(cfg, arrivals, greedy(), DryPayload(), FixedMeter(45.0), Telemetry({}), duration, FAST)
    assert hot.soc[-1] < cool.soc[-1]


def test_a_slow_gpu_really_delays_jobs():
    cfg, duration, arrivals = mission()

    class HalfSpeed(DryPayload):
        def nominal_rate(self, tick_s):
            return 2 * super().nominal_rate(tick_s)  # delivers half of what the plan expects

    fast, _ = run_flight(cfg, arrivals, predictive(4.0), DryPayload(), None, Telemetry({}), duration, FAST)
    slow, _ = run_flight(cfg, arrivals, predictive(4.0), HalfSpeed(), None, Telemetry({}), duration, FAST)
    assert slow.completed < fast.completed


def test_telemetry_records_every_tick():
    cfg, duration, arrivals = mission(orbits=1)
    telemetry = Telemetry({"mission": "test"})
    result, summary = run_flight(cfg, arrivals, greedy(), DryPayload(), None, telemetry, duration, FAST)
    assert len(telemetry.ticks) == len(result.soc)
    assert telemetry.finished
    assert summary["completed"] == result.completed
    assert telemetry.since(5)["ticks"][0]["i"] == 5


def test_stop_event_ends_the_mission_early():
    cfg, duration, arrivals = mission()
    stop = threading.Event()
    stop.set()
    result, _ = run_flight(cfg, arrivals, greedy(), DryPayload(), None, Telemetry({}), duration, FAST, stop=stop)
    assert result.t_min.size == 0
    assert result.min_soc == pytest.approx(cfg.initial_soc)


def test_recording_round_trips_into_a_replay(tmp_path):
    cfg, duration, arrivals = mission(orbits=1)
    path = tmp_path / "flight.jsonl"
    meta = {"mission": "test", "period_min": cfg.period_min}
    run_flight(cfg, arrivals, greedy(), DryPayload(), None, Telemetry(meta, path), duration, FAST)
    flight = load_flight(path)
    assert flight["meta"]["summary"]["policy"] == "greedy"
    html = replay_html({**flight, "ticks": flight["ticks"] + [{"text": "</script>oops"}]})
    assert SLOT not in html
    assert "</script>oops" not in html  # the LLM can't close our script block


def test_status_line_reads_the_spacecraft():
    cfg, _, arrivals = mission()
    craft = Spacecraft(cfg, arrivals, greedy(), duration_min=100)
    craft.begin_step()
    text = status_line(craft)
    assert "battery 60 percent" in text and "sunlight" in text


def test_prompt_format_is_chatml():
    assert CHATML.format("hi") == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


class FakeClient:
    """Streams a canned reply in quanta, the way Ollama does."""

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def stream(self, raw_prompt, seed=0):
        self.calls += 1
        said = raw_prompt.split("assistant\n", 1)[1]
        rest = self.reply[len(said):]
        for ch in rest[:3]:
            yield {"response": ch, "done": False}
        yield {"response": "", "done": True, "done_reason": "stop" if len(rest) <= 3 else "length"}


def test_generation_pauses_and_resumes_without_losing_text():
    client = FakeClient("abcdefgh")
    generation = Generation(client, "question")
    text = "".join(generation.step())
    assert text == "abc" and not generation.finished
    while not generation.finished:
        text += "".join(generation.step())
    assert text == "abcdefgh"
    assert client.calls == 3


def test_cpu_payload_does_real_work():
    payload = CpuPayload(size=32)
    assert payload.nominal_rate(1.0) > 1
    payload.assign(7, "x")
    payload.start()
    for _ in range(200):
        threading.Event().wait(0.005)
        if payload._units > 2:
            break
    payload.stop()
    assert payload.take_units() > 0


def test_sensor_meter_integrates_power():
    class FiveWatts:
        def read(self):
            return 5.0, 1.0

    meter = SensorMeter(FiveWatts(), hz=500)
    threading.Event().wait(0.3)
    joules = meter.joules()
    meter.close()
    assert joules == pytest.approx(5.0 * 0.3, rel=0.35)


def test_server_serves_dashboard_and_telemetry():
    telemetry = Telemetry({"mission": "test"})
    telemetry.push({"i": 0}, "hello")
    server = serve(telemetry, port=0)
    port = server.server_address[1]
    try:
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "Mission Control" in page
        data = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ticks?since=0"))
        assert data["ticks"] == [{"i": 0}] and data["text"] == "hello"
    finally:
        server.shutdown()


def test_dashboard_has_the_replay_slot():
    assert SLOT in DASHBOARD.read_text(encoding="utf-8")
