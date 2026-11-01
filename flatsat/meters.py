"""
meters.py — one interface for "how many joules has the payload used so far?"

The flight loop reads a meter at the start and end of every tick. The difference
is the real energy of that tick, so nothing is lost between samples.

  NvmlMeter    an Nvidia GPU's own hardware energy counter, in millijoules. Needs
               no wiring and can't miss a spike. It covers the GPU only, not the
               CPU or the rest of the laptop.
  SensorMeter  any sensor in measure/sensors.py (INA226, INA219, INA260, fake).
               Samples volts * amps in a background thread and integrates. This
               is the Pi path; it sees the whole board.

Each meter also has snapshot(): extra readings for the dashboard, such as the
real die temperature.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path


class NvmlMeter:
    def __init__(self, index: int = 0):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.name = pynvml.nvmlDeviceGetName(self.handle)
        self.joules()  # raises now, not mid-run, if this GPU has no energy counter

    def joules(self) -> float:
        return self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000.0

    def snapshot(self) -> dict:
        n, h = self.nvml, self.handle
        return {
            "real_temp_c": n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
            "real_clock_mhz": n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_GRAPHICS),
            "real_util_pct": n.nvmlDeviceGetUtilizationRates(h).gpu,
        }

    def conditions(self) -> dict:
        """What the result depends on. A laptop on battery caps its GPU lower."""
        n, h = self.nvml, self.handle
        return {
            "device": self.name,
            "driver": n.nvmlSystemGetDriverVersion(),
            "enforced_power_limit_w": n.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0,
            "on_ac_power": on_ac_power(),
        }

    def close(self) -> None:
        self.nvml.nvmlShutdown()


class SensorMeter:
    """Trapezoid-integrates a volts/amps sensor at roughly `hz` samples per second."""

    def __init__(self, sensor, hz: float = 50.0):
        self.sensor, self.period = sensor, 1.0 / hz
        self.name = type(sensor).__name__
        self.energy_j = 0.0
        self.power_w = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        last_t = time.monotonic()
        last_p = self._read_w()
        while not self._stop.is_set():
            time.sleep(self.period)
            now, p = time.monotonic(), self._read_w()
            self.energy_j += 0.5 * (p + last_p) * (now - last_t)
            last_t, last_p, self.power_w = now, p, p

    def _read_w(self) -> float:
        volts, amps = self.sensor.read()
        return volts * amps

    def joules(self) -> float:
        return self.energy_j

    def snapshot(self) -> dict:
        return {}

    def conditions(self) -> dict:
        return {"device": self.name}

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


def _power_status():
    if sys.platform != "win32":
        return None
    import ctypes

    class SystemPowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                    ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

    status = SystemPowerStatus()
    return status if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) else None


def on_ac_power() -> bool | None:
    """True on the charger, False on battery, None if the OS won't say."""
    status = _power_status()
    return {0: False, 1: True}.get(status.ACLineStatus) if status else None


def laptop_battery_low(floor_pct: int = 12) -> bool:
    """A long GPU run shouldn't flatten the laptop, and Windows caps power when it's low."""
    status = _power_status()
    if status is None or on_ac_power():
        return False
    return (status.BatteryLifePercent & 0xFF) < floor_pct


def make_meter(name: str, shunt_ohms: float = 0.008):
    if name == "nvml":
        return NvmlMeter()
    if name == "none":
        return None
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "measure"))
    from sensors import FakeSensor, INA219Sensor, INA226Sensor, INA260Sensor

    sensors = {"ina226": lambda: INA226Sensor(shunt_ohms=shunt_ohms), "ina219": INA219Sensor,
               "ina260": INA260Sensor, "fake": FakeSensor}
    return SensorMeter(sensors[name]())
