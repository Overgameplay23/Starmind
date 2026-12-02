"""
meters.py — one interface for "how many joules has the payload used so far?"

The flight loop reads a meter at the start and end of every tick. The difference
is the real energy of that tick. Both meters sample power in a background thread
(50 times a second by default) and integrate it, so nothing is lost between ticks.

  NvmlMeter    an Nvidia GPU's own power sensor. Needs no wiring. It covers the
               GPU only, not the CPU or the rest of the laptop.
  SensorMeter  any sensor in measure/sensors.py (INA226, INA219, INA260, fake),
               volts * amps. This is the Pi path; it sees the whole board.

NvmlMeter used to read the GPU's cumulative energy counter instead, which is
simpler and can't miss a spike. On 2026-11-08 that counter on the RTX 5070 Ti
laptop reported 450 W to 37 kW while the power sensor and nvidia-smi agreed on
5-35 W, with the same driver that gave sane counts on 2026-10-31. So the meter no
longer trusts it.

A reading the hardware can't produce raises MeterFault (see check_power), so a
broken sensor stops a run instead of filling it with nonsense.

Each meter also has snapshot(): extra readings for the dashboard, such as the
real die temperature.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path


class MeterFault(RuntimeError):
    """The meter reported something the hardware can't do."""


def check_power(meter, watts: float, where: str) -> float:
    """Returns watts if the hardware could really draw it, else raises MeterFault."""
    ceiling = getattr(meter, "max_plausible_w", None)
    # a current sensor near zero can read slightly negative
    if math.isfinite(watts) and watts >= -1.0 and (ceiling is None or watts <= ceiling):
        return watts
    expected = f"0 to {ceiling:.0f} W" if ceiling is not None else "a finite, non-negative power"
    name = getattr(meter, "name", type(meter).__name__)
    raise MeterFault(f"{name} read {watts:.1f} W {where}, but this hardware can only draw {expected}. "
                     "Stopping rather than recording a broken measurement.")


class IntegratingMeter:
    """Samples power at roughly `hz` per second in a background thread and trapezoid-integrates it."""

    name = "meter"
    max_plausible_w: float | None = None

    def __init__(self, hz: float = 50.0):
        self.period = 1.0 / hz
        self.energy_j = 0.0
        self.power_w = self._read_w()  # raises now, not mid-run, if the sensor can't be read
        self._error: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _read_w(self) -> float:
        raise NotImplementedError

    def _run(self) -> None:
        last_t, last_p = time.monotonic(), self.power_w
        try:
            while not self._stop.is_set():
                time.sleep(self.period)
                now, p = time.monotonic(), self._read_w()
                self.energy_j += 0.5 * (p + last_p) * (now - last_t)
                last_t, last_p, self.power_w = now, p, p
        except Exception as exc:  # a dead sampler would otherwise read as 0 W forever
            self._error = exc

    def joules(self) -> float:
        if self._error is not None:
            raise MeterFault(f"{self.name} stopped sampling: {self._error!r}") from self._error
        return self.energy_j

    def snapshot(self) -> dict:
        return {}

    def conditions(self) -> dict:
        return {"device": self.name}

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


class NvmlMeter(IntegratingMeter):
    """An Nvidia GPU's power sensor: the instant reading where the driver offers it."""

    def __init__(self, index: int = 0, hz: float = 50.0):
        import pynvml

        self.nvml = n = pynvml
        n.nvmlInit()
        self.handle = n.nvmlDeviceGetHandleByIndex(index)
        self.name = n.nvmlDeviceGetName(self.handle)
        try:
            max_limit_w = n.nvmlDeviceGetPowerManagementLimitConstraints(self.handle)[1] / 1000.0
        except n.NVMLError:  # not every board reports it; then only negative or infinite power is refused
            max_limit_w = None
        # brief excursions above the board's top power limit happen, readings of several times it don't
        self.max_plausible_w = 1.25 * max_limit_w if max_limit_w else None
        self.instant = self._instant_mw() is not None
        super().__init__(hz)

    def _instant_mw(self) -> int | None:
        n = self.nvml
        field = getattr(n, "NVML_FI_DEV_POWER_INSTANT", None)
        if field is None:
            return None
        try:
            value = n.nvmlDeviceGetFieldValues(self.handle, [field])[0]
        except n.NVMLError:
            return None
        return value.value.uiVal if value.nvmlReturn == n.NVML_SUCCESS else None

    def _read_w(self) -> float:
        mw = self._instant_mw() if self.instant else None
        if mw is None:  # an older driver, or the instant field failed this once: use the averaged reading
            mw = self.nvml.nvmlDeviceGetPowerUsage(self.handle)
        return mw / 1000.0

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
            "power_source": "instant power sensor" if self.instant else "averaged power sensor",
        }

    def close(self) -> None:
        super().close()  # stop sampling before NVML goes away
        self.nvml.nvmlShutdown()


class SensorMeter(IntegratingMeter):
    """Any volts/amps sensor in measure/sensors.py."""

    def __init__(self, sensor, hz: float = 50.0, max_plausible_w: float | None = None):
        self.sensor, self.name = sensor, type(sensor).__name__
        self.max_plausible_w = max_plausible_w
        super().__init__(hz)

    def _read_w(self) -> float:
        volts, amps = self.sensor.read()
        return volts * amps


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
