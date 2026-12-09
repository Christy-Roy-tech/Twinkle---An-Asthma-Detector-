"""
2 Hz Pediatric Sensor Packet Simulator (Matches Locked MCU JSON Schema).

Used when running Twinkle without physical STM32U585 hardware attached
(or during live hackathon judging demos to showcase all 4 physiological
scenarios cleanly). Emits exact 9-field packets:
  ts_ms, flex_norm, resp_rate, hr_bpm, motion_energy, is_active, pm25, o3, humidity
"""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Any, Dict

VALID_SCENARIOS = (
    "resting_calm",
    "toddler_play",
    "early_bronchospasm",
    "acute_trigger",
)


class PacketSimulator:
    def __init__(self, initial_scenario: str = "resting_calm", seed: int = 2026) -> None:
        self._lock = threading.Lock()
        self._scenario = initial_scenario if initial_scenario in VALID_SCENARIOS else "resting_calm"
        self._rng = random.Random(seed)
        self._start_time = time.monotonic()

    @property
    def scenario(self) -> str:
        with self._lock:
            return self._scenario

    def set_scenario(self, name: str) -> str:
        if name not in VALID_SCENARIOS:
            raise ValueError(f"Unknown scenario '{name}'. Expected one of {VALID_SCENARIOS}.")
        with self._lock:
            self._scenario = name
        return name

    def next_packet(self, pm25: float = 32.0, o3: float = 28.0, humidity: float = 65.0) -> Dict[str, Any]:
        elapsed = time.monotonic() - self._start_time
        ts_ms = int(elapsed * 1000.0) + 10000
        with self._lock:
            sc = self._scenario
            rng = self._rng

            if sc == "resting_calm":
                rr = 24.0 + rng.gauss(0.0, 0.5)
                hr = 98.0 + rng.gauss(0.0, 1.3)
                amp = 0.27
                motion = max(0.01, 0.05 + rng.gauss(0.0, 0.015))
                is_active = False
                asymmetric = False
            elif sc == "toddler_play":
                rr = 35.0 + rng.gauss(0.0, 1.0)
                hr = 140.0 + rng.gauss(0.0, 2.5)
                amp = 0.32
                motion = max(0.24, 0.46 + rng.gauss(0.0, 0.08))
                is_active = True
                asymmetric = False
            elif sc == "early_bronchospasm":
                rr = min(40.0, max(38.8, 39.4 + rng.gauss(0.0, 0.25)))
                hr = 136.0 + rng.gauss(0.0, 1.4)
                amp = 0.13
                motion = max(0.01, 0.07 + rng.gauss(0.0, 0.02))
                is_active = False
                asymmetric = True
            else:  # acute_trigger
                rr = 49.0 + rng.gauss(0.0, 0.9)
                hr = 156.0 + rng.gauss(0.0, 2.0)
                amp = 0.10
                motion = max(0.02, 0.09 + rng.gauss(0.0, 0.02))
                is_active = False
                asymmetric = True

            freq_hz = rr / 60.0
            wave = math.sin(2.0 * math.pi * freq_hz * elapsed)
            if asymmetric and wave < 0.0:
                wave *= 0.72
            flex = max(0.05, min(0.95, 0.48 + amp * wave + rng.gauss(0.0, 0.015)))

        return {
            "ts_ms": ts_ms,
            "flex_norm": round(flex, 2),
            "resp_rate": round(rr, 1),
            "hr_bpm": round(hr, 1),
            "motion_energy": round(motion, 2),
            "is_active": is_active,
            "pm25": round(pm25, 1),
            "o3": round(o3, 1),
            "humidity": round(humidity, 1),
        }
