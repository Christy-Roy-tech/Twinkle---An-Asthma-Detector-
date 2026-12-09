"""
Outdoor Air Quality & Weather Service (Open-Meteo + air_cache.json fallback).

STRICT CONSTRAINT:
  - NO BME680 sensor, NO indoor VOC, NO gas resistance fields.
  - Exclusively provides outdoor `pm25`, `o3`, `humidity` (and `temp_c` context)
    from Open-Meteo or the offline `air_cache.json` profiles (`live_or_cached`,
    `clean`, `high_trigger`), leaving `air_cache.json` strictly read-only.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

VALID_PROFILES = ("live_or_cached", "clean", "high_trigger")


@dataclass(frozen=True)
class AirReading:
    pm25: float
    o3: float
    humidity: float
    temp_c: float
    source: str
    profile: str
    updated_epoch_s: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "pm25": round(self.pm25, 2),
            "o3": round(self.o3, 2),
            "humidity": round(self.humidity, 2),
            "temp_c": round(self.temp_c, 1),
            "cold_air_risk": self.temp_c < 26.0,
            "source": self.source,
            "profile": self.profile,
            "updated_epoch_s": round(self.updated_epoch_s, 3),
        }


class AirQualityService:
    """Manages live Open-Meteo polling and read-only air_cache.json profiles."""

    def __init__(
        self,
        cache_path: Path,
        default_profile: str = "live_or_cached",
        refresh_interval_s: float = 300.0,
        enable_live_fetch: bool = True,
    ) -> None:
        self._cache_path = Path(cache_path)
        self._lock = threading.Lock()
        self._refresh_interval_s = refresh_interval_s
        self._enable_live_fetch = enable_live_fetch
        self._active_profile = default_profile if default_profile in VALID_PROFILES else "live_or_cached"
        self._profiles: Dict[str, Dict[str, object]] = {}
        self._location: Dict[str, object] = {"name": "Thiruvananthapuram", "lat": 8.5241, "lon": 76.9366}
        self._last_live_attempt_s = 0.0
        self._load_cache_readonly()

    def _load_cache_readonly(self) -> None:
        if not self._cache_path.exists():
            self._profiles = {
                "live_or_cached": {"pm25": 34.0, "o3": 30.0, "humidity": 70.0, "temp_c": 29.5, "source": "builtin-fallback"},
                "clean": {"pm25": 18.0, "o3": 22.0, "humidity": 58.0, "temp_c": 27.5, "source": "preset-clean"},
                "high_trigger": {"pm25": 125.0, "o3": 88.0, "humidity": 82.0, "temp_c": 31.0, "source": "preset-high-trigger"},
            }
            return

        raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
        self._location = raw.get("location", self._location)
        profiles = raw.get("profiles", {})
        for key in VALID_PROFILES:
            if key in profiles:
                p = profiles[key]
                self._profiles[key] = {
                    "pm25": float(p.get("pm25", 32.0)),
                    "o3": float(p.get("o3", 28.0)),
                    "humidity": float(p.get("humidity", 65.0)),
                    "temp_c": float(p.get("temp_c", 28.0)),
                    "source": str(p.get("source", f"cached-{key}")),
                }

    @property
    def active_profile(self) -> str:
        with self._lock:
            return self._active_profile

    @property
    def location(self) -> Dict[str, object]:
        with self._lock:
            return dict(self._location)

    def set_profile(self, profile_name: str) -> AirReading:
        if profile_name not in VALID_PROFILES:
            raise ValueError(f"Unknown air profile '{profile_name}'. Expected one of {VALID_PROFILES}.")
        with self._lock:
            self._active_profile = profile_name
        if profile_name == "live_or_cached" and self._enable_live_fetch:
            self.refresh_live_if_due(force=False)
        return self.get_current()

    def get_all_profiles(self) -> Dict[str, Dict[str, object]]:
        with self._lock:
            return {k: dict(v) for k, v in self._profiles.items()}

    def get_current(self) -> AirReading:
        with self._lock:
            prof_name = self._active_profile
            p = self._profiles.get(prof_name) or self._profiles["live_or_cached"]
            return AirReading(
                pm25=float(p["pm25"]),
                o3=float(p["o3"]),
                humidity=float(p["humidity"]),
                temp_c=float(p.get("temp_c", 28.0)),
                source=str(p["source"]),
                profile=prof_name,
                updated_epoch_s=self._last_live_attempt_s or time.time(),
            )

    def refresh_live_if_due(self, force: bool = False) -> Optional[AirReading]:
        if not self._enable_live_fetch:
            return None
        now = time.time()
        with self._lock:
            if not force and (now - self._last_live_attempt_s) < self._refresh_interval_s:
                return None
            self._last_live_attempt_s = now
            lat = float(self._location.get("lat", 8.5241))
            lon = float(self._location.get("lon", 76.9366))

        aq_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={lat}&longitude={lon}&current=pm2_5,ozone"
        )
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}&current=relative_humidity_2m,temperature_2m"
        )
        try:
            with urllib.request.urlopen(aq_url, timeout=4) as r1:
                aq = json.loads(r1.read().decode("utf-8")).get("current", {})
            with urllib.request.urlopen(wx_url, timeout=4) as r2:
                wx = json.loads(r2.read().decode("utf-8")).get("current", {})
            with self._lock:
                cached = self._profiles.get("live_or_cached", {})
                self._profiles["live_or_cached"] = {
                    "pm25": float(aq.get("pm2_5", cached.get("pm25", 32.0))),
                    "o3": float(aq.get("ozone", cached.get("o3", 28.0))),
                    "humidity": float(wx.get("relative_humidity_2m", cached.get("humidity", 68.0))),
                    "temp_c": float(wx.get("temperature_2m", cached.get("temp_c", 28.0))),
                    "source": "open-meteo-live",
                }
        except Exception:
            # Offline fallback: keep air_cache.json values intact in memory
            pass
        return self.get_current()
