"""
Twinkle Pediatric Bronchospasm Digital Twin Engine.

Fuses 2 Hz MCU physiological packets (`flex_norm`, `resp_rate`, `hr_bpm`,
`motion_energy`, `is_active`) with outdoor air quality & weather (`pm25`,
`o3`, `humidity`) from Open-Meteo / `air_cache.json`, executes the 1D-CNN
ONNX model over a 15-second (30-sample) window, filters out normal toddler
play motion artifacts, manages parent alerts, and generates MCU risk-state
commands for the Arduino UNO Q 8x13 LED matrix and RGB status LEDs.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from .air_service import AirQualityService
from .inference import BronchospasmCNNInference

LOCKED_PACKET_KEYS = (
    "ts_ms",
    "flex_norm",
    "resp_rate",
    "hr_bpm",
    "motion_energy",
    "is_active",
    "pm25",
    "o3",
    "humidity",
)


@dataclass
class AlertEvent:
    alert_id: int
    timestamp_utc: str
    risk_state: str
    risk_score: float
    title: str
    message: str
    acknowledged: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "timestamp_utc": self.timestamp_utc,
            "risk_state": self.risk_state,
            "risk_score": round(self.risk_score, 3),
            "title": self.title,
            "message": self.message,
            "acknowledged": self.acknowledged,
        }


class UnoQLinuxLedController:
    """Best-effort controller for QRB2210 Linux-side sysfs RGB LEDs when present."""

    def __init__(self) -> None:
        self._base = Path("/sys/class/leds")
        self._available = self._base.exists()

    def set_risk_color(self, risk_state: str, play_filtered: bool) -> None:
        if not self._available:
            return
        # On UNO Q Debian, user RGB LEDs live under /sys/class/leds/red:user, green:user, blue:user
        # (names vary across BSP revisions; write safely if matching paths exist).
        targets = {
            "LOW": (0, 128, 0),
            "MODERATE": (180, 110, 0),
            "HIGH": (255, 0, 0),
        }
        r, g, b = (0, 64, 220) if (play_filtered and risk_state != "HIGH") else targets.get(risk_state, (0, 128, 0))
        mapping = {"red": r, "green": g, "blue": b}
        for color_name, val in mapping.items():
            for candidate in self._base.glob(f"*{color_name}*"):
                brightness = candidate / "brightness"
                if brightness.exists():
                    try:
                        brightness.write_text(str(val), encoding="utf-8")
                    except OSError:
                        pass


class DigitalTwinEngine:
    """Stateful 2 Hz pediatric digital twin for children aged 1+."""

    def __init__(
        self,
        air_service: AirQualityService,
        inference: BronchospasmCNNInference,
        history_len: int = 120,
    ) -> None:
        self._air = air_service
        self._inference = inference
        self._lock = threading.Lock()
        self._window: Deque[List[float]] = deque(maxlen=inference.window_len)
        self._raw_history: Deque[Dict[str, Any]] = deque(maxlen=history_len)
        self._flex_recent: Deque[float] = deque(maxlen=10)  # 5 s @ 2 Hz
        self._alerts: Deque[AlertEvent] = deque(maxlen=25)
        self._alert_seq = 0
        self._consecutive_moderate = 0
        self._consecutive_high = 0
        self._last_alert_state = "LOW"
        self._last_state: Optional[Dict[str, Any]] = None
        self._source_mode = "simulator"
        self._linux_leds = UnoQLinuxLedController()
        self._mcu_command_callback = None

    def set_source_mode(self, mode: str) -> None:
        with self._lock:
            self._source_mode = mode

    def set_mcu_command_callback(self, cb) -> None:
        with self._lock:
            self._mcu_command_callback = cb

    def validate_and_fuse_packet(self, raw_packet: Dict[str, Any]) -> Dict[str, Any]:
        """Validate locked 9-field schema and fuse with live/cached outdoor air."""
        air = self._air.get_current()

        flex_norm = max(0.0, min(1.0, float(raw_packet.get("flex_norm", 0.44))))
        resp_rate = max(8.0, min(80.0, float(raw_packet.get("resp_rate", 24.0))))
        hr_bpm = max(45.0, min(220.0, float(raw_packet.get("hr_bpm", 98.0))))
        motion_energy = max(0.0, min(3.0, float(raw_packet.get("motion_energy", 0.05))))
        is_active = bool(raw_packet.get("is_active", False))
        ts_ms = int(raw_packet.get("ts_ms", int(time.time() * 1000) % 86400000))

        # Fuse outdoor Open-Meteo / air_cache.json profile
        return {
            "ts_ms": ts_ms,
            "flex_norm": round(flex_norm, 3),
            "resp_rate": round(resp_rate, 1),
            "hr_bpm": round(hr_bpm, 1),
            "motion_energy": round(motion_energy, 3),
            "is_active": is_active,
            "pm25": round(air.pm25, 1),
            "o3": round(air.o3, 1),
            "humidity": round(air.humidity, 1),
        }

    def ingest_packet(self, raw_packet: Dict[str, Any]) -> Dict[str, Any]:
        """Process one ~2 Hz packet, run 1D-CNN + play filter, and update twin state."""
        fused = self.validate_and_fuse_packet(raw_packet)
        air = self._air.get_current()

        raw_vec = [
            fused["flex_norm"],
            fused["resp_rate"],
            fused["hr_bpm"],
            fused["motion_energy"],
            fused["pm25"],
            fused["o3"],
            fused["humidity"],
        ]
        norm_vec = self._inference.normalize_sample(raw_vec)

        with self._lock:
            self._flex_recent.append(fused["flex_norm"])
            self._window.append(norm_vec)

            # Pad initial startup buffer by repeating earliest frame until 30 frames collected
            padded = list(self._window)
            while len(padded) < self._inference.window_len:
                padded.insert(0, padded[0])

            # Transpose (30, 7) -> (7, 30) for 1D-CNN
            channels = [[padded[t][c] for t in range(self._inference.window_len)] for c in range(7)]
            raw_cnn_score = self._inference.predict_window(channels)

            # Toddler Play Motion Filter
            play_filtered = bool(fused["is_active"] or fused["motion_energy"] >= 0.22)
            if play_filtered:
                # Attenuate false alarms caused by active toddler play
                calibrated_score = min(raw_cnn_score, 0.28)
            else:
                calibrated_score = raw_cnn_score

            # Risk tier classification
            if calibrated_score >= 0.70:
                risk_state = "HIGH"
            elif calibrated_score >= 0.40:
                risk_state = "MODERATE"
            else:
                risk_state = "LOW"

            # Chest excursion & environmental trigger indices
            chest_excursion = (
                max(self._flex_recent) - min(self._flex_recent) if len(self._flex_recent) >= 2 else 0.30
            )
            env_load = min(
                1.0,
                0.45 * (fused["pm25"] / 125.0)
                + 0.35 * (fused["o3"] / 150.0)
                + 0.20 * (max(0.0, fused["humidity"] - 50.0) / 40.0),
            )

            # Debounced parent alerting
            if risk_state == "HIGH":
                self._consecutive_high += 1
                self._consecutive_moderate += 1
            elif risk_state == "MODERATE":
                self._consecutive_high = 0
                self._consecutive_moderate += 1
            else:
                self._consecutive_high = 0
                self._consecutive_moderate = 0
                self._last_alert_state = "LOW"

            if not play_filtered:
                if self._consecutive_high >= 4 and self._last_alert_state != "HIGH":
                    self._push_alert(
                        "HIGH",
                        calibrated_score,
                        "High Bronchospasm Risk Detected",
                        (
                            f"Resting tachypnea ({fused['resp_rate']} bpm), elevated HR ({fused['hr_bpm']} bpm), "
                            f"and shallow chest expansion under outdoor triggers (PM2.5 {fused['pm25']}, O3 {fused['o3']}). "
                            "Check child immediately and follow your pediatric asthma action plan."
                        ),
                    )
                    self._last_alert_state = "HIGH"
                elif (
                    self._consecutive_moderate >= 6
                    and self._last_alert_state not in ("MODERATE", "HIGH")
                ):
                    self._push_alert(
                        "MODERATE",
                        calibrated_score,
                        "Early Airway Stress Pattern",
                        (
                            f"Subtle rise in breathing rate ({fused['resp_rate']} bpm) while resting "
                            f"with elevated outdoor air triggers (PM2.5 {fused['pm25']}, Humidity {fused['humidity']}%). "
                            "Move indoors, hydrate, and monitor closely."
                        ),
                    )
                    self._last_alert_state = "MODERATE"

            mcu_cmd = f"RISK:{risk_state}"
            env_cmd = f"ENV:{fused['pm25']:.1f},{fused['o3']:.1f},{fused['humidity']:.1f}"

            entry = {
                "packet": fused,
                "risk_score": round(calibrated_score, 4),
                "raw_cnn_score": round(raw_cnn_score, 4),
                "risk_state": risk_state,
                "play_filtered": play_filtered,
                "chest_excursion": round(chest_excursion, 3),
                "env_trigger_load": round(env_load, 3),
                "air": air.to_dict(),
                "location": self._air.location,
                "mcu_command": mcu_cmd,
                "env_command": env_cmd,
                "inference_backend": self._inference.backend_name,
                "source_mode": self._source_mode,
                "window_fill": len(self._window),
                "window_target": self._inference.window_len,
                "server_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._raw_history.append(
                {
                    "ts_ms": fused["ts_ms"],
                    "flex_norm": fused["flex_norm"],
                    "resp_rate": fused["resp_rate"],
                    "hr_bpm": fused["hr_bpm"],
                    "motion_energy": fused["motion_energy"],
                    "is_active": fused["is_active"],
                    "risk_score": entry["risk_score"],
                    "risk_state": risk_state,
                }
            )
            self._last_state = entry
            cb = self._mcu_command_callback

        self._linux_leds.set_risk_color(risk_state, play_filtered)
        if cb is not None:
            try:
                cb(mcu_cmd, env_cmd)
            except Exception:
                pass
        return self.get_snapshot()

    def _push_alert(self, risk_state: str, score: float, title: str, message: str) -> None:
        self._alert_seq += 1
        self._alerts.appendleft(
            AlertEvent(
                alert_id=self._alert_seq,
                timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                risk_state=risk_state,
                risk_score=score,
                title=title,
                message=message,
                acknowledged=False,
            )
        )

    def acknowledge_alerts(self) -> int:
        with self._lock:
            count = 0
            for a in self._alerts:
                if not a.acknowledged:
                    a.acknowledged = True
                    count += 1
            return count

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            state = dict(self._last_state) if self._last_state else {
                "packet": {
                    "ts_ms": 0,
                    "flex_norm": 0.44,
                    "resp_rate": 24.0,
                    "hr_bpm": 98.0,
                    "motion_energy": 0.05,
                    "is_active": False,
                    "pm25": self._air.get_current().pm25,
                    "o3": self._air.get_current().o3,
                    "humidity": self._air.get_current().humidity,
                },
                "risk_score": 0.05,
                "raw_cnn_score": 0.05,
                "risk_state": "LOW",
                "play_filtered": False,
                "chest_excursion": 0.30,
                "env_trigger_load": 0.20,
                "air": self._air.get_current().to_dict(),
                "location": self._air.location,
                "mcu_command": "RISK:LOW",
                "env_command": "ENV:32.0,28.0,65.0",
                "inference_backend": self._inference.backend_name,
                "source_mode": self._source_mode,
                "window_fill": 0,
                "window_target": self._inference.window_len,
                "server_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            state["history"] = list(self._raw_history)
            state["alerts"] = [a.to_dict() for a in self._alerts]
            state["active_alert"] = next((a.to_dict() for a in self._alerts if not a.acknowledged), None)
            return state
