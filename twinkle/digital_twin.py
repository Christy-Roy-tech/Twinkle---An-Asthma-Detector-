"""
Twinkle Pediatric Bronchospasm Digital Twin & 4-Tier Clinical Zone Engine.

Aligns the 7-channel 1D-CNN ONNX model with literature-backed pediatric asthma
thresholds:
  - Fleming et al. (Lancet 2011): Age-stratified healthy resting baselines (1-8y)
  - WHO 2021 Air Quality Guidelines: PM2.5 > 15 ug/m3 or O3 > 100 ug/m3
  - Clinical Trial +50% Rule: >= 50% rise above 60s resting baseline (Yellow Zone)
  - Cornwall NHS Limits: RR > 40 bpm; HR > 140 bpm (1-5y) or > 125 bpm (6+y)
  - US EPA / Salbutamol Rescue Tracking: 20-min HR grace + <4h frequency alert

Strict 7-channel input schema (`flex_norm`, `resp_rate`, `hr_bpm`, `motion_energy`,
`pm25`, `o3`, `humidity`) and 9-field STM32 JSON packets remain 100% intact.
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

AGE_GROUPS = {
    "1-5": {
        "label": "1-5 yrs",
        "default_rr": 26.0,
        "default_hr": 106.0,
        "hr_danger_bpm": 140.0,
        "rr_danger_bpm": 40.0,
    },
    "6+": {
        "label": "6+ yrs",
        "default_rr": 22.0,
        "default_hr": 94.0,
        "hr_danger_bpm": 125.0,
        "rr_danger_bpm": 40.0,
    },
}

WHO_PM25_LIMIT = 15.0
WHO_O3_LIMIT = 100.0
COLD_AIR_TEMP_C = 26.0
SALBUTAMOL_GRACE_S = 20 * 60       # 20-minute HR-tachycardia grace window
SALBUTAMOL_FREQUENT_S = 4 * 3600   # Warn / Red Zone if >= 2 puffs in < 4 hours
MPU_BREATHING_MAX_AGE_S = 15.0


@dataclass
class AlertEvent:
    alert_id: int
    timestamp_utc: str
    zone: str
    risk_state: str
    risk_score: float
    title: str
    message: str
    acknowledged: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "timestamp_utc": self.timestamp_utc,
            "zone": self.zone,
            "risk_state": self.risk_state,
            "risk_score": round(self.risk_score, 3),
            "title": self.title,
            "message": self.message,
            "acknowledged": self.acknowledged,
        }


class UnoQLinuxLedController:
    """Best-effort controller for QRB2210 Linux-side built-in RGB LEDs."""

    _BUILTIN_RGB = (
        Path("/dev/leds/builtin/led1_r/brightness"),
        Path("/dev/leds/builtin/led1_g/brightness"),
        Path("/dev/leds/builtin/led1_b/brightness"),
    )

    def __init__(self) -> None:
        self._sysfs_base = Path("/sys/class/leds")
        self._app_leds = None
        try:
            from arduino.app_utils import Leds  # type: ignore

            self._app_leds = Leds
        except Exception:
            self._app_leds = None

    def set_risk_color(self, risk_state: str, play_filtered: bool) -> None:
        targets = {
            "LOW": (0, 1, 0),
            "MODERATE": (1, 1, 0),
            "HIGH": (1, 0, 0),
        }
        r, g, b = (0, 0, 1) if (play_filtered and risk_state != "HIGH") else targets.get(risk_state, (0, 1, 0))

        if self._app_leds is not None:
            try:
                self._app_leds.set_led1_color(r, g, b)
                return
            except Exception:
                pass

        if all(p.exists() for p in self._BUILTIN_RGB):
            for path, val in zip(self._BUILTIN_RGB, (r, g, b)):
                try:
                    path.write_text(f"{val}\n", encoding="utf-8")
                except OSError:
                    pass
            return

        if not self._sysfs_base.exists():
            return
        for color_name, val in (("red", r * 255), ("green", g * 128), ("blue", b * 220)):
            for candidate in self._sysfs_base.glob(f"*{color_name}*"):
                brightness = candidate / "brightness"
                if brightness.exists():
                    try:
                        brightness.write_text(str(val), encoding="utf-8")
                    except OSError:
                        pass


class DigitalTwinEngine:
    """Stateful 2 Hz pediatric digital twin with 4-tier clinical zone rules."""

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
        self._flex_recent: Deque[float] = deque(maxlen=10)

        # 60-second calibrated resting baseline (120 samples @ 2 Hz)
        self._age_group = "1-5"
        self._baseline_rr_buf: Deque[float] = deque(maxlen=120)
        self._baseline_hr_buf: Deque[float] = deque(maxlen=120)
        self._calibrating = False

        # Optional MPU-6050 PCA breathing estimator fused from breathing.py
        self._mpu_rr_bpm: Optional[float] = None
        self._mpu_rr_quality: float = 0.0
        self._mpu_rr_reason: str = "warming up"
        self._mpu_rr_updated_s: float = 0.0

        # Parent Quick-Check controls
        self._cold_symptoms = False
        self._night_waking = False
        self._yellow_gt_24h = False
        self._salbutamol_puffs: List[float] = []

        self._red_vital_streak = 0
        self._alerts: Deque[AlertEvent] = deque(maxlen=25)
        self._alert_seq = 0
        self._last_alert_zone = "GREEN"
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

    def set_mpu_breathing(
        self, rate_bpm: Optional[float], quality: float, reason: str
    ) -> None:
        with self._lock:
            if rate_bpm is not None:
                self._mpu_rr_bpm = float(rate_bpm)
                self._mpu_rr_updated_s = time.monotonic()
            self._mpu_rr_quality = float(quality)
            self._mpu_rr_reason = str(reason)

    def reset_baseline_calibration(self) -> Dict[str, Any]:
        with self._lock:
            self._baseline_rr_buf.clear()
            self._baseline_hr_buf.clear()
            self._calibrating = True
            self._red_vital_streak = 0
        return self.re_evaluate_latest()

    def set_age_group(self, age_group: str) -> Dict[str, Any]:
        if age_group not in AGE_GROUPS:
            raise ValueError(f"Unsupported age group '{age_group}'. Expected '1-5' or '6+'.")
        with self._lock:
            self._age_group = age_group
            self._baseline_rr_buf.clear()
            self._baseline_hr_buf.clear()
            self._calibrating = True
        return self.re_evaluate_latest()

    def set_toggles(
        self,
        cold_symptoms: Optional[bool] = None,
        night_waking: Optional[bool] = None,
        yellow_gt_24h: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if cold_symptoms is not None:
                self._cold_symptoms = bool(cold_symptoms)
            if night_waking is not None:
                self._night_waking = bool(night_waking)
            if yellow_gt_24h is not None:
                self._yellow_gt_24h = bool(yellow_gt_24h)
        return self.re_evaluate_latest()

    def log_reliever_puff(self, now_epoch_s: Optional[float] = None) -> Dict[str, Any]:
        ts = now_epoch_s if now_epoch_s is not None else time.time()
        with self._lock:
            self._salbutamol_puffs.append(ts)
            cutoff = ts - 24 * 3600
            self._salbutamol_puffs = [t for t in self._salbutamol_puffs if t >= cutoff]
        return self.re_evaluate_latest()

    def clear_reliever_puffs(self) -> Dict[str, Any]:
        with self._lock:
            self._salbutamol_puffs.clear()
        return self.re_evaluate_latest()

    def re_evaluate_latest(self) -> Dict[str, Any]:
        with self._lock:
            pkt = dict(self._last_state["packet"]) if self._last_state else None
            diag = dict(self._last_state.get("diagnostics", {})) if self._last_state else {}
        if pkt is None:
            return self.get_snapshot()
        pkt.update({k: diag[k] for k in ("spo2_est", "finger_ok", "mpu_ok", "max_ok") if k in diag})
        return self.ingest_packet(pkt)

    def _reliever_status_unlocked(self, now_s: float) -> Dict[str, Any]:
        recent_4h = [t for t in self._salbutamol_puffs if (now_s - t) < SALBUTAMOL_FREQUENT_S]
        last_puff = self._salbutamol_puffs[-1] if self._salbutamol_puffs else None
        grace_rem = max(0.0, SALBUTAMOL_GRACE_S - (now_s - last_puff)) if last_puff is not None else 0.0
        grace_active = grace_rem > 0.0
        frequent_warning = len(recent_4h) >= 2
        return {
            "puff_count_4h": len(recent_4h),
            "last_puff_epoch_s": round(last_puff, 1) if last_puff is not None else None,
            "grace_active": grace_active,
            "grace_remaining_s": int(round(grace_rem)),
            "frequent_warning": frequent_warning,
        }

    def validate_and_fuse_packet(self, raw_packet: Dict[str, Any]) -> Dict[str, Any]:
        """Validate locked 9-field schema and fuse with live/cached outdoor air."""
        air = self._air.get_current()

        flex_norm = max(0.0, min(1.0, float(raw_packet.get("flex_norm", 0.44))))
        resp_rate = max(8.0, min(80.0, float(raw_packet.get("resp_rate", 24.0))))
        hr_bpm = max(45.0, min(220.0, float(raw_packet.get("hr_bpm", 98.0))))
        motion_energy = max(0.0, min(3.0, float(raw_packet.get("motion_energy", 0.05))))
        is_active = bool(raw_packet.get("is_active", False))
        ts_ms = int(raw_packet.get("ts_ms", int(time.time() * 1000) % 86400000))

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
        """Process one ~2 Hz packet through 1D-CNN + clinical 4-zone rules."""
        fused = self.validate_and_fuse_packet(raw_packet)
        air = self._air.get_current()
        now_s = time.time()
        now_mono = time.monotonic()

        spo2_raw = raw_packet.get("spo2_est")
        finger_ok = bool(raw_packet.get("finger_ok", False))
        mpu_ok = bool(raw_packet.get("mpu_ok", self._source_mode == "simulator"))
        max_ok = bool(raw_packet.get("max_ok", self._source_mode == "simulator"))
        spo2_est = (
            round(max(70.0, min(100.0, float(spo2_raw))), 1)
            if (finger_ok and spo2_raw is not None and float(spo2_raw) > 0.0)
            else None
        )

        with self._lock:
            # Fuse verified MPU-6050 PCA breathing rate when resting & fresh (hardware mode)
            play_filtered = bool(fused["is_active"] or fused["motion_energy"] > 0.35)
            breathing_source = "flex_a0"
            if (
                self._source_mode != "simulator"
                and not play_filtered
                and self._mpu_rr_bpm is not None
                and (now_mono - self._mpu_rr_updated_s) <= MPU_BREATHING_MAX_AGE_S
            ):
                fused["resp_rate"] = round(max(8.0, min(80.0, self._mpu_rr_bpm)), 1)
                breathing_source = "mpu6050_pca+flex"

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

            age_cfg = AGE_GROUPS[self._age_group]
            hr_danger_bpm = float(age_cfg["hr_danger_bpm"])
            rr_danger_bpm = float(age_cfg["rr_danger_bpm"])

            self._flex_recent.append(fused["flex_norm"])
            self._window.append(norm_vec)

            padded = list(self._window)
            while len(padded) < self._inference.window_len:
                padded.insert(0, padded[0])

            channels = [[padded[t][c] for t in range(self._inference.window_len)] for c in range(7)]
            raw_cnn_score = self._inference.predict_window(channels)

            reliever = self._reliever_status_unlocked(now_s)
            grace_active = bool(reliever["grace_active"])

            # Update 60-second resting baseline only during calm resting samples
            if (
                not play_filtered
                and not grace_active
                and fused["resp_rate"] <= 34.0
                and fused["hr_bpm"] <= (hr_danger_bpm - 12.0)
            ):
                self._baseline_rr_buf.append(fused["resp_rate"])
                self._baseline_hr_buf.append(fused["hr_bpm"])
                if len(self._baseline_rr_buf) >= 120:
                    self._calibrating = False

            if len(self._baseline_rr_buf) >= 6:
                baseline_rr = sum(self._baseline_rr_buf) / len(self._baseline_rr_buf)
                baseline_hr = sum(self._baseline_hr_buf) / len(self._baseline_hr_buf)
            else:
                baseline_rr = float(age_cfg["default_rr"])
                baseline_hr = float(age_cfg["default_hr"])

            rr_pct_delta = ((fused["resp_rate"] - baseline_rr) / max(1.0, baseline_rr)) * 100.0
            hr_pct_delta = ((fused["hr_bpm"] - baseline_hr) / max(1.0, baseline_hr)) * 100.0

            # Evaluate 4-tier Clinical Zone triggers
            reasons: List[str] = []

            red_rr = (not play_filtered) and (fused["resp_rate"] > rr_danger_bpm)
            red_hr = (not play_filtered) and (not grace_active) and (fused["hr_bpm"] > hr_danger_bpm)
            if red_rr or red_hr:
                self._red_vital_streak += 1
            else:
                self._red_vital_streak = 0

            red_vitals_confirmed = self._red_vital_streak >= 2
            red_y24 = self._yellow_gt_24h
            red_reliever = bool(reliever["frequent_warning"])

            yellow_rr50 = (not play_filtered) and (fused["resp_rate"] >= baseline_rr * 1.50)
            yellow_hr50 = (not play_filtered) and (not grace_active) and (fused["hr_bpm"] >= baseline_hr * 1.50)
            yellow_spo2 = (not play_filtered) and (spo2_est is not None and spo2_est < 92.0)
            yellow_symptoms = self._cold_symptoms or self._night_waking
            yellow_cnn = (not play_filtered) and (raw_cnn_score >= 0.68)

            who_pm25 = fused["pm25"] > WHO_PM25_LIMIT
            who_o3 = fused["o3"] > WHO_O3_LIMIT
            cold_air = air.temp_c < COLD_AIR_TEMP_C

            if red_vitals_confirmed or red_y24 or red_reliever:
                zone = "RED_ZONE"
                risk_state = "HIGH"
                calibrated_score = max(raw_cnn_score, 0.88)
                if red_rr:
                    reasons.append(f"Resting RR {fused['resp_rate']} > {int(rr_danger_bpm)} bpm (Cornwall NHS limit)")
                if red_hr:
                    reasons.append(f"Resting HR {fused['hr_bpm']} > {int(hr_danger_bpm)} bpm ({age_cfg['label']} limit)")
                if red_y24:
                    reasons.append("Yellow Zone persisting > 24 hours")
                if red_reliever:
                    reasons.append("Salbutamol reliever used >= 2 times in < 4 hours")
            elif yellow_rr50 or yellow_hr50 or yellow_spo2 or yellow_symptoms or yellow_cnn or red_rr or red_hr:
                zone = "YELLOW_ZONE"
                risk_state = "MODERATE"
                calibrated_score = max(min(raw_cnn_score, 0.84), 0.62)
                if yellow_rr50 or red_rr:
                    reasons.append(f"Resting RR +{rr_pct_delta:.0f}% over 60s baseline (>= +50% rule)")
                if yellow_hr50 or red_hr:
                    reasons.append(f"Resting HR +{hr_pct_delta:.0f}% over 60s baseline (>= +50% rule)")
                if yellow_spo2:
                    reasons.append(f"SpO2 screening trend {spo2_est:.1f}% < 92% (uncalibrated)")
                if self._cold_symptoms:
                    reasons.append("Parent logged Cold Symptoms")
                if self._night_waking:
                    reasons.append("Parent logged Night Waking")
                if yellow_cnn and not (yellow_rr50 or yellow_hr50 or yellow_symptoms or yellow_spo2 or red_rr or red_hr):
                    reasons.append("1D-CNN detected shallow/rapid chest-effort prototype pattern")
            elif who_pm25 or who_o3:
                zone = "RISK_RISING"
                risk_state = "MODERATE"
                calibrated_score = max(min(raw_cnn_score, 0.55), 0.40)
                if who_pm25:
                    reasons.append(f"PM2.5 {fused['pm25']} > {int(WHO_PM25_LIMIT)} ug/m3 (WHO 2021)")
                if who_o3:
                    reasons.append(f"Ozone {fused['o3']} > {int(WHO_O3_LIMIT)} ug/m3 (WHO 2021)")
                if cold_air:
                    reasons.append(f"Cold-air sensitivity ({air.temp_c:.1f} C < 26 C)")
                if play_filtered:
                    reasons.append("Motion gate active: toddler play vitals suppressed")
            else:
                zone = "GREEN"
                risk_state = "LOW"
                calibrated_score = min(raw_cnn_score, 0.19) if play_filtered else min(raw_cnn_score, 0.34)
                if play_filtered:
                    reasons.append("Motion gate active: toddler play elevated vitals suppressed")
                elif grace_active:
                    reasons.append("20-min Salbutamol HR grace active; breathing baseline calm")
                else:
                    reasons.append("Within Fleming resting baseline and WHO 2021 air guidelines")

            chest_excursion = (
                max(self._flex_recent) - min(self._flex_recent) if len(self._flex_recent) >= 2 else 0.30
            )
            env_load = min(
                1.0,
                0.50 * (fused["pm25"] / 75.0)
                + 0.35 * (fused["o3"] / 150.0)
                + 0.15 * (max(0.0, fused["humidity"] - 50.0) / 40.0),
            )

            # Alert generation on zone escalation
            if zone == "RED_ZONE" and self._last_alert_zone != "RED_ZONE":
                self._push_alert(
                    "RED_ZONE",
                    "HIGH",
                    calibrated_score,
                    "RED ZONE DANGER — Seek Urgent Clinical Assessment",
                    "; ".join(reasons)
                    + ". Check for <92% SpO2, blue/grey lips, or trouble speaking/feeding.",
                )
            elif zone == "YELLOW_ZONE" and self._last_alert_zone not in ("YELLOW_ZONE", "RED_ZONE"):
                self._push_alert(
                    "YELLOW_ZONE",
                    "MODERATE",
                    calibrated_score,
                    "YELLOW ZONE — Probable Airway Reaction",
                    "; ".join(reasons) + ". Follow your child's Yellow Zone asthma action plan.",
                )
            elif zone == "RISK_RISING" and self._last_alert_zone == "GREEN":
                self._push_alert(
                    "RISK_RISING",
                    "MODERATE",
                    calibrated_score,
                    "Risk Rising — Outdoor Air Triggers Elevated",
                    "; ".join(reasons) + ". Keep child indoors with clean air and monitor baseline.",
                )
            self._last_alert_zone = zone

            mcu_cmd = f"RISK:{risk_state}"
            env_cmd = f"ENV:{fused['pm25']:.1f},{fused['o3']:.1f},{fused['humidity']:.1f}"

            entry = {
                "packet": fused,
                "zone": zone,
                "risk_score": round(calibrated_score, 4),
                "raw_cnn_score": round(raw_cnn_score, 4),
                "risk_state": risk_state,
                "zone_reasons": reasons,
                "play_filtered": play_filtered,
                "chest_excursion": round(chest_excursion, 3),
                "env_trigger_load": round(env_load, 3),
                "age_group": self._age_group,
                "limits": {
                    "rr_danger_bpm": rr_danger_bpm,
                    "hr_danger_bpm": hr_danger_bpm,
                    "who_pm25_limit": WHO_PM25_LIMIT,
                    "who_o3_limit": WHO_O3_LIMIT,
                    "cold_air_temp_c": COLD_AIR_TEMP_C,
                },
                "baseline": {
                    "rr_bpm": round(baseline_rr, 1),
                    "hr_bpm": round(baseline_hr, 1),
                    "rr_pct_delta": round(rr_pct_delta, 1),
                    "hr_pct_delta": round(hr_pct_delta, 1),
                    "samples_collected": len(self._baseline_rr_buf),
                    "samples_target": 120,
                    "calibrating": self._calibrating and len(self._baseline_rr_buf) < 120,
                },
                "diagnostics": {
                    "spo2_est": spo2_est,
                    "finger_ok": finger_ok,
                    "mpu_ok": mpu_ok,
                    "max_ok": max_ok,
                    "breathing_source": breathing_source,
                    "mpu_rr_bpm": round(self._mpu_rr_bpm, 1) if self._mpu_rr_bpm is not None else None,
                    "mpu_rr_quality": round(self._mpu_rr_quality, 2),
                    "mpu_rr_reason": self._mpu_rr_reason,
                },
                "toggles": {
                    "cold_symptoms": self._cold_symptoms,
                    "night_waking": self._night_waking,
                    "yellow_gt_24h": self._yellow_gt_24h,
                },
                "reliever": reliever,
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
                    "zone": zone,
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

    def _push_alert(self, zone: str, risk_state: str, score: float, title: str, message: str) -> None:
        self._alert_seq += 1
        self._alerts.appendleft(
            AlertEvent(
                alert_id=self._alert_seq,
                timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                zone=zone,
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
            air = self._air.get_current()
            age_cfg = AGE_GROUPS[self._age_group]
            reliever = self._reliever_status_unlocked(time.time())
            state = dict(self._last_state) if self._last_state else {
                "packet": {
                    "ts_ms": 0,
                    "flex_norm": 0.44,
                    "resp_rate": 24.0,
                    "hr_bpm": 98.0,
                    "motion_energy": 0.05,
                    "is_active": False,
                    "pm25": air.pm25,
                    "o3": air.o3,
                    "humidity": air.humidity,
                },
                "zone": "GREEN",
                "risk_score": 0.08,
                "raw_cnn_score": 0.08,
                "risk_state": "LOW",
                "zone_reasons": ["Initializing 60-second resting baseline"],
                "play_filtered": False,
                "chest_excursion": 0.30,
                "env_trigger_load": 0.20,
                "age_group": self._age_group,
                "limits": {
                    "rr_danger_bpm": age_cfg["rr_danger_bpm"],
                    "hr_danger_bpm": age_cfg["hr_danger_bpm"],
                    "who_pm25_limit": WHO_PM25_LIMIT,
                    "who_o3_limit": WHO_O3_LIMIT,
                    "cold_air_temp_c": COLD_AIR_TEMP_C,
                },
                "baseline": {
                    "rr_bpm": age_cfg["default_rr"],
                    "hr_bpm": age_cfg["default_hr"],
                    "rr_pct_delta": 0.0,
                    "hr_pct_delta": 0.0,
                    "samples_collected": 0,
                    "samples_target": 120,
                    "calibrating": self._calibrating,
                },
                "diagnostics": {
                    "spo2_est": None,
                    "finger_ok": False,
                    "mpu_ok": False,
                    "max_ok": False,
                    "breathing_source": "flex_a0",
                    "mpu_rr_bpm": None,
                    "mpu_rr_quality": 0.0,
                    "mpu_rr_reason": "warming up",
                },
                "toggles": {
                    "cold_symptoms": self._cold_symptoms,
                    "night_waking": self._night_waking,
                    "yellow_gt_24h": self._yellow_gt_24h,
                },
                "reliever": reliever,
                "air": air.to_dict(),
                "location": self._air.location,
                "mcu_command": "RISK:LOW",
                "env_command": f"ENV:{air.pm25:.1f},{air.o3:.1f},{air.humidity:.1f}",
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
