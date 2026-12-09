"""
Arduino UNO Q Bridge & Serial Link (STM32U585 MCU <-> QRB2210 Linux MPU).

Primary link inside Arduino App Lab: `arduino.app_utils.Bridge` over
`/var/run/arduino-router.sock`, receiving 2 Hz `twinkle_packet` JSON strings and
5 Hz `imu_flex_batch` (25 Hz raw IMU + flex) batches, and pushing `RISK:<STATE>` /
`ENV:<pm25>,<o3>,<humidity>` commands back via `Bridge.notify("set_risk_state", ...)`.

Fallback link outside App Lab: UART/USB-CDC (`pyserial`) when available.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Optional, Sequence, Tuple

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore
except Exception:  # pragma: no cover
    serial = None  # type: ignore

try:
    import numpy as np
    from breathing import estimate_breathing_rate
except Exception:  # pragma: no cover
    np = None  # type: ignore
    estimate_breathing_rate = None  # type: ignore


DEFAULT_CANDIDATE_PORTS: Sequence[str] = (
    "/dev/ttyHS1",
    "/dev/ttyACM0",
    "/dev/ttyUSB0",
)


def detect_serial_port(explicit_port: Optional[str] = None) -> Optional[str]:
    if explicit_port:
        return explicit_port
    if serial is None:
        return None
    ports = [p.device for p in serial.tools.list_ports.comports()]
    for candidate in DEFAULT_CANDIDATE_PORTS:
        if candidate in ports:
            return candidate
    for dev in ports:
        if "ACM" in dev or "USB" in dev or "COM" in dev:
            return dev
    return None


class McuRouterBridge:
    """Arduino App Lab RouterBridge adapter for STM32U585 <-> Python."""

    def __init__(
        self,
        on_packet: Optional[Callable[[dict], None]] = None,
        on_breathing: Optional[Callable[[Any], None]] = None,
    ) -> None:
        self._on_packet = on_packet
        self._on_breathing = on_breathing
        self._bridge = None
        self._stop = threading.Event()
        self._imu_lock = threading.Lock()
        self._imu_buffer: Deque[Tuple[int, int, int, int, int]] = deque(maxlen=1500)
        self._worker: Optional[threading.Thread] = None
        self._last_env_sent = ""
        self._last_risk_sent = ""
        self.connected = False
        self.packets_received = 0
        self.last_packet_epoch_s = 0.0
        self.last_error: Optional[str] = None

    def start(self) -> bool:
        try:
            from arduino.app_utils import Bridge  # type: ignore

            self._bridge = Bridge
            Bridge.provide("twinkle_packet", self._handle_packet)
            Bridge.provide("imu_flex_batch", self._handle_imu_batch)
            self.connected = True
            self.last_error = None
            self._stop.clear()
            self._worker = threading.Thread(
                target=self._breathing_loop, name="twinkle-pca-breathing", daemon=True
            )
            self._worker.start()
            return True
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            return False

    def stop(self) -> None:
        self._stop.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self.connected = False

    def _handle_packet(self, payload: str) -> None:
        try:
            pkt = json.loads(payload)
            self.packets_received += 1
            self.last_packet_epoch_s = time.time()
            if self._on_packet is not None:
                self._on_packet(pkt)
        except Exception as exc:
            self.last_error = str(exc)

    def _handle_imu_batch(self, payload: str) -> None:
        try:
            rows = []
            for rec in payload.split(";"):
                if not rec:
                    continue
                parts = rec.split(",")
                if len(parts) >= 5:
                    rows.append(
                        (
                            int(parts[0]),
                            int(parts[1]),
                            int(parts[2]),
                            int(parts[3]),
                            int(parts[4]),
                        )
                    )
            if not rows:
                return
            with self._imu_lock:
                if self._imu_buffer and rows[0][0] < self._imu_buffer[-1][0]:
                    self._imu_buffer.clear()
                self._imu_buffer.extend(rows)
        except Exception as exc:
            self.last_error = str(exc)

    def _breathing_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(2.0)
            if np is None or estimate_breathing_rate is None or self._on_breathing is None:
                continue
            with self._imu_lock:
                if len(self._imu_buffer) < 25 * 20:
                    continue
                arr = np.array(self._imu_buffer, dtype=float)
            arr = arr[arr[:, 0] >= arr[-1, 0] - 30000.0]
            try:
                res = estimate_breathing_rate(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])
                self._on_breathing(res)
            except Exception as exc:
                self.last_error = str(exc)

    def send_feedback(self, risk_cmd: str, env_cmd: str) -> None:
        if not self.connected or self._bridge is None:
            return
        try:
            rc = risk_cmd.strip()
            ec = env_cmd.strip()
            if rc and rc != self._last_risk_sent:
                self._bridge.notify("set_risk_state", rc)
                self._last_risk_sent = rc
            if ec and ec != self._last_env_sent:
                self._bridge.notify("set_risk_state", ec)
                self._last_env_sent = ec
        except Exception as exc:
            self.last_error = str(exc)


class McuSerialBridge:
    """Background UART/USB-CDC reader/writer thread for the STM32U585 MCU."""

    def __init__(
        self,
        port: Optional[str],
        baudrate: int = 115200,
        on_packet: Optional[Callable[[dict], None]] = None,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self._on_packet = on_packet
        self._ser = None
        self._stop = threading.Event()
        self._write_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.connected = False
        self.packets_received = 0
        self.last_packet_epoch_s = 0.0
        self.last_error: Optional[str] = None
        self._last_env_sent = ""

    def start(self) -> bool:
        if serial is None or not self.port:
            self.last_error = "pyserial unavailable or no port specified"
            return False
        try:
            self._ser = serial.Serial(self.port, self.baudrate, timeout=1.0)
            self.connected = True
            self.last_error = None
            self._stop.clear()
            self._thread = threading.Thread(target=self._run_loop, name="twinkle-mcu-serial", daemon=True)
            self._thread.start()
            return True
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            return False

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
        self.connected = False

    def send_feedback(self, risk_cmd: str, env_cmd: str) -> None:
        if not self.connected or self._ser is None:
            return
        with self._write_lock:
            try:
                self._ser.write((risk_cmd.strip() + "\n").encode("utf-8"))
                if env_cmd != self._last_env_sent:
                    self._ser.write((env_cmd.strip() + "\n").encode("utf-8"))
                    self._last_env_sent = env_cmd
            except Exception as exc:
                self.last_error = str(exc)

    def _run_loop(self) -> None:
        while not self._stop.is_set() and self._ser is not None:
            try:
                raw = self._ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("{"):
                    continue
                pkt = json.loads(line)
                self.packets_received += 1
                self.last_packet_epoch_s = time.time()
                if self._on_packet is not None:
                    self._on_packet(pkt)
            except Exception as exc:
                self.last_error = str(exc)
                time.sleep(0.2)
