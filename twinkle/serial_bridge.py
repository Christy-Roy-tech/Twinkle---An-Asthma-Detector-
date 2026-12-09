"""
Arduino UNO Q Serial / RouterBridge Link (STM32U585 MCU <-> QRB2210 Linux MPU).

Reads ~2 Hz locked JSON packets from the STM32U585 over UART/USB-CDC
(`pyserial`) and writes `RISK:<STATE>` / `ENV:<pm25>,<o3>,<humidity>`
feedback commands back to the MCU for the 8x13 LED matrix & RGB LEDs.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Callable, Optional, Sequence

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore
except Exception:  # pragma: no cover
    serial = None  # type: ignore


DEFAULT_CANDIDATE_PORTS: Sequence[str] = (
    "/dev/ttyHS1",   # Qualcomm QRB2210 <-> STM32U585 hardware UART on UNO Q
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


class McuSerialBridge:
    """Background reader/writer thread for the STM32U585 MCU."""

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
                if self._on_packet is not None:
                    self._on_packet(pkt)
            except Exception as exc:
                self.last_error = str(exc)
                time.sleep(0.2)
