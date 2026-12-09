"""
Twinkle App Lab Entrypoint (Qualcomm QRB2210 Linux MPU & Desktop).

Inside Arduino App Lab (`/app/python/main.py`), `uvicorn` serves the FastAPI +
WebSocket Digital Twin dashboard on port 8000 while `TwinkleRuntime` listens to
STM32U585 sensor packets via `arduino.app_utils.Bridge` (`twinkle_packet` and
`imu_flex_batch`), falling back cleanly to UART Serial or simulator mode.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from twinkle.server import app  # noqa: E402


def main() -> None:
    host = os.environ.get("TWINKLE_HOST", "0.0.0.0")
    port = int(os.environ.get("TWINKLE_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
