"""
Twinkle: breathing rate on the Linux side of the Arduino UNO Q.

The sketch sends one accelerometer sample every 20 milliseconds through the
Bridge. This program keeps the last minute, and every UPDATE_S seconds it
analyses the last WINDOW_S seconds and prints the breathing rate.

NOT run on a real board by the author. The signal processing itself
(breathing.py) was tested on synthetic data only.
"""

import threading
import time
from collections import deque

import numpy as np
from arduino.app_utils import App, Bridge

from breathing import estimate_breathing_rate

WINDOW_S = 30           # seconds of data per estimate (at least 20)
UPDATE_S = 5            # how often to produce a new estimate
KEEP_S = 60             # seconds of samples kept in memory
SAMPLES_PER_S = 50
LOG_RAW = True          # save raw samples so you can tune thresholds on real data
LOG_FILE = "raw_samples.csv"
STALE_AFTER_S = 30      # report "no reliable reading" after this long without one

buffer = deque(maxlen=KEEP_S * SAMPLES_PER_S)
lock = threading.Lock()
recent_rates = deque(maxlen=3)
last_update = 0.0
last_good_time = time.monotonic()
log_handle = open(LOG_FILE, "a", buffering=1) if LOG_RAW else None


def on_sample(t_ms, ax, ay, az):
    """Called by the Bridge for every sample the sketch sends."""
    with lock:
        if buffer and t_ms < buffer[-1][0]:      # the board restarted: start fresh
            buffer.clear()
        buffer.append((t_ms, ax, ay, az))
    if log_handle:
        log_handle.write(f"{t_ms},{ax},{ay},{az}\n")


Bridge.provide("imu_sample", on_sample)


def report(rate, result):
    """Hook for the rest of Twinkle: alerts, baseline comparison, the phone app."""
    if rate is None:
        print(f"breathing: no reliable reading ({result.reason})")
    else:
        print(f"breathing: {rate:.0f} breaths per minute "
              f"(quality {result.quality:.2f}, spectral {result.spectral_bpm:.1f}, "
              f"counted {result.counted_bpm:.1f})")


def loop():
    global last_update, last_good_time
    time.sleep(0.5)
    now = time.monotonic()
    if now - last_update < UPDATE_S:
        return
    last_update = now

    with lock:
        if not buffer:
            print("breathing: no samples received yet")
            return
        data = np.array(buffer, dtype=float)

    data = data[data[:, 0] >= data[-1, 0] - WINDOW_S * 1000]
    result = estimate_breathing_rate(data[:, 0], data[:, 1], data[:, 2], data[:, 3])

    if result.rate_bpm is not None:
        recent_rates.append(result.rate_bpm)
        last_good_time = now
        report(float(np.median(recent_rates)), result)       # median of the last three
    elif now - last_good_time > STALE_AFTER_S:
        recent_rates.clear()
        report(None, result)
    # Otherwise stay quiet: a single rejected window is normal.


App.run(user_loop=loop)
