"""
Breathing rate from a chest-mounted three-axis accelerometer (MPU-6050).

Pipeline (one call per analysis window, for example the last 30 seconds):
  1. convert raw counts to units of gravity and resample to a uniform grid
  2. motion gating: refuse to answer when the child is moving too much
  3. remove the baseline and band-pass each axis
  4. fuse the three axes into one breathing waveform (principal component
     analysis, or simply the axis with the most breathing-band power)
  5. estimate the rate two independent ways (spectral peak and peak counting)
  6. accept the reading only if the peak is clear and both methods agree

All thresholds marked "tune" are starting values. They come from reasoning
and synthetic tests, NOT from real toddler data. Tune them on real recordings.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

# ---- Settings ---------------------------------------------------------------
COUNTS_PER_G = 16384.0          # MPU-6050 at the plus-or-minus 2 g range
TARGET_FS = 50.0                # uniform sampling rate after resampling (hertz)
MIN_WINDOW_S = 20.0             # shortest window we accept (seconds)

BAND_LOW_HZ = 0.10              # 6 breaths per minute
BAND_HIGH_HZ = 1.20             # 72 breaths per minute (covers fast toddler breathing)
FILTER_ORDER = 4                # zero-phase filter, so the effective order doubles

MOTION_HIGHPASS_HZ = 4.0        # above breathing and heartbeat motion
MOTION_RMS_LIMIT_G = 0.03       # tune: reject windows with more motion than this
BAND_RMS_LIMIT_G = 0.05         # tune: breathing-band movement above this is body movement
STEADY_RATIO_MAX = 2.5          # tune: loudest third of the window vs quietest third
PEAK_SHARE_MIN = 0.30           # tune: share of band power near the main peak
METHODS_AGREE_BPM = 3.0         # the two methods must agree within this (breaths per minute)
MIN_BREATHS = 4                 # fewest detected breaths we accept


@dataclass
class BreathingResult:
    rate_bpm: Optional[float]   # breaths per minute, or None when unreliable
    quality: float              # 0 to 1, share of band power near the main peak
    reason: str                 # "ok" or why the window was rejected
    spectral_bpm: Optional[float] = None
    counted_bpm: Optional[float] = None
    motion_rms_g: Optional[float] = None


def _resample_uniform(t_ms, samples, fs):
    """Interpolate irregularly timed samples onto a uniform time grid."""
    t = (np.asarray(t_ms, dtype=float) - t_ms[0]) / 1000.0
    grid = np.arange(0.0, t[-1], 1.0 / fs)
    out = np.vstack([np.interp(grid, t, samples[:, k]) for k in range(samples.shape[1])])
    return grid, out


def _bandpass(x, fs, low, high, order=FILTER_ORDER):
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def _highpass(x, fs, cutoff, order=FILTER_ORDER):
    sos = butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def _fuse(axes, fs, method):
    """Return one breathing waveform from three band-passed axes."""
    if method == "best_axis":
        return axes[np.argmax(np.sum(axes**2, axis=1))]
    centred = axes - axes.mean(axis=1, keepdims=True)
    # First principal component = direction of greatest variance.
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return vt[0] * np.sqrt(centred.shape[1])


def _spectral_peak(x, fs):
    """Strongest frequency in the breathing band and its share of band power."""
    n = len(x)
    window = np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(n * 8)))          # zero padding for fine resolution
    spectrum = np.abs(np.fft.rfft(x * window, nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (freqs >= BAND_LOW_HZ) & (freqs <= BAND_HIGH_HZ)
    f_band, p_band = freqs[band], spectrum[band]
    f0 = f_band[np.argmax(p_band)]
    near = (f_band >= f0 - 0.15) & (f_band <= f0 + 0.15)
    share = float(p_band[near].sum() / p_band.sum())
    return float(f0), share


def _count_breaths(x, fs, f0):
    """Peak counting after narrowing the filter around the found frequency."""
    low = max(0.05, f0 - 0.4)
    high = min(f0 + 0.4, 0.45 * fs)
    narrowed = _bandpass(x, fs, low, high, order=2)
    min_gap = int(0.6 * fs / f0)                      # at least 60% of a breath apart
    peaks, _ = find_peaks(narrowed, distance=max(min_gap, 1),
                          prominence=0.3 * np.std(narrowed))
    if len(peaks) < MIN_BREATHS:
        return None, len(peaks)
    gaps = np.diff(peaks) / fs
    return float(60.0 / np.median(gaps)), len(peaks)


def estimate_breathing_rate(t_ms, ax, ay, az, fusion="pca") -> BreathingResult:
    """
    t_ms: sample times in milliseconds (from the microcontroller clock)
    ax, ay, az: raw accelerometer counts
    fusion: "pca" or "best_axis"
    """
    t_ms = np.asarray(t_ms, dtype=float)
    raw = np.column_stack([ax, ay, az]).astype(float) / COUNTS_PER_G

    if len(t_ms) < 10 or (t_ms[-1] - t_ms[0]) / 1000.0 < MIN_WINDOW_S:
        return BreathingResult(None, 0.0, "window too short")

    _, data = _resample_uniform(t_ms, raw, TARGET_FS)          # shape (3, n)
    fs = TARGET_FS

    # Motion gating on energy above the breathing and heartbeat range.
    fast = _highpass(data, fs, MOTION_HIGHPASS_HZ)
    motion = float(np.sqrt(np.mean(np.sum(fast**2, axis=0))))
    if motion > MOTION_RMS_LIMIT_G:
        return BreathingResult(None, 0.0, "too much motion", motion_rms_g=motion)

    data = data - data.mean(axis=1, keepdims=True)
    axes = _bandpass(data, fs, BAND_LOW_HZ, BAND_HIGH_HZ)
    wave = _fuse(axes, fs, fusion)

    # Slow body movement lands inside the breathing band, so frequency alone cannot
    # tell it apart. Check the amplitude: too large, or not steady across the window.
    band_rms = float(np.sqrt(np.mean(np.sum(axes**2, axis=0))))
    if band_rms > BAND_RMS_LIMIT_G:
        return BreathingResult(None, 0.0, "body movement (too large)",
                               motion_rms_g=motion)
    thirds = np.array_split(np.sum(axes**2, axis=0), 3)
    powers = np.array([np.mean(p) for p in thirds])
    if powers.max() > STEADY_RATIO_MAX**2 * max(powers.min(), 1e-12):
        return BreathingResult(None, 0.0, "signal not steady",
                               motion_rms_g=motion)

    f0, share = _spectral_peak(wave, fs)
    spectral_bpm = f0 * 60.0
    if share < PEAK_SHARE_MIN:
        return BreathingResult(None, share, "no clear breathing peak",
                               spectral_bpm=spectral_bpm, motion_rms_g=motion)

    counted_bpm, _ = _count_breaths(wave, fs, f0)
    if counted_bpm is None:
        return BreathingResult(None, share, "too few breaths detected",
                               spectral_bpm=spectral_bpm, motion_rms_g=motion)

    if abs(counted_bpm - spectral_bpm) > METHODS_AGREE_BPM:
        return BreathingResult(None, share, "methods disagree",
                               spectral_bpm=spectral_bpm, counted_bpm=counted_bpm,
                               motion_rms_g=motion)

    return BreathingResult((counted_bpm + spectral_bpm) / 2.0, share, "ok",
                           spectral_bpm=spectral_bpm, counted_bpm=counted_bpm,
                           motion_rms_g=motion)
