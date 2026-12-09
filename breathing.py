"""
Breathing rate from a chest-mounted three-axis accelerometer (MPU-6050).

Pipeline (one call per analysis window, for example the last 30 seconds):
  1. convert raw counts to units of gravity and resample to a uniform grid
  2. motion gating: refuse to answer when the child is moving too much
  3. remove the baseline and band-pass each axis
  4. fuse the three axes into one breathing waveform (principal component
     analysis preserving physical g-units, or best-axis)
  5. estimate the rate two independent ways (spectral peak and peak counting)
  6. accept the reading only if the peak is clear and both methods agree

Supports SciPy when available and includes a pure-NumPy Butterworth + peak-finding
fallback so it runs offline inside the Arduino UNO Q App Lab container.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    from scipy.signal import butter as _scipy_butter
    from scipy.signal import find_peaks as _scipy_find_peaks
    from scipy.signal import sosfiltfilt as _scipy_sosfiltfilt

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - used on UNO Q offline container
    _HAS_SCIPY = False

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


# ---- Pure-NumPy Butterworth & Peak-Finding Fallback -------------------------
def _analog_butter_poles(order: int) -> np.ndarray:
    m = np.arange(-order + 1, order, 2)
    return -np.exp(1j * np.pi * m / (2.0 * order))


def _bilinear_zpk(z: np.ndarray, p: np.ndarray, k: float, fs: float):
    fs2 = 2.0 * fs
    z_d = (fs2 + z) / (fs2 - z)
    p_d = (fs2 + p) / (fs2 - p)
    n_zeros = len(p) - len(z)
    if n_zeros > 0:
        z_d = np.concatenate([z_d, -np.ones(n_zeros, dtype=complex)])
    k_d = float(k * np.real(np.prod(fs2 - z) / np.prod(fs2 - p)))
    return z_d, p_d, k_d


def _zpk_to_sos(z: np.ndarray, p: np.ndarray, k: float) -> np.ndarray:
    # Pair conjugate poles and zeros into second-order sections.
    p_sorted = sorted(p, key=lambda c: (abs(c.imag), c.real, -c.imag))
    z_sorted = sorted(z, key=lambda c: (abs(c.imag), c.real, -c.imag))
    used_p = [False] * len(p_sorted)
    used_z = [False] * len(z_sorted)

    def _pop_pair(items, used):
        pairs = []
        for i in range(len(items)):
            if used[i]:
                continue
            used[i] = True
            c1 = items[i]
            best_j = None
            if abs(c1.imag) > 1e-9:
                for j in range(i + 1, len(items)):
                    if not used[j] and abs(items[j] - np.conj(c1)) < 1e-6:
                        best_j = j
                        break
            if best_j is None:
                for j in range(i + 1, len(items)):
                    if not used[j] and abs(items[j].imag) <= 1e-9:
                        best_j = j
                        break
            if best_j is None:
                for j in range(i + 1, len(items)):
                    if not used[j]:
                        best_j = j
                        break
            if best_j is not None:
                used[best_j] = True
                pairs.append([c1, items[best_j]])
            else:
                pairs.append([c1])
        return pairs

    p_pairs = _pop_pair(p_sorted, used_p)
    z_pairs = _pop_pair(z_sorted, used_z)
    while len(z_pairs) < len(p_pairs):
        z_pairs.append([])

    sos = np.zeros((len(p_pairs), 6), dtype=float)
    for idx, (pp, zz) in enumerate(zip(p_pairs, z_pairs)):
        b = np.real(np.poly(zz)) if zz else np.array([1.0])
        a = np.real(np.poly(pp))
        b_pad = np.zeros(3, dtype=float)
        a_pad = np.zeros(3, dtype=float)
        b_pad[: len(b)] = b
        a_pad[: len(a)] = a
        if idx == 0:
            b_pad *= k
        sos[idx, :3] = b_pad
        sos[idx, 3:] = a_pad
    return sos


def _numpy_butter_sos(order: int, wn, btype: str, fs: float) -> np.ndarray:
    p_lp = _analog_butter_poles(order)
    z_lp = np.array([], dtype=complex)
    k_lp = 1.0

    if btype == "highpass":
        wc = 2.0 * fs * np.tan(np.pi * float(wn) / fs)
        z = np.zeros(len(p_lp), dtype=complex)
        p = wc / p_lp
        k = float(k_lp * np.real(np.prod(-1.0 / p_lp)))
    elif btype == "bandpass":
        low, high = float(wn[0]), float(wn[1])
        w1 = 2.0 * fs * np.tan(np.pi * low / fs)
        w2 = 2.0 * fs * np.tan(np.pi * high / fs)
        bw = w2 - w1
        w0 = np.sqrt(w1 * w2)
        p_half = 0.5 * bw * p_lp
        disc = np.sqrt(p_half**2 - w0**2 + 0j)
        p = np.concatenate([p_half + disc, p_half - disc])
        z = np.zeros(order, dtype=complex)
        k = float(k_lp * (bw**order))
    else:
        raise ValueError(f"Unsupported btype: {btype}")

    z_d, p_d, k_d = _bilinear_zpk(z, p, k, fs)
    return _zpk_to_sos(z_d, p_d, k_d)


def _sos_filter_1d(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = x.astype(float, copy=True)
    for b0, b1, b2, a0, a1, a2 in sos:
        if a0 != 1.0:
            b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
        z1 = 0.0
        z2 = 0.0
        out = np.empty_like(y)
        for i in range(len(y)):
            xi = y[i]
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            out[i] = yi
        y = out
    return y


def _numpy_sosfiltfilt(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    n = arr.shape[1]
    padlen = min(3 * (2 * sos.shape[0] + 1), max(n - 1, 0))
    out = np.empty_like(arr)
    for row in range(arr.shape[0]):
        sig = arr[row]
        if padlen > 0:
            left = 2.0 * sig[0] - sig[padlen:0:-1]
            right = 2.0 * sig[-1] - sig[-2 : -padlen - 2 : -1]
            ext = np.concatenate([left, sig, right])
        else:
            ext = sig
        fwd = _sos_filter_1d(sos, ext)
        rev = _sos_filter_1d(sos, fwd[::-1])[::-1]
        out[row] = rev[padlen : padlen + n] if padlen > 0 else rev
    return out[0] if is_1d else out


def _numpy_find_peaks(x: np.ndarray, distance: int = 1, prominence: float = 0.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return np.array([], dtype=int)
    candidates = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    if len(candidates) == 0:
        return np.array([], dtype=int)

    if prominence > 0.0:
        kept = []
        for idx in candidates:
            h = x[idx]
            left_min = h
            for j in range(idx - 1, -1, -1):
                if x[j] > h:
                    break
                if x[j] < left_min:
                    left_min = x[j]
            right_min = h
            for j in range(idx + 1, n):
                if x[j] > h:
                    break
                if x[j] < right_min:
                    right_min = x[j]
            if h - max(left_min, right_min) >= prominence:
                kept.append(idx)
        candidates = np.array(kept, dtype=int)

    if distance > 1 and len(candidates) > 1:
        order = np.argsort(-x[candidates], kind="mergesort")
        selected = np.ones(len(candidates), dtype=bool)
        for pos in order:
            if not selected[pos]:
                continue
            pk = candidates[pos]
            for other_pos in range(len(candidates)):
                if other_pos != pos and selected[other_pos]:
                    if abs(int(candidates[other_pos]) - int(pk)) < distance:
                        selected[other_pos] = False
        candidates = candidates[selected]

    return np.sort(candidates)


# ---- Signal Processing Helpers ----------------------------------------------
def _resample_uniform(t_ms, samples, fs):
    """Interpolate irregularly timed samples onto a uniform time grid."""
    t = (np.asarray(t_ms, dtype=float) - t_ms[0]) / 1000.0
    grid = np.arange(0.0, t[-1], 1.0 / fs)
    out = np.vstack([np.interp(grid, t, samples[:, k]) for k in range(samples.shape[1])])
    return grid, out


def _bandpass(x, fs, low, high, order=FILTER_ORDER, use_scipy: Optional[bool] = None):
    sc = _HAS_SCIPY if use_scipy is None else (use_scipy and _HAS_SCIPY)
    if sc:
        sos = _scipy_butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
        return _scipy_sosfiltfilt(sos, x, axis=-1)
    sos = _numpy_butter_sos(order, [low, high], btype="bandpass", fs=fs)
    return _numpy_sosfiltfilt(sos, x)


def _highpass(x, fs, cutoff, order=FILTER_ORDER, use_scipy: Optional[bool] = None):
    sc = _HAS_SCIPY if use_scipy is None else (use_scipy and _HAS_SCIPY)
    if sc:
        sos = _scipy_butter(order, cutoff, btype="highpass", fs=fs, output="sos")
        return _scipy_sosfiltfilt(sos, x, axis=-1)
    sos = _numpy_butter_sos(order, cutoff, btype="highpass", fs=fs)
    return _numpy_sosfiltfilt(sos, x)


def _find_peaks(x, distance, prominence, use_scipy: Optional[bool] = None):
    sc = _HAS_SCIPY if use_scipy is None else (use_scipy and _HAS_SCIPY)
    if sc:
        peaks, _ = _scipy_find_peaks(x, distance=distance, prominence=prominence)
        return peaks
    return _numpy_find_peaks(x, distance=distance, prominence=prominence)


def _fuse(axes, fs, method):
    """Return one breathing waveform from three band-passed axes in physical g-units."""
    if method == "best_axis":
        return axes[np.argmax(np.sum(axes**2, axis=1))]
    centred = axes - axes.mean(axis=1, keepdims=True)
    # Project onto first spatial singular vector so physical g-unit amplitude is preserved.
    u, _, _ = np.linalg.svd(centred, full_matrices=False)
    return u[:, 0] @ centred


def _spectral_peak(x, fs):
    """Strongest frequency in the breathing band and its share of band power."""
    n = len(x)
    window = np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(max(n * 8, 64))))  # zero padding for fine resolution
    spectrum = np.abs(np.fft.rfft(x * window, nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (freqs >= BAND_LOW_HZ) & (freqs <= BAND_HIGH_HZ)
    f_band, p_band = freqs[band], spectrum[band]
    total_power = float(p_band.sum())
    if total_power <= 1e-18:
        return 0.0, 0.0
    f0 = f_band[np.argmax(p_band)]
    near = (f_band >= f0 - 0.15) & (f_band <= f0 + 0.15)
    share = float(p_band[near].sum() / total_power)
    return float(f0), share


def _count_breaths(x, fs, f0, use_scipy: Optional[bool] = None):
    """Peak counting after narrowing the filter around the found frequency."""
    if f0 <= 0.0:
        return None, 0
    low = max(0.05, f0 - 0.4)
    high = min(f0 + 0.4, 0.45 * fs)
    narrowed = _bandpass(x, fs, low, high, order=2, use_scipy=use_scipy)
    min_gap = int(0.6 * fs / f0)                      # at least 60% of a breath apart
    peaks = _find_peaks(
        narrowed,
        distance=max(min_gap, 1),
        prominence=0.3 * float(np.std(narrowed)),
        use_scipy=use_scipy,
    )
    if len(peaks) < MIN_BREATHS:
        return None, len(peaks)
    gaps = np.diff(peaks) / fs
    return float(60.0 / np.median(gaps)), len(peaks)


def estimate_breathing_rate(t_ms, ax, ay, az, fusion="pca", use_scipy: Optional[bool] = None) -> BreathingResult:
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
    fast = _highpass(data, fs, MOTION_HIGHPASS_HZ, use_scipy=use_scipy)
    motion = float(np.sqrt(np.mean(np.sum(fast**2, axis=0))))
    if motion > MOTION_RMS_LIMIT_G:
        return BreathingResult(None, 0.0, "too much motion", motion_rms_g=motion)

    data = data - data.mean(axis=1, keepdims=True)
    axes = _bandpass(data, fs, BAND_LOW_HZ, BAND_HIGH_HZ, use_scipy=use_scipy)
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

    counted_bpm, _ = _count_breaths(wave, fs, f0, use_scipy=use_scipy)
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
