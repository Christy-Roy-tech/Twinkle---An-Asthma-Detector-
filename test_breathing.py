"""
Synthetic test for breathing.py. Run:  python test_breathing.py

This checks the algorithm on simulated data only. It does NOT prove accuracy
on real children. Record real data and compare with manual breath counts.
"""

import numpy as np

from breathing import estimate_breathing_rate

FS = 50.0
COUNTS_PER_G = 16384.0


def simulate(rate_bpm, seconds=30, noise_g=0.003, breath_g=0.01, heart_g=0.003,
             heart_hz=2.0, motion=None, rng=None):
    # motion = (frequency_hz, amplitude_g, start_fraction, end_fraction) or None
    rng = rng or np.random.default_rng()
    n = int(seconds * FS)
    t = np.arange(n) / FS
    # Breathing with slow rate variation (irregular, like a child) plus a harmonic.
    f = rate_bpm / 60.0
    drift = 1.0 + 0.05 * np.sin(2 * np.pi * rng.uniform(0.02, 0.06) * t + rng.uniform(0, 6.28))
    phase = 2 * np.pi * np.cumsum(f * drift) / FS
    breath = breath_g * (np.sin(phase) + 0.25 * np.sin(2 * phase + 0.7))
    heart = heart_g * np.sin(2 * np.pi * heart_hz * t)
    # Random sensor orientation: gravity plus breathing split across the axes.
    mix = rng.normal(size=3)
    mix /= np.linalg.norm(mix)
    gravity = np.array([0.2, 0.1, 0.97])
    sig = np.outer(mix, breath + heart) + gravity[:, None]
    sig += rng.normal(0, noise_g, size=sig.shape)
    if motion:
        m_hz, m_g, m_start, m_end = motion
        burst = (t >= seconds * m_start) & (t <= seconds * m_end)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        sig += np.outer(direction, m_g * np.sin(2 * np.pi * m_hz * t) * burst)
    counts = np.round(sig * COUNTS_PER_G).astype(int)
    t_ms = t * 1000 + rng.normal(0, 1.0, n)            # clock jitter of about 1 millisecond
    t_ms = np.maximum.accumulate(t_ms)
    return t_ms, counts[0], counts[1], counts[2]


def run(label, rates, trials=40, fusion="pca", **kwargs):
    rng = np.random.default_rng(7)
    print(f"\n{label} (fusion={fusion})")
    for rate in rates:
        errors, rejected = [], 0
        for _ in range(trials):
            t, x, y, z = simulate(rate, rng=rng, **kwargs)
            r = estimate_breathing_rate(t, x, y, z, fusion=fusion)
            if r.rate_bpm is None:
                rejected += 1
            else:
                errors.append(abs(r.rate_bpm - rate))
        if errors:
            print(f"  {rate:3d} per minute: accepted {trials - rejected:2d}/{trials}, "
                  f"mean error {np.mean(errors):.2f}, worst {np.max(errors):.2f}")
        else:
            print(f"  {rate:3d} per minute: all {trials} windows rejected")


if __name__ == "__main__":
    rates = [18, 25, 32, 40, 50, 60]
    run("Quiet, typical noise", rates)
    run("Quiet, typical noise", rates, fusion="best_axis")
    run("Noisy sensor (0.008 g noise)", rates, noise_g=0.008)
    print("\nMovement during the window (want: rejected, or accurate)")
    for hz, g, a, b in [(6, 0.12, 0.3, 0.8), (3, 0.10, 0.3, 0.8), (1.5, 0.10, 0.3, 0.8),
                        (0.8, 0.10, 0.3, 0.8), (0.4, 0.20, 0.3, 0.8),
                        (0.8, 0.10, 0.0, 1.0), (0.4, 0.20, 0.0, 1.0)]:
        run(f"  {hz} hertz, {g} g, from {a:.0%} to {b:.0%} of window", [32], trials=60,
            motion=(hz, g, a, b))
