"""Baseline metrics used for comparison.

* ``jerk``                - a generic smoothness measure (mean magnitude of the
                            third derivative, normalised), common in motion
                            quality work; it knows nothing about the principles.
* ``ab_squash_stretch``   - a re-implementation, on geometric data, of the
                            squash-and-stretch score described in AnimationBench
                            (Wu et al., 2026): 0.7 * area preservation +
                            0.3 * shape-change magnitude, in [0, 100].
* ``ab_slow_in_out``      - an approximation of AnimationBench's rule-based
                            slow-in/slow-out score (speed curve smoothed with a
                            9-frame moving average, split into first 20 %,
                            middle and last 20 %), in [0, 5].

The AnimationBench versions work here on exact shape/position data instead of
segmentation masks and point tracks, i.e. under the most favourable
conditions for them.
"""

from __future__ import annotations

import numpy as np

from .animation import Animation


def jerk(anim: Animation) -> float:
    p = anim.pos
    j = np.gradient(np.gradient(np.gradient(p, anim.dt, axis=0), anim.dt, axis=0), anim.dt, axis=0)
    length = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) + 1e-9
    dur = anim.n_frames * anim.dt
    return float(np.mean(np.linalg.norm(j, axis=1)) * dur ** 3 / length)


def ab_squash_stretch(anim: Animation, tau: float = 0.3) -> float:
    area = anim.area_ratio()
    r_bar = float(np.mean(np.abs(area - 1)))
    aniso = np.abs(np.log(np.maximum(anim.s_par, 1e-6) / np.maximum(anim.s_perp, 1e-6)))
    d_bar = float(np.mean(aniso))
    S = 100 * (1 - min(1.0, r_bar))
    D = 100 * min(1.0, d_bar / tau)
    return 0.7 * S + 0.3 * D


def ab_slow_in_out(anim: Animation) -> float:
    speed = np.linalg.norm(np.gradient(anim.pos, anim.dt, axis=0), axis=1)
    moving = np.where(speed > 0.03 * speed.max())[0]
    if len(moving) < 10:
        return 0.0
    s = speed[moving[0]:moving[-1] + 1]
    s = np.convolve(s, np.ones(9) / 9, mode="same")
    n = len(s)
    a, b = int(0.2 * n), int(0.8 * n)
    start, mid, end = s[:a].mean(), s[a:b].mean(), s[b:].mean()
    score = 0.0
    if s.max() / max(min(start, end), 1e-9) >= 2.0:
        score += 1
    if mid > 0 and (mid - start) / mid >= 0.15:
        score += 1
    if mid > 0 and (mid - end) / mid >= 0.20:
        score += 1
    acc_phase = np.argmax(s) / n
    dec_phase = 1 - acc_phase
    score += 1 if acc_phase >= 0.05 else 0
    score += 1 if dec_phase >= 0.05 else 0
    return float(score)
