"""Re-implementations of two existing methods that apply principles
automatically. In experiment E5 their output is evaluated with the metrics.

* ``chenney_stretch``  - velocity-dependent, volume-preserving stretch
  (Chenney et al., NPAR 2002): s = (k |v| s_max + 1) / (k |v| + 1).
* ``cartoon_filter``   - the cartoon animation filter (Wang et al., 2006):
  x*(t) = x(t) - A * (x * LoG)(t), i.e. the motion minus a smoothed, scaled
  second derivative. It creates anticipation and follow-through.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .animation import Animation


def chenney_stretch(anim: Animation, k: float = 0.5, s_max: float = 1.4) -> Animation:
    v = anim.velocity()
    speed = np.linalg.norm(v, axis=1)
    s = (k * speed * s_max + 1) / (k * speed + 1)
    theta = np.arctan2(v[:, 1], v[:, 0])
    meta = dict(anim.meta, method="chenney_stretch", k=k, s_max=s_max)
    return Animation(anim.pos.copy(), anim.fps, theta, s, 1 / s, anim.chain, meta)


def cartoon_filter(anim: Animation, amplitude: float = 1.0, sigma_s: float = 0.08) -> Animation:
    sigma = sigma_s * anim.fps                      # in frames
    second = gaussian_filter1d(anim.pos, sigma, axis=0, order=2, mode="nearest")
    pos = anim.pos - amplitude * sigma ** 2 * second
    meta = dict(anim.meta, method="cartoon_filter", amplitude=amplitude, sigma_s=sigma_s)
    return Animation(pos, anim.fps, anim.theta.copy(), anim.s_par.copy(), anim.s_perp.copy(),
                     anim.chain, meta)
