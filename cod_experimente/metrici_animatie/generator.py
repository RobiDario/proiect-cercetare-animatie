"""Procedural generator of test animations.

Each scene exposes one parameter per principle, so that the same motion can
be produced *correct*, *without* the principle, *exaggerated* or *wrongly
applied*. The generated animations are the controlled stimuli of the
experiments (E1, E2, E5 and the perceptual studies E3, E4).
"""

from __future__ import annotations

import numpy as np

from .animation import Animation

G = 9.81


def _rng(seed):
    return np.random.default_rng(seed)


# ------------------------------------------------------------ easing curves
def ease(u: np.ndarray, k: float = 2.0, mode: str = "inout") -> np.ndarray:
    """Easing curve on [0, 1].

    * ``inout`` with k=1 is linear; k>1 slows down near both poses.
    * ``reversed`` is fast near the poses and slow in the middle (an error).
    """
    u = np.clip(u, 0, 1)
    if mode == "inout":
        a, b = u ** k, (1 - u) ** k
        return a / (a + b)
    if mode == "reversed":
        x = 2 * u - 1
        return 0.5 + 0.5 * np.sign(x) * np.abs(x) ** k
    raise ValueError(mode)


# ================================================================ bouncing ball
def bouncing_ball(deform: float = 0.25, volume_error: float = 0.0, axis_offset_deg: float = 0.0,
                  fps: float = 30, seed: int = 0) -> Animation:
    """A ball bouncing three times, with squash and stretch.

    deform          - maximum |s - 1| (0 = no squash and stretch)
    volume_error    - relative area gain at maximum deformation (0 = area preserved)
    axis_offset_deg - rotation of the deformation axis away from the motion (0 = correct)
    """
    rng = _rng(seed)
    r = 0.5
    h0 = rng.uniform(2.0, 3.0)
    vx = rng.uniform(1.0, 2.0)
    e = 0.75
    tc = 0.10                                  # contact duration
    vy, y, t = 0.0, h0, 0.0
    ts, ys, phase = [], [], []                 # phase: 0 air, 1 contact
    dt = 1.0 / fps
    # integrate analytically by small steps
    bounces = 0
    contact_left = 0.0
    while bounces < 3 or y > r + 1e-6 or contact_left > 0:
        if contact_left > 0:
            ts.append(t); ys.append(r); phase.append(1)
            contact_left -= dt
            if contact_left <= 0:
                vy = v_out
            t += dt
            continue
        ts.append(t); ys.append(y); phase.append(0)
        vy -= G * dt
        y += vy * dt
        if y <= r:
            y = r
            v_out = -vy * e
            vy = 0.0
            contact_left = tc
            bounces += 1
            if bounces >= 3:
                v_out = 0.0
        t += dt
        if t > 8:
            break
    # final hold
    for _ in range(int(0.3 * fps)):
        ts.append(t); ys.append(r); phase.append(1 if False else 0); t += dt
    ts = np.array(ts); ys = np.array(ys); phase = np.array(phase)
    xs = vx * ts
    pos = np.stack([xs, ys], 1)
    vel = np.gradient(pos, dt, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    vmax = speed.max()
    T = len(ts)
    s_par = np.ones(T)
    theta = np.arctan2(vel[:, 1], vel[:, 0])
    # stretch in the air (coupled to speed), squash on contact
    air = phase == 0
    s_par[air] = 1 + deform * (speed[air] / vmax)
    idx = np.where(phase == 1)[0]
    if len(idx):
        # each contact: sin-shaped squash along the normal
        groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        for g in groups:
            k = np.arange(len(g))
            s_par[g] = 1 - deform * np.sin(np.pi * (k + 1) / (len(g) + 1))
            theta[g] = np.pi / 2
    dev = np.abs(s_par - 1)
    area = 1 + volume_error * (dev / max(deform, 1e-9))
    s_perp = area / s_par
    theta = theta + np.radians(axis_offset_deg)
    meta = {"scene": "bouncing_ball", "deform": deform, "volume_error": volume_error,
            "axis_offset_deg": axis_offset_deg, "seed": seed}
    return Animation(pos, fps, theta, s_par, s_perp, meta=meta)


# ======================================================================= jump
def jump(anticipation: float = 0.15, direction_deg: float = 0.0, height: float = 1.2,
         fps: float = 30, seed: int = 0) -> Animation:
    """A character (body centre) that crouches and jumps.

    anticipation  - crouch depth as a fraction of the jump height (0 = none)
    direction_deg - direction of the preparatory motion, measured from
                    "opposite to the jump" (0 = correct, 180 = same as the jump)
    """
    rng = _rng(seed)
    height = height * rng.uniform(0.85, 1.15)
    dt = 1.0 / fps
    base = np.array([0.0, 1.0])
    up = np.array([0.0, 1.0])
    a = np.radians(direction_deg)
    prep_dir = np.array([np.sin(a), -np.cos(a)])
    frames = []
    for _ in range(int(0.4 * fps)):                       # stand still
        frames.append(base.copy())
    n_prep = int(0.30 * fps)
    for i in range(1, n_prep + 1):                        # crouch (eased)
        u = ease(np.array([i / n_prep]), 2.0)[0]
        frames.append(base + prep_dir * anticipation * height * u)
    for _ in range(int(0.06 * fps)):
        frames.append(frames[-1].copy())
    start = frames[-1].copy()
    # ballistic jump from the crouch point back to the base height
    rise = height + max(0.0, base[1] - start[1])
    v0 = np.sqrt(2 * G * rise)
    vx = 0.0                                               # the jump itself is vertical
    t = dt
    while True:
        y = start[1] + v0 * t - 0.5 * G * t * t
        x = start[0] + vx * t
        if y <= base[1] and t > v0 / G:
            frames.append(np.array([x, base[1]]))
            break
        frames.append(np.array([x, y]))
        t += dt
    for _ in range(int(0.5 * fps)):
        frames.append(frames[-1].copy())
    pos = np.array(frames)
    meta = {"scene": "jump", "anticipation": anticipation, "direction_deg": direction_deg, "seed": seed}
    return Animation(pos, fps, meta=meta)


# ================================================================= keyed move
def keyed_move(k: float = 2.0, mode: str = "inout", arc: float = 0.0, zigzag: float = 0.0,
               distance: float = 4.0, duration: float = 1.0, fps: float = 30, seed: int = 0) -> Animation:
    """An object moving between two key poses, with holds before and after.

    k, mode - easing (k=1 linear, k>1 slow in/out, mode='reversed' is an error)
    arc     - height of the arc as a fraction of the distance (0 = straight)
    zigzag  - amplitude of a zig-zag added to the path (an error)
    """
    rng = _rng(seed)
    distance *= rng.uniform(0.8, 1.2)
    duration *= rng.uniform(0.85, 1.15)
    hold = int(0.4 * fps)
    n = int(round(duration * fps))
    u = ease(np.linspace(0, 1, n), k, mode)
    x = distance * u
    y = arc * distance * np.sin(np.pi * u)
    if zigzag > 0:
        y = y + zigzag * distance * np.sin(6 * np.pi * u)
    path = np.stack([x, y], 1)
    pos = np.vstack([np.repeat(path[:1], hold, 0), path, np.repeat(path[-1:], hold, 0)])
    meta = {"scene": "keyed_move", "k": k, "mode": mode, "arc": arc, "zigzag": zigzag, "seed": seed}
    return Animation(pos, fps, meta=meta)


# ================================================================= tail swing
def tail_swing(mode: str = "damped", damping: float = 0.25, gain: float = 1.0,
               fps: float = 30, seed: int = 0, n_points: int = 5) -> Animation:
    """A body that moves and stops, dragging a tail (free appendage).

    mode: 'damped' (correct), 'rigid' (no follow-through), 'undamped' (never
    settles), 'reversed' (the tail leads instead of following).
    """
    rng = _rng(seed)
    dist = rng.uniform(3.0, 5.0)
    dur = rng.uniform(0.8, 1.2)
    L = 1.5
    dt = 1.0 / fps
    hold0, hold1 = int(0.3 * fps), int(2.2 * fps)
    n = int(round(dur * fps))
    u = ease(np.linspace(0, 1, n), 2.0)
    x = np.r_[np.zeros(hold0), dist * u, np.full(hold1, dist)]
    T = len(x)
    body = np.stack([x, np.ones(T)], 1)
    acc = np.gradient(np.gradient(x, dt), dt)
    omega = 2 * np.pi * 1.2
    zeta = 0.0 if mode == "undamped" else damping
    kappa = 0.08 * gain
    delta = np.zeros(T)
    if mode != "rigid":
        d, w = 0.0, 0.0
        sub = 10
        for t in range(T):
            for _ in range(sub):
                a = -omega ** 2 * d - 2 * zeta * omega * w + kappa * acc[t] * omega ** 2 / 9.81
                w += a * dt / sub
                d += w * dt / sub
            delta[t] = d
        if mode == "reversed":
            delta = -delta
    rest = np.radians(200.0)
    chain = np.zeros((T, n_points, 2))
    for i in range(n_points):
        frac = i / (n_points - 1)
        ang = rest - delta * frac              # bend grows towards the tip
        # integrate along the chain
        if i == 0:
            chain[:, 0] = body
        else:
            seg = L / (n_points - 1)
            chain[:, i] = chain[:, i - 1] + seg * np.stack([np.cos(ang), np.sin(ang)], 1)
    meta = {"scene": "tail_swing", "mode": mode, "damping": damping, "gain": gain, "seed": seed}
    return Animation(body, fps, chain=chain, meta=meta)
