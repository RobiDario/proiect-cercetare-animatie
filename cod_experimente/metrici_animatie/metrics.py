"""Objective metrics for five principles of animation.

Every metric returns a :class:`PrincipleResult` with

* ``values``  - the raw measurements (dimensionless unless stated);
* ``verdict`` - one of ``correct``, ``absent``, ``exaggerated``, ``wrong``
                (or ``n/a`` when the principle cannot be evaluated);
* ``problem`` - a continuous score, >= 1 means "applied wrongly"; used to
                rank animations and to compute ROC curves;
* ``flagged`` - indices of the frames where a problem was found;
* ``message`` - a short human-readable explanation.

The thresholds below are *preliminary*: they were chosen from the
definitions of the principles (Lasseter 1987; Thomas & Johnston 1981) and
from generated examples, and are meant to be re-calibrated with the
detection thresholds measured in the perceptual study.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

from .animation import Animation

VERDICTS = ("correct", "absent", "exaggerated", "wrong")

# ----------------------------------------------------------------- thresholds
THRESHOLDS = {
    "ss_presence": 0.03,     # min deformation |s-1| for squash & stretch to exist
    "ss_volume": 0.10,       # max relative area change
    "ss_align_deg": 20.0,    # max angle between deformation axis and motion
    "ss_exaggerated": 0.60,  # max deformation before it is exaggerated
    "ant_presence": 0.02,    # min anticipation / main action ratio
    "ant_angle_deg": 45.0,   # max angle between anticipation and -direction
    "ant_exaggerated": 0.35,
    "sio_linear": 0.025,     # |easing index| below which the timing is linear
    "ft_presence": 0.05,     # min overshoot of the appendage (fraction of its length)
    "ft_exaggerated": 0.60,
    "ft_decay": 0.35,        # RMS residual / peak amplitude above which it never settles
    "arc_presence": 0.03,    # min deviation from the straight line (fraction of chord)
    "arc_exaggerated": 0.50,
    "arc_wiggle": 0.008,     # max RMS deviation from a smooth arc (fraction of chord)
}


@dataclass
class PrincipleResult:
    principle: str
    verdict: str
    problem: float
    values: Dict[str, float] = field(default_factory=dict)
    flagged: List[int] = field(default_factory=list)
    message: str = ""

    def as_row(self) -> dict:
        row = {"principle": self.principle, "verdict": self.verdict, "problem": self.problem}
        row.update({f"{self.principle}_{k}": v for k, v in self.values.items()})
        return row


# -------------------------------------------------------------------- helpers
def _smooth(x: np.ndarray, fps: float, light: bool = False, seconds: float = None) -> np.ndarray:
    """Savitzky-Golay smoothing, robust to tracking / capture noise."""
    T = len(x)
    seconds = seconds if seconds is not None else (0.1 if light else 0.2)
    win = int(round(fps * seconds)) | 1  # odd window
    win = max(5, min(win, T - (1 - T % 2)))
    if win < 5 or T < 7:
        return x
    return savgol_filter(x, win, 3, axis=0, mode="nearest")


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 1e-12)


def motion_segments(speed: np.ndarray, hold_rel: float = 0.05, min_len: int = 6, min_hold: int = 3):
    """Split a speed curve into segments of motion separated by holds.

    A hold is a run of at least ``min_hold`` frames slower than
    ``hold_rel`` x peak speed; shorter slow-downs stay inside the segment.
    """
    thr = hold_rel * speed.max() if speed.max() > 0 else 0
    moving = speed > thr
    # close short gaps (momentary slow-downs are not key poses)
    i, T = 0, len(moving)
    while i < T:
        if not moving[i]:
            j = i
            while j < T and not moving[j]:
                j += 1
            if 0 < i and j < T and j - i < min_hold:
                moving[i:j] = True
            i = j
        else:
            i += 1
    segs, start = [], None
    for i, m in enumerate(moving):
        if m and start is None:
            start = i
        if not m and start is not None:
            segs.append((max(0, start - 1), i))
            start = None
    if start is not None:
        segs.append((max(0, start - 1), len(speed) - 1))
    return [(a, b) for a, b in segs if b - a + 1 >= min_len]


def _ranges(idx) -> str:
    idx = sorted(set(int(i) for i in idx))
    if not idx:
        return ""
    out, a, b = [], idx[0], idx[0]
    for i in idx[1:]:
        if i == b + 1:
            b = i
        else:
            out.append(f"{a}-{b}" if a != b else f"{a}")
            a = b = i
    out.append(f"{a}-{b}" if a != b else f"{a}")
    return ", ".join(out)


def _strokes(vel: np.ndarray, speed: np.ndarray, rel: float = 0.05):
    """Split motion into strokes: runs of motion separated by holds, direction
    reversals or pauses (speed minima below half of the neighbouring peaks)."""
    moving = speed > rel * speed.max()
    cuts = set()
    T = len(speed)
    for t in range(1, T - 1):
        if moving[t] and moving[t - 1] and vel[t] @ vel[t - 1] < 0:
            cuts.add(t)
    runs, start = [], None
    for t in range(T):
        if moving[t] and start is None:
            start = t
        if (not moving[t] or t == T - 1) and start is not None:
            runs.append((start, t if moving[t] else t - 1))
            start = None
    for a, b in runs:
        for t in range(a + 1, b):
            if speed[t] <= speed[t - 1] and speed[t] <= speed[t + 1]:
                left, right = speed[a:t].max(), speed[t:b + 1].max()
                if speed[t] < 0.5 * min(left, right):
                    cuts.add(t)
    strokes = []
    for a, b in runs:
        pts = [a] + sorted(c for c in cuts if a < c <= b) + [b + 1]
        strokes += [(pts[i], pts[i + 1] - 1) for i in range(len(pts) - 1) if pts[i + 1] - 1 > pts[i]]
    return strokes or [(0, T - 1)]


# ===================================================== 1. squash and stretch
def squash_stretch(anim: Animation, th: dict = THRESHOLDS) -> PrincipleResult:
    pos = _smooth(anim.pos, anim.fps)
    vel = np.gradient(pos, anim.dt, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    acc = np.gradient(vel, anim.dt, axis=0)
    # light temporal smoothing of the log-scales makes the measure robust to
    # per-frame noise while keeping short contact squashes
    s_par = np.exp(_smooth(np.log(np.maximum(anim.s_par, 1e-6)), anim.fps, light=True))
    s_perp = np.exp(_smooth(np.log(np.maximum(anim.s_perp, 1e-6)), anim.fps, light=True))
    dev = np.abs(s_par - 1)
    amp = float(dev.max())
    deformed = dev > th["ss_presence"]
    if amp < th["ss_presence"]:
        return PrincipleResult("ss", "absent", 0.0, {"amplitude": amp, "volume_error": 0.0,
                               "align_deg": 0.0, "speed_coupling": 0.0},
                               message="No squash and stretch: the shape never deforms.")

    area_err = np.abs(s_par * s_perp - 1)
    vol_err = float(area_err[deformed].max())

    # reference direction: stretch follows the motion (velocity), squash follows
    # the force that causes it (acceleration, e.g. the contact impulse)
    vmin = 0.05 * speed.max()
    ref = _unit(vel)
    squash = s_par < 1
    ref[squash] = _unit(acc)[squash]
    still = (speed <= vmin) & ~squash
    ref[still] = np.array([0.0, 1.0])
    axis = anim.axis()
    cosang = np.abs(np.sum(axis * ref, axis=1)).clip(0, 1)
    ang = np.degrees(np.arccos(cosang))
    aniso = np.abs(s_par - s_perp)
    w = np.where(aniso > th["ss_presence"], aniso, 0.0)
    align = float(np.sum(w * ang) / np.sum(w)) if w.sum() > 0 else 0.0

    air = deformed & (speed > vmin)
    coupling = 0.0
    if air.sum() > 5 and np.std(s_par[air]) > 1e-9:
        coupling = float(spearmanr(s_par[air] - 1, speed[air])[0])

    problem = max(vol_err / th["ss_volume"], align / th["ss_align_deg"])
    flagged = np.where((area_err > th["ss_volume"]) |
                       ((ang > th["ss_align_deg"]) & (aniso > th["ss_presence"])))[0]
    vals = {"amplitude": amp, "volume_error": vol_err, "align_deg": align,
            "speed_coupling": coupling}
    if vol_err > th["ss_volume"]:
        return PrincipleResult("ss", "wrong", problem, vals, flagged.tolist(),
                               f"Area changes by up to {100 * vol_err:.0f}% (frames {_ranges(flagged)}): "
                               "volume is not preserved.")
    if align > th["ss_align_deg"]:
        return PrincipleResult("ss", "wrong", problem, vals, flagged.tolist(),
                               f"Deformation axis is {align:.0f} deg away from the direction of motion "
                               f"(frames {_ranges(flagged)}).")
    if amp > th["ss_exaggerated"]:
        flagged = np.where(dev > th["ss_exaggerated"])[0]
        return PrincipleResult("ss", "exaggerated", problem, vals, flagged.tolist(),
                               f"Deformation reaches {100 * amp:.0f}% (frames {_ranges(flagged)}).")
    return PrincipleResult("ss", "correct", problem, vals,
                           message=f"Squash and stretch present ({100 * amp:.0f}%), volume kept "
                                   f"within {100 * vol_err:.0f}%, aligned with motion.")


# ============================================================ 2. anticipation
def anticipation(anim: Animation, window_s: float = 0.6, th: dict = THRESHOLDS) -> PrincipleResult:
    pos = _smooth(anim.pos, anim.fps, light=True)
    vel = np.gradient(pos, anim.dt, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    if speed.max() <= 1e-9:
        return PrincipleResult("ant", "n/a", 0.0, message="The object never moves.")
    # split the motion into strokes (runs of motion without direction
    # reversal); the main action is the stroke with the largest displacement
    strokes = _strokes(vel, speed)
    # main action = the first stroke that is (almost) as large as the largest one
    sizes = [np.linalg.norm(pos[b] - pos[a]) for a, b in strokes]
    t0, t1 = next(st for st, z in zip(strokes, sizes) if z >= 0.8 * max(sizes))
    d = pos[t1] - pos[t0]
    d = d / max(np.linalg.norm(d), 1e-12)
    main = float((pos[t1] - pos[t0]) @ d)
    ts = max(0, t0 - int(round(window_s * anim.fps)))
    if main <= 1e-9 or t0 - ts < 2:
        return PrincipleResult("ant", "absent", 0.0, {"ratio": 0.0, "back_ratio": 0.0, "angle_deg": 0.0},
                               message="No preparatory motion before the main action.")
    e = pos[ts:t0 + 1] - pos[ts]
    k = int(np.argmax(np.linalg.norm(e, axis=1)))
    emax = e[k]
    ratio = float(np.linalg.norm(emax) / main)
    back = float(max(0.0, -(e @ d).min()) / main)
    vals = {"ratio": ratio, "back_ratio": back, "angle_deg": 0.0, "onset_frame": float(t0)}
    if ratio < th["ant_presence"]:
        return PrincipleResult("ant", "absent", 0.0, vals,
                               message="No preparatory motion before the main action.")
    ang = float(np.degrees(np.arccos(np.clip(emax @ (-d) / np.linalg.norm(emax), -1, 1))))
    vals["angle_deg"] = ang
    problem = ang / th["ant_angle_deg"]
    window = list(range(ts, t0 + 1))
    if ang > th["ant_angle_deg"]:
        return PrincipleResult("ant", "wrong", problem, vals, window,
                               f"Preparatory motion goes {ang:.0f} deg away from the opposite of the "
                               f"action (frames {_ranges(window)}): anticipation in the wrong direction.")
    if back > th["ant_exaggerated"]:
        return PrincipleResult("ant", "exaggerated", problem, vals, window,
                               f"Anticipation is {100 * back:.0f}% of the main action (frames {_ranges(window)}).")
    return PrincipleResult("ant", "correct", problem, vals,
                           message=f"Anticipation present: {100 * back:.0f}% of the main action, "
                                   "opposite to it.")


# ====================================================== 3. slow in, slow out
def slow_in_out(anim: Animation, th: dict = THRESHOLDS) -> PrincipleResult:
    """Easing index from the progress curve of each move between two poses.

    Progress u(tau) in [0, 1] is the displacement along the move, tau in
    [0, 1] the normalised time between leaving the first pose (u = 2 %) and
    reaching the second (u = 98 %). With linear timing u = tau. The index

        E = mean_{tau in {0.1, 0.2}} [ (tau - u(tau)) + (u(1 - tau) - (1 - tau)) ] / 2

    is ~0 for linear timing, positive when the object eases out of and into
    the poses (slow in / slow out) and negative when it is fast at the poses
    and slow in the middle (reversed easing).
    """
    pos = _smooth(anim.pos, anim.fps, seconds=0.3)
    speed = np.linalg.norm(np.gradient(pos, anim.dt, axis=0), axis=1)
    segs = motion_segments(speed, hold_rel=0.08, min_len=8,
                           min_hold=max(3, int(0.1 * anim.fps)))
    if not segs:
        return PrincipleResult("sio", "n/a", 0.0, message="No motion between poses.")
    worst = None
    for a, b in segs:
        a0, b0 = max(0, a - 3), min(len(pos) - 1, b + 3)      # include the poses
        p = pos[a0:b0 + 1]
        c = p[-1] - p[0]
        cl = np.linalg.norm(c)
        if cl < 1e-9:
            continue
        u = (p - p[0]) @ c / cl ** 2
        i0 = int(np.argmax(u >= 0.02))
        i1 = len(u) - 1 - int(np.argmax(u[::-1] <= 0.98))
        if i1 - i0 < 4:
            continue
        tt = np.linspace(0, 1, i1 - i0 + 1)
        uu = (u[i0:i1 + 1] - 0.02) / 0.96
        vals_e = []
        for tau in (0.1, 0.2):
            vals_e.append(((tau - np.interp(tau, tt, uu)) + (np.interp(1 - tau, tt, uu) - (1 - tau))) / 2)
        E = float(np.mean(vals_e))
        if worst is None or E < worst[0]:
            worst = (E, a, b)
    if worst is None:
        return PrincipleResult("sio", "n/a", 0.0, message="No motion between poses.")
    E, a, b = worst
    vals = {"ease_index": E}
    seg = list(range(a, b + 1))
    problem = -E / th["sio_linear"]
    if E < -th["sio_linear"]:
        return PrincipleResult("sio", "wrong", problem, vals, seg,
                               f"The object leaves and reaches the poses fast and slows down in the middle "
                               f"(frames {_ranges(seg)}): easing is reversed.")
    if E < th["sio_linear"]:
        return PrincipleResult("sio", "absent", problem, vals, seg,
                               f"Constant speed up to the poses (frames {_ranges(seg)}): no slow in / slow out.")
    return PrincipleResult("sio", "correct", problem, vals,
                           message=f"Slow in / slow out present (easing index {E:.2f}).")


# ============================================================ 4. follow-through
def follow_through(anim: Animation, th: dict = THRESHOLDS) -> PrincipleResult:
    if anim.chain is None:
        return PrincipleResult("ft", "n/a", 0.0, message="No free appendage to evaluate.")
    parent = _smooth(anim.chain[:, 0], anim.fps, seconds=0.3)
    r = _smooth(anim.chain[:, -1] - anim.chain[:, 0], anim.fps, seconds=0.3)
    L = float(np.sum(np.linalg.norm(np.diff(anim.chain[0], axis=0), axis=1)))
    vp = np.gradient(parent, anim.dt, axis=0)
    sp = np.linalg.norm(vp, axis=1)
    moving = np.where(sp > 0.15 * sp.max())[0]
    if len(moving) == 0 or moving[-1] >= len(sp) - 5:
        return PrincipleResult("ft", "n/a", 0.0, message="The body never stops; follow-through not measurable.")
    ts = int(moving[-1]) + 1
    tail_len = len(r) - ts
    r_rest = r[-max(3, tail_len // 10):].mean(axis=0)
    dev = np.linalg.norm(r[ts:] - r_rest, axis=1) / L
    over = float(dev.max())
    vals = {"overshoot": over, "direction": 0.0, "residual": 0.0, "settle_s": 0.0}
    if over < th["ft_presence"]:
        return PrincipleResult("ft", "absent", 0.0, vals,
                               message="The appendage stops together with the body: no follow-through.")
    v_before = vp[max(0, ts - 5):ts].mean(axis=0)
    early = min(len(dev), int(0.5 * anim.fps))
    k = int(np.argmax(dev[:early]))
    direction = float(_unit(r[ts + k] - r_rest) @ _unit(v_before))
    q = int(0.75 * len(dev))
    residual = float(np.sqrt(np.mean(dev[q:] ** 2)) / over)
    below = np.where(dev >= 0.05)[0]
    settle = float((below[-1] + 1) / anim.fps) if len(below) else 0.0
    vals.update({"direction": direction, "residual": residual, "settle_s": settle})
    after = list(range(ts, len(r)))
    if direction < 0:
        return PrincipleResult("ft", "wrong", 1 + abs(direction), vals, after[:early],
                               f"After the body stops the appendage moves backwards (frames {_ranges(after[:early])}): "
                               "it leads instead of following through.")
    if residual > th["ft_decay"]:
        return PrincipleResult("ft", "wrong", residual / th["ft_decay"], vals, after[q:],
                               f"The appendage keeps oscillating (frames {_ranges(after[q:])}): the motion never settles.")
    if over > th["ft_exaggerated"]:
        return PrincipleResult("ft", "exaggerated", residual / th["ft_decay"], vals, after[:early],
                               f"Overshoot of {100 * over:.0f}% of the appendage length.")
    return PrincipleResult("ft", "correct", residual / th["ft_decay"], vals,
                           message=f"Follow-through present: overshoot {100 * over:.0f}%, settles in {settle:.2f} s.")


# ===================================================================== 5. arcs
def arcs(anim: Animation, th: dict = THRESHOLDS) -> PrincipleResult:
    """For each move between poses, the lateral offset from the straight line
    (chord) is fitted with a smooth low-order polynomial. Its height measures
    the arc; the RMS of what the smooth curve cannot explain measures zig-zag ('wiggle')."""
    pos = _smooth(anim.pos, anim.fps, seconds=0.3)
    speed = np.linalg.norm(np.gradient(pos, anim.dt, axis=0), axis=1)
    segs = motion_segments(speed, hold_rel=0.08, min_len=8,
                           min_hold=max(3, int(0.1 * anim.fps))) or [(0, len(pos) - 1)]
    worst = None
    for a, b in segs:
        p = pos[a:b + 1]
        c = p[-1] - p[0]
        cl = np.linalg.norm(c)
        if cl < 1e-9:
            continue
        u = (p - p[0]) @ (c / cl) / cl                   # position along the chord, 0..1
        n = np.array([-c[1], c[0]]) / cl
        off = (p - p[0]) @ n / cl                       # lateral offset, fraction of chord
        coef = np.polyfit(u, off, 4)          # smooth arc (low order); zig-zag stays in the residual
        fit = np.polyval(coef, u)
        h = float(np.abs(fit).max())
        wiggle = float(np.sqrt(np.mean((off - fit) ** 2)))
        item = (wiggle, h, a, b)
        if worst is None or wiggle > worst[0]:
            worst = item
    if worst is None:
        return PrincipleResult("arc", "n/a", 0.0, message="No motion.")
    wiggle, h, a, b = worst
    vals = {"deviation": h, "wiggle": wiggle}
    seg = list(range(a, b + 1))
    problem = wiggle / th["arc_wiggle"]
    if wiggle > th["arc_wiggle"]:
        return PrincipleResult("arc", "wrong", problem, vals, seg,
                               f"The path zig-zags around its arc (frames {_ranges(seg)}, "
                               f"wiggle {100 * wiggle:.1f}% of the distance).")
    if h < th["arc_presence"]:
        return PrincipleResult("arc", "absent", problem, vals, seg,
                               f"Straight-line motion (frames {_ranges(seg)}): no arc.")
    if h > th["arc_exaggerated"]:
        return PrincipleResult("arc", "exaggerated", problem, vals, seg,
                               f"The arc rises {100 * h:.0f}% of the distance travelled.")
    return PrincipleResult("arc", "correct", problem, vals,
                           message=f"Motion follows an arc ({100 * h:.0f}% of the distance).")


PRINCIPLES = {
    "ss": squash_stretch,
    "ant": anticipation,
    "sio": slow_in_out,
    "ft": follow_through,
    "arc": arcs,
}


def analyze(anim: Animation, principles: Optional[List[str]] = None) -> Dict[str, PrincipleResult]:
    """Run the selected (default: all) principle metrics on one animation."""
    names = principles or list(PRINCIPLES)
    return {n: PRINCIPLES[n](anim) for n in names}
