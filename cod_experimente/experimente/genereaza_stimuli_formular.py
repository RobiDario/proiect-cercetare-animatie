"""Stimulii pentru studiul perceptual (E3), în varianta cu formular online.

Generează 20 de animații scurte: 5 principii x 4 condiții (lipsă, corect,
exagerat, greșit). Fiecare animație e salvată ca GIF cu un cod neutru
(S01.gif ... S20.gif), în ordine amestecată, ca participanții să nu poată
ghici condiția după nume sau după poziția în formular.

Cheia (ce condiție are fiecare cod și ce verdict dau metricile) se scrie în
studiu_perceptual/cheie_stimuli.csv și NU se arată participanților.

Rulare:   python experimente/genereaza_stimuli_formular.py
Rezultat: studiu_perceptual/gif/S01.gif ... S20.gif, studiu_perceptual/cheie_stimuli.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrici_animatie import generator as gen  # noqa: E402
from metrici_animatie import metrics as M  # noqa: E402

FPS = 30
W, H = 480, 270          # dimensiunea GIF-ului
SS = 3                   # supraeșantionare pentru margini netede
ORDER_SEED = 7           # sămânța pentru ordinea amestecată

# (principiu, condiție, funcție, parametri) - câte o condiție din fiecare tip
PLAN = [
    ("ss", "absent", gen.bouncing_ball, dict(deform=0.0)),
    ("ss", "correct", gen.bouncing_ball, dict(deform=0.25)),
    ("ss", "exaggerated", gen.bouncing_ball, dict(deform=0.8)),
    ("ss", "wrong", gen.bouncing_ball, dict(deform=0.3, volume_error=0.4)),
    ("ant", "absent", gen.jump, dict(anticipation=0.0)),
    ("ant", "correct", gen.jump, dict(anticipation=0.15)),
    ("ant", "exaggerated", gen.jump, dict(anticipation=0.6)),
    ("ant", "wrong", gen.jump, dict(anticipation=0.2, direction_deg=180)),
    ("sio", "absent", gen.keyed_move, dict(k=1)),
    ("sio", "correct", gen.keyed_move, dict(k=2)),
    ("sio", "correct", gen.keyed_move, dict(k=4)),
    ("sio", "wrong", gen.keyed_move, dict(k=2, mode="reversed")),
    ("ft", "absent", gen.tail_swing, dict(mode="rigid")),
    ("ft", "correct", gen.tail_swing, dict(mode="damped", damping=0.3)),
    ("ft", "exaggerated", gen.tail_swing, dict(mode="damped", damping=0.15, gain=6)),
    ("ft", "wrong", gen.tail_swing, dict(mode="undamped")),
    ("arc", "absent", gen.keyed_move, dict(k=2, arc=0.0)),
    ("arc", "correct", gen.keyed_move, dict(k=2, arc=0.2)),
    ("arc", "exaggerated", gen.keyed_move, dict(k=2, arc=0.8)),
    ("arc", "wrong", gen.keyed_move, dict(k=2, arc=0.15, zigzag=0.05)),
]

BG = (245, 243, 238)
GROUND = (60, 60, 60)
OBJ = (214, 69, 65)
DARK = (35, 35, 35)


# ------------------------------------------------------------------ desenare
class Camera:
    """Transformă coordonatele scenei (metri, y în sus) în pixeli."""

    def __init__(self, xmin, xmax, ymin, ymax, margin=0.12):
        sx, sy = xmax - xmin, ymax - ymin
        xmin -= margin * sx; xmax += margin * sx
        ymin -= margin * sy; ymax += margin * sy
        self.k = min(W / (xmax - xmin), H / (ymax - ymin)) * SS
        self.cx = (xmin + xmax) / 2
        self.cy = (ymin + ymax) / 2

    def __call__(self, x, y):
        return (W * SS / 2 + (x - self.cx) * self.k, H * SS / 2 - (y - self.cy) * self.k)

    def len(self, d):
        return d * self.k


def ellipse_poly(c, a, b, theta, n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ca, sa = np.cos(theta), np.sin(theta)
    x = a * np.cos(t); y = b * np.sin(t)
    return [(c[0] + ca * xi - sa * yi, c[1] + sa * xi + ca * yi) for xi, yi in zip(x, y)]


def draw_frame(anim, t, cam, scene, ground_y):
    img = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(img)
    if ground_y is not None:
        gy = cam(0, ground_y)[1]
        d.line([(0, gy), (W * SS, gy)], fill=GROUND, width=2 * SS)
    x, y = anim.pos[t]
    if scene == "bouncing_ball":
        r = 0.5
        a, b = r * anim.s_par[t], r * anim.s_perp[t]
        # pe sol, elipsa e deformată pe verticală: o lipim de sol
        th = anim.theta[t]
        yy = y
        if abs(np.sin(th)) > 0.99 and anim.s_par[t] < 1:
            yy = ground_y + a
        c = cam(x, yy)
        d.polygon(ellipse_poly(c, cam.len(a), cam.len(b), -th), fill=OBJ, outline=DARK)
    elif scene == "jump":
        # personaj simplu: corp (elipsă) și ochi; poziția = centrul corpului.
        # În ghemuire picioarele rămân pe sol și corpul se turtește.
        half = 1.0
        bottom, top = y - half, y + half
        if bottom < ground_y:
            bottom, top = ground_y, y + half
        h = max(top - bottom, 0.2)
        w = 0.8 * np.sqrt(2 * half / h)        # aria rămâne aproximativ constantă
        p0, p1 = cam(x - w / 2, top), cam(x + w / 2, bottom)
        d.ellipse([p0[0], p0[1], p1[0], p1[1]], fill=OBJ, outline=DARK, width=SS)
        for dx in (-0.12, 0.12):
            e = cam(x + dx, top - 0.35)
            rr = cam.len(0.06)
            d.ellipse([e[0] - rr, e[1] - rr, e[0] + rr, e[1] + rr], fill=DARK)
    elif scene == "keyed_move":
        c = cam(x, y)
        rr = cam.len(0.35)
        d.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], fill=OBJ, outline=DARK, width=SS)
    elif scene == "tail_swing":
        pts = [cam(px, py) for px, py in anim.chain[t]]
        d.line(pts, fill=DARK, width=4 * SS, joint="curve")
        tip = pts[-1]; rr = 3 * SS
        d.ellipse([tip[0] - rr, tip[1] - rr, tip[0] + rr, tip[1] + rr], fill=DARK)
        c = cam(x, y)
        s = cam.len(0.4)
        d.rounded_rectangle([c[0] - s, c[1] - s, c[0] + s, c[1] + s], radius=SS * 6,
                            fill=OBJ, outline=DARK, width=SS)
    return img.resize((W, H), Image.LANCZOS)


def scene_bounds(anim, scene):
    p = anim.pos
    if scene == "tail_swing":
        p = np.vstack([p, anim.chain.reshape(-1, 2)])
        return p[:, 0].min() - 0.5, p[:, 0].max() + 0.5, p[:, 1].min() - 0.5, p[:, 1].max() + 0.5
    if scene == "bouncing_ball":
        return p[:, 0].min() - 0.6, p[:, 0].max() + 0.6, 0.0, p[:, 1].max() + 0.6
    if scene == "jump":
        return -2.5, 2.5, -0.1, p[:, 1].max() + 1.2
    return p[:, 0].min() - 0.4, p[:, 0].max() + 0.4, p[:, 1].min() - 0.4, p[:, 1].max() + 0.4


def save_gif(anim, path):
    scene = anim.meta["scene"]
    xmin, xmax, ymin, ymax = scene_bounds(anim, scene)
    if scene == "keyed_move":                  # aceeași încadrare pentru toate mișcările
        xmin, xmax, ymin, ymax = -0.5, 5.3, -1.0, 4.0
    cam = Camera(xmin, xmax, ymin, ymax)
    ground = {"bouncing_ball": 0.0, "jump": 0.0}.get(scene)
    frames = [draw_frame(anim, t, cam, scene, ground) for t in range(anim.n_frames)]
    frames += [frames[-1]] * int(0.5 * FPS)    # pauză înainte de reluare
    frames = [f.quantize(colors=64, dither=Image.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(round(1000 / FPS)), optimize=True, disposal=1)


def main() -> None:
    out = ROOT / "studiu_perceptual"
    (out / "gif").mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(ORDER_SEED).permutation(len(PLAN))
    rows = []
    for i, j in enumerate(order, start=1):
        pr, label, fn, kw = PLAN[j]
        anim = fn(fps=FPS, seed=0, **kw)
        code = f"S{i:02d}"
        save_gif(anim, out / "gif" / f"{code}.gif")
        r = M.PRINCIPLES[pr](anim)
        rows.append({"cod": code, "principiu": pr, "conditie": label, "parametri": json.dumps(kw),
                     "verdict_metrica": r.verdict, "problema": round(r.problem, 4),
                     "durata_s": round(anim.n_frames / FPS, 2)})
        print(code, pr, label, "->", r.verdict)
    pd.DataFrame(rows).to_csv(out / "cheie_stimuli.csv", index=False)


if __name__ == "__main__":
    main()
