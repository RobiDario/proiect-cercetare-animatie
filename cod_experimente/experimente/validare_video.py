"""E7: validarea extragerii traiectoriei din video.

Înainte de a aplica metricile pe filme, trebuie verificat că lanțul
video -> urmărire (CSRT) -> compensarea mișcării camerei -> metrici dă
aceleași verdicte ca traiectoria exactă. Pentru asta se randează video-uri
sintetice cu aceleași animații ca în E1 (anticipare, slow in/out, arcuri),
peste un fundal texturat, cu o cameră care se deplasează și face zoom.
Traiectoria exactă e cunoscută, deci se poate compara:

  * verdictul pe traiectoria exactă (ca în E1);
  * verdictul pe traiectoria extrasă din video, cu și fără compensarea camerei.

Rulare:   python experimente/validare_video.py
Rezultate: rezultate/E7_validare_video.csv, rezultate/E7_rezumat.csv
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experimente"))

from metrici_animatie import metrics as M  # noqa: E402
from metrici_animatie.video import track_clip  # noqa: E402
from ruleaza_experimente import DESIGN  # noqa: E402

FPS = 24
W, H = 640, 360
PX = 70.0                  # pixeli pe unitate, la zoom 1
SEEDS = (0, 1, 2)


def texture(seed: int, size=(1600, 3200)) -> np.ndarray:
    """Fundal cu detalii (pete și linii), ca să existe puncte de urmărit."""
    rng = np.random.default_rng(seed + 100)
    img = cv2.GaussianBlur(rng.integers(90, 200, (*size, 3)).astype(np.uint8), (0, 0), 6)
    for _ in range(400):
        c = tuple(int(v) for v in rng.integers(40, 230, 3))
        x, y = int(rng.integers(0, size[1])), int(rng.integers(0, size[0]))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), c, -1)
        else:
            cv2.line(img, (x, y), (x + int(rng.integers(-80, 80)), y + int(rng.integers(-80, 80))), c, 3)
    return img


def render(anim, scene: str, seed: int, path: str, camera: bool):
    """Scrie video-ul și întoarce dreptunghiul personajului în primul cadru."""
    bg = texture(seed)
    Hs, Ws = bg.shape[:2]
    p = anim.pos
    # poziția în scenă (pixeli): centrată în textură
    origin = np.array([Ws / 2 - PX * p[:, 0].mean(), Hs / 2 + PX * p[:, 1].mean()])
    scene_px = np.stack([origin[0] + PX * p[:, 0], origin[1] - PX * p[:, 1]], 1)
    T = len(p)
    tt = np.linspace(0, 1, T)
    if camera:   # camera urmărește aproximativ personajul, cu întârziere, și face zoom
        follow = np.cumsum(scene_px - scene_px[0], axis=0) / np.arange(1, T + 1)[:, None]
        cam = scene_px[0] + 0.6 * follow + np.stack([40 * np.sin(2 * np.pi * tt), 15 * tt], 1)
        zoom = 1.0 + 0.15 * tt
    else:
        cam = np.repeat(scene_px.mean(0, keepdims=True), T, 0)
        zoom = np.ones(T)
    if scene == "jump":
        rx, ry = 0.32 * PX, 0.42 * PX
    else:
        rx = ry = 0.35 * PX
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    box0 = None
    for t in range(T):
        img = bg.copy()
        c = tuple(int(round(v)) for v in scene_px[t])
        cv2.ellipse(img, c, (int(rx), int(ry)), 0, 0, 360, (65, 69, 214), -1, cv2.LINE_AA)
        cv2.ellipse(img, c, (int(rx), int(ry)), 0, 0, 360, (30, 30, 30), 2, cv2.LINE_AA)
        Z = zoom[t]
        A = np.array([[Z, 0, W / 2 - Z * cam[t, 0]], [0, Z, H / 2 - Z * cam[t, 1]]])
        frame = cv2.warpAffine(img, A, (W, H), flags=cv2.INTER_LINEAR)
        if t == 0:
            sx, sy = A @ np.array([*scene_px[0], 1.0])
            box0 = (sx - Z * rx - 3, sy - Z * ry - 3, 2 * Z * rx + 6, 2 * Z * ry + 6)
        vw.write(frame)
    vw.release()
    return box0, T


def main() -> None:
    out = ROOT / "rezultate"
    out.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for pr, label, fn, kw in DESIGN:
            if pr not in ("ant", "sio", "arc"):
                continue
            for seed in SEEDS:
                anim = fn(fps=FPS, seed=seed, **kw)
                scene = anim.meta["scene"]
                exact = M.PRINCIPLES[pr](anim).verdict
                for camera in (False, True):
                    path = f"{tmp}/v.mp4"
                    box0, T = render(anim, scene, seed, path, camera)
                    for comp in ((False, True) if camera else (True,)):
                        tr = track_clip(path, 0.0, (T - 1) / FPS, init_box=box0, compensate_camera=comp)
                        from metrici_animatie.animation import Animation
                        est = M.PRINCIPLES[pr](Animation(tr.pos, tr.fps)).verdict
                        rows.append({"principiu": pr, "asteptat": label, "parametri": str(kw),
                                     "seed": seed, "camera_mobila": camera, "compensare": comp,
                                     "verdict_exact": exact, "verdict_video": est,
                                     "cadre_pierdute": int((~tr.ok).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "E7_validare_video.csv", index=False)
    df["corect"] = df.verdict_video == df.asteptat
    df["acord_cu_exact"] = df.verdict_video == df.verdict_exact
    summ = df.groupby(["camera_mobila", "compensare", "principiu"]).agg(
        n=("corect", "size"), acuratete=("corect", "mean"), acord_cu_exact=("acord_cu_exact", "mean"))
    summ.to_csv(out / "E7_rezumat.csv")
    print(summ.round(3))


if __name__ == "__main__":
    main()
