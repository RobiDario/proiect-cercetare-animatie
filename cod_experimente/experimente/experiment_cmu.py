"""E6: metricile aplicate pe date reale - CMU Motion Capture Database.

Mișcări umane reale, înregistrate cu motion capture (120 fps), în conversia
BVH a lui B. Hahne. Se analizează trei principii care au sens pentru un
schelet rigid: anticiparea (sărituri), slow in / slow out și arcurile
(mișcările mâinii între două poze). Squash & stretch și follow-through nu
se pot măsura pe un schelet rigid.

Pentru fiecare mișcare reală se evaluează:
  * varianta naturală (așa cum a fost înregistrată);
  * variante modificate controlat, în care principiul e eliminat sau
    stricat (de ex. săritura fără ghemuire, mâna mișcată cu viteză
    constantă, traiectoria îndreptată). Verdictul așteptat pentru acestea
    e cunoscut, deci se poate măsura acuratețea pe date reale.

Rulare:   python experimente/experiment_cmu.py
Date:     se descarcă automat în date/cmu_bvh/ (aprox. 25 MB)
Rezultate: rezultate/E6_*.csv, rezultate/figuri/fig5_*.png, fig6_*.png
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrici_animatie import metrics as M  # noqa: E402
from metrici_animatie import mocap  # noqa: E402
from metrici_animatie.animation import Animation  # noqa: E402
from metrici_animatie.generator import ease  # noqa: E402

FPS = 30
MIRROR = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data"
DATA = ROOT / "date" / "cmu_bvh"

# înregistrările folosite (cod CMU: descrierea din indexul bazei de date)
JUMPS = {
    "13_11": "forward jump", "13_13": "forward jump", "13_19": "forward jump",
    "13_32": "forward jump", "13_39": "jump", "13_40": "jump", "13_41": "jump",
    "13_42": "jump", "16_01": "jump", "16_02": "jump", "16_05": "forward jump",
    "16_06": "forward jump", "16_07": "forward jump", "16_09": "forward jump",
    "16_10": "forward jump", "49_02": "jump up and down, hop on one foot",
}
ARMS = {
    "13_26": "direct traffic, wave", "13_27": "direct traffic, wave, point",
    "13_28": "direct traffic, wave, point", "14_24": "direct traffic, wave, point",
    "14_25": "direct traffic, wave, point", "14_26": "direct traffic, wave, point",
    "15_06": "lean forward, reach for", "15_07": "lean forward, tiptoe, reach for",
    "02_05": "punch/strike",
}


def fetch(code: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{code}.bvh"
    if not path.exists():
        subj = f"{int(code.split('_')[0]):03d}"
        urllib.request.urlretrieve(f"{MIRROR}/{subj}/{code}.bvh", path)
    return path


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ================================================================== sărituri
def jump_windows(hips: np.ndarray):
    """Găsește săriturile (vârfurile înălțimii șoldului) și întoarce, pentru
    fiecare, (start, ghemuire_început, ghemuire_jos, apex, sfârșit) în cadre."""
    y = savgol_filter(hips[:, 1], 9, 3)
    stand = np.median(y)
    peaks, _ = find_peaks(y, height=stand * 1.12, distance=int(0.8 * FPS),
                          prominence=stand * 0.12)
    out = []
    for a in peaks:
        lo = max(0, a - int(0.8 * FPS))
        t0 = lo + int(np.argmin(y[lo:a]))                   # fundul ghemuirii
        lo2 = max(0, t0 - int(0.8 * FPS))
        ts = lo2 + int(np.argmax(y[lo2:t0 + 1]))            # începutul ghemuirii
        s = max(0, min(ts - int(0.2 * FPS), a - int(1.3 * FPS)))
        e = min(len(y) - 1, a + int(0.7 * FPS))
        if t0 - ts >= 3 and s <= ts:
            out.append((s, ts, t0, a, e))
    return out


def jump_variants(p: np.ndarray, ts: int, t0: int, a: int):
    """Varianta naturală și variantele modificate ale unei sărituri (2D)."""
    nat = p.copy()
    no_ant = p.copy()
    no_ant[:t0] = p[t0]                                     # pornește direct din ghemuit
    # ghemuire exagerată: adâncimea devine egală cu înălțimea săriturii
    # (în E1, anticiparea exagerată are 0,8-1,2 din săritură)
    rise = p[a, 1] - p[t0, 1]
    depth = p[ts, 1] - p[t0, 1]
    delta = np.array([0.0, -max(rise - depth, 0.0)])
    i = np.arange(len(p))
    w = np.where(i <= t0, smoothstep((i - ts) / max(t0 - ts, 1)),
                 1 - smoothstep((i - t0) / max(a - t0, 1)))
    w[i < ts] = 0
    w[i > a] = 0
    exa = p + w[:, None] * delta
    return {"natural": (nat, None), "fara_anticipare": (no_ant, "absent"),
            "anticipare_exagerata": (exa, "exaggerated")}


# ============================================================ mișcările mâinii
def arm_segments(hand: np.ndarray, hips: np.ndarray):
    """Mișcări ale mâinii între două poze de repaus: segmente între pauze,
    de 0,3-2,5 s, suficient de lungi și fără oscilații (fluturat)."""
    q = savgol_filter(hand, 9, 3, axis=0)
    sp = np.linalg.norm(np.gradient(q, 1 / FPS, axis=0), axis=1)
    thr = 0.12 * np.percentile(sp, 95)
    moving = sp > thr
    scale = np.median(hips[:, 1])                           # înălțimea șoldului
    segs, start = [], None
    for t, m in enumerate(moving):
        if m and start is None:
            start = t
        if (not m or t == len(moving) - 1) and start is not None:
            a, b = start, t
            start = None
            dur = (b - a) / FPS
            chord = np.linalg.norm(q[b] - q[a])
            length = np.sum(np.linalg.norm(np.diff(q[a:b + 1], axis=0), axis=1))
            hold_before = a >= int(0.3 * FPS) and not moving[a - int(0.2 * FPS):a].any()
            hold_after = b + int(0.2 * FPS) < len(moving) and not moving[b:b + int(0.2 * FPS)].any()
            if (0.3 <= dur <= 2.5 and chord >= 0.25 * scale and length / chord <= 1.5
                    and hold_before and hold_after):
                segs.append((a, b))
    return segs


def retime(p: np.ndarray, i0: int, i1: int, prog):
    """Păstrează drumul dintre cadrele i0 și i1, dar schimbă viteza: progresul
    pe lungimea drumului devine prog(tau), tau = timpul normalizat."""
    seg = p[i0:i1 + 1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    s = s / s[-1]
    tau = np.linspace(0, 1, len(seg))
    target = prog(tau)
    out = p.copy()
    out[i0:i1 + 1] = np.stack([np.interp(target, s, seg[:, d]) for d in range(2)], 1)
    return out


def reshape_path(p: np.ndarray, i0: int, i1: int, mode: str):
    """Modifică forma drumului, păstrând viteza de-a lungul coardei."""
    seg = p[i0:i1 + 1]
    c = seg[-1] - seg[0]
    cl = np.linalg.norm(c)
    d = c / cl
    n = np.array([-d[1], d[0]])
    u = (seg - seg[0]) @ d / cl
    off = (seg - seg[0]) @ n
    if mode == "drept":
        off = np.zeros_like(off)
    elif mode == "zigzag":
        off = off + 0.05 * cl * np.sin(6 * np.pi * np.clip(u, 0, 1))
    out = p.copy()
    out[i0:i1 + 1] = seg[0] + np.outer(u * cl, d) + np.outer(off, n)
    return out


def metric_segment(p: np.ndarray):
    """Mișcarea principală din fereastră, delimitată la fel ca în metrici
    (netezire 0,3 s, pauză = viteză sub 8% din maxim), ca modificarea să
    acopere exact mișcarea evaluată."""
    q = M._smooth(p, FPS, seconds=0.3)
    sp = np.linalg.norm(np.gradient(q, 1 / FPS, axis=0), axis=1)
    segs = M.motion_segments(sp, hold_rel=0.08, min_len=8, min_hold=max(3, int(0.1 * FPS)))
    if not segs:
        return 0, len(p) - 1
    return max(segs, key=lambda ab: np.linalg.norm(p[ab[1]] - p[ab[0]]))


def arm_variants(p: np.ndarray, i0: int, i1: int):
    return {
        "natural": (p.copy(), None),
        "viteza_constanta": (retime(p, i0, i1, lambda t: t), ("sio", "absent")),
        # easing inversat: rapid la poze, încet la mijloc (fără oprire la mijloc,
        # altfel mișcarea s-ar rupe în două mișcări separate)
        "easing_inversat": (retime(p, i0, i1, lambda t: 0.5 * t + 0.5 * ease(t, 2.0, "reversed")),
                            ("sio", "wrong")),
        "drum_drept": (reshape_path(p, i0, i1, "drept"), ("arc", "absent")),
        "drum_zigzag": (reshape_path(p, i0, i1, "zigzag"), ("arc", "wrong")),
    }


# ======================================================================= main
def main() -> None:
    out = ROOT / "rezultate"
    (out / "figuri").mkdir(parents=True, exist_ok=True)
    rows = []
    examples = {}

    # ---- sărituri: anticiparea, pe traiectoria șoldului
    for code, desc in JUMPS.items():
        P = mocap.load_joints(fetch(code), ["Hips"], FPS)
        hips = P["Hips"]
        for k, (s, ts, t0, a, e) in enumerate(jump_windows(hips)):
            # acțiunea principală a unei sărituri e desprinderea pe verticală,
            # deci se analizează componenta verticală a traiectoriei șoldului
            p2 = mocap.to_vertical_plane(hips[s:e + 1])
            p2[:, 0] = 0.0
            for var, (pv, expected) in jump_variants(p2, ts - s, t0 - s, a - s).items():
                r = M.anticipation(Animation(pv, FPS))
                rows.append({"set": "sarituri" if code != "49_02" else "sarituri_repetate",
                             "fisier": code, "descriere": desc, "miscare": k,
                             "principiu": "ant", "varianta": var, "asteptat": expected,
                             "verdict": r.verdict, "problema": r.problem,
                             "ant_raport_inapoi": r.values.get("back_ratio"),
                             "ant_unghi": r.values.get("angle_deg"),
                             "durata_ghemuire_s": (t0 - ts) / FPS})
                if code == "16_01" and k == 0:
                    examples[var] = pv

    # ---- mâna: slow in / slow out și arcuri
    for code, desc in ARMS.items():
        P = mocap.load_joints(fetch(code), ["Hips", "RightHand", "LeftHand"], FPS)
        for hand in ("RightHand", "LeftHand"):
            for k, (a, b) in enumerate(arm_segments(P[hand], P["Hips"])):
                s, e = a - int(0.3 * FPS), b + int(0.3 * FPS)
                p2 = mocap.to_best_plane(P[hand][s:e + 1])
                i0, i1 = metric_segment(p2)
                for var, (pv, exp) in arm_variants(p2, i0, i1).items():
                    anim = Animation(pv, FPS)
                    for pr in ("sio", "arc"):
                        if exp is not None and exp[0] != pr:
                            continue
                        r = M.PRINCIPLES[pr](anim)
                        rows.append({"set": "mana", "fisier": code, "descriere": desc,
                                     "miscare": f"{hand}-{k}", "principiu": pr, "varianta": var,
                                     "asteptat": None if exp is None else exp[1],
                                     "verdict": r.verdict, "problema": r.problem,
                                     "sio_index": r.values.get("ease_index"),
                                     "arc_inaltime": r.values.get("deviation"),
                                     "arc_wiggle": r.values.get("wiggle"),
                                     "durata_s": (b - a) / FPS})

    df = pd.DataFrame(rows)
    df.to_csv(out / "E6_cmu_evaluari.csv", index=False, na_rep="")

    # ---- rezumat 1: ce spun metricile despre mișcarea naturală
    nat = df[df.varianta == "natural"]
    dist = pd.crosstab([nat.set, nat.principiu], nat.verdict)
    dist["total"] = dist.sum(axis=1)
    dist.to_csv(out / "E6_cmu_naturale.csv")

    # ---- rezumat 2: acuratețea pe variantele modificate
    mod = df[df.varianta != "natural"].copy()
    mod["corect"] = mod.verdict == mod.asteptat
    acc = mod.groupby(["set", "principiu", "varianta"]).agg(n=("corect", "size"), acuratete=("corect", "mean"))
    acc.to_csv(out / "E6_cmu_acuratete.csv")

    # ---- statistici descriptive pentru varianta naturală
    desc = {
        "ant_raport_inapoi": nat[nat.set == "sarituri"].ant_raport_inapoi.describe(),
        "sio_index": nat[nat.principiu == "sio"].sio_index.describe(),
        "arc_inaltime": nat[nat.principiu == "arc"].arc_inaltime.describe(),
        "arc_wiggle": nat[nat.principiu == "arc"].arc_wiggle.describe(),
    }
    pd.DataFrame(desc).to_csv(out / "E6_cmu_statistici.csv")

    print("Mișcări analizate:", nat.groupby(["set", "principiu"]).size().to_dict())
    print("\nVerdicte pe mișcarea naturală:\n", dist)
    print("\nAcuratețe pe variantele modificate:\n", acc)
    print("\nStatistici (natural):\n", pd.DataFrame(desc).round(3))

    figures(df, examples, out / "figuri")


def figures(df, examples, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = M.THRESHOLDS
    nat = df[df.varianta == "natural"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    v = nat[nat.set == "sarituri"].ant_raport_inapoi
    ax[0].hist(v, bins=12, color="0.6", edgecolor="k")
    ax[0].axvline(th["ant_presence"], ls=":", c="k")
    ax[0].axvline(th["ant_exaggerated"], ls="--", c="k")
    ax[0].set_xlabel("anticipare: adâncime / săritură (β)")
    ax[0].set_ylabel("număr de mișcări")
    v = nat[nat.principiu == "sio"].sio_index
    ax[1].hist(v, bins=12, color="0.6", edgecolor="k")
    for x in (-th["sio_linear"], th["sio_linear"]):
        ax[1].axvline(x, ls="--", c="k")
    ax[1].set_xlabel("slow in/out: indicele E")
    v = nat[nat.principiu == "arc"].arc_inaltime
    ax[2].hist(v, bins=12, color="0.6", edgecolor="k")
    ax[2].axvline(th["arc_presence"], ls=":", c="k")
    ax[2].axvline(th["arc_exaggerated"], ls="--", c="k")
    ax[2].set_xlabel("arcuri: înălțimea h")
    from matplotlib.ticker import MaxNLocator
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_cmu_distributii.png", dpi=200)
    plt.close(fig)

    if examples:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        t = np.arange(len(examples["natural"])) / FPS
        styles = {"natural": ("k", "-", "naturală"), "fara_anticipare": ("0.5", "--", "fără anticipare"),
                  "anticipare_exagerata": ("0.3", ":", "anticipare exagerată")}
        for k, (c, ls, lab) in styles.items():
            ax.plot(t, examples[k][:, 1], c=c, ls=ls, label=lab)
        ax.set_xlabel("timp (s)")
        ax.set_ylabel("înălțimea șoldului (unități BVH)")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig6_cmu_saritura.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
