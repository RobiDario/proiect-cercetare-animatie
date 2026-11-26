"""Studiul de caz pe date inițiale: experimentele E1, E2 și E5.

E1  validarea metricilor: acuratețea verdictelor și AUC, la 4 niveluri de zgomot
E2  comparația cu metrici existente (jerk, scoruri în stilul AnimationBench), AUC
    cu interval de încredere bootstrap de 95%
E5  evaluarea metodelor lui Chenney et al. (2002) și Wang et al. (2006)

Rulare:   python experimente/ruleaza_experimente.py
Rezultate: rezultate/*.csv, rezultate/figuri/*.png, date/stimuli.jsonl.gz
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrici_animatie import generator as gen  # noqa: E402
from metrici_animatie import metrics as M  # noqa: E402
from metrici_animatie import baselines as B  # noqa: E402
from metrici_animatie import methods as ME  # noqa: E402
from metrici_animatie.animation import Animation  # noqa: E402

FPS = [24, 30, 60]
NOISE = [0.0, 0.005, 0.01, 0.02]
SEEDS = 6
N_BOOT = 2000

# ------------------------------------------------- planul de stimuli (Tabelul 4)
DESIGN = []
for d in (0.1, 0.2, 0.3, 0.45):
    DESIGN.append(("ss", "correct", gen.bouncing_ball, dict(deform=d)))
DESIGN.append(("ss", "absent", gen.bouncing_ball, dict(deform=0.0)))
for d in (0.7, 0.85):
    DESIGN.append(("ss", "exaggerated", gen.bouncing_ball, dict(deform=d)))
for v in (0.2, 0.4):
    DESIGN.append(("ss", "wrong", gen.bouncing_ball, dict(deform=0.25, volume_error=v)))
for a in (45, 90):
    DESIGN.append(("ss", "wrong", gen.bouncing_ball, dict(deform=0.25, axis_offset_deg=a)))
for a in (0.08, 0.15, 0.25):
    DESIGN.append(("ant", "correct", gen.jump, dict(anticipation=a)))
DESIGN.append(("ant", "absent", gen.jump, dict(anticipation=0.0)))
for a in (0.8, 1.2):
    DESIGN.append(("ant", "exaggerated", gen.jump, dict(anticipation=a)))
for a, d in ((0.15, 180), (0.15, 90), (0.25, 120)):
    DESIGN.append(("ant", "wrong", gen.jump, dict(anticipation=a, direction_deg=d)))
for k in (1.5, 2, 3, 5):
    DESIGN.append(("sio", "correct", gen.keyed_move, dict(k=k)))
DESIGN.append(("sio", "absent", gen.keyed_move, dict(k=1)))
for k in (1.5, 2):
    DESIGN.append(("sio", "wrong", gen.keyed_move, dict(k=k, mode="reversed")))
for z in (0.2, 0.3, 0.4):
    DESIGN.append(("ft", "correct", gen.tail_swing, dict(mode="damped", damping=z)))
DESIGN.append(("ft", "absent", gen.tail_swing, dict(mode="rigid")))
DESIGN.append(("ft", "exaggerated", gen.tail_swing, dict(mode="damped", damping=0.15, gain=6)))
DESIGN.append(("ft", "wrong", gen.tail_swing, dict(mode="undamped")))
DESIGN.append(("ft", "wrong", gen.tail_swing, dict(mode="reversed", damping=0.25)))
for h in (0.1, 0.2, 0.35):
    DESIGN.append(("arc", "correct", gen.keyed_move, dict(k=2, arc=h)))
DESIGN.append(("arc", "absent", gen.keyed_move, dict(k=2, arc=0.0)))
for h in (0.7, 0.9):
    DESIGN.append(("arc", "exaggerated", gen.keyed_move, dict(k=2, arc=h)))
for z in (0.04, 0.06):
    DESIGN.append(("arc", "wrong", gen.keyed_move, dict(k=2, arc=0.15, zigzag=z)))


def add_noise(anim: Animation, level: float, rng) -> Animation:
    """Zgomot gaussian proporțional cu dimensiunea mișcării (secțiunea 1.2.2)."""
    if level == 0:
        return anim
    ext = np.linalg.norm(np.ptp(anim.pos, axis=0)) + 1e-9
    pos = anim.pos + rng.normal(0, level * ext, anim.pos.shape)
    s_par = anim.s_par * (1 + rng.normal(0, level, anim.n_frames))
    s_perp = anim.s_perp * (1 + rng.normal(0, level, anim.n_frames))
    chain = None if anim.chain is None else anim.chain + rng.normal(0, level * ext, anim.chain.shape)
    return Animation(pos, anim.fps, anim.theta + rng.normal(0, level, anim.n_frames),
                     s_par, s_perp, chain, dict(anim.meta, noise=level))


def auc(pos, neg) -> float:
    """AUC = P(scor greșit > scor corect) + 0,5 P(egal)  (formula 13)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def auc_ci(pos, neg, rng, n=N_BOOT):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    vals = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    out = ROOT / "rezultate"
    (out / "figuri").mkdir(parents=True, exist_ok=True)
    (ROOT / "date").mkdir(exist_ok=True)
    rng = np.random.default_rng(12345)
    boot = np.random.default_rng(2026)

    # ---------------------------------------------------------- E1 + E2: evaluări
    rows, stimuli = [], []
    for pr, label, fn, kw in DESIGN:
        for sd in range(SEEDS):
            anim = fn(fps=FPS[sd % 3], seed=sd, **kw)
            stimuli.append({"principle": pr, "label": label, "params": kw, "seed": sd,
                            "animation": anim.to_dict()})
            for nl in NOISE:
                a = add_noise(anim, nl, rng)
                r = M.PRINCIPLES[pr](a)
                row = {"principle": pr, "label": label, "params": json.dumps(kw), "seed": sd,
                       "fps": anim.fps, "noise": nl, "verdict": r.verdict, "problem": r.problem,
                       "jerk": B.jerk(a)}
                if pr == "ss":
                    row["ab_ss"] = B.ab_squash_stretch(a)
                if pr == "sio":
                    row["ab_sio"] = B.ab_slow_in_out(a)
                row.update({f"v_{k}": v for k, v in r.values.items()})
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "evaluari.csv", index=False, na_rep="")
    with gzip.open(ROOT / "date" / "stimuli.jsonl.gz", "wt") as f:
        for s in stimuli:
            f.write(json.dumps(s) + "\n")

    # E1: acuratețe și confuzie
    df["hit"] = df.verdict == df.label
    acc = df.groupby(["principle", "noise"])["hit"].mean().unstack("noise")
    acc.to_csv(out / "E1_acuratete.csv")
    d0 = df[df.noise == 0]
    pd.crosstab([d0.principle, d0.label], d0.verdict).to_csv(out / "E1_confuzie_fara_zgomot.csv")
    d1 = df[df.noise == 0.01]
    pd.crosstab([d1.principle, d1.label], d1.verdict).to_csv(out / "E1_confuzie_zgomot_1.csv")

    # E2: AUC cu interval de încredere
    auc_rows = []
    for (pr, nl), g in df.groupby(["principle", "noise"]):
        c = g[g.label == "correct"]
        groups = [("toate erorile", g[g.label == "wrong"])]
        if pr == "ss":
            groups += [("volum", g[(g.label == "wrong") & g.params.str.contains("volume_error")]),
                       ("axa", g[(g.label == "wrong") & g.params.str.contains("axis_offset")])]
        for name, w in groups:
            methods = [("metricile propuse", w.problem, c.problem), ("jerk", w.jerk, c.jerk)]
            if pr == "ss":
                methods.append(("AnimationBench", -w.ab_ss, -c.ab_ss))
            if pr == "sio":
                methods.append(("AnimationBench", -w.ab_sio, -c.ab_sio))
            for mname, pw, pc in methods:
                lo, hi = auc_ci(pw, pc, boot)
                auc_rows.append({"principle": pr, "noise": nl, "errors": name, "method": mname,
                                 "auc": auc(pw, pc), "ci_low": lo, "ci_high": hi,
                                 "n_wrong": len(w), "n_correct": len(c)})
    aucdf = pd.DataFrame(auc_rows)
    aucdf.to_csv(out / "E2_auc.csv", index=False)

    # ----------------------------------------------------------------------- E5
    e5 = []
    for A in (0, 0.5, 1, 2, 4, 8, 16, 32):
        for scene, base in (("deplasare liniara", gen.keyed_move(k=1, seed=0)),
                            ("saritura fara anticipare", gen.jump(anticipation=0.0, seed=0))):
            f = ME.cartoon_filter(base, amplitude=A)
            ra, rs = M.anticipation(f), M.slow_in_out(f)
            e5.append({"method": "Wang (filtru cartoon)", "scene": scene, "param": A,
                       "ant_verdict": ra.verdict, "ant_beta": ra.values.get("back_ratio", 0.0),
                       "ant_phi_deg": ra.values.get("angle_deg", 0.0),
                       "sio_verdict": rs.verdict, "sio_E": rs.values.get("ease_index", np.nan)})
    for s_max in (1.2, 1.5, 2.0):
        for k in (0.0, 0.1, 0.3, 1.0, 3.0):
            f = ME.chenney_stretch(gen.bouncing_ball(deform=0.0, seed=0), k=k, s_max=s_max)
            r = M.squash_stretch(f)
            e5.append({"method": "Chenney (alungire)", "scene": f"minge, s_max={s_max}", "param": k,
                       "ss_verdict": r.verdict, "ss_A": r.values["amplitude"],
                       "ss_EV": r.values["volume_error"], "ss_Ealpha_deg": r.values["align_deg"],
                       "ss_spearman": r.values["speed_coupling"]})
    e5 = pd.DataFrame(e5)
    e5.to_csv(out / "E5_metode_existente.csv", index=False)

    figures(df, aucdf, e5, out / "figuri")
    print("E1 acuratete:\n", acc.round(3).to_string())
    print("\nE2 AUC:\n", aucdf.round(3).to_string())
    print("\nE5:\n", e5.round(3).to_string())


def figures(df, aucdf, e5, figdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    names = {"ss": "Squash and stretch", "ant": "Anticipare", "sio": "Slow in / slow out",
             "ft": "Follow-through", "arc": "Arcuri"}

    # Figura 1: acuratețea în funcție de zgomot
    acc = df.groupby(["principle", "noise"])["hit"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for (pr, lab), mk in zip(names.items(), "osD^v"):
        g = acc[acc.principle == pr]
        ax.plot(100 * g.noise, 100 * g.hit, marker=mk, label=lab, lw=1.5)
    ax.set_xlabel("zgomot (% din dimensiunea mișcării)")
    ax.set_ylabel("verdicte corecte (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks([100 * n for n in NOISE])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(figdir / "fig1_acuratete_zgomot.png", dpi=160); plt.close(fig)

    # Figura 2: AUC la zgomot 1%, metricile propuse vs. comparații
    sub = aucdf[(aucdf.noise == 0.01) & (aucdf.errors != "toate erorile") | (aucdf.noise == 0.01) & (aucdf.principle != "ss")]
    sub = sub[(sub.errors != "toate erorile") | (sub.principle != "ss")]
    labels = []
    for pr in ["ss", "ant", "sio", "ft", "arc"]:
        for e in (["volum", "axa"] if pr == "ss" else ["toate erorile"]):
            labels.append((pr, e))
    meths = ["metricile propuse", "jerk", "AnimationBench"]
    colors = {"metricile propuse": "#1f3b73", "jerk": "#9a9a9a", "AnimationBench": "#d08c2a"}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    w = 0.26
    for i, m in enumerate(meths):
        xs, ys, lo, hi = [], [], [], []
        for j, (pr, e) in enumerate(labels):
            r = sub[(sub.principle == pr) & (sub.errors == e) & (sub.method == m)]
            if len(r):
                xs.append(j + (i - 1) * w); ys.append(r.auc.iloc[0])
                lo.append(r.auc.iloc[0] - r.ci_low.iloc[0]); hi.append(r.ci_high.iloc[0] - r.auc.iloc[0])
        ax.bar(xs, ys, w, color=colors[m], label=m, yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8})
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.text(len(labels) - 0.5, 0.52, "la întâmplare", fontsize=7, ha="right")
    ax.set_xticks(range(len(labels)),
                  ["S&S\nvolum", "S&S\naxă", "Antici-\npare", "Slow in /\nslow out", "Follow-\nthrough", "Arcuri"],
                  fontsize=8)
    ax.set_ylabel("AUC (zgomot 1%)")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout(); fig.savefig(figdir / "fig2_auc_comparatie.png", dpi=160); plt.close(fig)

    # Figura 3: exemplu – minge cu volum nepăstrat
    bad = gen.bouncing_ball(deform=0.25, volume_error=0.2, seed=1)
    r = M.squash_stretch(bad)
    flagged = set(r.flagged)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    p = bad.pos
    a1.plot(p[:, 0], p[:, 1], color="0.6", lw=1)
    br = 0.035 * max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))
    for t in range(0, bad.n_frames, max(1, bad.n_frames // 30)):
        hl = t in flagged
        a1.add_patch(Ellipse(p[t], 2 * br * bad.s_par[t], 2 * br * bad.s_perp[t], angle=np.degrees(bad.theta[t]),
                             facecolor="#bbbbbb" if hl else "none", edgecolor="k" if hl else "#1f3b73",
                             lw=1.2 if hl else 0.8))
    a1.set_aspect("equal"); a1.set_xlabel("x"); a1.set_ylabel("y")
    a1.set_title("Traiectoria (gri = cadre în care aria se abate cu peste 10%)", fontsize=10)
    t = np.arange(bad.n_frames)
    a2.plot(t, bad.area_ratio(), color="#1f3b73", lw=1.2, label="aria / aria inițială")
    a2.plot(t, bad.speed() / bad.speed().max(), color="0.5", ls="--", lw=1, label="viteza (normalizată)")
    for i in flagged:
        a2.axvspan(i - 0.5, i + 0.5, color="#cccccc", lw=0)
    a2.axhline(1.10, color="k", lw=0.7, ls=":")
    a2.set_xlabel("cadru"); a2.set_title("Evoluția pe cadre", fontsize=10)
    a2.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout(); fig.savefig(figdir / "fig3_exemplu_volum.png", dpi=160); plt.close(fig)

    # Figura 4: filtrul lui Wang – anticiparea în funcție de A
    w5 = e5[e5.method.str.startswith("Wang")]
    amps = sorted(w5.param.unique())
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhspan(100 * M.THRESHOLDS["ant_presence"], 100 * M.THRESHOLDS["ant_exaggerated"],
               color="#e3e3e3", label="zona „corect”")
    for scene, mk in (("deplasare liniara", "o"), ("saritura fara anticipare", "s")):
        g = w5[w5.scene == scene].sort_values("param")
        ax.plot(range(len(amps)), 100 * g.ant_beta, marker=mk,
                label=scene.replace("liniara", "liniară").replace("saritura fara", "săritură fără"))
    ax.set_xticks(range(len(amps)), [f"{a:g}" for a in amps])
    ax.set_xlabel("amplitudinea A a filtrului (Wang et al.)")
    ax.set_ylabel("β – anticipare (% din acțiune)")
    ax.legend(fontsize=8, frameon=False, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(figdir / "fig4_wang_anticipare.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
