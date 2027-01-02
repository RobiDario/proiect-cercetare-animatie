"""E3: analiza studiului perceptual (formularul Google Forms).

Intrare:
  * studiu_perceptual/raspunsuri.csv - exportul din Google Forms
    (Răspunsuri -> Descarcă răspunsurile .csv), salvat cu acest nume;
  * studiu_perceptual/cheie_stimuli.csv - condiția și verdictul metricii
    pentru fiecare animație (S01-S20, în ordinea din formular).

Analize:
  1. nota medie (1-5) pe condiție (lipsă / corect / exagerat / greșit);
     test Friedman pe participanți și comparații Wilcoxon „corect” vs.
     celelalte condiții, cu corecția Holm;
  2. acordul dintre eticheta aleasă de participanți și verdictul metricii
     (pe răspunsuri și pe eticheta majoritară a fiecărei animații), față de
     nivelul întâmplării (25%); kappa Cohen între metrică și majoritate;
  3. acordul participanților între ei (kappa Fleiss) și fidelitatea
     notelor medii (split-half, Spearman-Brown).

Rulare:   python experimente/analiza_perceptual.py [cale_raspunsuri.csv]
Rezultate: rezultate/E3_*.csv, rezultate/figuri/fig7_*.png, fig8_*.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studiu_perceptual"
OUT = ROOT / "rezultate"
LABELS = ["absent", "correct", "exaggerated", "wrong"]
LABEL_RO = {"absent": "lipsă / rigidă", "correct": "corect / potrivită",
            "exaggerated": "exagerat", "wrong": "greșit / ciudată"}
PRINC_RO = {"ss": "squash & stretch", "ant": "anticipare", "sio": "slow in/out",
            "ft": "follow-through", "arc": "arcuri"}
RNG = np.random.default_rng(0)


def label_of(text) -> str | None:
    """Răspunsul la întrebarea 2 -> una din cele 4 etichete (după cuvântul cheie,
    ca să nu conteze diferențe mici de text în formular)."""
    if not isinstance(text, str):
        return None
    t = text.lower()
    for key, lab in (("rigid", "absent"), ("potrivit", "correct"),
                     ("exagerat", "exaggerated"), ("ciudat", "wrong")):
        if key in t:
            return lab
    return None


def load(path: Path):
    raw = pd.read_csv(path)
    key = pd.read_csv(STUDY / "cheie_stimuli.csv")
    cols = list(raw.columns)
    c_consent = next(c for c in cols if c.lower().startswith("sunt de acord"))
    c_exp = next(c for c in cols if "experiență" in c.lower() or "experienta" in c.lower())
    c_age = next(c for c in cols if "vârstă" in c.lower() or "varsta" in c.lower())
    rating_cols = [c for c in cols if c.startswith("Cât de naturală")]
    label_cols = [c for c in cols if c.startswith("Cum ai descrie")]
    assert len(rating_cols) == len(label_cols) == len(key) == 20, "formularul trebuie să aibă 20 de animații"

    keep = raw[c_consent].astype(str).str.startswith("Da")
    keep &= ~raw[c_age].astype(str).str.lower().str.contains("sub 18")
    raw = raw[keep].reset_index(drop=True)

    rows = []
    for pid, r in raw.iterrows():
        for i, code in enumerate(key.cod):
            rows.append({"participant": pid, "experienta": r[c_exp], "cod": code,
                         "nota": pd.to_numeric(r[rating_cols[i]], errors="coerce"),
                         "eticheta": label_of(r[label_cols[i]])})
    long = pd.DataFrame(rows).merge(key, on="cod")
    return raw, long, key


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fleiss_kappa(counts: np.ndarray) -> float:
    """counts: (animații, categorii), câte persoane au ales fiecare categorie."""
    n = counts.sum(1)
    N = len(counts)
    p_j = counts.sum(0) / n.sum()
    P_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e)


def boot_ci(x, f=np.mean, n=2000):
    x = np.asarray(x)
    b = [f(RNG.choice(x, len(x))) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else STUDY / "raspunsuri.csv"
    raw, long, key = load(path)
    OUT.mkdir(exist_ok=True)
    n_part = long.participant.nunique()
    long.to_csv(OUT / "E3_raspunsuri_long.csv", index=False)

    # ---------------------------------------------------------------- per animație
    dist = pd.crosstab(long.cod, long.eticheta, normalize="index").reindex(columns=LABELS, fill_value=0)
    per = key.set_index("cod").join(long.groupby("cod").nota.agg(nota_medie="mean", nota_sd="std"))
    per = per.join(dist.add_prefix("p_"))
    per["eticheta_majoritara"] = dist.idxmax(1)
    per["acord_majoritate_metrica"] = per.eticheta_majoritara == per.verdict_metrica
    per.to_csv(OUT / "E3_per_animatie.csv")

    # ---------------------------------------------------------- 1. note pe condiții
    by_cond = long.groupby("conditie").nota.agg(["mean", "std", "count"]).reindex(LABELS)
    ci = {c: boot_ci(long[long.conditie == c].nota.dropna()) for c in LABELS}
    by_cond["ci_low"] = [ci[c][0] for c in LABELS]
    by_cond["ci_high"] = [ci[c][1] for c in LABELS]
    # media fiecărui participant pe condiție (teste pe participanți, nu pe răspunsuri)
    pm = long.pivot_table(index="participant", columns="conditie", values="nota", aggfunc="mean")[LABELS]
    fr = stats.friedmanchisquare(*[pm[c] for c in LABELS])
    tests = []
    for c in ("absent", "exaggerated", "wrong"):
        w = stats.wilcoxon(pm["correct"], pm[c])
        tests.append({"comparatie": f"correct vs {c}", "dif_medie": (pm["correct"] - pm[c]).mean(),
                      "W": w.statistic, "p": w.pvalue})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p)
    by_cond.to_csv(OUT / "E3_note_pe_conditie.csv")
    tests.to_csv(OUT / "E3_teste_note.csv", index=False)
    by_pc = long.pivot_table(index="principiu", columns="conditie", values="nota", aggfunc="mean")
    by_pc = by_pc.reindex(columns=LABELS)
    by_pc.to_csv(OUT / "E3_note_principiu_conditie.csv")

    # ----------------------------------------------- 2. acordul om - metrică
    lab = long.dropna(subset=["eticheta"])
    agree = (lab.eticheta == lab.verdict_metrica)
    binom = stats.binomtest(int(agree.sum()), len(agree), 0.25, alternative="greater")
    per_pr = lab.assign(acord=agree).groupby("principiu").acord.mean()
    maj_kappa = cohen_kappa(per.verdict_metrica, per.eticheta_majoritara)
    conf = pd.crosstab(lab.verdict_metrica, lab.eticheta, normalize="index").reindex(
        index=LABELS, columns=LABELS, fill_value=0)
    conf.to_csv(OUT / "E3_confuzie_metrica_vs_oameni.csv")

    # ------------------------------------------- 3. acordul participanților
    counts = pd.crosstab(lab.cod, lab.eticheta).reindex(columns=LABELS, fill_value=0).to_numpy()
    fk = fleiss_kappa(counts)
    wide = long.pivot_table(index="participant", columns="cod", values="nota")
    rs = []
    for _ in range(1000):
        idx = RNG.permutation(len(wide))
        a, b = wide.iloc[idx[: len(idx) // 2]].mean(), wide.iloc[idx[len(idx) // 2:]].mean()
        r = stats.spearmanr(a, b).statistic
        rs.append(2 * r / (1 + r))
    split_half = float(np.mean(rs))

    summary = pd.DataFrame([
        ("participanti", n_part),
        ("participanti_cu_experienta", int((raw.filter(like="experiență").iloc[:, 0] == "Da").sum())),
        ("friedman_chi2", fr.statistic), ("friedman_p", fr.pvalue),
        ("acord_raspunsuri_metrica", agree.mean()), ("acord_binom_p_vs_25", binom.pvalue),
        ("acord_majoritate_metrica", per.acord_majoritate_metrica.mean()),
        ("kappa_cohen_majoritate_metrica", maj_kappa),
        ("kappa_fleiss_participanti", fk),
        ("fidelitate_split_half_note", split_half),
    ], columns=["indicator", "valoare"])
    for p, v in per_pr.items():
        summary.loc[len(summary)] = (f"acord_raspunsuri_metrica_{p}", v)
    summary.to_csv(OUT / "E3_rezumat.csv", index=False)

    pd.set_option("display.width", 160)
    print(summary.round(4).to_string(index=False))
    print("\nNote pe condiție:\n", by_cond.round(2))
    print("\nTeste:\n", tests.round(4))
    print("\nNote principiu x condiție:\n", by_pc.round(2))
    print("\nConfuzie (rând = verdictul metricii, coloană = ce au ales oamenii):\n", conf.round(2))
    print("\nPe animație:\n", per[["principiu", "conditie", "nota_medie", "eticheta_majoritara",
                                  "p_absent", "p_correct", "p_exaggerated", "p_wrong"]].round(2))
    figures(by_pc, conf, long)


def cohen_kappa(a, b) -> float:
    a, b = pd.Series(list(a)), pd.Series(list(b))
    po = (a == b).mean()
    pe = sum((a == l).mean() * (b == l).mean() for l in LABELS)
    return (po - pe) / (1 - pe)


def figures(by_pc, conf, long):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = OUT / "figuri"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    marks = {"ss": "o", "ant": "s", "sio": "^", "ft": "D", "arc": "v"}
    x = np.arange(len(LABELS))
    for i, (pr, row) in enumerate(by_pc.iterrows()):
        ax.plot(x + (i - 2) * 0.06, row.values, marker=marks[pr], ls="-", lw=0.8,
                color=str(0.15 + 0.15 * i), label=PRINC_RO[pr])
    m = long.groupby("conditie").nota.mean().reindex(LABELS)
    ax.plot(x, m.values, "k-", lw=2.5, label="toate")
    ax.set_xticks(x, [LABEL_RO[l] for l in LABELS])
    ax.set_ylabel("nota medie (1-5)")
    ax.set_ylim(1, 5)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_note_pe_conditie.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4))
    im = ax.imshow(conf.values, cmap="Greys", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            v = conf.values[i, j]
            ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", color="w" if v > 0.5 else "k")
    names = ["lipsă", "corect", "exagerat", "greșit"]
    ax.set_xticks(range(4), names)
    ax.set_yticks(range(4), names)
    ax.set_xlabel("ce au ales participanții")
    ax.set_ylabel("verdictul metricii")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig8_confuzie_oameni.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
