"""E8: metricile pe filme animate reale (filmele open-source Blender).

Pași:
  1. În studiu_filme/clipuri_filme.csv se trec clipurile alese: fișierul
     video, momentul de început și de sfârșit (secunde), personajul și ce
     principii se evaluează (ant, sio, arc, separate prin ;).
     Un clip = o singură mișcare clară, fără tăieturi de montaj în interior.
  2. La prima rulare, pentru fiecare clip nou se deschide primul cadru și se
     desenează cu mouse-ul un dreptunghi în jurul personajului (Enter).
     Traiectoria extrasă se salvează în date/traiectorii_filme/, deci
     dreptunghiul se desenează o singură dată.
  3. Se calculează metricile și, dacă există date/youtube_filme.csv, se
     compară rezultatele pe film cu aprecierea publicului (Spearman).

Rulare:   python experimente/analiza_filme.py
Rezultate: rezultate/E8_filme_evaluari.csv, rezultate/E8_filme_pe_film.csv,
           rezultate/E8_corelatie_youtube.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrici_animatie import metrics as M  # noqa: E402
from metrici_animatie.animation import Animation  # noqa: E402

CLIPS = ROOT / "studiu_filme" / "clipuri_filme.csv"
TRACKS = ROOT / "date" / "traiectorii_filme"
YOUTUBE = ROOT / "date" / "youtube_filme.csv"


def clip_id(r) -> str:
    return f"{Path(r.fisier).stem}_{r.start:.2f}_{r.sfarsit:.2f}".replace(" ", "_")


def get_track(r):
    TRACKS.mkdir(parents=True, exist_ok=True)
    path = TRACKS / f"{clip_id(r)}.json"
    if path.exists():
        d = json.loads(path.read_text())
        return np.array(d["pos"]), d["fps"], d["pierdute"], d["miscare_camera"]
    from metrici_animatie.video import track_clip
    video = Path(r.fisier)
    if not video.is_absolute():
        video = ROOT / "studiu_filme" / video
    print(f"Clip: {r.film} {r.start}-{r.sfarsit}s ({r.personaj})")
    tr = track_clip(str(video), float(r.start), float(r.sfarsit))
    d = {"film": r.film, "start": r.start, "sfarsit": r.sfarsit, "personaj": r.personaj,
         "fps": tr.fps, "pos": tr.pos.round(5).tolist(), "size": tr.size.round(5).tolist(),
         "pierdute": int((~tr.ok).sum()), "miscare_camera": tr.camera_motion}
    path.write_text(json.dumps(d))
    return tr.pos, tr.fps, d["pierdute"], d["miscare_camera"]


def main() -> None:
    clips = pd.read_csv(CLIPS, comment="#")
    rows = []
    for r in clips.itertuples():
        pos, fps, lost, cam = get_track(r)
        anim = Animation(pos, fps)
        for pr in str(r.principii).split(";"):
            pr = pr.strip()
            res = M.PRINCIPLES[pr](anim)
            rows.append({"film": r.film, "clip": clip_id(r), "personaj": r.personaj,
                         "principiu": pr, "verdict": res.verdict, "problema": res.problem,
                         "cadre_pierdute": lost, "miscare_camera_px": round(cam, 2),
                         **{f"v_{k}": v for k, v in res.values.items()
                            if isinstance(v, (int, float))}})
    out = ROOT / "rezultate"
    df = pd.DataFrame(rows)
    df.to_csv(out / "E8_filme_evaluari.csv", index=False)
    print(pd.crosstab(df.principiu, df.verdict))

    # pe film: proporția evaluărilor cu verdict „correct” și problema medie
    per = df.groupby("film").agg(n=("verdict", "size"),
                                 proportie_corect=("verdict", lambda v: (v == "correct").mean()),
                                 problema_medie=("problema", "mean")).reset_index()
    per.to_csv(out / "E8_filme_pe_film.csv", index=False)
    print(per)

    if YOUTUBE.exists():
        yt = pd.read_csv(YOUTUBE)
        m = per.merge(yt, on="film")
        res = []
        for score in ("proportie_corect", "problema_medie"):
            for aud in ("aprecieri_la_1000_viz", "vizualizari_pe_zi"):
                x = m[[score, aud]].dropna()
                if len(x) >= 4:
                    rho, p = spearmanr(x[score], x[aud])
                    res.append({"scor": score, "apreciere": aud, "n_filme": len(x),
                                "spearman_rho": rho, "p": p})
        pd.DataFrame(res).to_csv(out / "E8_corelatie_youtube.csv", index=False)
        print(pd.DataFrame(res).round(3))


if __name__ == "__main__":
    main()
