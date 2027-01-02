# Cod pentru experimente – metrici obiective pentru principiile animației

Codul folosit în studiul de caz (capitolul 2 al raportului). Nu este o aplicație:
conține doar generarea stimulilor, calculul metricilor și analiza rezultatelor.

| Fișier | Rol |
|---|---|
| `metrici_animatie/animation.py` | reprezentarea animației (secțiunea 1.3.1) |
| `metrici_animatie/generator.py` | generarea stimulilor controlați (1.4.1) |
| `metrici_animatie/metrics.py` | cele cinci metrici, formulele 2–11 (1.3.3–1.3.7) |
| `metrici_animatie/baselines.py` | jerk și scorurile în stilul AnimationBench (1.6) |
| `metrici_animatie/methods.py` | metodele lui Chenney et al. și Wang et al. (E5) |
| `experimente/ruleaza_experimente.py` | rulează E1, E2, E5 și produce tabelele și figurile |
| `metrici_animatie/mocap.py` | citirea fișierelor BVH (motion capture) și proiecția traiectoriilor în 2D |
| `experimente/experiment_cmu.py` | E6: metricile pe date reale (CMU Motion Capture Database) |
| `metrici_animatie/video.py` | extragerea traiectoriei unui personaj dintr-un clip video (urmărire CSRT + compensarea mișcării camerei) |
| `experimente/validare_video.py` | E7: verifică extragerea din video pe video-uri sintetice cu traiectorie cunoscută |
| `experimente/youtube_statistici.py` | statisticile publice YouTube ale filmelor Blender (YouTube Data API v3) |
| `experimente/analiza_filme.py` | E8: metricile pe clipuri din filmele Blender și comparația cu aprecierea publicului |
| `experimente/genereaza_stimuli_formular.py` | generează cele 20 de GIF-uri pentru studiul perceptual (E3) și cheia lor |
| `experimente/analiza_perceptual.py` | E3: analiza răspunsurilor din formular (note, acordul cu metricile, acordul între participanți) |
| `studiu_perceptual/raspunsuri.csv` | răspunsurile anonime exportate din Google Forms |
| `studiu_perceptual/formular.md` | textul formularului Google Forms folosit în E3 |

Rulare (Python 3.10+):

```bash
pip install -r requirements.txt
python experimente/ruleaza_experimente.py
```

Rezultatele apar în `rezultate/` (CSV și figuri), iar stimulii generați în `date/stimuli.jsonl.gz`.
Rezultatele sunt deterministe (semințe fixe).

Stimulii pentru studiul perceptual:

```bash
python experimente/genereaza_stimuli_formular.py
```

GIF-urile apar în `studiu_perceptual/gif/`, iar cheia (condiția fiecărui GIF și verdictul
metricilor) în `studiu_perceptual/cheie_stimuli.csv`.

Experimentul pe date reale (E6, CMU Motion Capture Database):

```bash
python experimente/experiment_cmu.py
```

La prima rulare descarcă 25 de înregistrări BVH (aprox. 25 MB) în `date/cmu_bvh/`, dintr-o copie
publică a bazei de date de pe GitHub. Fișierele descărcate nu se pun în repository. Rezultatele
apar în `rezultate/E6_*.csv` și `rezultate/figuri/fig5_cmu_distributii.png`, `fig6_cmu_saritura.png`.

Datele CMU: "The data used in this project was obtained from mocap.cs.cmu.edu. The database was
created with funding from NSF EIA-0196217."

Validarea extragerii din video (E7, durează aprox. 5 minute):

```bash
python experimente/validare_video.py
```

Filmele Blender (E8):

1. Filmele descărcate se pun în `studiu_filme/filme/` (nu se pun în repository).
2. Clipurile alese se trec în `studiu_filme/clipuri_filme.csv`.
3. Statisticile YouTube (cheia API doar ca variabilă de mediu, niciodată în cod):

   ```bash
   set YOUTUBE_API_KEY=cheia_ta
   python experimente/youtube_statistici.py
   ```

4. Analiza (la clipurile noi se desenează o dată dreptunghiul în jurul personajului):

   ```bash
   python experimente/analiza_filme.py
   ```

Analiza studiului perceptual (E3), după ce răspunsurile sunt salvate în
`studiu_perceptual/raspunsuri.csv`:

```bash
python experimente/analiza_perceptual.py
```
