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
| `experimente/genereaza_stimuli_formular.py` | generează cele 20 de GIF-uri pentru studiul perceptual (E3) și cheia lor |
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
