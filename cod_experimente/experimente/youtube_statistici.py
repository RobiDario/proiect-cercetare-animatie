"""Aprecierea publicului pentru filmele open-source Blender (YouTube Data API v3).

Pentru fiecare film se caută încărcarea oficială (canalul „Blender” sau
„Blender Studio”) și se salvează statisticile publice: vizualizări,
aprecieri, comentarii, data publicării, durata și licența declarată.
Se folosește doar API-ul oficial; nu se descarcă niciun video de pe YouTube.

Cheia API se citește din variabila de mediu YOUTUBE_API_KEY și nu se pune
niciodată în cod sau în repository. În Windows (cmd):

    set YOUTUBE_API_KEY=cheia_ta
    python experimente/youtube_statistici.py

Rezultat: date/youtube_filme.csv (verifică manual coloanele titlu_youtube și canal)
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
API = "https://www.googleapis.com/youtube/v3"
CANALE = {"Blender", "Blender Studio"}

# filmele animate ale Blender Studio (an, titlu folosit la căutare)
FILME = [
    (2006, "Elephants Dream"),
    (2008, "Big Buck Bunny"),
    (2010, "Sintel"),
    (2013, "Caminandes 1: Llama Drama"),
    (2013, "Caminandes 2: Gran Dillama"),
    (2015, "Glass Half"),
    (2015, "Cosmos Laundromat"),
    (2016, "Caminandes 3: Llamigos"),
    (2017, "Agent 327: Operation Barbershop"),
    (2018, "The Daily Dweebs"),
    (2018, "Hero"),
    (2019, "Spring"),
    (2020, "Coffee Run"),
    (2021, "Sprite Fright"),
    (2022, "Charge"),
    (2023, "Wing It!"),
]


def call(endpoint: str, **params) -> dict:
    params["key"] = os.environ["YOUTUBE_API_KEY"]
    url = f"{API}/{endpoint}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def find_official(title: str):
    res = call("search", part="snippet", q=f"{title} Blender open movie", type="video", maxResults=10)
    for it in res.get("items", []):
        if it["snippet"]["channelTitle"] in CANALE:
            return it["id"]["videoId"], it["snippet"]["channelTitle"], it["snippet"]["title"]
    return None


def main() -> None:
    if not os.environ.get("YOUTUBE_API_KEY"):
        sys.exit("Lipsește variabila de mediu YOUTUBE_API_KEY (vezi instrucțiunile din fișier).")
    rows = []
    now = datetime.now(timezone.utc)
    for year, title in FILME:
        hit = find_official(title)
        if hit is None:
            print(f"[negăsit] {title}")
            rows.append({"an": year, "film": title})
            continue
        vid, channel, yt_title = hit
        v = call("videos", part="snippet,statistics,contentDetails,status", id=vid)["items"][0]
        st = v["statistics"]
        pub = datetime.fromisoformat(v["snippet"]["publishedAt"].replace("Z", "+00:00"))
        views = int(st.get("viewCount", 0))
        likes = int(st["likeCount"]) if "likeCount" in st else None
        rows.append({
            "an": year, "film": title, "video_id": vid, "canal": channel, "titlu_youtube": yt_title,
            "publicat": pub.date().isoformat(), "durata": v["contentDetails"]["duration"],
            "licenta_youtube": v["status"].get("license"),
            "vizualizari": views, "aprecieri": likes,
            "comentarii": int(st["commentCount"]) if "commentCount" in st else None,
            "aprecieri_la_1000_viz": None if likes is None or views == 0 else 1000 * likes / views,
            "vizualizari_pe_zi": views / max((now - pub).days, 1),
            "data_colectarii": now.date().isoformat(),
        })
        print(f"{title:35s} {channel:15s} {views:>12,} viz  {likes} aprecieri")
    out = ROOT / "date" / "youtube_filme.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSalvat în {out}. Verifică dacă fiecare rând e încărcarea oficială a filmului.")


if __name__ == "__main__":
    main()
