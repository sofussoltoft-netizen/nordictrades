"""Henter frie 1-minuts kurser næsten døgnet rundt fra HistData.com for indeks, guld, sølv, olie og valuta og samler dem til 5 minutter."""
import io
import os
import pickle
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from calendar import timegm
from concurrent.futures import ThreadPoolExecutor

import numpy as np

UD = "cfddata"
MARKEDER = ("nsxusd spxusd grxeur ukxgbp frxeur etxeur jpxjpy hkxhkd auxaud xauusd xagusd wtiusd bcousd "
            "eurusd gbpusd usdjpy audusd usdcad usdchf nzdusd eurjpy gbpjpy eurgbp").split()
SIDE = "https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


def hent(m, y, md=None):
    """Én zip-fil: et helt år eller, i det nyeste år, en måned. None hvis den ikke findes."""
    ref = SIDE + f"{m}/{y}" + (f"/{md}" if md else "")
    for i in range(4):
        try:
            s = urllib.request.urlopen(urllib.request.Request(ref, headers=UA), timeout=60).read().decode("utf-8", "replace")
            tk = re.search(r'id="tk"\s+value="([^"]*)"', s)
            if not tk or not tk[1]:
                return None
            q = dict(tk=tk[1], date=y, datemonth=f"{y}{md:02d}" if md else y, platform="ASCII", timeframe="M1", fxpair=m.upper())
            b = urllib.request.urlopen(urllib.request.Request("https://www.histdata.com/get.php", urllib.parse.urlencode(q).encode(), {**UA, "Referer": ref}), timeout=120).read()
            time.sleep(.5)
            if b[:2] != b"PK":
                return None
            z = zipfile.ZipFile(io.BytesIO(b))
            return z.read(next(n for n in z.namelist() if n.lower().endswith(".csv")))
        except (urllib.error.URLError, TimeoutError, ConnectionError, zipfile.BadZipFile) as e:
            fejl = e
        time.sleep(5 * 2 ** i)
    print("FEJL", m, y, md, repr(fejl)[:100], flush=True)
    return None


def fem(b):
    """(tid i UTC, o, h, l, c, antal minutter) pr. 5 minutter. Filens tid er altid EST uden sommertid."""
    t = b.replace(b";", b" ").split()
    n = len(t) // 7
    dag = {}
    d, k = t[0:7 * n:7], np.array(t[1:7 * n:7], dtype="S6").astype(int)
    for x in set(d):
        dag[x] = timegm((int(x[:4]), int(x[4:6]), int(x[6:8]), 5, 0, 0))
    ts = np.array([dag[x] for x in d]) + k // 10000 * 3600 + k // 100 % 100 * 60
    p = np.array([t[i:7 * n:7] for i in (2, 3, 4, 5)], dtype="S20").astype(float)
    o = np.argsort(ts, kind="stable")
    ts, p = ts[o], p[:, o]
    s = ts // 300 * 300
    i = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    e = np.r_[i[1:], len(s)] - 1
    return np.column_stack([s[i], p[0][i], np.maximum.reduceat(p[1], i), np.minimum.reduceat(p[2], i), p[3][e], e - i + 1])


def marked(m):
    p = f"{UD}/{m}.pkl"
    if os.path.exists(p):
        return m, 0
    x = []
    for y in range(2012, 2026):
        b = hent(m, y)
        if b:
            x.append(fem(b))
    for md in range(1, 13):
        b = hent(m, 2026, md)
        if b:
            x.append(fem(b))
    if not x:
        return m, 0
    x = np.concatenate(x)
    x = x[np.unique(x[:, 0], return_index=True)[1]]
    pickle.dump(x, open(p, "wb"), protocol=4)
    return m, len(x)


def main():
    os.makedirs(UD, exist_ok=True)
    t = time.time()
    with ThreadPoolExecutor(3) as ex:
        for m, n in ex.map(marked, MARKEDER):
            if n:
                x = pickle.load(open(f"{UD}/{m}.pkl", "rb"))
                y = np.array([time.gmtime(v).tm_year for v in x[::200, 0]])
                print(m, n, "barer pr. år:", {int(v): int((y == v).sum() * 200) for v in np.unique(y)}, "efter", round(time.time() - t), "sek", flush=True)


if __name__ == "__main__":
    main()
