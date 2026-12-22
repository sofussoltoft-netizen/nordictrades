"""Henter "aktier i spil": handlen i de første 5 minutter for alle større aktier siden 2016 og minutkurser for de 24 med mest usædvanlig handel hver dag."""
import os
import pickle
import urllib.parse
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import numpy as np
from . import smaa_hent as H

UD = "spildata"
BARS = "https://data.alpaca.markets/v2/stocks/bars"


def utc(d, minut):
    D = date.fromordinal(d)
    return (datetime(D.year, D.month, D.day, tzinfo=H.NY) + timedelta(minutes=minut)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def dage():
    """{dag: [(aktie, åbning, forrige luk, ATR14, snitvolumen 14 dage, faktor)]} i dagens egne kurser. Kun ting, man kender ved åbning."""
    ud = defaultdict(list)
    for mappe, fra, til in (("smaadata/gl", date(2016, 1, 1), date(2020, 12, 31)), ("smaadata", date(2021, 1, 1), date(2026, 12, 18))):
        adj, raa = (pickle.load(open(f"{mappe}/{n}.pkl", "rb")) for n in ("dag_split", "dag_raa"))
        for s, a in adj.items():
            r = raa.get(s)
            if r is None or len(r) != len(a) or len(a) < 16:
                continue
            tr = np.maximum(a[1:, 2], a[:-1, 4]) - np.minimum(a[1:, 3], a[:-1, 4])
            c1, c2 = np.r_[0, np.cumsum(tr)], np.r_[0, np.cumsum(a[:, 5])]
            for i in range(15, len(a)):
                if not fra.toordinal() <= a[i, 0] <= til.toordinal() or a[i, 0] - a[i - 1, 0] > 6 or a[i, 1] <= 0:
                    continue
                f = r[i, 1] / a[i, 1]
                atr, vol = (c1[i - 1] - c1[i - 15]) / 14 * f, (c2[i] - c2[i - 14]) / 14 / f
                if r[i, 1] >= 4 and vol >= 5e5 and atr >= .25:
                    ud[int(a[i, 0])].append((s, r[i, 1], a[i - 1, 4] * f, atr, vol, f))
    return dict(ud)


def bars(syms, d, tf, slut):
    """Alle barer fra 9.30 til slut (minutter efter åbning)."""
    q = dict(symbols=",".join(syms), timeframe=tf, limit=10000, adjustment="raw", feed="sip", start=utc(d, 570), end=utc(d, 570 + slut - 1))
    ud = defaultdict(list)
    try:
        for b in H.pages(BARS, q, "bars"):
            for s, rows in b.items():
                ud[s] += rows
    except RuntimeError as e:
        if "HTTP 4" not in str(e) or len(syms) < 100:
            raise
        n = len(syms) // 2   # for lang adresse
        return {**bars(syms[:n], d, tf, slut), **bars(syms[n:], d, tf, slut)}
    return ud


def foerste(D, ds):
    def one(d):
        L = D[d]
        syms, x = [e[0] for e in L], np.full((len(L), 5), np.nan, np.float32)
        nr = {s: i for i, s in enumerate(syms)}
        for i in range(0, len(syms), 1000):
            for s, rows in bars(syms[i:i + 1000], d, "5Min", 5).items():
                b = rows[0]
                x[nr[s]] = b["o"], b["h"], b["l"], b["c"], b["v"]
        return d, (syms, np.array([e[1:] for e in L], np.float64), x)
    with H.ThreadPoolExecutor(16) as ex:
        return dict(ex.map(one, ds))


def udvalg(F):
    """De 24 aktier om dagen med størst volumen i de første 5 minutter i forhold til deres eget snit de foregående 14 dage."""
    hist, ud = defaultdict(list), {}
    for n, d in enumerate(sorted(F)):
        syms, m, x = F[d]
        L = []
        for s, e, b in zip(syms, m, x):
            v = b[4] * e[4]                                   # split-justeret volumen
            h = [w for k, w in hist[s] if n - k <= 14]
            if len(h) >= 8 and v == v and np.mean(h) > 0 and e[0] >= 5 and e[3] >= 1e6 and e[2] >= .5:
                L.append((v / np.mean(h), s, *e[:4]))
            if v == v:
                hist[s] = hist[s][-14:] + [(n, v)]
        ud[d] = sorted(L, reverse=True)[:24]
    return ud


def minutter(U, ds):
    def one(d):
        L = U[d]
        x = np.full((len(L), 390, 5), np.nan, np.float32)
        nr, t0 = {e[1]: i for i, e in enumerate(L)}, datetime.fromisoformat(utc(d, 570).replace("Z", "+00:00"))
        for s, rows in (bars(list(nr), d, "1Min", 390) if L else {}).items():
            for b in rows:
                k = int((datetime.fromisoformat(b["t"].replace("Z", "+00:00")) - t0).total_seconds()) // 60
                if 0 <= k < 390:
                    x[nr[s], k] = b["o"], b["h"], b["l"], b["c"], b["v"]
        return d, (L, x)
    with H.ThreadPoolExecutor(16) as ex:
        return dict(ex.map(one, ds))


def main():
    os.makedirs(UD, exist_ok=True)
    H.DIR = UD
    kal = H.saved("kalender", lambda: pickle.load(open("smaadata/b/kalender.pkl", "rb")))
    D = H.saved("dage", lambda: {d: L for d, L in dage().items() if str(date.fromordinal(d)) in kal})
    print(len(D), "dage,", round(np.mean([len(L) for L in D.values()])), "aktier om dagen", flush=True)
    aar = lambda y, X: sorted(d for d in X if date.fromordinal(d).year == y)
    F = {}
    for y in range(2016, 2027):
        F.update(H.saved(f"foerste{y}", lambda: foerste(D, aar(y, D))))
    U = H.saved("udvalg", lambda: udvalg(F))
    print("aktier i spil om dagen:", np.mean([len(L) for L in U.values()]), "- volumen i forhold til normalt, median af nr. 1/5/20:",
          [round(float(np.median([L[i][0] for L in U.values() if len(L) > i])), 1) for i in (0, 4, 19)], flush=True)
    for y in range(2016, 2027):
        H.saved(f"minut{y}", lambda: minutter(U, aar(y, U)))


if __name__ == "__main__":
    main()
