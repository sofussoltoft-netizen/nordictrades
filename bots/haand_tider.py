"""Kan de to meldingsregler følges i hånden fra Danmark? Hvornår på døgnet kommer meldingerne, og hvad sker der, hvis man kun handler, når man er vågen (7-23 dansk tid)? Ingen ny regel, kun et tjek af den låste."""
import pickle
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from .kort_bog import FIL as FIL2
from .korea_bog import FIL
from .korea_bog_an import handel
from .korea_laast import samlet
from .upbit_tabel import UP

DK = ZoneInfo("Europe/Copenhagen")


def sene(t, vaagen, sover):
    """sekunder fra meldingen til man kan sælge, når man sover mellem sover og vaagen; None hvis det er for sent"""
    e = datetime.fromtimestamp(t + 3600, DK)
    if vaagen <= e.hour < sover: return 3600
    m = e.replace(hour=vaagen, minute=5, second=0, microsecond=0)
    if e.hour >= sover: m += timedelta(days=1)
    return int(m.timestamp() - t)


def grupper(R, typ, dag, rente, stop, valg):
    g, sidst, tabt = defaultdict(list), {}, 0
    for x in sorted(R, key=lambda q: q[0]):
        if not typ(x[2]) or x[0] - sidst.get(x[1], 0) < dag: continue
        sidst[x[1]] = x[0]; d = valg(x[0])
        if d is None or d > 6 * 3600: tabt += 1; continue
        v = handel(x, d=d, h=9 * 3600 - d, stop=stop)
        if v is not None and np.isfinite(v): g[x[0] // 1800 * 1800].append(v - (0 if x[4] else rente))
    return [(t, float(np.mean(g[t])), "") for t in sorted(g)], tabt


def main():
    U, B = pickle.load(open(FIL, "rb")), pickle.load(open(FIL2, "rb")); alle = lambda y: True
    for navn, R, typ in (("Upbit", U, UP), ("Binance", B, alle)):
        T = sorted({x[0] for x in R if typ(x[2])}); print("KH", navn, "dansk time for salget (1 t efter meldingen):", dict(sorted(Counter(datetime.fromtimestamp(t + 3600, DK).hour for t in T).items())))
    for navn, valg in (("altid 1 time efter (bot)", lambda t: 3600), ("altid 2 timer efter", lambda t: 7200), ("altid 3 timer efter", lambda t: 10800), ("vågen 7-23, ellers sælges kl. 7.05", lambda t: sene(t, 7, 23)), ("vågen 8-23, ellers sælges kl. 8.05", lambda t: sene(t, 8, 23)), ("vågen 7-23, nattens springes over", lambda t: 3600 if sene(t, 7, 23) == 3600 else None), ("kun nattens (bot kl. 23-7)", lambda t: None if sene(t, 7, 23) == 3600 else 3600)):
        H, a = grupper(U, UP, 86400, .69, 30, valg); K, b = grupper(B, alle, 1, .04, None, valg); print("KH", navn, "| sprunget over eller for sent:", a + b)
        for n, Q in (("  Upbit", H), ("  Binance", K), ("  begge", sorted(H + K))):
            if len(Q) > 4: samlet(n + " " + navn, Q, 1.)


if __name__ == "__main__":
    main()
