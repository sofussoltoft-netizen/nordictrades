"""Runde 51, del 4: kort salg på Kraken efter koreanske noteringer, regnet på Krakens egne ordrebøger. Sælger til buddet for 1.000 dollar, køber tilbage til udbuddet for 1.000 dollar, gebyr 0,05 % pr. side og rente. 2026 vises kun med AABN=1 (én gang, for den valgte udgave)."""
import os
import pickle
import time
from collections import defaultdict

import numpy as np

from .korea_bog import FIL

GEB, LAAST = .05, 1767225600


def handel(x, d=3600, h=28800, s=1.5, w=1800, stop=None):
    """afkast i % efter alt eller None"""
    t, m, ty, b, F = x; slut = t - t % 86400 + 85800; ud = min(t + d + h, slut); sp = 100 * (b[:, 4] - b[:, 3]) / b[:, 4]
    if ud < t + d + 3600: return None
    i = np.flatnonzero((b[:, 0] >= t + d) & (b[:, 0] < t + d + w) & (sp <= s))
    if not len(i): return None
    i = i[0]; p = b[i, 3]; z = None
    if stop:
        o = (np.arange(len(b)) > i) & (b[:, 0] < ud) & (b[:, 4] >= p * (1 + stop / 100)) & (sp <= 4); j = np.flatnonzero(o[1:] & o[:-1]) + 1
        if len(j): z = j[0]
    if z is None:
        j = np.flatnonzero((b[:, 0] >= ud) & (b[:, 0] <= min(ud + w, slut + 540)) & (sp <= s))
        if len(j): z = j[0]
        else:
            j = np.flatnonzero((b[:, 0] >= ud) & (b[:, 0] <= min(ud + w, slut + 540)) & np.isfinite(b[:, 4]))
            if not len(j): j = np.flatnonzero((b[:, 0] > b[i, 0]) & np.isfinite(b[:, 4]))
            if not len(j): return None
            z = j[np.argmin(b[j, 4])] if b[j[0], 0] >= ud else j[-1]
    return 100 * (1 - b[z, 4] / p) - 2 * GEB + 100 * sum(r for u, r in F if b[i, 0] < u <= b[z, 0])


def linje(R, navn, typ, del_=1 / 3, **kw):
    ud = []
    for fra, til in ((0, 1751328000), (1751328000, LAAST)) + (((LAAST, 9e9),) if os.environ.get("AABN") else ()):
        g = defaultdict(list); sidst = {}
        for x in sorted(R, key=lambda q: q[0]):
            if not typ(x[2]) or not fra <= x[0] < til or x[0] - sidst.get(x[1], 0) < 86400: continue
            sidst[x[1]] = x[0]; v = handel(x, **kw)
            if v is not None and np.isfinite(v): g[x[0] // 1800].append(v)
        a = np.array([np.mean(g[k]) for k in sorted(g)])
        if len(a) < 5: ud.append(f"n {len(a)}"); continue
        md = (min(til, 1798000000) - max(fra, 1704067200)) / 2629800; k = np.cumprod(1 + del_ * a / 100); fald = (np.r_[1, k] / np.maximum.accumulate(np.r_[1, k]) - 1).min()
        ud.append("n %3d snit %+.2f%% med %+.2f plus %d%% t %.1f værst %+.0f | %+.1f%%/md fald %.0f%%" % (len(a), a.mean(), np.median(a), 100 * (a > 0).mean(), a.mean() / a.std(ddof=1) * len(a)**.5, a.min(), 100 * (k[-1]**(1 / md) - 1), 100 * fald))
    print("KN %-40s | %s" % (navn, " || ".join(ud)), flush=True)


def main():
    R = pickle.load(open(FIL, "rb")); print("KN", len(R), "med bog;", len({x[1] for x in R}), "mønter; en tredjedel af kontoen pr. handel; jan 2024-juni 2025 || juli-dec 2025")
    n = lambda y: y.startswith("noteres")
    for navn, typ in (("alle noteringer", n), ("upbit KRW", lambda y: y == "noteres_KRW_upbit"), ("upbit alle", lambda y: n(y) and y.endswith("upbit")), ("bithumb", lambda y: y == "noteres_KRW_bithumb"), ("coinone", lambda y: y == "noteres_KRW_coinone"), ("advarsler", lambda y: y.startswith("advarsel")), ("fjernelser", lambda y: y.startswith("fjernes"))):
        for d in (1800, 3600, 7200):
            for st in (None, 10, 20, 30): linje(R, f"{navn}: ind {d // 60} min, 8 t, stop {st or 0} %", typ, d=d, stop=st)
        for s in (.7, 1, 2.5, 4): linje(R, f"{navn}: spread højst {s} %, ind 60, stop 20", typ, s=s, stop=20)
        for h in (14400, 21600, 36000): linje(R, f"{navn}: {h // 3600} timer, ind 60, stop 20", typ, h=h, stop=20)


if __name__ == "__main__":
    main()
