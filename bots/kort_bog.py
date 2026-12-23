"""Runde 42, del 6: kort salg på Krakens futures efter Binances meldinger, regnet på de rigtige købs- og salgsbud minut for minut. Sælger til det bud, der kan tage 1.000 dollar, og køber tilbage til det salgsbud, der kan tage 1.000 dollar. Gebyr 0,05 % pr. side, og den rente, korte positioner har betalt.
Hovedreglen er låst på forhånd: ind en time efter, ud otte timer senere, senest 23.50 UTC. Resten er kun til at se, hvor følsomt det er. Kun samlede tal og afkast skrives ud."""
import os
import pickle
import time
from collections import defaultdict

import numpy as np

from .fjern_boers import hent

FIL, GEB = "nyheddata/kort_bog.pkl", .05


def bog(m, fra, til):
    """[tid, bud, udbud, bud ved 1.000 $, udbud ved 1.000 $] pr. minut"""
    ud = {}
    while fra < til:
        r = hent(f"https://futures.kraken.com/api/charts/v1/analytics/PF_{m}USD/orderbook?since={fra}&to={til}&interval=60").get("result") or {}; time.sleep(.15); T = r.get("timestamp") or []; d = r.get("data") or {}
        if not T: break
        f = lambda s, n: [float(x) if x not in (None, "") else np.nan for x in d[s][n]]
        for x in zip(T, f("bid", "bestPrice"), f("ask", "bestPrice"), f("bid", "slippage1k"), f("ask", "slippage1k")): ud[x[0]] = x
        if T[-1] + 60 >= til or (not r.get("more") and len(T) < 100): break
        fra = max(fra + 60, T[-1] + 60)
    return np.array([ud[k] for k in sorted(ud)]).reshape(-1, 5)


def rente(m, fra, til):
    F = hent(f"https://futures.kraken.com/derivatives/api/v4/historicalfundingrates?symbol=PF_{m}USD").get("rates") or []; time.sleep(.2)
    return [(time.mktime(time.strptime(x["timestamp"][:19], "%Y-%m-%dT%H:%M:%S")), float(x.get("relativeFundingRate") or 0)) for x in F if time.strftime("%Y-%m-%dT%H", time.gmtime(fra)) <= x["timestamp"][:13] <= time.strftime("%Y-%m-%dT%H", time.gmtime(til))]


def hent_alt():
    if os.path.exists(FIL): return pickle.load(open(FIL, "rb"))
    os.makedirs("nyheddata", exist_ok=True); E = [(int(a), b, c) for a, b, c in (l.split() for l in open(os.path.join(os.path.dirname(__file__), "kort_liste.txt")))]; R = []
    for t, m, ty in E:
        if t < 1647000000: continue
        b = bog(m, t - 3600, t - t % 86400 + 86400)
        if len(b) and np.isfinite(b[:, 1]).any(): R.append((t, m, ty, b, rente(m, t, t - t % 86400 + 86400))); print("KG", time.strftime("%F %H:%M", time.gmtime(t)), ty, m, len(b), "minutter, spread lige før %.2f%%, efter 1 time %.2f%%" % tuple(100 * np.nanmedian((b[o, 2] - b[o, 1]) / b[o, 2]) if (o := (b[:, 0] >= t + a) & (b[:, 0] < t + a + 600)).any() else np.nan for a in (-1800, 3600)), flush=True)
    pickle.dump(R, open(FIL, "wb")); return R


def handel(x, d, h, maks=None, stop=None, k=(3, 4)):
    """afkast i % efter alt; nan = ingen handel"""
    t, m, ty, b, F = x; ind = t + d; ud = min(ind + h, t - t % 86400 + 85800)
    if ud < ind + 1800: return np.nan
    i = np.flatnonzero((b[:, 0] >= ind) & (b[:, 0] < ind + 600) & np.isfinite(b[:, k[0]])); 
    if not len(i): return np.nan
    i = i[0]; s = 100 * (b[i, 2] - b[i, 1]) / b[i, 2]
    if maks is not None and s > maks: return np.nan
    p = b[i, k[0]]; j = np.flatnonzero((b[:, 0] > b[i, 0]) & (b[:, 0] <= ud) & np.isfinite(b[:, k[1]])); 
    if not len(j): return np.nan
    q = b[j, k[1]]; z = len(q) - 1
    if stop is not None and (q >= p * (1 + stop / 100)).any(): z = int(np.argmax(q >= p * (1 + stop / 100)))
    return 100 * (1 - q[z] / p) - 2 * GEB + 100 * sum(r for s_, r in F if b[i, 0] < s_ <= b[j[z], 0])


def samlet(R, navn, typ=("mærke", "fjernes"), fra=0, **kw):
    g = defaultdict(list)
    for x in R:
        if x[2] in typ and x[0] >= fra:
            v = handel(x, **kw)
            if np.isfinite(v): g[x[0]].append(v)
    T = sorted(g); a = np.array([np.mean(g[t]) for t in T]); y = np.array([time.gmtime(t).tm_year for t in T])
    if len(a) < 5: return
    md = max(1, (1798000000 - max(fra, 1704067200)) / 2629800); k = np.cumprod(1 + a[np.array(T) >= 1704067200] / 100); top = np.maximum.accumulate(np.r_[1, k]); fald = (np.r_[1, k] / top - 1).min()
    print("KH %-46s %2d meldinger, %+.2f%% (median %+.2f, plus %d, værste %+.1f, t %.1f) | fra 2024: 1.000 kr -> %.0f = %+.1f%%/md, største fald %.0f%% | %s" % (navn, len(a), a.mean(), np.median(a), (a > 0).sum(), a.min(), a.mean() / a.std() * len(a)**.5, 1000 * k[-1], 100 * (k[-1]**(1 / md) - 1), 100 * fald, " ".join("%d: %+.1f (%d)" % (q, a[y == q].mean(), (y == q).sum()) for q in np.unique(y))), flush=True); return a


def main():
    t0 = time.time(); R = hent_alt(); print("KH", len(R), "mønter med ordrebog i", len({x[0] for x in R}), "meldinger, sek", round(time.time() - t0), flush=True)
    samlet(R, "HOVEDREGEL: 1 time efter, 8 timer", d=3600, h=28800); samlet(R, "  kun fjernes", ("fjernes",), d=3600, h=28800); samlet(R, "  kun mærke", ("mærke",), d=3600, h=28800); samlet(R, "  bedste bud i stedet for 1.000 dollar", d=3600, h=28800, k=(1, 2))
    for s in (1, 2, 3, 5): samlet(R, f"  kun spread op til {s} %", d=3600, h=28800, maks=s)
    for s in (10, 15, 25, 40): samlet(R, f"  stop ved {s} % imod", d=3600, h=28800, stop=s)
    for d in (300, 900, 1800, 3600, 7200):
        for h in (14400, 28800, 86400): samlet(R, "  ind efter %d min, holdt højst %d timer" % (d / 60, h / 3600), d=d, h=h)
    for x in R:
        v = [handel(x, d, 28800) for d in (900, 3600)]; print("KI", time.strftime("%F %H:%M", time.gmtime(x[0])), x[2], x[1], "efter alle omkostninger, 8 timer: ind efter 15 min %+.1f, 1 time %+.1f" % tuple(v), flush=True)
    print("KH færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
