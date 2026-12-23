"""Runde 42, del 7: samme korte salg, men handlet som et menneske ville gøre det: vent op til en halv time på, at købs- og salgsbud ligger tæt, og spring mønten over, hvis de ikke gør. Kun samlede tal og afkast skrives ud."""
import pickle
import time
from collections import defaultdict

import numpy as np

from .kort_bog import FIL, GEB


def handel(x, d=3600, h=28800, s=2., w=1800, stop=None):
    """(afkast i % efter alt, spread ind, spread ud) eller None"""
    t, m, ty, b, F = x; slut = t - t % 86400 + 85800; ud = min(t + d + h, slut); sp = 100 * (b[:, 4] - b[:, 3]) / b[:, 4]
    if ud < t + d + 3600: return None
    i = np.flatnonzero((b[:, 0] >= t + d) & (b[:, 0] < t + d + w) & (sp <= s))
    if not len(i): return None
    i = i[0]; p = b[i, 3]; mid = (b[:, 1] + b[:, 2]) / 2
    if stop is not None:
        j = np.flatnonzero((np.arange(len(b)) > i) & (b[:, 0] < ud) & (np.minimum(b[:, 2], np.r_[b[1:, 2], np.nan]) >= p * (1 + stop / 100)))
        if len(j): ud = b[j[0] + 1 if j[0] + 1 < len(b) else j[0], 0]
    j = np.flatnonzero((b[:, 0] >= ud) & (b[:, 0] <= min(ud + w, slut + 540)) & (sp <= s))
    if len(j): z = j[0]; q = b[z, 4]
    else:
        j = np.flatnonzero((b[:, 0] >= ud) & (b[:, 0] <= min(ud + w, slut + 540)) & np.isfinite(b[:, 4])); 
        if not len(j): j = np.flatnonzero((b[:, 0] > b[i, 0]) & np.isfinite(b[:, 4]))
        if not len(j): return None
        z = j[np.argmin(b[j, 4])] if b[j[0], 0] >= ud else j[-1]; q = b[z, 4]
    return 100 * (1 - q / p) - 2 * GEB + 100 * sum(r for u, r in F if b[i, 0] < u <= b[z, 0]), sp[i], sp[z]


def samlet(R, navn, typ=("mærke", "fjernes"), gear=1., vis=False, **kw):
    g, S, n = defaultdict(list), [], 0
    for x in R:
        if x[2] in typ:
            n += 1; v = handel(x, **kw)
            if v is not None and np.isfinite(v[0]): g[x[0]].append(v[0]); S.append(v[1:])
    T = sorted(g); a = gear * np.array([np.mean(g[t]) for t in T]); y = np.array([time.gmtime(t).tm_year for t in T])
    if len(a) < 5: return
    md = (1798000000 - 1704067200) / 2629800; k = np.cumprod(1 + a / 100); fald = (np.r_[1, k] / np.maximum.accumulate(np.r_[1, k]) - 1).min()
    print("KJ %-52s %2d mønter i %2d meldinger, %+.2f%% (median %+.2f, plus %d, værste %+.1f, t %.1f), spread ind/ud %.1f/%.1f | 1.000 kr -> %.0f = %+.1f%%/md, største fald %.0f%% | %s" % (navn, len(S), len(a), a.mean(), np.median(a), (a > 0).sum(), a.min(), a.mean() / a.std() * len(a)**.5, *np.median(S, 0), 1000 * k[-1], 100 * (k[-1]**(1 / md) - 1), 100 * fald, " ".join("%d: %+.1f (%d)" % (q, a[y == q].mean(), (y == q).sum()) for q in np.unique(y))), flush=True)


def main():
    R = pickle.load(open(FIL, "rb")); print("KJ", len(R), "mønter", flush=True)
    for navn, typ in (("fjernes", ("fjernes",)), ("mærke", ("mærke",)), ("begge", ("mærke", "fjernes"))):
        for s in (1, 1.5, 2, 3, 5): samlet(R, f"{navn}: spread højst {s} %", typ, s=s)
        for w in (600, 3600): samlet(R, f"{navn}: spread højst 2 %, vent {w // 60} min", typ, w=w)
        for d in (900, 1800, 5400, 7200): samlet(R, f"{navn}: ind efter {d // 60} min", typ, d=d)
        for h in (14400, 21600, 36000, 43200, 86400): samlet(R, f"{navn}: holdt {h // 3600} timer", typ, h=h)
        for st in (15, 25, 40): samlet(R, f"{navn}: stop {st} % imod", typ, stop=st)
        for g in (1.5, 2, 3): samlet(R, f"{navn}: gearing {g}x", typ, gear=g); samlet(R, f"{navn}: gearing {g}x, stop 25 %", typ, gear=g, stop=25)
    print("KJ færdig")


if __name__ == "__main__":
    main()
