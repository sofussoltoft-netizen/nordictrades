"""Runde 45, del 3: kan man leve af de skæve renter på Krakens tynde futures? Rør 1: kort på futuren, når longs betaler meget i timen, og mønten købt et andet sted (Revolut X). Rør 2: lang på futuren, når shorts betaler, og mønten solgt kort et andet sted (OKX). Rør 3 og 4: det samme uden modpart.
Renten for en time er kendt, når timen begynder. Handler et kvarter inde i timen til de rigtige bud (bedste bud eller prisen for 1.000 dollar), gebyr 0,05 % pr. side, alt lukkes senest 23.45 UTC. Modparten regnes til indekskursen plus en fast omkostning.
Vælg på 2025, tjek januar-juni 2026, lås juli-december. Kun samlede tal og afkast skrives ud."""
import glob
import os
import pickle
import time

import numpy as np
from numba import njit

SK, GEB = 900, .05
T0, T1 = 1735689600, 1797984000
GR = np.arange(T0, T1, SK); N = len(GR)
PER = {"2025": (T0, 1767225600), "jan-jun 26": (1767225600, 1782864000), "jul-dec 26": (1782864000, T1)}


def gitter(x, kol, frem=3):
    """seneste værdi, højst frem trin gammel"""
    ud = np.full(N, np.nan)
    if len(x):
        i = ((x[:, 0] - T0) // SK).astype(int); o = (i >= 0) & (i < N); ud[i[o]] = x[o, kol]
        for k in range(1, frem + 1): v = np.roll(ud, 1); v[0] = np.nan; ud = np.where(np.isfinite(ud), ud, v)
    return ud


def laes():
    R = {}
    for f in sorted(glob.glob("revxdata/kraken_rente_*.pkl")):
        for s, F, I, B in pickle.load(open(f, "rb")):
            if len(F) < 200 or len(B) < 1000 or len(I) < 1000: continue
            r = np.full(N, 0.); i = ((F[:, 0] - T0) // SK).astype(int)
            for a, v in zip(i, F[:, 1]):
                if 0 <= a < N: r[a:a + 4] = v
            R[s[3:-3]] = np.stack([gitter(B, 1, 1), gitter(B, 2, 1), gitter(B, 3, 1), gitter(B, 4, 1), gitter(I, 4), r])     # Krakens ordrebog er fra slutningen af kvarteret (målt i del 5), så indekset skal også være det
    return R


@njit(cache=True)
def handler(X, side, g, gud, maks, k1, spmax, hedge):
    """[ind-trin, ud-trin, futurens afkast, indeksets afkast, rente, spread ind] i %, handel ved kvarteret efter hel time"""
    ud = []; n = X.shape[1]; t = 1; bi, ai = (2, 3) if k1 else (0, 1)
    while t < n - 8:
        r = X[5, t] * side; ti = t // 4; dag = t // 96
        if r < g or (t % 96) > 80: t += 4; continue
        b, a, i0 = X[bi, t], X[ai, t], X[4, t]
        if not (b > 0 and a > 0 and i0 > 0) or 100 * (a / b - 1) > spmax: t += 4; continue
        pin = b if side > 0 else a; rente = 0.; u = t; slut = min(dag * 96 + 95, t + maks * 4)
        while True:
            u += 4
            if u > slut: u = slut; break
            if X[5, u] * side < gud and X[bi, u] > 0 and X[ai, u] > 0: break
        for q in range(t, u): rente += side * X[5, q] / 4
        v = u
        while v < min(u + 8, dag * 96 + 95) and not (X[bi, v] > 0 and X[ai, v] > 0): v += 1
        pud = X[ai, v] if side > 0 else X[bi, v]; i1 = X[4, v]
        if pud > 0 and i1 > 0: ud.append((float(t), float(v), side * (1 - pud / pin) * 100, side * (i1 / i0 - 1) * 100, rente, 100 * (a / b - 1)))
        t = (v // 4) * 4 + 1 if v % 4 <= 1 and v > t else (v // 4 + 1) * 4 + 1
    return ud


def vis(navn, R, side, g, gud, maks, k1, spmax, omk, kun=None):
    H = [(s, *h) for s, X in R.items() if kun is None or s in kun for h in handler(X, side, g, gud, maks, k1, spmax, True)]
    if len(H) < 30: print("KS", navn, "kun", len(H)); return None
    A = np.array([x[1:] for x in H]); ts = T0 + A[:, 0] * SK; hold = (A[:, 1] - A[:, 0]) / 4; med = A[:, 2] + A[:, 3] + A[:, 4] - 2 * GEB - omk; uden = A[:, 2] + A[:, 4] - 2 * GEB; ud = []
    for p, (a, b) in PER.items():
        o = (ts >= a) & (ts < b)
        if o.sum() < 5: ud.append(p + ": -"); continue
        d = (ts[o] // 86400).astype(int); m = np.array([med[o][d == q].mean() for q in np.unique(d)]); w = np.array([uden[o][d == q].mean() for q in np.unique(d)])
        ud.append("%s: %d handler/%d dage, med modpart %+.2f%% (median %+.2f, plus %d%%, t %.1f), uden %+.2f (t %.1f)" % (p, o.sum(), len(m), med[o].mean(), np.median(med[o]), 100 * (med[o] > 0).mean(), m.mean() / m.std() * len(m)**.5, uden[o].mean(), w.mean() / w.std() * len(w)**.5))
    print("KS %-40s holdt %.1f t, rente %+.2f, futuren %+.2f, indeks %+.2f, spread %.2f | " % (navn, hold.mean(), A[:, 4].mean(), A[:, 2].mean(), A[:, 3].mean(), np.median(A[:, 5])) + " | ".join(ud), flush=True); return H


def main():
    t0 = time.time(); R = laes(); print("KS", len(R), "futures, sek", round(time.time() - t0), flush=True); L = os.environ.get("LAAST") == "1"
    if not L:
        global PER; PER = {k: v for k, v in PER.items() if k != "jul-dec 26"}; [X.__setitem__((slice(None), GR >= 1782864000), np.nan) for X in R.values()]
    for side, sn in ((1, "kort"), (-1, "lang")):
        for k1 in (0, 1):
            for spm in (1., 3.):
                for g, gud in ((.05, .02), (.1, .03), (.2, .05), (.3, .1), (.45, .2)):
                    for maks in (24,): vis(f"{sn} rente>{g} ud<{gud} spread<{spm:g}% {'1.000$' if k1 else 'bedste'}", R, side, g, gud, maks, k1, spm, .3)
    print("KS færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
