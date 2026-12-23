"""Runde 46: står Krakens tynde futures tit skævt mod resten af markedet? Går ind, når Krakens rigtige pris for 1.000 dollar er mindst p0 bedre end Binances future, og ud, når forskellen er væk (senest 23.45 UTC).
Prøver også at få det til at falde: skævheden skal have stået i L kvarterer i træk, og ordrerne kan komme et kvarter for sent. Med og uden modpart, og som konto med K pladser. Vælg på december 2025-juni 2026; LAAST=1 åbner juli-december for KUN."""
import itertools
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from .kraken_rente3 import GEB, N, T0, SK, laes
from .kraken_rente6 import MODGEB, modpart


@njit(cache=True)
def handler(X, side, p0, p1, L, lag, spmax):
    """[ind, ud, Krakens afkast, modpartens, rente begge steder, Krakens rente, tvunget] i %. side 1: kort på Kraken"""
    ud = []; n = X.shape[1]; t = 1; r0 = 0
    while t < n - 8:
        dag = t // 96
        if t % 96 > 80: t = (dag + 1) * 96 + 1; r0 = 0; continue
        b, a, i0 = X[2, t], X[3, t], X[4, t]
        ok = b > 0 and a > 0 and i0 > 0
        if ok: ok = 100 * (a / b - 1) <= spmax and side * ((b if side > 0 else a) / i0 - 1) * 100 >= p0
        r0 = r0 + 1 if ok else 0
        if r0 < L: t += 1; continue
        e = t + lag; pin = X[2, e] if side > 0 else X[3, e]; r0 = 0
        if not (pin > 0 and X[4, e] > 0): t += 1; continue
        slut = dag * 96 + 95 - lag; u = e + 1; tv = 1.; w = -1
        while u <= slut:
            po = X[3, u] if side > 0 else X[2, u]
            if po > 0 and X[4, u] > 0 and X[4, u + lag] > 0 and (X[3, u + lag] if side > 0 else X[2, u + lag]) > 0:
                w = u
                if side * (po / X[4, u] - 1) * 100 <= p1: tv = 0.; break
            u += 1
        if w < 0: t = (dag + 1) * 96 + 1; continue
        u = w + lag; po = X[3, u] if side > 0 else X[2, u]; r = 0.; rk = 0.
        for q in range(e + 1, u + 1): r += side * X[5, q]; rk += side * X[6, q]
        ud.append((float(e), float(u), side * (1 - po / pin) * 100, side * (X[4, u] / X[4, e] - 1) * 100, r, rk, tv)); t = u + 1
    return ud


def konto(H, v, K):
    """H sorteret efter indgang; K pladser, hver 1/K af kontoen. Slutværdi, månedsafkast og største fald (efter hver handel)"""
    fri = np.zeros(K); eq = 1.; top = 1.; dd = 0.; n = 0; aaben = []
    for h, x in zip(H, v):
        aaben.sort()
        while aaben and aaben[0][0] <= h[1]: _, g = aaben.pop(0); eq += g; top = max(top, eq); dd = min(dd, eq / top - 1)
        if len(aaben) < K: aaben.append((h[2], eq / K * x / 100)); n += 1
    for _, g in sorted(aaben): eq += g; top = max(top, eq); dd = min(dd, eq / top - 1)
    return eq, dd, n


def data(laast):
    R = laes(); vende = (1782864000 - T0) // SK
    with ThreadPoolExecutor(24) as ex: M = dict(zip(R, ex.map(modpart, R)))
    D = {}
    for m, X in R.items():
        if M[m] is None: continue
        p, kendt, b = M[m]; mid = (X[0] + X[1]) / 2; sk = np.nanmedian(mid / p); p = p * (10. ** round(np.log10(sk)) if sk > 0 else 1.)
        if not .9 < np.nanmedian(mid / p) < 1.1: continue
        Y = np.stack([X[0], X[1], X[2], X[3], p, X[5] / 4 - b, X[5] / 4]); Y[:5, :vende if laast else 0] = np.nan; Y[:5, N if laast else vende:] = np.nan; D[m] = Y
    return D, ((N if laast else vende) - (vende if laast else (1765929600 - T0) // SK)) / 96


def main():
    t0 = time.time(); D, dage = data(os.environ.get("LAAST") == "1"); print("KX", len(D), "futures,", round(dage), "dage | sek", round(time.time() - t0), flush=True)
    G = list(itertools.product((.5, 1., 1.5, 2., 3.), (-.3, 0., .2, .5), (1, 2, 4, 8), (0, 1)))
    if os.environ.get("KUN"): G = [tuple(f(x) for f, x in zip((float, float, int, int), k.split(";"))) for k in os.environ["KUN"].split("|")]
    for q in G:
        for side in (1, -1, 0):
            H = sorted((h[0] + j * 1e-6, *h, j) for j, Y in enumerate(D.values()) for s in ((1, -1) if side == 0 else (side,)) for h in handler(Y, s, *q, 3.))
            if len(H) < 20: continue
            A = np.array(H)[:, 1:]; uden = A[:, 2] + A[:, 5] - 2 * GEB; med = A[:, 2] + A[:, 3] + A[:, 4] - 2 * GEB - MODGEB; H2 = [(0, h[0], h[1]) for h in A]; k = [konto(H2, uden, K) for K in (1, 3, 6)]; km = [konto(H2, med / 2, K) for K in (1, 3)]
            print("KX ind>%.1f ud<%.1f stået %d kvarterer, %2d min for sent | %-5s %5d handler %3d futures | uden modpart %+.2f%% (median %+.2f, plus %.0f%%, værst %.1f) | med %+.2f%% (median %+.2f, plus %.0f%%, værst %.1f) | tvunget %.0f%% holdt %.1f t | konto uden: 1 plads %+.1f %%/md fald %.0f%%, 3: %+.1f/%.0f, 6: %+.1f/%.0f | med modpart (halvt hvert sted): 1 plads %+.1f/%.0f, 3: %+.1f/%.0f" % (*q[:3], 15 * q[3], {1: "kort", -1: "lang", 0: "begge"}[side], len(A), len(np.unique(A[:, 7])), uden.mean(), np.median(uden), 100 * (uden > 0).mean(), uden.min(), med.mean(), np.median(med), 100 * (med > 0).mean(), med.min(), 100 * A[:, 6].mean(), (A[:, 1] - A[:, 0]).mean() / 4, *[y for z in k + km for y in (100 * (max(z[0], 1e-9) ** (30.4 / dage) - 1), 100 * z[1])]), flush=True)
    print("KX færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
