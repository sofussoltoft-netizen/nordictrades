"""Runde 26: faste bud i mønter med fast værdi på Revolut X. Køb lidt under og sælg lidt over den normale kurs, mange gange om dagen, 0 % i gebyr på faste bud.
Normal kurs: midten mellem køb og salg de seneste W minutter (dollarpar) eller Binances eurokurs gange parrets normale skævhed (europar). Et bud tæller kun som handlet, når nogen handlede til en dårligere kurs end vores.
Lukkes samme dag: de sidste to timer sælges kun, først på den normale kurs, og til sidst til markedspris med 0,09 %."""
import glob
import os
import pickle
import sys
from itertools import product

import numba as nb
import numpy as np
from . import revolutx as rx

MAPPE = "revxdata"


@nb.njit(cache=True)
def koer(t, p, q, s, F, trin, K, dk, ds, lat, andre, froe, gebyr, valuta, start=10800., slut=86300., stop=79200.):
    """F: normal kurs pr. sekund. dk/ds: afstand til køb/salg som andel. Giver (afkast, køb, salg, solgt til sidst)."""
    np.random.seed(froe); penge, ant, nk, ns, rest = K, 0., 0, 0, 0.
    for i in range(len(t)):
        if t[i] < start: continue
        if t[i] > slut: break
        f = F[int(t[i] - lat)]
        if not f > 0: continue
        if s[i] < 0 and penge > .5 and t[i] < stop:                                                  # nogen sælger: rammer de vores købsbud?
            b = np.floor(f * (1 - dk) / trin + 1e-9) * trin
            if p[i] < b - trin * .5 and np.random.random() >= andre:
                v = min(penge, q[i] * p[i]); penge -= v * (1 + gebyr); ant += v / b; nk += 1
        elif s[i] > 0 and ant * p[i] > .5:
            a = np.ceil(f * (1 + (ds if t[i] < stop else 0.)) / trin - 1e-9) * trin
            if p[i] > a + trin * .5 and np.random.random() >= andre:
                v = min(ant, q[i]); penge += v * a * (1 - gebyr); ant -= v; ns += 1
    if ant > 0:
        rest = ant * F[int(slut)] * (1 - .0009 - .0002); penge += rest
    return penge / K - 1, nk, ns, rest / K


def normal(x, W, ref=None):
    """Midten mellem folks køb og salg de seneste W minutter, pr. sekund, kun bagud. Med ref: skævheden mod ref i stedet for kursen selv."""
    ud = np.full(86401, np.nan); r = x[:, 1] / (ref[np.minimum(x[:, 0].astype(int), 86399)] if ref is not None else 1.); k, s = x[:, 3] > 0, x[:, 3] < 0
    for h in range(60, 86401, 60):
        a = (x[:, 0] >= h - 60 * W) & (x[:, 0] < h); u, v = r[a & k], r[a & s]
        ud[h:h + 60] = (np.median(u) + np.median(v)) / 2 if min(len(u), len(v)) >= 3 else ud[h - 1]
    return ud * np.r_[ref, ref[-1]][:86401] if ref is not None else ud


def main():
    dage = sorted(f.split("/s")[-1][:-4] for f in glob.glob(MAPPE + "/s2*.pkl")); R = {}
    for d in dage:
        H, B, trin = pickle.load(open(f"{MAPPE}/s{d}.pkl", "rb")); eur = B["EUR"][0].astype(float)[::10] if "EUR" in B else None
        for p, x in H.items():
            if len(x) < 100 or x[0, 0] > 20000: continue
            a, b = p.split("/"); ref = 1 / eur if eur is not None and b == "EUR" and a not in ("EURC", "EUR") else eur if eur is not None and a in ("EURC", "EUR") and b != "EUR" else None
            for W in (15, 60, 240):
                F = normal(x, W, ref)
                for dk, ds in product((0., .5e-4, 1e-4, 2e-4, 4e-4), (0., .5e-4, 1e-4, 2e-4, 4e-4)):
                    for sag, (lat, andre, g) in dict(normal=(.5, 0., 0.), mellem=(1., .5, 0.), hård=(2., .8, .0009)).items():
                        R.setdefault((p, W, dk, ds, sag), []).append(koer(x[:, 0], x[:, 1], x[:, 2], x[:, 3], F, trin[p], 145., dk, ds, lat, andre, 1, g, 0))
    par = sorted({k[0] for k in R}); print("SM", len(dage), "dage,", len(par), "par,", len(R) // 2, "udgaver", flush=True)
    jan = np.array([d < "2026-07" for d in dage]); print("SM valgt på %d dage før juli, resten er tjek" % jan.sum())
    for sag in ("normal", "mellem", "hård"):
        for p in par:
            z = sorted(((np.mean([v[0] for v, j in zip(R[k], jan if len(R[k]) == len(jan) else [True] * 99) if j or not jan.any()]), k) for k in R if k[0] == p and k[4] == sag), reverse=True)[:4]; alle = [np.mean([v[0] for v in R[k]]) for k in R if k[0] == p and k[4] == sag]; print('SM %s %s: %d af %d udgaver i plus på alle dage, median %+.3f%%/dag' % (sag, p, sum(a > 0 for a in alle), len(alle), 100 * np.median(alle)))
            for m, k in z: v = np.array(R[k]); print("SM %-6s %-10s W=%3d min køb -%.3f%% salg +%.3f%%: valgt %+.3f, alle %+.3f, efter juli %+.3f%%/dag, i plus %d af %d, køb/salg pr. dag %.0f/%.0f, solgt til sidst %.0f%%" % (sag, p, k[1], 100 * k[2], 100 * k[3], 100 * m, 100 * v[:, 0].mean(), 100 * (v[~jan, 0].mean() if len(v) == len(jan) and (~jan).any() else np.nan), (v[:, 0] > 0).sum(), len(v), v[:, 1].mean(), v[:, 2].mean(), 100 * v[:, 3].mean()), flush=True)


if __name__ == "__main__":
    main()
