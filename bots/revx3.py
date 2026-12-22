"""Runde 13, del 3: en lille konto, der stiller faste bud på Revolut X. Køber under Binances kurs, sælger over den, sælger resten til markedspris efter højst et par timer og altid ved døgnets slut.
Buddet handles kun, når en anden solgte billigere end vores bud (eller købte dyrere end vores salgsordre), og højst for det beløb, den anden handlede for."""
import os
import pickle
import sys

import numba as nb
import numpy as np
from .revx2 import S, basis, fair

TAKER = .0009


@nb.njit(cache=True)
def dag(t, p, q, sg, F, d1, d2, L, tmax, kapital, halv, maker, eps):
    """Afkast af kapitalen på én dag for ét par. (gevinst, handler, omsætning, tvangssalg, tid med beholdning)"""
    cash, inv, ind, kost, n, oms, tv, tid, sidst = kapital, 0., -1., 0., 0, 0., 0, 0., 0.
    for i in range(len(t)):
        k = int(t[i])
        if k < 130 or k >= S - 600:
            continue
        # for gammel beholdning sælges til markedspris, så snart fristen er nået
        if inv > 0 and t[i] - ind > tmax:
            u = min(int(ind + tmax), S - 601)
            x = F[u] * (1 - halv - TAKER)
            cash += inv * x; oms += inv * x; inv = 0.; tv += 1; tid += tmax
        ref = F[k - L]
        if sg[i] < 0:
            b = ref * (1 - d1)
            if p[i] < b * (1 - eps) and cash > kapital * .02:
                v = min(cash / (b * (1 + maker)), q[i])
                cash -= v * b * (1 + maker); oms += v * b; n += 1
                if inv <= 0:
                    ind = t[i]
                inv += v
        elif inv > 0:
            a = ref * (1 + d2)
            if p[i] > a * (1 + eps):
                v = min(inv, q[i])
                cash += v * a * (1 - maker); oms += v * a; n += 1; inv -= v
                if inv * a < kapital * .001:
                    cash += inv * a * (1 - halv - TAKER); inv = 0.; tid += t[i] - ind
    if inv > 0:
        u = min(int(ind + tmax), S - 601)
        cash += inv * F[u] * (1 - halv - TAKER); oms += inv * F[u]; tv += 1; tid += u - ind
    return cash / kapital - 1, n, oms / kapital, tv, tid / S


def hent():
    """[(dag, par, t, p, q, sg, F, halvt spread)]"""
    ud = []
    for d in sorted(x[:-4] for x in os.listdir("revxdata") if x[0] == "2"):
        D, B = pickle.load(open(f"revxdata/{d}.pkl", "rb")), pickle.load(open(f"revxdata/b{d}.pkl", "rb"))
        ba = {q: basis(D, B, q) for q in ("USD", "EUR")}
        for s, x in D.items():
            if len(x) < 5:
                continue
            F = fair(D, B, s) * ba[s.split("/")[1]]
            F = np.where(np.isfinite(F), F, F[np.isfinite(F)][0])
            k = x[:, 0].astype(int)
            h = np.clip(np.median(x[:, 3] * (x[:, 1] / F[k] - 1)), .0002, .03)        # typisk halvt spread den dag
            ud.append((d, s, x[:, 0], x[:, 1], x[:, 2], x[:, 3], F, float(h)))
    return ud


def main():
    X = hent()
    dage = sorted({x[0] for x in X}); par = sorted({x[1] for x in X})
    print(len(dage), "dage,", len(par), "par", flush=True)
    for kap in (20., 100.):
        for d1 in (.001, .002, .003, .005, .008):
            for d2 in (0., .001, .002, .004):
                for L in (3, 20):
                    for tmax in (1800, 7200, 28800):
                        R = np.full((len(dage), len(par)), np.nan); N = np.zeros_like(R); T = np.zeros_like(R); O = np.zeros_like(R)
                        for d, s, t, p, q, sg, F, h in X:
                            i, j = dage.index(d), par.index(s)
                            R[i, j], N[i, j], O[i, j], T[i, j], _ = dag(t, p, q, sg, F, d1, d2, L, tmax, kap, h, 0., 2e-5)
                        m = np.nanmean(R, 1)
                        print("KREDS kapital pr. par %3.0f køb %.1f%% under, salg %.1f%% over, %2ds, frist %4.1ft | afkast/dag snit %+.3f%% værste %+.3f%% | handler/dag pr. par %.1f, tvangssalg %.1f, omsætning %.1fx | %% par i plus %.0f"
                              % (kap, 100 * d1, 100 * d2, L, tmax / 3600, 100 * m.mean(), 100 * m.min(), N.sum() / np.isfinite(R).sum(), T.sum() / np.isfinite(R).sum(), O.sum() / np.isfinite(R).sum(), 100 * (np.nanmean(R, 0) > 0).mean()), flush=True)


if __name__ == "__main__":
    main()
