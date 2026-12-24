"""Runde 13, del 3: en lille konto, der stiller faste bud på Revolut X. Køber under Binances kurs, sælger over den, sælger resten til markedspris efter en frist og altid ved døgnets slut.
Buddet handles kun, når en anden solgte billigere end vores bud (eller købte dyrere end vores salgsordre), og højst for det beløb, den anden handlede for.
Alt, vi stiller bud ud fra, er L sekunder gammelt. Forholdet mellem USDT og dollar/euro findes kun ud fra den seneste times handler."""
import itertools
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from .revx2 import S, fair

TAKER = .0009
MAPPE = "revxdata"


@nb.njit(cache=True)
def dag(t, p, q, sg, F, d1, d2, L, tmax, kapital, halv, maker, eps, start):
    """Én dag, ét par. Giver (afkast af kapitalen, handler, omsætning/kapital, tvangssalg, andel af tiden med beholdning, dybeste punkt)."""
    cash, inv, ind, n, oms, tv, tid, dyb = kapital, 0., -1., 0, 0., 0, 0., 0.
    for i in range(len(t)):
        k = int(t[i])
        if k < start or k >= S - 120:
            continue
        if inv > 0 and t[i] - ind > tmax:                      # fristen er nået: sælg til markedspris
            u = min(int(ind + tmax), S - 121)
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
        dyb = min(dyb, cash + inv * F[k] - kapital)
    if inv > 0:
        u = min(int(ind + tmax), S - 121)
        cash += inv * F[u] * (1 - halv - TAKER); oms += inv * F[u]; tv += 1; tid += u - ind
    return cash / kapital - 1, n, oms / kapital, tv, tid / S, dyb / kapital


def basis(D, B, q):
    """Kun handler fra den foregående time. Før kl. 1 bruges de første handler, men der handles ikke der."""
    x = [(t, p / fair(D, B, f"{b}/{q}")[int(t)]) for b in ("BTC", "ETH", "SOL", "XRP") if f"{b}/{q}" in D for t, p, *_ in D[f"{b}/{q}"]]
    if len(x) < 50:                                             # for få handler i de store par: brug alle par
        x = [(t, p / fair(D, B, s)[int(t)]) for s in D if s.endswith("/" + q) for t, p, *_ in D[s]]
    x = np.array(sorted(x)); ud = np.full(S, np.median(x[:200, 1]))
    for h in range(300, S, 300):
        a, b = np.searchsorted(x[:, 0], (h - 3600, h))
        if b - a >= 10:
            ud[h:h + 300] = np.median(x[a:b, 1])
        else:
            ud[h:h + 300] = ud[h - 1]
    return ud


def lokal(x, F):
    """Parrets egen skævhed mod Binance: midt mellem køb og salg de foregående to timer (0, hvis der er for få)."""
    ud = np.zeros(S); k = x[:, 0].astype(int); r = x[:, 1] / F[k] - 1
    kb, sl = x[:, 3] > 0, x[:, 3] < 0
    tk, rk, ts, rs = x[kb, 0], r[kb], x[sl, 0], r[sl]
    for h in range(600, S, 300):
        a, b = np.searchsorted(tk, (h - 7200, h)); c, d = np.searchsorted(ts, (h - 7200, h))
        if b - a >= 5 and d - c >= 5:
            ud[h:h + 300] = np.clip((np.median(rk[a:b]) + np.median(rs[c:d])) / 2, -.005, .005)
        else:
            ud[h:h + 300] = ud[h - 1]
    return ud


def hent(d):
    D, B = pickle.load(open(f"{MAPPE}/{d}.pkl", "rb")), pickle.load(open(f"{MAPPE}/b{d}.pkl", "rb"))
    ba, ud = {q: basis(D, B, q) for q in ("USD", "EUR")}, []
    for s, x in D.items():
        if len(x) < 20:
            continue
        F = fair(D, B, s) * ba[s.split("/")[1]]
        if not np.isfinite(F).any():
            continue
        F = np.where(np.isfinite(F), F, F[np.isfinite(F)][0])
        k = x[:, 0].astype(int)
        h = float(np.clip(np.median(x[:, 3] * (x[:, 1] / F[k] - 1)), .0002, .03))
        ud.append((d, s, x, F, lokal(x, F), h))
    return ud


GITTER = list(itertools.product((.001, .0015, .002, .003, .005), (.0005, .001, .002, .003), (3, 15), (1800, 7200, 28800), (0, 1), (20., 100.)))


def en(d):
    ud = {}
    for d, s, x, F, lo, h in hent(d):
        FL = F * (1 + lo)
        ud[s] = (h, len(x), np.array([dag(x[:, 0], x[:, 1], x[:, 2], x[:, 3], FL if lk else F, d1, d2, L, tm, kap, h, 0., 2e-5, 3600) for d1, d2, L, tm, lk, kap in GITTER]))
    return d, ud


def main():
    dage = sorted(x[:-4] for x in os.listdir(MAPPE) if x[0] == "2")
    with ProcessPoolExecutor() as ex:
        R = dict(ex.map(en, dage))
    pickle.dump(R, open(f"{MAPPE}/kreds.pkl", "wb"))
    print(len(dage), "dage,", len({s for r in R.values() for s in r}), "par,", len(GITTER), "indstillinger", flush=True)
    A = np.array([np.mean([v[2][:, 0] for v in R[d].values()], 0) for d in dage])            # dage x indstillinger, snit over alle par
    for j in np.argsort(-A.mean(0))[:12]:
        d1, d2, L, tm, lk, kap = GITTER[j]
        print("KREDS alle par | køb %.2f%% under, salg %.2f%% over, %2ds gammel, frist %.1ft, egen skævhed %d, %3.0f pr. par | afkast/dag %+.2f%% værste dag %+.2f%%" % (100 * d1, 100 * d2, L, tm / 3600, lk, kap, 100 * A[:, j].mean(), 100 * A[:, j].min()))
    for ix in ((.002, .001, 15, 7200, 1, 100.), (.002, .001, 3, 7200, 1, 100.), (.003, .001, 15, 7200, 1, 100.), (.002, .001, 15, 7200, 1, 20.), (.002, .001, 15, 7200, 0, 100.)):
        j = GITTER.index(ix)
        print("KREDS fast indstilling", ix, "afkast/dag pr. dag:", " ".join("%+.2f%%" % (100 * x) for x in A[:, j]))
        L = []
        for s in {s for r in R.values() for s in r}:
            z = np.array([R[d][s][2][j] for d in dage if s in R[d]])
            L.append((z[:, 0].mean(), s, np.mean([R[d][s][0] for d in dage if s in R[d]]), z))
        for a, s, h, z in sorted(L, reverse=True)[:60] if ix == (.002, .001, 15, 7200, 1, 100.) else []:
            print("PARDAG %-10s halvt spread %.3f%% | afkast/dag %s | handler %.0f, omsætning %.1fx, tvangssalg %.1f, tid med beholdning %.0f%%, dybest %.1f%%" % (s, 100 * h, " ".join("%+.2f%%" % (100 * x) for x in z[:, 0]), *z[:, 1:4].mean(0), 100 * z[:, 4].mean(), 100 * z[:, 5].min()))


if __name__ == "__main__":
    main()
