"""Runde 13, del 8: samme konto som revx6, men botten flytter sine bud hvert sekund med en kurs, der er L sekunder gammel (1-4 s). Det er det, en rigtig bot på en lille server kan.
Er Binance-kursen faldet mere end ARB under vores bud, før vi nåede at flytte det, regnes hele buddet for ramt (andre udnytter det)."""
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from .revx2 import S
from .revx4 import MAPPE
from .revx6 import hent, tael


@nb.njit(cache=True)
def konto(t, w, p, q, sg, M, H, V, L, hmin, c1, dmin, kv, c2, T, andel, K, foran, maker, arb, taker=.0009, start=10800):
    """Giver (afkast, handler, omsætning/kapital, tvangssalg, snit af andel i mønter, dybeste punkt, antal ramt af andre, gevinst derfra målt 5 min. efter)."""
    P, N = M.shape[0], len(t)
    inv, ind, bid, ask, rest = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P)
    cash, n, oms, tv, tid, dyb, i, trin, na, ga = K, 0, 0., 0, 0., 0., 0, 0, 0, 0.
    while i < N and t[i] < start:
        i += 1
    for g in range(start, S - 60):
        k, aktive, slut = g - L, 0, g >= S - 61
        for j in range(P):
            m, h = M[j, k], H[j, k]
            bid[j] = ask[j] = rest[j] = 0.
            if inv[j] > 0:
                alder = g - ind[j]
                if alder > T or slut:
                    x = M[j, g] * (1 - max(H[j, g], .0005) - taker)
                    cash += inv[j] * x; oms += inv[j] * x; inv[j] = 0.; tv += 1
                else:
                    ask[j] = m * (1 + (max(c2 * h, .0002) if alder < T * .5 else 0.))
            if h >= hmin and h > 0 and g < S - 3600 and inv[j] * m < andel * K * .8:
                bid[j] = m * (1 - max(dmin, c1 * h, kv * V[j, k])); aktive += 1
        for j in range(P):
            if bid[j] > 0:
                rest[j] = min(cash / aktive, andel * K - inv[j] * bid[j])
                if bid[j] > M[j, g] * (1 + arb):
                    if inv[j] <= 0:
                        ind[j] = g
                    inv[j] += rest[j] / bid[j]; cash -= rest[j] * (1 + maker); oms += rest[j]; n += 1; na += 1
                    ga += rest[j] * (M[j, min(g + 300, S - 1)] / bid[j] - 1); rest[j] = 0.
            if inv[j] > 0 and ask[j] > 0 and ask[j] < M[j, g] * (1 - arb):
                cash += inv[j] * ask[j] * (1 - maker); oms += inv[j] * ask[j]; inv[j] = 0.; n += 1; na += 1
        while i < N and t[i] < g + 1:
            j = w[i]
            if sg[i] < 0:
                if rest[j] > 0 and p[i] < bid[j] * (1 - 2e-5):
                    b = p[i] * (1 + 2e-5) if foran else bid[j]
                    v = min(rest[j] / b, q[i])
                    if inv[j] <= 0:
                        ind[j] = g
                    inv[j] += v; cash -= v * b * (1 + maker); oms += v * b; rest[j] -= v * b; n += 1
                    if rest[j] < K * 1e-4:
                        rest[j] = 0.
            elif inv[j] > 0 and ask[j] > 0 and p[i] > ask[j] * (1 + 2e-5):
                a = p[i] * (1 - 2e-5) if foran else ask[j]
                v = min(inv[j], q[i])
                inv[j] -= v; cash += v * a * (1 - maker); oms += v * a; n += 1
                if inv[j] * a < K * 2e-4:
                    cash += inv[j] * a * (1 - H[j, g] - taker); inv[j] = 0.
            i += 1
        if g % 60 == 0:
            e = cash
            for j in range(P):
                e += inv[j] * M[j, g]
            dyb = min(dyb, e / K - 1); tid += 1 - cash / e; trin += 1
    return cash / K - 1, n, oms / K, tv, tid / max(trin, 1), dyb, na, ga / K


GITTER = [dict(L=L, hmin=hm, c1=c1, dmin=dm, kv=kv, c2=c2, T=T, andel=an) for L, hm, c1, dm, kv, c2, T, an in itertools.product(
    (1, 2, 4), (.001, .0015, .002), (.6, .9), (.0015, .0025), (0., .3, .6, 1.), (.3, .7), (3600, 14400), (.1, .25))]
KONTI = [(145., 0, 0., .001), (725., 0, 0., .001), (145., 0, 0., .0005), (145., 0, 0., 9.), (145., 1, 0., .001)]
NAVN = ["145 USD", "725 USD", "145 USD, hård (andre rammer os ved 0,05 %)", "145 USD, ingen rammer os", "145 USD, lige foran den anden"]


def en(d):
    n, X, M, H, V = hent(d)
    a = (X[:, 0].copy(), X[:, 4].astype(np.int64), X[:, 1].copy(), X[:, 2].copy(), X[:, 3].copy(), M, H, V)
    return d, n, np.array([[konto(*a, **g, K=K, foran=fo, maker=ma, arb=ar) for g in GITTER] for K, fo, ma, ar in KONTI], np.float32)


def main():
    dage = [d for d in sorted(x[:-4] for x in os.listdir(MAPPE) if x[0] == "2") if os.environ.get("FRA", "") <= d <= os.environ.get("TIL", "9")]
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        R = list(ex.map(en, dage))
    A = np.array([r[2] for r in R])
    np.savez(f"{MAPPE}/konto_{dage[0]}_{dage[-1]}.npz", A=A, dage=dage)
    print("KONTO", len(dage), "dage", dage[0], "til", dage[-1], "|", len(GITTER), "indstillinger | sek.", round(time.time() - t0), flush=True)
    vis = lambda g: " ".join(f"{k}={v}" for k, v in g.items())
    for c in range(len(KONTI)):
        B = A[:, c, :, 0]
        print("KONTO --", NAVN[c], ": snit af alle %+.2f%%/dag, andel i plus %.0f%%" % (100 * B.mean(), 100 * (B.mean(0) > 0).mean()))
        for j in np.argsort(-B.mean(0))[:5]:
            x = A[:, c, j]
            print("KONTO    ", vis(GITTER[j]), "|", tael(x[:, 0]), "| handler %.0f oms. %.1fx tvang %.0f i mønter %.0f%% dybest %+.1f%% ramt %.0f gange %+.2f%%" % (
                x[:, 1].mean(), x[:, 2].mean(), x[:, 3].mean(), 100 * x[:, 4].mean(), 100 * x[:, 5].min(), x[:, 6].mean(), 100 * x[:, 7].mean()))
        for k in GITTER[0]:
            print("KONTO     efter", k, {v: "%+.2f%%" % (100 * B[:, [i for i, g in enumerate(GITTER) if g[k] == v]].mean()) for v in sorted({g[k] for g in GITTER})})


if __name__ == "__main__":
    main()
