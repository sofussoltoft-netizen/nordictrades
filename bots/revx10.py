"""Runde 13, del 13: den låste regel regnet med Revolut X' egne grænser: højst 10 ordreændringer i sekundet, og penge i åbne bud er bundet.
De farligste ordrer (hvor kursen er løbet fra dem) flyttes først. Ordrer flyttes kun, når de ligger mere end tol skævt. Ændrer ikke reglen, men viser, om den kan køres i praksis."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from .revx2 import S
from .revx4 import MAPPE
from .revx6 import hent, tael
from .revx9 import FASER, VALGT, trin_af


@nb.njit(cache=True)
def konto(t, w, p, q, sg, M, H, V, trin, L, hmin, c1, dmin, kv, c2, T, andel, K, maker, arb, likv, R, tol, taker=.0009, start=10800):
    """Giver (afkast, handler, omsætning, ramt, flytninger, nye ordrer, tab hvor ramt, gevinster, tab)."""
    P, N = M.shape[0], len(t)
    inv, ind, bid, ask, rest, ko = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P)
    ib, ia, pri = np.zeros(P), np.zeros(P), np.zeros(2 * P)
    cash, n, oms, na, fl, ny, vin, tab, i = K, 0, 0., 0, 0, 0, 0., 0., 0
    while i < N and t[i] < start:
        i += 1
    for g in range(start, S - 60):
        k, slut = g - L, g >= S - 61
        aktive = 0
        for j in range(P):
            m, h = M[j, k], H[j, k]
            ib[j] = ia[j] = 0.
            if inv[j] > 0:
                alder = g - ind[j]
                if alder > T or slut:
                    x = M[j, g] * (1 - max(H[j, g], .0005) - taker)
                    y = inv[j] * x - ko[j]; ko[j] = 0.; vin += max(y, 0.); tab += max(-y, 0.)
                    cash += inv[j] * x; oms += inv[j] * x; inv[j] = 0.; ask[j] = 0.; ny += 1
                else:
                    a = m * (1 + (max(c2 * h, .0002) if alder < T * .5 else 0.))
                    ia[j] = np.ceil(a / trin[j] - 1e-9) * trin[j] if trin[j] > 0 else a
            else:
                ask[j] = 0.
            if h >= hmin and h > 0 and g < S - 3600 and inv[j] * m < andel * K * .8:
                b = m * (1 - max(dmin, c1 * h, kv * V[j, k]))
                ib[j] = np.floor(b / trin[j] + 1e-9) * trin[j] if trin[j] > 0 else b
                aktive += 1
            # vigtighed: hvor farligt er det at lade ordren ligge
            z = 0.
            if ib[j] > 0:
                z = .5 * tol + 1e-9 + 1. if rest[j] <= 0 else (2. + 1e3 * (bid[j] / ib[j] - 1) if bid[j] > ib[j] * (1 + tol) else (1. if bid[j] < ib[j] * (1 - 2 * tol) else 0.))
            elif rest[j] > 0:
                z = 1.5
            pri[2 * j] = z
            z = 0.
            if ia[j] > 0:
                z = 1.6 if ask[j] <= 0 else (2. + 1e3 * (ia[j] / ask[j] - 1) if ask[j] < ia[j] * (1 - tol) else (1. if ask[j] > ia[j] * (1 + 2 * tol) else 0.))
            pri[2 * j + 1] = z
        bundet = 0.
        for j in range(P):
            bundet += rest[j]
        for _ in range(R):
            e = np.argmax(pri)
            if pri[e] <= 0:
                break
            j = e // 2; pri[e] = 0.
            if e % 2 == 0:
                bundet -= rest[j]; ny += rest[j] <= 0; fl += 1
                rest[j] = bid[j] = 0.
                if ib[j] > 0:
                    v = min((cash - bundet), cash / max(aktive, 1) * 1.0, andel * K - inv[j] * ib[j])
                    if v > .5:
                        rest[j] = v; bid[j] = ib[j]; bundet += v
            else:
                ny += ask[j] <= 0; fl += 1; ask[j] = ia[j]
        for j in range(P):
            if rest[j] > 0 and bid[j] > M[j, g] * (1 + arb):
                if likv:
                    x = rest[j] / bid[j] * M[j, g] * (1 - max(H[j, g], .0005) - taker) - rest[j] * (1 + maker)
                    cash += x; vin += max(x, 0.); tab += max(-x, 0.); oms += 2 * rest[j]; n += 2
                else:
                    if inv[j] <= 0:
                        ind[j] = g
                    inv[j] += rest[j] / bid[j]; ko[j] += rest[j] * (1 + maker); cash -= rest[j] * (1 + maker); oms += rest[j]; n += 1
                na += 1; rest[j] = 0.
            if inv[j] > 0 and ask[j] > 0 and ask[j] < M[j, g] * (1 - arb):
                x = inv[j] * ask[j] * (1 - maker); y = x - ko[j]; ko[j] = 0.; vin += max(y, 0.); tab += max(-y, 0.)
                cash += x; oms += x; inv[j] = 0.; ask[j] = 0.; n += 1; na += 1
        while i < N and t[i] < g + 1:
            j = w[i]
            if sg[i] < 0:
                if rest[j] > 0 and p[i] < bid[j] * (1 - 2e-5):
                    v = min(rest[j] / bid[j], q[i]) * bid[j]
                    if inv[j] <= 0:
                        ind[j] = g
                    inv[j] += v / bid[j]; ko[j] += v * (1 + maker); cash -= v * (1 + maker); oms += v; rest[j] -= v; n += 1
                    if rest[j] < .5:
                        rest[j] = 0.
            elif inv[j] > 0 and ask[j] > 0 and p[i] > ask[j] * (1 + 2e-5):
                v = min(inv[j], q[i])
                y = v * ask[j] * (1 - maker) - ko[j] * v / inv[j]; ko[j] *= 1 - v / inv[j]; vin += max(y, 0.); tab += max(-y, 0.)
                inv[j] -= v; cash += v * ask[j] * (1 - maker); oms += v * ask[j]; n += 1
                if inv[j] * ask[j] < K * 2e-4:
                    x = inv[j] * ask[j] * (1 - H[j, g] - taker); y = x - ko[j]; ko[j] = 0.; vin += max(y, 0.); tab += max(-y, 0.)
                    cash += x; inv[j] = 0.; ask[j] = 0.
            i += 1
    e = cash
    for j in range(P):
        e += inv[j] * M[j, S - 61]
    return e / K - 1, n, oms / K, na, fl, ny, vin / K, tab / K


KONTI = {"145 USD": (145., 0., .001, 0), "725 USD": (725., 0., .001, 0), "725 USD, hård": (725., 0., .001, 1), "725 USD, gebyr 0,09 %": (725., .0009, .001, 0), "1450 USD": (1450., 0., .001, 0)}
GR = [(1, 10, .0003), (1, 10, .001), (1, 5, .0005), (1, 1000, .0), (2, 10, .0005)]                    # (forsinkelse, flytninger pr. sekund, tolerance)


def en(x):
    d, trin = x
    n, X, M, H, V = hent(d)
    a = (X[:, 0].copy(), X[:, 4].astype(np.int64), X[:, 1].copy(), X[:, 2].copy(), X[:, 3].copy(), M, H, V, np.array([trin.get(s, 0.) for s in n]))
    return [[konto(*a, **dict(VALGT, L=L), K=K, maker=ma, arb=ar, likv=li, R=R, tol=tol) for L, R, tol in GR] for K, ma, ar, li in KONTI.values()]


def main():
    fra, til = FASER[os.environ.get("FASE", "valg")]
    dage = [d for d in sorted(x[:-4] for x in os.listdir(MAPPE) if x[0] == "2") if fra <= d <= til]
    trin = trin_af(); t0 = time.time()
    with ProcessPoolExecutor() as ex:
        A = np.array(list(ex.map(en, [(d, trin) for d in dage])))
    print("PRAKSIS", len(dage), "dage", dage, "sek.", round(time.time() - t0))
    for c, navn in enumerate(KONTI):
        for b, (L, R, tol) in enumerate(GR):
            x = A[:, c, b]
            print("PRAKSIS %-22s kurs %d s gammel, højst %4d flytninger/s, tolerance %.2f%% | %s | handler %.0f oms. %.1fx ramt %.0f, flytninger %.0f nye ordrer %.0f, gevinster %.2f%% tab %.2f%% | %s" % (
                navn, L, R, 100 * tol, tael(x[:, 0]), x[:, 1].mean(), x[:, 2].mean(), x[:, 3].mean(), x[:, 4].mean(), x[:, 5].mean(), 100 * x[:, 6].mean(), 100 * x[:, 7].mean(), " ".join("%+.2f" % (100 * q) for q in x[:, 0])), flush=True)


if __name__ == "__main__":
    main()
