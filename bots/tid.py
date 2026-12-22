"""Runde 5b: faste tidspunkter på døgnet og store ryk på 24-timers kurser. Alt åbnes efter kl. 1 og lukkes før kl. 22 dansk tid, så der er intet natgebyr.
Barerne lige omkring børsernes pause kl. 23-24 bruges ikke, for dér er spreadet stort og kurserne misvisende."""
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numba as nb
import numpy as np
from .billig import lagm
from .cfd import LAAST, NY, OMK, PER, session, sh

START = 19   # kl. 19 i New York dagen før = kl. 1 i Danmark


def en(m):
    x = pickle.load(open(f"cfddata/{m}.pkl", "rb"))
    ds, a = session(x, NY, (START - 24) * 60, 16 * 60 + 50)
    if len(ds) < 500:
        return m, None, None
    O, C = a[:, :, 0], a[:, :, 3]
    D, T = C.shape
    c = OMK[m][0]
    dag = np.r_[np.nan, C[1:, -1] / C[:-1, -1] - 1]              # fra i går kl. 22 til i dag kl. 22
    us = C[:, -1] / O[:, (14 * 60 + 30) // 5] - 1                # USA's dag kl. 15.30-21.50
    gu, gd = np.r_[np.nan, us[:-1]], np.r_[np.nan, dag[:-1]]     # kendt kl. 1
    v = lagm(np.abs(np.nan_to_num(dag))[:, None], 20)[:, 0]
    v1 = lagm(np.abs(np.nan_to_num(dag))[:, None], 120)[:, 0]
    B = {"alle dage": np.ones(D, bool), "efter fald i USA": gu < 0, "efter stigning i USA": gu > 0, "efter stort fald": gd < -v, "urolig": v > v1, "rolig": v <= v1}
    ud = {}
    for s in range(0, 22):
        for L in (1, 2, 3, 4, 6, 8, 10, 13, 16, 20):
            i, j = s * 12, min((s + L) * 12, T) - 1
            if (s + L) * 12 > T + 6:
                continue
            r = C[:, j] / O[:, i] - 1
            for bn, b in B.items():
                for rn, q in (("køb", 1), ("short", -1)):
                    ud[f"kl. {(START + 6 + s) % 24:02d} i {L} timer", bn, rn] = (np.where(b, q * r, 0), np.where(b, 2 * c, 0))
    # store ryk
    r5 = C / O - 1
    sd = lagm(np.abs(r5), 30)
    for k in (3, 5, 8):
        for hold in (3, 6, 12, 24):
            for wn, w0, w1 in (("hele døgnet", 12, T - 30), ("Europa kl. 8-15", 84, 168), ("USA kl. 15.30-21", 174, T - 30)):
                g, t = ryk(r5, sd, O, C, k, hold, w0, w1)
                for rn, q in (("følg", 1), ("imod", -1)):
                    ud[f"ryk over {k}x, hold {hold * 5} min", wn, rn] = (q * g, 2 * c * t)
    return m, ds, ud


@nb.njit(cache=True)
def ryk(r5, sd, O, C, k, hold, w0, w1):
    D, T = O.shape
    g, n = np.zeros(D), np.zeros(D)
    for d in range(D):
        t = w0
        while t < min(w1, T - hold - 1):
            if sd[d, t] > 0 and abs(r5[d, t]) > k * sd[d, t]:
                g[d] += np.sign(r5[d, t]) * (C[d, t + hold] / O[d, t + 1] - 1); n[d] += 1
                t += hold
            t += 1
    return g, n


def main():
    M = [m for m in OMK if os.path.exists(f"cfddata/{m}.pkl")]
    with ProcessPoolExecutor() as ex:
        R = [r for r in ex.map(en, M) if r[1] is not None]
    K, S, E = [], [], []
    for m, ds, ud in R:
        y = np.array([date.fromordinal(int(d)).year for d in ds])
        P = [(y >= A) & (y <= B) for A, B in PER]
        for k, (g, t) in ud.items():
            if (g[P[1]] != 0).sum() < 60:
                continue
            K.append((m,) + k)
            S.append([sh((g - f * t)[z]) for f in (1, 2.5) for z in P])
            E.append([2100 * (g - t)[z].mean() for z in P])
    S, E, n = np.nan_to_num(np.array(S), nan=-9), np.array(E), len(PER)
    for navn, f in (("faste tidspunkter", lambda k: k[1][:2] == "kl"), ("store ryk", lambda k: k[1][:3] == "ryk")):
        ix = np.array([i for i, k in enumerate(K) if f(k)])
        s = S[ix]
        va, vh = (4 * s[:, 0] + 5 * s[:, 1]) / 9, (4 * s[:, n] + 5 * s[:, n + 1]) / 9
        print(f"\n== {navn}: {len(ix)} varianter; Sharpe>1 i valg {(va > 1).sum()}, også tjek {((va > 1) & (s[:, 2] > 1)).sum()}, begge hårdt {((vh > 1) & (s[:, n + 2] > 1)).sum()}")
        o = np.argsort(-va)
        for q in (20, 100, 500):
            print("  de %d bedste i valget: %.2f -> tjek %.2f (hårdt %.2f)" % (q, va[o[:q]].mean(), s[o[:q], 2].mean(), s[o[:q], n + 2].mean()))
        for i in np.argsort(-s[:, :3].min(1))[:30]:
            print("  normal", " ".join("%5.2f" % q for q in s[i, :n]), "| hårdt", " ".join("%5.2f" % q for q in s[i, n:]), "| %/md ved 1x", " ".join("%.2f" % q for q in E[ix[i]]), K[ix[i]])
    print("\n== Nasdaq, S&P, DAX, guld: køb alle dage, normal 2012-15 / 2016-20 / 2021-23")
    for i, k in enumerate(K):
        if k[0] in ("nsxusd", "spxusd", "grxeur", "xauusd") and k[2] in ("alle dage", "efter fald i USA") and k[3] == "køb" and k[1] in [f"kl. {a:02d} i {b} timer" for a, b in ((1, 13), (1, 8), (1, 6), (7, 1), (8, 1), (8, 2), (7, 8), (1, 20), (15, 6), (1, 10))]:
            print("  ", " ".join("%5.2f" % q for q in S[i]), "| %/md", " ".join("%.2f" % q for q in E[i]), k)


if __name__ == "__main__":
    main()
