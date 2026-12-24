"""Runde 15, del 7: glemte salgsbud med rigtige punge. I virkeligheden skal man have dollar for at købe i dollar-par og euro for at købe i euro-par. Hvad giver kun dollar, kun euro, eller halvdelen af hver, mod en fælles pung?
Også hvornår på døgnet gevinsten kommer."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from . import revolutx as rx

MAPPE = "revxdata"
PUNGE = {"fælles pung": (1., 1., 1), "kun dollar": (1., 0., 0), "kun euro": (0., 1., 0), "halvt af hver": (.5, .5, 0)}


@nb.njit(cache=True)
def konto(t1, w1, p1, q1, t2, w2, p2, q2, s2, M, bs, H, kt, vl, K, pu, pe, faelles, lat, hv, maker, glid, x=.003, c2=.8, T=7200, taker=.0009, start=108000, slut=rx.TRIN - 610):
    P = M.shape[0]; ejer, siden, salg, kost, ind = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P)
    pung = np.array([K, 0.]) if faelles else np.array([K * pu, K * pe]); v0 = np.zeros(P, np.int64) if faelles else vl
    i, k, n = 0, 0, 0; L = []
    while i < len(t1) and t1[i] * 10 < start: i += 1
    while k < len(t2) and t2[k] * 10 < start: k += 1
    for g in range(start, slut + 1):
        for j in range(P):
            if ejer[j] <= 0: continue
            v = s = 0.; geb = maker
            if g - siden[j] > T * 10 or g == slut:
                v = ejer[j]; s = M[j, g] * (1 - max(H[j, g // 10], .0005)); geb = taker
            else:
                a = M[j, g - lat] * (1 + (max(c2 * H[j, (g - lat) // 10], .0002) if g - siden[j] < T * 5 else 0.))
                if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006): salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
                if salg[j] > 0 and salg[j] < M[j, g] * (1 - bs[j] / 2 - .0011): v = ejer[j]; s = salg[j]
            if v > 0:
                y = v * s * (1 - geb); pung[v0[j]] += y; L.append((siden[j] / 36000, (ind[j] + y - kost[j]) / K)); ejer[j] = salg[j] = kost[j] = ind[j] = 0.
        while i < len(t1) and t1[i] * 10 < g + 1:
            j = w1[i]; kr = p1[i] * (1 + x)
            if g // 10 < rx.S - 3600 and M[j, g - lat - 1] > kr and M[j, g - lat - hv] > kr and H[j, (g - lat) // 10] > 0:
                v = min(pung[v0[j]] / (1 + taker), .25 * K - ejer[j] * p1[i], q1[i] * p1[i])
                if v > 1:
                    if ejer[j] <= 0: siden[j] = g
                    ejer[j] += v / (p1[i] * (1 + glid)); pung[v0[j]] -= v * (1 + taker); kost[j] += v * (1 + taker); n += 1
            i += 1
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; y = v * salg[j] * (1 - maker); pung[v0[j]] += y; ind[j] += y
                if ejer[j] * salg[j] < .05:
                    pung[v0[j]] += ejer[j] * salg[j] * .99; L.append((siden[j] / 36000, (ind[j] - kost[j]) / K)); ejer[j] = salg[j] = kost[j] = ind[j] = 0.
            k += 1
    return pung.sum() / K - 1, n, L


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = rx.klargoer(H, B); kt = np.zeros(len(navne)); vl = np.array([int(s.endswith("EUR")) for s in navne])
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]
    ud, timer = {}, np.zeros((2, 24))
    for K in (145., 725.):
        for m, (navn, (andre, lat, hv, maker, glid)) in enumerate((("som regnet", rx.NORMAL), ("hårdt", rx.HAARDT))):
            Y = X[np.random.default_rng(int(dag.replace("-", ""))).random(len(X)) >= andre]
            for p, (pu, pe, f) in PUNGE.items():
                u, n, L = konto(r[:, 0].copy(), r[:, 3].astype(np.int64), r[:, 1].copy(), r[:, 2].copy(), Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy(), M, bs, sp, kt, vl, K, pu, pe, f, lat, hv, maker, glid)
                ud[(K, navn, p)] = (u, n)
                if K == 145 and p == "fælles pung":
                    for h, y in L: timer[m, int(h)] += y
    return dag, ud, timer, vl.mean()


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(en, dage))
    print("S6", len(dage), "dage | sek.", round(time.time() - t0), "| andel euro-par %.0f%%" % (100 * np.mean([r[3] for r in R])), flush=True)
    for K in (145., 725.):
        for navn in ("som regnet", "hårdt"):
            for p in PUNGE:
                A = np.array([r[1][(K, navn, p)] for r in R]); f = lambda a, b: 100 * np.mean([x[0] for x, r in zip(A, R) if a <= r[0] < b] or [np.nan])
                print("S6 %.0f %-10s %-14s alle %+.2f%%/dag (plus %d af %d) | jan-jun %+.2f, jul-sep %+.2f, okt-dec %+.2f | %.0f køb/dag" % (K, navn, p, 100 * A[:, 0].mean(), (A[:, 0] > 0).sum(), len(A), f("2026-01", "2026-07"), f("2026-07", "2026-10"), f("2026-10", "2027"), A[:, 1].mean()), flush=True)
    T = 100 * np.mean([r[2] for r in R], 0)
    for m, navn in enumerate(("som regnet", "hårdt")):
        print("S6 bidrag pr. time (UTC) %s:" % navn, " ".join("%02d:%+.2f" % (h, T[m, h]) for h in range(3, 24)))


if __name__ == "__main__":
    main()
