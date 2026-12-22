"""Runde 15, del 6: hvor kommer gevinsten fra i glemte salgsbud? Hver dags resultat deles i fire: hvor billigt vi købte mod Binance, hvad kursen gjorde, mens vi ejede mønten, hvor dyrt vi solgte, og gebyr.
Kommer gevinsten kun fra kursens bevægelse, er det held. Kommer den fra købet, er det en rigtig fordel."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from . import revolutx as rx

MAPPE = "revxdata"


@nb.njit(cache=True)
def konto(t1, w1, p1, q1, t2, w2, p2, q2, s2, M, bs, H, kt, K, lat, hv, maker, glid, x=.003, c2=.8, T=7200, taker=.0009, start=108000, slut=rx.TRIN - 610):
    """Som rx.glemte, men giver også (billigt købt, kursen undervejs, dyrt solgt, gebyr) som andel af kontoen, og hver handel: (par, trin købt, sekunder ejet, resultat)."""
    P = M.shape[0]; ejer, siden, salg, mk, kost, ind = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P)
    penge, i, k = K, 0, 0; D = np.zeros(4); L = []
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
                if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006):
                    salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
                if salg[j] > 0 and salg[j] < M[j, g] * (1 - bs[j] / 2 - .0011):
                    v = ejer[j]; s = salg[j]
            if v > 0:
                D[1] += v * M[j, g] - mk[j]; D[2] += v * (s - M[j, g]); D[3] -= v * s * geb; y = v * s * (1 - geb); penge += y; ind[j] += y
                L.append((float(j), siden[j], (g - siden[j]) / 10, ind[j] / kost[j] - 1)); ejer[j] = salg[j] = mk[j] = kost[j] = ind[j] = 0.
        while i < len(t1) and t1[i] * 10 < g + 1:
            j = w1[i]; kr = p1[i] * (1 + x)
            if g // 10 < rx.S - 3600 and M[j, g - lat - 1] > kr and M[j, g - lat - hv] > kr and H[j, (g - lat) // 10] > 0:
                v = min(penge / (1 + taker), .25 * K - ejer[j] * p1[i], q1[i] * p1[i])
                if v > 1:
                    if ejer[j] <= 0: siden[j] = g
                    n = v / (p1[i] * (1 + glid)); ejer[j] += n; penge -= v * (1 + taker); mk[j] += n * M[j, g]; D[0] += n * M[j, g] - v; D[3] -= v * taker; kost[j] += v * (1 + taker)
            i += 1
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); s = salg[j]; D[1] += v * M[j, g] - mk[j] * v / ejer[j]; D[2] += v * (s - M[j, g]); D[3] -= v * s * maker; mk[j] -= mk[j] * v / ejer[j]; ejer[j] -= v; y = v * s * (1 - maker); penge += y; ind[j] += y
                if ejer[j] * s < .05:
                    penge += ejer[j] * s * .99; L.append((float(j), siden[j], (g - siden[j]) / 10, ind[j] / kost[j] - 1)); ejer[j] = salg[j] = mk[j] = kost[j] = ind[j] = 0.
            k += 1
    return penge / K - 1, D / K, L


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = rx.klargoer(H, B); kt = np.zeros(len(navne)); btc = np.mean(M[:, -610] / M[:, 108000] - 1)
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]
    ud = []
    for K in (145., 725.):
        for andre, lat, hv, maker, glid in (rx.NORMAL, rx.HAARDT):
            Y = X[np.random.default_rng(int(dag.replace("-", ""))).random(len(X)) >= andre]
            u, D, L = konto(r[:, 0].copy(), r[:, 3].astype(np.int64), r[:, 1].copy(), r[:, 2].copy(), Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy(), M, bs, sp, kt, K, lat, hv, maker, glid)
            ud.append((u, D, np.array(L).reshape(-1, 4)))
    return dag, btc, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(en, dage))
    print("S4", len(dage), "dage | sek.", round(time.time() - t0), flush=True)
    for c, navn in enumerate(("145 som regnet", "145 hårdt", "725 som regnet", "725 hårdt")):
        for pn, fra, til in (("jan-jun", "2026-01", "2026-07"), ("jul-sep", "2026-07", "2026-10"), ("okt-dec", "2026-10", "2027"), ("alle", "2026-01", "2027")):
            Q = [r for r in R if fra <= r[0] < til]
            if not Q: continue
            u = np.array([r[2][c][0] for r in Q]); D = np.array([r[2][c][1] for r in Q]).mean(0); L = np.concatenate([r[2][c][2] for r in Q]); b = np.array([r[1] for r in Q])
            print("S4 %-15s %-8s %2d dage: %+.2f%%/dag (median %+.2f, plus %d) = købt billigt %+.2f, kursen undervejs %+.2f, solgt dyrt %+.2f, gebyr %+.2f | pr. handel %+.2f%% (median %+.2f, plus %.0f%%, værst %+.1f%%), %.0f handler/dag, ejet median %.0f min | mønterne samlet %+.2f%%/dag, sammenhæng med dagens resultat %.2f" % (
                navn, pn, len(Q), 100 * u.mean(), 100 * np.median(u), (u > 0).sum(), *100 * D, 100 * L[:, 3].mean(), 100 * np.median(L[:, 3]), 100 * (L[:, 3] > 0).mean(), 100 * L[:, 3].min(), len(L) / len(Q), np.median(L[:, 2]) / 60, 100 * b.mean(), np.corrcoef(u, b)[0, 1]), flush=True)
    ned = [r for r in R if r[1] < 0]
    print("S4 dage hvor mønterne faldt:", len(ned), "| snit pr. dag", " / ".join("%+.2f%% (plus %d)" % (100 * np.mean([r[2][c][0] for r in ned]), sum(r[2][c][0] > 0 for r in ned)) for c in range(4)))


if __name__ == "__main__":
    main()
