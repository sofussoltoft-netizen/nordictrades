"""Kontrol: er de glemte salgsbud ægte, eller går Revolut X' ur bare bagud? Hvis handlernes tidspunkter var for sene, ville folks salg efter et kurshop op også stå til den gamle, lave kurs.
Er salgsbuddene derimod glemt, er købene billige, mens salgene allerede sker til den nye kurs. Måles efter hop på mindst 0,3 % på ét sekund på Binance, op og ned, alle 48 dage."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx

MAPPE = "revxdata"; KANT = np.array([-3, -1, 0, .3, .6, 1, 1.5, 2, 3, 5, 10, 20])


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); navne, X, M, bs, sp, ur = rx.klargoer(H, B); ud = []
    for j in range(len(navne)):
        m = M[j].astype(float); x = X[X[:, 4] == j]; t = x[:, 0]; r = np.zeros(len(m)); r[10:] = m[10:] / m[:-10] - 1
        for tegn in (1, -1):
            g = np.flatnonzero(tegn * r > .003); g = g[g > 108000]
            if not len(g): continue
            g = g[np.r_[True, np.diff(g) > 300]]                                                    # et nyt hop tæller først efter 30 sekunders ro
            for k in g:
                a, b = np.searchsorted(t, (k / 10 - 3, k / 10 + 20))
                for z in range(a, b):
                    nu = min(int(t[z] * 10), len(m) - 1); h = sp[j, max(nu // 10 - 30, 0)]
                    if h > 0: ud.append((tegn, t[z] - k / 10, x[z, 3], x[z, 1] / m[nu] - 1, x[z, 1] / m[max(k - 10, 0)] - 1, m[min(k + 5, len(m) - 1)] / m[k - 10] - 1, h))
    return np.array(ud).reshape(-1, 7)


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); t0 = time.time()
    with ProcessPoolExecutor(4) as ex: A = np.concatenate(list(ex.map(en, dage)))
    print("UR", len(dage), "dage,", len(A), "handler nær et hop | sek.", round(time.time() - t0), flush=True)
    for tegn, hop in ((1, "op"), (-1, "ned")):
        for side, navn in ((1, "køb"), (-1, "salg")):
            for a, b in zip(KANT[:-1], KANT[1:]):
                x = A[(A[:, 0] == tegn) & (A[:, 2] == side) & (A[:, 1] >= a) & (A[:, 1] < b)]
                if len(x) < 20: continue
                n = x[:, 3] * tegn; g = np.mean(x[:, 3] * tegn < -(x[:, 6] + .002)) if side == tegn else np.mean(x[:, 3] * tegn < -(x[:, 6] + .002))
                print("UR hop %-3s %-4s %4.1f til %4.1f s efter: %5d handler, kurs mod Binance nu median %+.2f%% (25/75 %%: %+.2f/%+.2f), mod Binance før hoppet %+.2f%%, hoppet %+.2f%%, halvt spread %.2f%% | andel mindst 0,2 %% dårligere end normalt spread %.0f%%" % (
                    hop, navn, a, b, len(x), 100 * np.median(x[:, 3]), *(100 * np.percentile(x[:, 3], (25, 75))), 100 * np.median(x[:, 4]), 100 * np.median(x[:, 5]), 100 * np.median(x[:, 6]), 100 * g), flush=True)


if __name__ == "__main__":
    main()
