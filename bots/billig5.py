"""Runde 9: støjbånd (samme 128 varianter som på Nasdaq, slået sammen) på 52 store amerikanske aktier, hver for sig og som samlet portefølje. 2024-26 vises ikke."""
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
from .billig import lagm, load
from .billig2 import grund, stoej
from .billig3 import dag, flyt, sh


def en(x):
    s, ds, a = x
    O, C, r, pc, vw, s14 = grund(a)
    ab = np.abs(C / O[:, :1] - 1)
    vt = np.nan_to_num(np.minimum(4, .02 / s14))
    ud = {}
    for navn, mus in (("alle 128", (1., 1.25, 1.5, 2.)), ("bredt bånd", (2., 3.))):
        h = flyt(np.mean([stoej(C, vw, O[:, 0], pc, lagm(ab, n), mu, ev, u) for n in (14, 30, 60, 90) for mu in mus for ev in (6, 12) for u in (0, 1, 2, 3)], 0))
        for rn, q in (("begge", h), ("køb", np.maximum(h, 0)), ("short", np.minimum(h, 0))):
            g, t, _ = dag(q, r)
            ud[navn, rn] = (vt * g, vt * t)
    return s, ds, ud


def main():
    X = load("store", range(2016, 2024))
    with ProcessPoolExecutor() as ex:
        R = list(ex.map(en, [(s, *v) for s, v in X.items()]))
    days = np.array(sorted({int(d) for _, ds, _ in R for d in ds}))
    y = np.array([date.fromordinal(int(d)).year for d in days])
    P = [y <= 2020, y >= 2021]
    for k in R[0][2]:
        G, T = np.full((len(R), len(days)), np.nan), np.full((len(R), len(days)), np.nan)
        for i, (_, ds, ud) in enumerate(R):
            j = np.searchsorted(days, ds)
            G[i, j], T[i, j] = ud[k]
        print("STORE", k, "handlet %.1f gange kontoen pr. dag pr. aktie" % np.nanmean(T))
        for c in (0, .0001, .0002, .0004):
            v = np.nanmean(G - c * T, 0)
            print("   hele porteføljen, omkostning %.2f%% pr. side: Sharpe %s | %%/md ved 1x %s" % (100 * c, " / ".join("%.2f" % sh(v[p]) for p in P), " / ".join("%.2f" % (2100 * v[p].mean()) for p in P)), "| pr. år", {int(q): round(100 * float(v[y == q].sum()), 1) for q in np.unique(y)}, flush=True)
        S = np.array([[sh(np.nan_to_num(G[i, p] - .0002 * T[i, p])) for p in P] for i in range(len(R))])
        o = np.argsort(-S[:, 0])
        print("   10 bedste aktier i valget (0,02%%): %s" % ", ".join("%s %.2f/%.2f" % (R[i][0], *S[i]) for i in o[:10]), "| snit af alle %.2f/%.2f" % tuple(S.mean(0)), "| sammenhæng %.2f" % np.corrcoef(S.T)[0, 1])
        v = np.nanmean((G - .0002 * T)[o[:10]], 0)
        print("   de 10 som portefølje: Sharpe %s" % " / ".join("%.2f" % sh(v[p]) for p in P), flush=True)


if __name__ == "__main__":
    main()
