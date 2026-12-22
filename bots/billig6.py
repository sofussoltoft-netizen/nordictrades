"""Runde 9b: støjbånd på de K mest urolige af de 52 store aktier, valgt hver måned ud fra de foregående dages udsving (eller systemets eget seneste år). Aktiecfd'er koster ca. 0,03-0,05 % pr. side. 2024-26 vises ikke."""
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
    h = flyt(np.mean([stoej(C, vw, O[:, 0], pc, lagm(ab, n), mu, ev, u) for n in (14, 30, 60, 90) for mu in (1., 1.25, 1.5, 2.) for ev in (6, 12) for u in (0, 1, 2, 3)], 0))
    ud = {}
    for rn, q in (("begge", h), ("køb", np.maximum(h, 0)), ("short", np.minimum(h, 0))):
        g, t, _ = dag(q, r)
        ud[rn] = (g, t)
    dr = np.r_[np.nan, C[1:, -1] / C[:-1, -1] - 1]
    v60 = np.full(len(C), np.nan)
    for i in range(61, len(C)):
        v60[i] = dr[i - 60:i].std()
    oms = lagm((C * a[:, :, 4]).sum(1)[:, None], 60)[:, 0]
    return s, ds, ud, s14, v60, oms


def main():
    X = load("store", range(2016, 2024))
    with ProcessPoolExecutor() as ex:
        R = list(ex.map(en, [(s, *v) for s, v in X.items()]))
    days = np.array(sorted({int(d) for q in R for d in q[1]}))
    y = np.array([date.fromordinal(int(d)).year for d in days])
    md = np.array([date.fromordinal(int(d)).year * 12 + date.fromordinal(int(d)).month for d in days])
    n, D = len(R), len(days)
    F = lambda: np.full((n, D), np.nan)
    G, T, S14, V60, OMS = {k: F() for k in ("begge", "køb", "short")}, {k: F() for k in ("begge", "køb", "short")}, F(), F(), F()
    for i, (_, ds, ud, s14, v60, oms) in enumerate(R):
        j = np.searchsorted(days, ds)
        S14[i, j], V60[i, j], OMS[i, j] = s14, v60, oms
        for k in ud:
            G[k][i, j], T[k][i, j] = ud[k]
    P = [y <= 2020, y >= 2021]
    foerst = np.r_[True, md[1:] != md[:-1]]
    vt = np.minimum(3., .02 / S14)
    egen = np.full((n, D), np.nan)                       # systemets eget resultat de foregående 250 dage
    nt = np.nan_to_num(vt * (G["begge"] - .0004 * T["begge"]))
    cs = np.cumsum(nt, 1)
    egen[:, 251:] = (cs[:, 250:-1] - cs[:, :-251]) / np.maximum(np.array([[1]]), 1)
    egen[np.isnan(V60)] = np.nan
    for navn, M in (("60-dages udsving", V60), ("systemets eget seneste år", egen), ("udsving x omsætning over midten", np.where(OMS > np.nanmedian(OMS, 0), V60, np.nan))):
        for K in (3, 5, 10, 15, 25):
            med = np.zeros((n, D), bool)
            nu = np.zeros(n, bool)
            for d in range(D):
                if foerst[d]:
                    v = np.where(np.isnan(M[:, d]), -9, M[:, d])
                    nu = np.zeros(n, bool); nu[np.argsort(-v)[:K]] = True; nu &= v > -9
                med[:, d] = nu
            for k in ("begge", "køb"):
                ud = []
                for c in (.0002, .0003, .0004, .0006):
                    v = np.where(med, np.nan_to_num(vt * (G[k] - c * T[k])), 0).sum(0) / K
                    ud.append("%s: %s" % (c * 100, " / ".join("%.2f" % sh(v[p]) for p in P)))
                    if c == .0004:
                        ek = " | %%/md ved 2%%-mål %s | pr. år %s" % (" / ".join("%.2f" % (2100 * v[p].mean()) for p in P), {int(q): round(100 * float(v[y == q].sum()), 1) for q in np.unique(y)})
                print("VALGT efter %-34s K %2d %-5s Sharpe ved omkostning i %% pr. side: %s%s" % (navn, K, k, "; ".join(ud), ek), flush=True)
    st = [R[i][0] for i in range(n)]
    print("mest valgte efter udsving (K 10):", sorted(((int(np.isin(d, 1).sum()), s) for s, d in zip(st, (np.argsort(np.argsort(-np.nan_to_num(V60, nan=-9), 0), 0) < 10).astype(int))), reverse=True)[:18])


if __name__ == "__main__":
    main()
