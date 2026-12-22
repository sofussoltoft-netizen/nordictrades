"""Runde 30: bedre udgang. Botten venter i dag på, at nogen køber mønten, og sælger ellers til markedspris efter to timer. Når kursen falder på Binance, bliver andres KØBSbud også glemt.
Må botten sælge til et købsbud, der ligger y over (eller under) Binances kurs (0,09 % i gebyr), i stedet for at vente? Og er to timer den rigtige frist, når vi regner strengt?
Hurtig udgave med vilde mønter, kun de 24 dage, valget må se. Vælges på januar-juni hårdt regnet; resten er tjek. Prøves senere på dage, ingen har set."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numba as nb
import numpy as np
from . import revolutx as rx
from .revx_streng import SAG
from .revx_uden import periode
from .revx_vild2 import konto2

MAPPE = "revxdata"
XS, CS, TS, YS = (.003, .004, .006), (0., .8), (1800, 3600, 7200, 14400), (9., -.001, 0., .001, .003)
SAGER = ("som regnet", "mellem", "hårdt")


@nb.njit(cache=True)
def konto3(t1, w1, p1, q1, t2, w2, p2, q2, s2, t3, w3, p3, q3, M, H, kt, K, x, hv, c2, T, y, andel, lat, maker, glid, taker=.0009, start=108000, slut=rx.TRIN - 610):
    """Som konto2 uden snupperi, men med salg til andres købsbud (t3..: hver gang nogen solgte til et bud, hvert prisniveau for sig), når buddet er mindst y over Binance. y = 9 slår det fra."""
    P = M.shape[0]; ejer, siden, salg, liste = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P, np.int64)
    penge, n, L, i, k, l = K, 0, 0, 0, 0, 0; V = np.zeros(3); res = np.zeros(P)
    while i < len(t1) and t1[i] * 10 < start: i += 1
    while k < len(t2) and t2[k] * 10 < start: k += 1
    while l < len(t3) and t3[l] * 10 < start: l += 1
    for g in range(start, slut + 1):
        for z in range(L - 1, -1, -1):
            j = liste[z]; m = M[j, g - lat]; h = H[j, (g - lat) // 10]
            if g - siden[j] > T * 10 or g == slut:
                v = ejer[j] * M[j, g] * (1 - max(H[j, g // 10], .0005) - taker); V[2] += v; penge += v; res[j] += v; ejer[j] = salg[j] = 0.
            else:
                a = m * (1 + (max(c2 * h, .0002) if g - siden[j] < T * 5 else 0.))
                if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006):
                    salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
            if ejer[j] <= 0:
                L -= 1; liste[z] = liste[L]
        while i < len(t1) and t1[i] * 10 < g + 1:
            j = w1[i]; kr = p1[i] * (1 + x)
            if g // 10 < rx.S - 3600 and M[j, g - lat - 1] > kr and M[j, g - lat - hv] > kr and H[j, (g - lat) // 10] > 0:
                v = min(penge / (1 + taker), andel * K - ejer[j] * p1[i], q1[i] * p1[i])
                if v > 1:
                    if ejer[j] <= 0:
                        siden[j] = g; liste[L] = j; L += 1
                    ejer[j] += v / (p1[i] * (1 + glid)); penge -= v * (1 + taker); res[j] -= v * (1 + taker); n += 1
            i += 1
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; V[0] += v * salg[j]; penge += v * salg[j] * (1 - maker); res[j] += v * salg[j] * (1 - maker)
                if ejer[j] * salg[j] < .05:
                    penge += ejer[j] * salg[j] * .99; res[j] += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            k += 1
        while l < len(t3) and t3[l] * 10 < g + 1:
            j = w3[l]
            if y < 1 and ejer[j] > 0 and g - siden[j] >= lat and p3[l] > M[j, g - lat - 1] * (1 + y) and p3[l] > M[j, g - lat - hv] * (1 + y):
                v = min(ejer[j], q3[l]); ejer[j] -= v; e = v * p3[l] * (1 - glid) * (1 - taker); V[1] += v * p3[l]; penge += e; res[j] += e
                if ejer[j] * p3[l] < .05:
                    penge += ejer[j] * p3[l] * .99; res[j] += ejer[j] * p3[l] * .99; ejer[j] = salg[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            l += 1
    return penge, n, V, res


def klar(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))
    A = {**H2, **H}; navne, X, M, bs, sp, ur = rx.klargoer(A, {**B2, **B}); kt = np.array([par.get(s, 0.) for s in navne]); moent = np.array([s.split("/")[0] for s in navne]); top = np.array([s in H for s in navne]); W = np.array([V.get(m, np.zeros(1440, np.float32)) for m in moent])
    def side(g):
        r = np.concatenate([np.c_[(x := A[s])[x[:, 3] == g][:, :3], np.full((x[:, 3] == g).sum(), j)] for j, s in enumerate(navne)]); return r[np.argsort(r[:, 0], kind="stable")]
    r, q = side(1), side(-1); j = r[:, 3].astype(np.int64); r = r[(W[j, np.maximum(r[:, 0].astype(int) // 60 - 1, 0)] >= .15) | top[j]]
    return r, q, X, M, bs, sp, kt, moent


def kol(a): return a[:, 0].copy(), a[:, -1].astype(np.int64), a[:, 1].copy(), a[:, 2].copy()


def en(dag):
    r, q, X, M, bs, sp, kt, moent = klar(dag); fr = int(dag.replace("-", "")); ud = {}; tjek = 0.
    for sag in SAGER:
        andre, lat, hv, maker, glid = SAG[sag]; antal = 2 if andre else 1; rng = [np.random.default_rng(fr * 10 + k) for k in range(antal)]; Y = [X[g.random(len(X)) >= andre] for g in rng]; Q = [q[g.random(len(q)) >= andre] for g in rng]
        for x, c2, T, y in product(XS, CS, TS, YS):
            w = [konto3(*kol(r), *kol(a), a[:, 3].copy(), *kol(b), M, sp, kt, 145., x, hv, c2, T, y, .25, lat, maker, glid) for a, b in zip(Y, Q)]; bm = {}
            for jj, v in enumerate(np.mean([z[3] for z in w], 0) / 145): bm[moent[jj]] = bm.get(moent[jj], 0.) + v
            ud[sag, x, c2, T, y] = (100 * (np.mean([z[0] for z in w]) / 145 - 1), np.mean([z[1] for z in w]), *(np.mean([z[2] for z in w], 0) / 145), 100 * max(bm.values()), 100 * bm.get("INIT", 0.))
            if y == 9 and T == 7200: tjek = max(tjek, abs(w[0][0] - konto2(*kol(r), *kol(Y[0]), Y[0][:, 3].copy(), M, bs, sp, kt, 145., x, 0., hv, c2, T, .25, lat, maker, glid, 0)[0][0]))
    return dag, ud, tjek


def main():
    alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); dage = [d for d in alle[::2] if os.path.exists(f"{MAPPE}/v{d}.pkl")]; dage = dage[:int(os.environ.get("ANTAL", 99))]; t0 = time.time(); en_ = en(dage[0]); print("UD første dag", round(time.time() - t0), "sek. | forskel til konto2", en_[2], flush=True)
    with ProcessPoolExecutor(4) as ex: L = [en_, *ex.map(en, dage[1:])]
    R = {d: u for d, u, _ in L}; P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); U = [*product(XS, CS, TS, YS)]; print("UD", len(dage), "dage,", len(U), "udgaver | sek.", round(time.time() - t0), "| største forskel til konto2", max(t for *_, t in L), flush=True)
    D = {p: [d for d in dage if periode(d) == p] for p in P}; snit = lambda sag, u, dd, i=0: float(np.mean([R[d][(sag, *u)][i] for d in dd])) if dd else np.nan
    def vis(maerke, u):
        for sag in SAGER: print("UD", maerke, u, "%-10s" % sag, " | ".join("%s %+.2f (uden INIT %+.2f, uden bedste %+.2f)" % (p, snit(sag, u, D[p]), snit(sag, u, D[p]) - snit(sag, u, D[p], 6), snit(sag, u, D[p]) - snit(sag, u, D[p], 5)) for p in P), "| køb %.0f, solgt til købere/købsbud/markedet i gange kontoen %.1f/%.1f/%.1f" % tuple(snit(sag, u, dage, i) for i in (1, 2, 3, 4)), flush=True)
    vis("NU", (.004, 0., 7200, 9.))
    for sag in ("hårdt", "mellem"):
        for u in sorted(U, key=lambda u: -snit(sag, u, D["jan-jun"]))[:3]: vis("valgt " + sag, u)
    for navn, i, V in (("x", 0, XS), ("c2", 1, CS), ("frist", 2, TS), ("y", 3, YS)):
        for v in V: print("UD snit over alle udgaver med", navn, v, "|", " | ".join("%s: " % sag + ", ".join("%s %+.2f" % (p, np.mean([snit(sag, u, D[p]) for u in U if u[i] == v])) for p in P) for sag in SAGER), flush=True)


if __name__ == "__main__":
    main()
