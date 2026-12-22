"""Runde 15, del 2: én lille konto, der køber andres glemte salgsbud (0,09 % i gebyr) og sætter mønten til salg med et fast bud (0 %). Alt sælges samme dag.
Vi tager kun et salgsbud, som nogen faktisk købte lidt senere, og kun hvis det allerede var forældet, da vores ordre skulle være sendt. FASE=valg: gitter på januar-juni. Ellers REGLER på alle dage."""
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from . import fastebud as fb
from .revx6 import tael
from .revx9 import trin_af

MAPPE = "revxdata"


@nb.njit(cache=True)
def konto(t1, w1, p1, q1, t2, w2, p2, q2, s2, M, bs, H, kt, K, x, xh, hv, c2, T, andel, lat=3, taker=.0009, start=108000, slut=fb.TRIN - 610):
    """t1..: enkelte køb (hvert prisniveau for sig). t2..: samlede ordrer til vores faste salg. Giver (saldo, køb, omsat, solgt til markedet)."""
    P = M.shape[0]; ejer, siden, salg, liste = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P, np.int64)
    penge, n, oms, tv, L, i, k = K, 0, 0., 0, 0, 0, 0
    while i < len(t1) and t1[i] * 10 < start: i += 1
    while k < len(t2) and t2[k] * 10 < start: k += 1
    for g in range(start, slut + 1):
        for z in range(L - 1, -1, -1):
            j = liste[z]; m = M[j, g - lat]; h = H[j, (g - lat) // 10]
            if g - siden[j] > T * 10 or g == slut:
                y = ejer[j] * M[j, g] * (1 - max(H[j, g // 10], .0005) - taker); penge += y; oms += y; ejer[j] = salg[j] = 0.; tv += 1
            else:
                a = m * (1 + (max(c2 * h, .0002) if g - siden[j] < T * 5 else 0.))
                if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006):
                    salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
                if salg[j] > 0 and salg[j] < M[j, g] * (1 - bs[j] / 2 - .0011):
                    penge += ejer[j] * salg[j]; oms += ejer[j] * salg[j]; ejer[j] = salg[j] = 0.
            if ejer[j] <= 0:
                L -= 1; liste[z] = liste[L]
        while i < len(t1) and t1[i] * 10 < g + 1:
            j = w1[i]; kr = p1[i] * (1 + x + xh * H[j, (g - lat) // 10])
            if g // 10 < fb.S - 3600 and M[j, g - lat - 1] > kr and M[j, g - lat - hv] > kr and H[j, (g - lat) // 10] > 0:
                v = min(penge / (1 + taker), andel * K - ejer[j] * p1[i], q1[i] * p1[i])
                if v > 1:
                    if ejer[j] <= 0:
                        siden[j] = g; liste[L] = j; L += 1
                    ejer[j] += v / p1[i]; penge -= v * (1 + taker); oms += v; n += 1
            i += 1
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; penge += v * salg[j]; oms += v * salg[j]
                if ejer[j] * salg[j] < .05:
                    penge += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            k += 1
    return penge, n, oms, tv


GITTER = [dict(x=x, xh=xh, hv=hv, c2=c2, T=T) for x, xh, hv, c2, T in itertools.product((.0015, .002, .003, .005), (0., .5, 1.), (1, 10, 20, 50), (0., .4, .8), (1800, 7200, 14400))]
KONTI = [("1.000 kr", 145., 0.), ("1.000 kr, andre tager halvdelen af vores salg", 145., .5), ("5.000 kr", 725., 0.), ("5.000 kr, andre tager halvdelen af vores salg", 725., .5)]


def en(a):
    dag, trin, G = a
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = fb.klargoer(H, B); kt = np.array([trin.get(s, 0.) for s in navne])
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]
    ud = []
    for _, K, andre in KONTI:
        Y = X[np.random.default_rng(int(dag.replace("-", ""))).random(len(X)) >= andre]
        c = (r[:, 0].copy(), r[:, 3].astype(np.int64), r[:, 1].copy(), r[:, 2].copy(), Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy(), M, bs, sp, kt, K)
        ud.append([konto(*c, g["x"], g["xh"], g["hv"], g["c2"], g["T"], .25) for g in G])
    return np.array(ud) / np.array([k[1] for k in KONTI])[:, None, None] ** np.array([1, 0, 1, 0]) - np.array([1, 0, 0, 0])


def main():
    dage = [d for d in sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")) if os.environ.get("FRA", "") <= d <= os.environ.get("TIL", "9")]
    valg, trin, t0 = os.environ.get("FASE") == "valg", trin_af(), time.time()
    G = GITTER if valg else eval(os.environ["REGLER"])
    with ProcessPoolExecutor(4) as ex:
        A = np.array(list(ex.map(en, [(d, trin, G) for d in dage])))
    print("S2", len(dage), "dage", dage, len(G), "regler | sek.", round(time.time() - t0), flush=True)
    for c, (navn, *_) in enumerate(KONTI):
        B = A[:, c, :, 0]
        if valg:
            print("S2 ==", navn, "snit af alle %+.2f%%/dag, i plus %.0f%%" % (100 * B.mean(), 100 * (B.mean(0) > 0).mean()))
            for k in G[0]:
                print("S2    efter", k, {v: "%+.2f%%" % (100 * B[:, [i for i, g in enumerate(G) if g[k] == v]].mean()) for v in sorted({g[k] for g in G})})
            for j in np.argsort(-B.mean(0))[:5]:
                print("S2   ", G[j], "|", tael(B[:, j]), "| køb %.0f omsat %.1fx til marked %.0f | %s" % (*A[:, c, j, 1:].mean(0), " ".join("%+.2f" % (100 * y) for y in B[:, j])), flush=True)
        else:
            for j, g in enumerate(G):
                for pn, fra, til in (("jan-jun", "2026-01", "2026-07"), ("jul-sep", "2026-07", "2026-10"), ("okt-dec", "2026-10", "2027")):
                    ix = [k for k, d in enumerate(dage) if fra <= d < til]
                    if ix:
                        print("S2 %s %s %s |" % (navn, g, pn), tael(B[ix, j]), "| køb %.0f omsat %.1fx til marked %.0f | %s" % (*A[ix, c, j, 1:].mean(0), " ".join("%+.2f" % (100 * y) for y in B[ix, j])), flush=True)


if __name__ == "__main__":
    main()
