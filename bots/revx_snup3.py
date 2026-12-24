"""Runde 15, del 4 (samme konto som del 2, men med de ting, der kan gå galt): én lille konto, der køber andres glemte salgsbud (0,09 % i gebyr) og sætter mønten til salg med et fast bud (0 %). Alt sælges samme dag.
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
def konto(t1, w1, p1, q1, t2, w2, p2, q2, s2, M, bs, H, kt, K, x, xh, hv, c2, T, andel, lat, maker, glid, taker=.0009, start=108000, slut=fb.TRIN - 610):
    """t1..: enkelte køb (hvert prisniveau for sig). t2..: samlede ordrer til vores faste salg. Giver (saldo, køb, omsat, solgt til markedet)."""
    P = M.shape[0]; ejer, siden, salg, liste = np.zeros(P), np.zeros(P), np.zeros(P), np.zeros(P, np.int64)
    penge, n, oms, tv, L, i, k = K, 0, 0., 0, 0, 0, 0; res, ant = np.zeros(P), np.zeros(P)
    while i < len(t1) and t1[i] * 10 < start: i += 1
    while k < len(t2) and t2[k] * 10 < start: k += 1
    for g in range(start, slut + 1):
        for z in range(L - 1, -1, -1):
            j = liste[z]; m = M[j, g - lat]; h = H[j, (g - lat) // 10]
            if g - siden[j] > T * 10 or g == slut:
                y = ejer[j] * M[j, g] * (1 - max(H[j, g // 10], .0005) - taker); penge += y; res[j] += y; oms += y; ejer[j] = salg[j] = 0.; tv += 1
            else:
                a = m * (1 + (max(c2 * h, .0002) if g - siden[j] < T * 5 else 0.))
                if g - siden[j] >= lat and (salg[j] <= 0 or salg[j] < a * .9997 or salg[j] > a * 1.0006):
                    salg[j] = np.ceil(a / kt[j] - 1e-9) * kt[j] if kt[j] > 0 else a
                if salg[j] > 0 and salg[j] < M[j, g] * (1 - bs[j] / 2 - .0011):
                    penge += ejer[j] * salg[j] * (1 - maker); res[j] += ejer[j] * salg[j] * (1 - maker); oms += ejer[j] * salg[j]; ejer[j] = salg[j] = 0.
            if ejer[j] <= 0:
                L -= 1; liste[z] = liste[L]
        while i < len(t1) and t1[i] * 10 < g + 1:
            j = w1[i]; kr = p1[i] * (1 + x + xh * H[j, (g - lat) // 10])
            if g // 10 < fb.S - 3600 and M[j, g - lat - 1] > kr and M[j, g - lat - hv] > kr and H[j, (g - lat) // 10] > 0:
                v = min(penge / (1 + taker), andel * K - ejer[j] * p1[i], q1[i] * p1[i])
                if v > 1:
                    if ejer[j] <= 0:
                        siden[j] = g; liste[L] = j; L += 1
                    ejer[j] += v / (p1[i] * (1 + glid)); penge -= v * (1 + taker); res[j] -= v * (1 + taker); ant[j] += 1; oms += v; n += 1
            i += 1
        while k < len(t2) and t2[k] * 10 < g + 1:
            j = w2[k]
            if s2[k] > 0 and ejer[j] > 0 and salg[j] > 0 and p2[k] > salg[j] * (1 + 2e-5):
                v = min(ejer[j], q2[k]); ejer[j] -= v; penge += v * salg[j] * (1 - maker); res[j] += v * salg[j] * (1 - maker); oms += v * salg[j]
                if ejer[j] * salg[j] < .05:
                    penge += ejer[j] * salg[j] * .99; res[j] += ejer[j] * salg[j] * .99; ejer[j] = salg[j] = 0.
                    for z in range(L):
                        if liste[z] == j:
                            L -= 1; liste[z] = liste[L]; break
            k += 1
    return (penge, n, oms, tv), res, ant


REGEL = dict(x=.003, xh=0., hv=10, c2=.8, T=7200)              # låst 22. dec. kl. 16:53 UTC ud fra januar-juni
# navn: (andel af vores salg, andre tager; forsinkelse i tiendedele sekund; så længe skal kursen have været forældet; gebyr på fast salg; ekstra dårlig købskurs)
SAG = {"grund": (0., 3, 10, 0., 0.), "andre tager 80 % af salgene": (.8, 3, 10, 0., 0.), "andre tager 90 %": (.9, 3, 10, 0., 0.), "gebyr 0,09 % på salg": (0., 3, 10, .0009, 0.), "1 s langsom": (0., 10, 20, 0., 0.),
       "2 s langsom": (0., 20, 30, 0., 0.), "5 s langsom": (0., 50, 60, 0., 0.), "10 s langsom": (0., 100, 110, 0., 0.), "køb 0,05 % dyrere": (0., 3, 10, 0., .0005), "alt på én gang": (.8, 20, 30, .0009, .0005)}


def en(a):
    dag, trin = a
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = fb.klargoer(H, B); kt = np.array([trin.get(s, 0.) for s in navne])
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]
    ud, bidrag = [], None
    for K in (145., 725.):
        for navn, (andre, lat, hv, maker, glid) in SAG.items():
            Y = X[np.random.default_rng(int(dag.replace("-", ""))).random(len(X)) >= andre]
            u, res, ant = konto(r[:, 0].copy(), r[:, 3].astype(np.int64), r[:, 1].copy(), r[:, 2].copy(), Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy(), M, bs, sp, kt, K,
                                REGEL["x"], REGEL["xh"], hv, REGEL["c2"], REGEL["T"], .25, lat, maker, glid)
            ud.append([u[0] / K - 1, u[1], u[2] / K, u[3]])
            if K == 725. and navn == "grund":
                bidrag = {s: (100 * res[j] / K, int(ant[j])) for j, s in enumerate(navne) if ant[j]}
    return np.array(ud).reshape(2, len(SAG), 4), bidrag


def main():
    dage = [d for d in sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")) if os.environ.get("FRA", "") <= d <= os.environ.get("TIL", "9")]
    trin, t0 = trin_af(), time.time()
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(en, [(d, trin) for d in dage]))
    A = np.array([r[0] for r in R])
    print("S3", len(dage), "dage", dage, "| sek.", round(time.time() - t0), flush=True)
    for c, navn in enumerate(("1.000 kr", "5.000 kr")):
        for j, sag in enumerate(SAG):
            for pn, fra, til in (("jan-jun", "2026-01", "2026-07"), ("jul-sep", "2026-07", "2026-10"), ("okt-dec", "2026-10", "2027")):
                ix = [k for k, d in enumerate(dage) if fra <= d < til]
                if ix:
                    print("S3 %s %-28s %s |" % (navn, sag, pn), tael(A[ix, c, j, 0]), "| køb %.0f omsat %.1fx til marked %.0f | %s" % (*A[ix, c, j, 1:].mean(0), " ".join("%+.2f" % (100 * y) for y in A[ix, c, j, 0])), flush=True)
    s = {}
    for _, b in R:
        for p, (x, n) in b.items():
            e = s.setdefault(p, [0., 0, 0, 0]); e[0] += x; e[1] += n; e[2] += 1; e[3] += x > 0
    o = sorted(s, key=lambda p: -s[p][0]); tot = sum(v[0] for v in s.values())
    print("S3 bidrag i alt %.0f%% fra %d par. Størst:" % (tot, len(s)), ", ".join("%s %+.1f (%d køb, plus %d af %d dage)" % (p, s[p][0], s[p][1], s[p][3], s[p][2]) for p in o[:25]), "| mindst:", ", ".join("%s %+.1f" % (p, s[p][0]) for p in o[-10:]))


if __name__ == "__main__":
    main()
