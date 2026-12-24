"""Hvad ville en hurtigere bot få ud af de glemte bud (begge veje)? Samme regel, samme 16 tilfældige dage som i grundig.py, men med forskellig reaktionstid.
Et bud tæller kun, hvis det stadig lå der efter reaktionstiden og først derefter blev taget af en anden. Den, der er hurtigere end os, får det altså.
Udskriften har kun samlede tal, ingen kurser.    python -m bots.hurtig 2026-09-01"""
import json
import sys
import time
from collections import defaultdict

import numpy as np
from . import rxm as rx

KOL = lambda x: (x[:, 0].copy(), x[:, -1].astype(np.int64), x[:, 1].copy(), x[:, 2].copy())
AABEN = lambda t: ((t - 240) % 19380 >= 660) & ((t - 240) % 19380 < 17400) & (t >= 900)      # livebottens pauser
SAG = {"mildt": (0., 0., 0.), "mellem": (.5, 0., 0.), "hårdt": (.8, .0009, .0005)}             # andel af vores salg, andre tager; gebyr på faste bud; så meget dyrere køber vi
FART = {"nu": (10, 20), "1,0": (9, 1), "0,5": (4, 1), "0,3": (2, 1), "0,2": (1, 1), "0,1": (0, 1)}  # (forsinket, glemt) i tiendedele; reaktionstiden er summen
KANT = (1, 2, 3, 5, 10, 20, 50, 200, 600)                                                       # tiendedele sekund


def tynd(koeb, M, glemt, forsinket):
    """Kun de køb, livebotten kunne nå: ét prisniveau, og så fem sekunders ro i parret."""
    ud, sidst = [], {}
    for x in koeb:
        t, p, q, j = x; g, j = int(t * 10), int(j); lim = p * (1 + rx.BEGGE_VEJE[0])
        if g < glemt + forsinket + 2 or not (M[j, g - forsinket - 1] > lim and M[j, g - forsinket - glemt] > lim): continue
        u, kurs = sidst.get(j, (-99, 0))
        if t - u >= 5: sidst[j] = (t, p); ud.append(x)
        elif t - u < 1 and p <= kurs * (1 + 1e-6): ud.append(x)
    return np.array(ud).reshape(-1, 4)


def alder(koeb, M, sp):
    """Hvor længe havde de glemte bud ligget, da nogen tog dem? Dollar pr. aldersgruppe; første gruppe er under 0,1 sekund."""
    ud = np.zeros(len(KANT) + 1)
    for t, p, q, j in koeb:
        g, j = int(t * 10), int(j)
        if g < 108000 or sp[j, g // 10] <= 0: continue
        m = M[j, g - 600:g + 1] > p * (1 + rx.BEGGE_VEJE[0])
        if not m[-1]: continue
        a = 600 if m.all() else int(np.argmin(m[::-1])) - 1
        ud[np.searchsorted(KANT, a, side="right")] += p * q
    return ud


def regn(dag, h, top, B, V, par):
    navne, X, M, bs, sp, ur = rx.klargoer(h, B); moent = [s.split("/")[0] for s in navne]; top = np.array([s in top for s in navne])
    trin = np.array([par.get(s, 0.) for s in navne])
    koeb, salg = (np.concatenate([np.c_[h[s][h[s][:, 3] == g, :3], np.full((h[s][:, 3] == g).sum(), j)] for j, s in enumerate(navne)]) for g in (1, -1))
    koeb, salg = (x[np.argsort(x[:, 0], kind="stable")] for x in (koeb, salg))
    W = np.array([V.get(m, np.zeros(1440)) for m in moent]) >= rx.UDSVING; j = koeb[:, 3].astype(int)
    koeb = koeb[(W[j, np.maximum(koeb[:, 0].astype(int) // 60 - 1, 0)] | top[j]) & (bs[j] <= rx.GROV)]
    print("ALDER", json.dumps(dict(dag=dag, usd=[round(x) for x in alder(koeb, M, sp)])), flush=True)
    for sag, (andre, gebyr, dyrere) in SAG.items():
        D = []
        for k in range(5 if andre else 1):
            r = np.random.default_rng(int(dag.replace("-", "")) * 10 + k); D.append((X[r.random(len(X)) >= andre], salg[r.random(len(salg)) >= andre]))
        for fart, (fors, glemt) in FART.items():
            kb = tynd(koeb[AABEN(koeb[:, 0])], M, glemt, fors) if fart == "nu" else koeb
            for K in (145., 725.):
                R = [rx.glemte(*KOL(kb), *KOL(b), *KOL(a), a[:, 3].copy(), M, sp, trin, K, fors, glemt, gebyr, dyrere, *rx.BEGGE_VEJE) for a, b in D] if len(kb) else []
                pr = defaultdict(float)
                for m, v in zip(moent, np.mean([z[3] for z in R], 0) / K * 100 if R else []): pr[m] += v
                L = sorted(pr.items(), key=lambda z: -z[1])
                print("HU", json.dumps(dict(dag=dag, sag=sag, fart=fart, K=int(K), afkast=round(100 * (np.mean([z[0] for z in R]) / K - 1), 3) if R else 0., handler=round(float(np.mean([z[1] for z in R])), 1) if R else 0,
                                            omsat=round(float(np.mean([z[2] for z in R])) / K, 1) if R else 0, top=[[m, round(v, 2)] for m, v in L[:2]])), flush=True)


def main(dag):
    t0 = time.time()
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P)
    par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in rx.UDELADT and p.split("/")[-1] in ("USD", "EUR")}
    H, B = rx.hent(dag, par); H2, B2, V = rx.hent_vilde(dag, par, H, B)
    print("hentet", len(H), "+", len(H2), "par på", round(time.time() - t0), "sek.", flush=True)
    regn(dag, H | {p: x for p, x in H2.items() if p not in H}, H, B2 | B, V, par)
    print("færdig", round(time.time() - t0), "sek.")


if __name__ == "__main__":
    main(sys.argv[1])
