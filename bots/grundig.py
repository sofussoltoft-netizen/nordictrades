"""Glemte bud (begge veje) og dybe bud på tilfældige dage, reglerne ikke er valgt på, regnet både som før og med livebottens egne begrænsninger:
den holder pause ca. 40 minutter i hver kørsel på godt fem timer, ser på buddene ca. én gang i sekundet to gange i træk og rører ikke samme par igen de næste fem sekunder.
Pr. dag og konto: afkast, den bedste mønts andel og de andres. Ingen kurser i udskriften.    python -m bots.grundig 2026-09-01"""
import json
import sys
import time
from collections import defaultdict

import numpy as np
from . import rxm as rx
from .revx_dybe3 import dybe2

SAG = {"mildt": rx.NORMAL, "hårdt": rx.HAARDT}
KOL = lambda x: (x[:, 0].copy(), x[:, -1].astype(np.int64), x[:, 1].copy(), x[:, 2].copy())
AABEN = lambda t: ((t - 240) % 19380 >= 660) & ((t - 240) % 19380 < 17400) & (t >= 900)      # kørslerne begynder kl. 00.04, 05.27, 10.50 ...


def tynd(koeb, M, glemt, forsinket):
    """Kun de køb, livebotten kunne nå: ét prisniveau, og så fem sekunders ro i parret."""
    ud, sidst = [], {}
    for x in koeb:
        t, p, q, j = x; g, j = int(t * 10), int(j); lim = p * (1 + rx.BEGGE_VEJE[0])
        if g < glemt + 2 or not (M[j, g - forsinket - 1] > lim and M[j, g - forsinket - glemt] > lim): continue
        u, kurs = sidst.get(j, (-99, 0))
        if t - u >= 5: sidst[j] = (t, p); ud.append(x)
        elif t - u < 1 and p <= kurs * (1 + 1e-6): ud.append(x)
    return np.array(ud).reshape(-1, 4)


def main(dag):
    t0 = time.time()
    P = rx.revolut("/configuration/pairs"); P = P.get("data", P)
    par = {p: float(v["quote_step"]) for p, v in P.items() if p.split("/")[0] not in rx.UDELADT and p.split("/")[-1] in ("USD", "EUR")}
    H, B = rx.hent(dag, par); H2, B2, V = rx.hent_vilde(dag, par, H, B); h = H | {p: x for p, x in H2.items() if p not in H}          # de mest handlede først
    print("hentet", len(H), "+", len(H2), "par på", round(time.time() - t0), "sek.", flush=True)
    navne, X, M, bs, sp, ur = rx.klargoer(h, B2 | B); moent = [s.split("/")[0] for s in navne]; top = np.array([s in H for s in navne])
    trin = np.array([par.get(s, 0.) for s in navne])
    koeb, salg = (np.concatenate([np.c_[h[s][h[s][:, 3] == g, :3], np.full((h[s][:, 3] == g).sum(), j)] for j, s in enumerate(navne)]) for g in (1, -1))
    koeb, salg = (x[np.argsort(x[:, 0], kind="stable")] for x in (koeb, salg))
    W = np.array([V.get(m, np.zeros(1440)) for m in moent]) >= rx.UDSVING; j = koeb[:, 3].astype(int)
    koeb = koeb[(W[j, np.maximum(koeb[:, 0].astype(int) // 60 - 1, 0)] | top[j]) & (bs[j] <= rx.GROV)]
    maa = (W | top[:, None]) & (bs <= rx.GROV)[:, None]; aaben_min = AABEN(np.arange(1440) * 60)
    for sag, (andre, fors, glemt, gebyr, dyrere) in SAG.items():
        D = []
        for k in range(5 if andre else 1):
            r = np.random.default_rng(int(dag.replace("-", "")) * 10 + k); D.append((X[r.random(len(X)) >= andre], r.random(len(salg)) >= andre))
        for virkelig in (False, True):
            gl = max(glemt, 20) if virkelig else glemt
            kb = tynd(koeb[AABEN(koeb[:, 0])], M, gl, fors) if virkelig else koeb
            for K in (145., 725.):
                G = [rx.glemte(*KOL(kb), *KOL(salg[b]), *KOL(a), a[:, 3].copy(), M, sp, trin, K, fors, gl, gebyr, dyrere, *rx.BEGGE_VEJE) for a, b in D] if len(kb) else []
                N = [dybe2(*KOL(a), a[:, 3].copy(), *KOL(salg), b, maa & aaben_min if virkelig else maa, M, sp, bs, trin, K, rx.DYBE_BUD, rx.DYBT, 0., float(rx.DYBT_HUSK), .8, 14400, -.001, fors, fors, gebyr, dyrere, 2) for a, b in D]
                for navn, R in (("glemte", G), ("dybe", N)):
                    pr = defaultdict(float)
                    for m, v in zip(moent, np.mean([z[3] for z in R], 0) / K * 100 if R else []): pr[m] += v
                    L = sorted(pr.items(), key=lambda z: -z[1]); a = 100 * (np.mean([z[0] for z in R]) / K - 1) if R else 0.
                    print("GR", json.dumps(dict(dag=dag, regel=navn, sag=sag, virkelig=virkelig, K=int(K), afkast=round(a, 3), handler=round(float(np.mean([z[1] for z in R])), 1) if R else 0, top=[[m, round(v, 2)] for m, v in L[:3]], bund=[[m, round(v, 2)] for m, v in L[-2:]])), flush=True)
    print("færdig", round(time.time() - t0), "sek.")


if __name__ == "__main__":
    main(sys.argv[1])
