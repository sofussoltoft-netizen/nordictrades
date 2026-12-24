"""Runde 30, del 4: hvor bredt kommer gevinsten fra i glemte bud begge veje? Reglen er låst, intet vælges her.
1) Gevinst pr. mønt over alle dage. 2) Resultatet, når de 1, 3, 5, 10 og 20 mønter, der gav mest i alt, slet ikke må handles (hårdere end virkeligheden, for man kender dem først bagefter). 3) Hvilke timer på dagen?"""
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from .revx_streng import SAG
from .revx_uden import periode
from .revx_udgang import klar, kol, konto3

MAPPE = "revxdata"; REGEL = (.004, .8, 14400, -.001); K = 145.; UDEN = (0, 1, 3, 5, 10, 20)


def regn(D, dag, sag, forbudt=(), timer=None):
    r, q, X, M, bs, sp, kt, moent = D; fr = int(dag.replace("-", "")); x, c2, T, y = REGEL; andre, lat, hv, maker, glid = SAG[sag]; w = []
    if len(forbudt): r = r[~np.isin(moent[r[:, 3].astype(int)], list(forbudt))]
    if timer: r = r[(r[:, 0] >= timer[0] * 3600) & (r[:, 0] < timer[1] * 3600)]
    for k in range(4 if andre else 1):
        g = np.random.default_rng(fr * 10 + k); Y = X[g.random(len(X)) >= andre]; Q = q[g.random(len(q)) >= andre]; w.append(konto3(*kol(r), *kol(Y), Y[:, 3].copy(), *kol(Q), M, sp, kt, K, x, hv, c2, T, y, .25, lat, maker, glid))
    bm = defaultdict(float)
    for j, v in enumerate(np.mean([z[3] for z in w], 0) / K):
        if v: bm[moent[j]] += 100 * v
    return 100 * (np.mean([z[0] for z in w]) / K - 1), dict(bm), np.mean([z[1] for z in w])


def dag_(a):
    """Alle udgaver for én dag, så dagen kun læses én gang."""
    dag, L = a; D = klar(dag); return {(dag, *l): regn(D, dag, *l) for l in L}


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set() if os.environ.get("SET") == "ingen" else set(alle[::2]); laast = [d for d in dage if d not in set_]; t0 = time.time(); dag_((dage[0], [("hårdt", ())])); P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec")
    with ProcessPoolExecutor(4) as ex:
        kør = lambda L: {k: v for u in ex.map(dag_, [(d, L) for d in dage]) for k, v in u.items()}
        R = kør([(s, ()) for s in SAG]); print("V6", len(dage), "dage, heraf låste", len(laast), "| sek.", round(time.time() - t0), flush=True); T = {}
        for s in SAG:
            t, n = defaultdict(float), defaultdict(int)
            for d in dage:
                for m, v in R[d, s, ()][1].items(): t[m] += v / len(dage); n[m] += 1
            T[s] = L = sorted(t, key=t.get, reverse=True); i_alt = sum(t.values()); pl = [m for m in L if t[m] > 0]
            print("V6 %-10s %+.2f%%/dag fra %d mønter, %d gav plus og %d minus | de 1/3/5/10/20 bedste gav %s af det hele | bedst: %s | værst: %s" % (s, i_alt, len(L), len(pl), len(L) - len(pl), "/".join("%.0f%%" % (100 * sum(t[m] for m in L[:k]) / i_alt) for k in (1, 3, 5, 10, 20)), " ".join("%s %+.2f (%d dage)" % (m, t[m], n[m]) for m in L[:12]), " ".join("%s %+.2f (%d)" % (m, t[m], n[m]) for m in L[-5:])), flush=True)
        F = {(s, k): tuple(sorted(T[s][:k])) for s in SAG for k in UDEN}; U = kør([(s, f) for (s, k), f in F.items() if k]) | R
        for (s, k), f in F.items():
            a = np.array([U[d, s, f][0] for d in dage]); b = np.array([U[d, s, f][0] for d in laast])
            print("V6 %-10s uden de %2d bedste mønter: alle dage %+.2f%%/dag (%d af %d i plus), låste %+.2f (%d af %d) | %s" % (s, k, a.mean(), (a > 0).sum(), len(a), b.mean(), (b > 0).sum(), len(b), " ".join("%s %+.2f" % (p, np.mean([U[d, s, f][0] for d in dage if periode(d) == p])) for p in P if any(periode(d) == p for d in dage))), flush=True)
        G = kør([(s, (), (h, h + 4)) for s in ("som regnet", "hårdt") for h in range(0, 24, 4)])
        for s in ("som regnet", "hårdt"): print("V6 %-10s kun køb i fire timer ad gangen, %%/dag: %s" % (s, " | ".join("kl. %02d-%02d UTC %+.2f (%.0f køb)" % (h, h + 4, np.mean([G[d, s, (), (h, h + 4)][0] for d in dage]), np.mean([G[d, s, (), (h, h + 4)][2] for d in dage])) for h in range(0, 24, 4))), flush=True)
    print("V6 færdig | sek.", round(time.time() - t0))


if __name__ == "__main__":
    main()
