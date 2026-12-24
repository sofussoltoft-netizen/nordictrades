"""Runde 13, del 15: ny udgave af reglen til det marked, der er nu. Valgt på otte dage fra september-december (kørt i 0,1-sekunders trin, 0,3 s forsinkelse).
Prøves derefter på dage, der ikke er set (oktober-december, gruppe G) og juli-september (gruppe F)."""
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from .revx4 import MAPPE
from .revx6 import tael
from .revx9 import VALGT, trin_af
from .revx_ms import klar, konto

GITTER = [dict(hmin=hm, c1=c1, dmin=dm, kv=kv, c2=c2, T=14400, andel=.25) for hm, c1, dm, kv, c2 in itertools.product(
    (.0003, .0007, .001, .002), (.6, .95), (.001, .002), (.3, .5, .75, 1., 1.5), (.7, 1.))]
KONTI = {"145 USD": (145., 0), "725 USD": (725., 0), "725 USD, hård": (725., 1)}


def en(x):
    d, trin, G, lat = x
    n, X, M, H, V, sp = klar(d)
    a = (X[:, 0].copy(), X[:, 4].astype(np.int64), X[:, 1].copy(), X[:, 2].copy(), X[:, 3].copy(), M, sp, H, V, np.array([trin.get(s, 0.) for s in n]))
    h = np.array([np.median(q[q > 0]) if (q > 0).any() else 0. for q in H])
    return ([[konto(*a, lat=lat, **g, K=K, maker=0., arb=.0011, likv=li, tol=.0005) for g in G] for K, li in KONTI.values()], [len(n), (h >= .0003).sum(), (h >= .001).sum(), (h >= .002).sum(), np.median(V) * 100])


def main():
    dage = [d for d in sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")) if os.environ.get("FRA", "") <= d <= os.environ.get("TIL", "9")]
    G = GITTER if not os.environ.get("REGLER") else [dict(VALGT_, **{}) for VALGT_ in eval(os.environ["REGLER"])]
    lat = int(os.environ.get("LAT", 3)); trin = trin_af(); t0 = time.time()
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(en, [(d, trin, G, lat) for d in dage]))
    A = np.array([r[0] for r in R])
    pickle.dump((dage, G, A), open(f"{MAPPE}/ms2res_{dage[0]}_{lat}.pkl", "wb"))
    print("M2", len(dage), "dage", dage, len(G), "regler, forsinkelse", lat / 10, "s | sek.", round(time.time() - t0))
    for d, r in zip(dage, R):
        print("M2 dag", d, "par %d, med halvt spread over 0,03/0,1/0,2 %%: %d/%d/%d, udsving på 10 min %.2f%%" % tuple(r[1]))
    gl = {k: VALGT[k] for k in ("hmin", "c1", "dmin", "kv", "c2", "T", "andel")}
    vis = lambda g: " ".join(f"{k}={v}" for k, v in g.items() if k not in ("T", "andel"))
    rang = A[:, :, :, 0].mean(0)
    for c, navn in enumerate(KONTI):
        B = A[:, c, :, 0]
        print("M2 --", navn, "snit af alle %+.2f%%/dag, i plus %.0f%%" % (100 * B.mean(), 100 * (B.mean(0) > 0).mean()))
        for j in np.argsort(-B.mean(0))[:7]:
            x = A[:, c, j]
            print("M2   ", vis(G[j]), "|", tael(x[:, 0]), "| handler %.0f oms. %.1fx ramt %.0f nye %.0f flyt %.0f, gevinster %.2f%% tab %.2f%% | %s" % (x[:, 1].mean(), x[:, 2].mean(), x[:, 3].mean(), x[:, 5].mean(), x[:, 4].mean(), 100 * x[:, 6].mean(), 100 * x[:, 7].mean(), " ".join("%+.2f" % (100 * q) for q in x[:, 0])))
        if len(G) > 8:
            for k in ("hmin", "c1", "dmin", "kv", "c2"):
                print("M2    efter", k, {v: "%+.2f%%" % (100 * B[:, [i for i, g in enumerate(G) if g[k] == v]].mean()) for v in sorted({g[k] for g in G})}, flush=True)


if __name__ == "__main__":
    main()
