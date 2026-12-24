"""Runde 13, del 16: hvad hvis andre overbyder os? I en time med alle bud (revx_bbo_an) blev et nyt bedste bud overbudt af andre i 28 % af tilfældene efter 2 sekunder og ca. halvdelen efter et minut.
Derfor fjernes her en tilfældig andel P af de handler, vi ellers ville have fået, mens alle tab på forældede bud beholdes. REGEL=ny viser hele gitteret (valg af regel til markedet nu), ellers kun den låste regel."""
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from .revx4 import MAPPE
from .revx6 import tael
from .revx9 import VALGT, trin_af
from .revx_ms import klar, konto

FAST = {k: VALGT[k] for k in ("hmin", "c1", "dmin", "kv", "c2", "T", "andel")}
GITTER = [dict(FAST, hmin=hm, c1=c1, dmin=.0015, kv=kv, c2=c2) for hm, kv, c1, c2 in itertools.product((.0007, .001, .0015, .002, .003), (.3, .5, .75, 1., 1.5), (.6, .95), (.7, 1.))]
KONTI = {"145 USD": (145., 0., 0), "725 USD": (725., 0., 0), "145 USD, hård": (145., 0., 1), "725 USD, hård": (725., 0., 1), "725 USD, gebyr 0,09 %": (725., .0009, 0)}


def en(x):
    d, trin, G, PP, lat, konti = x
    n, X, M, H, V, sp = klar(d); tr = np.array([trin.get(s, 0.) for s in n]); r = []
    for p, fro in PP:
        Y = X[np.random.default_rng(fro).random(len(X)) >= p]
        a = (Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy(), M, sp, H, V, tr)
        r.append([[konto(*a, lat=lat, **g, K=K, maker=ma, arb=.0011, likv=li, tol=.0003) for g in G] for K, ma, li in konti])
    return r


def main():
    dage = [d for d in sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")) if os.environ.get("FRA", "") <= d <= os.environ.get("TIL", "9")]
    trin, lat, t0 = trin_af(), int(os.environ.get("LAT", 3)), time.time()
    ny = os.environ.get("REGEL") == "ny"
    G = GITTER if ny else [dict(FAST, **g) for g in eval(os.environ.get("REGLER", "[{}]"))]
    PP = [(0., 0), (.5, 1)] if ny else [(p, f) for p in (0., .25, .5, .75) for f in ((0,) if p == 0 else (1, 2, 3))]
    konti = {k: v for k, v in KONTI.items() if not ny or k in ("145 USD", "725 USD", "725 USD, hård")}
    with ProcessPoolExecutor(4) as ex:
        A = np.array(list(ex.map(en, [(d, trin, G, PP, lat, list(konti.values())) for d in dage])))      # dag x tynding x konto x regel x tal
    print("M3", len(dage), "dage", dage, len(G), "regler, forsinkelse", lat / 10, "s | sek.", round(time.time() - t0), flush=True)
    per = {"jan-jun": ("2026-01", "2026-07"), "jul-sep": ("2026-07", "2026-10"), "okt-dec": ("2026-10", "2027"), "alle": ("", "9")}
    if not ny:
        for j, g in enumerate(G):
            print("M3 regel", g)
            for c, navn in enumerate(konti):
                for pn, (fra, til) in per.items():
                    i = [k for k, d in enumerate(dage) if fra <= d < til]
                    if not i or (pn == "alle" and len(i) == len(dage) and len({d[:7] for d in dage}) < 4):
                        continue
                    for p in (0., .25, .5, .75):
                        m = [k for k, q in enumerate(PP) if q[0] == p]
                        x = A[i][:, m, c, j]; y = x[:, :, 0].mean(1)
                        print("M3 %-22s %-8s andre tager %2.0f%% | %s | handler %.0f, gevinster %.2f%% tab %.2f%%%s" % (navn, pn, 100 * p, tael(y), x[..., 1].mean(), 100 * x[..., 6].mean(), 100 * x[..., 7].mean(), " | " + " ".join("%+.2f" % (100 * q) for q in y) if len(i) < 13 else ""), flush=True)
        return
    f = lambda p, c, hm, kv: 100 * A[:, p, c][:, [i for i, g in enumerate(G) if g["hmin"] == hm and g["kv"] == kv], 0].mean()
    for p, q in enumerate(PP):
        for c, navn in enumerate(konti):
            print("M3 == andre tager %.0f%%, %s: snit pr. dag efter mindste halve spread (rækker) og kv (kolonner)" % (100 * q[0], navn))
            for hm in sorted({g["hmin"] for g in G}):
                print("M3    hmin %.2f%% | " % (100 * hm) + "  ".join("kv %.2f: %+.2f%%" % (kv, f(p, c, hm, kv)) for kv in sorted({g["kv"] for g in G})), flush=True)
    s = (A[:, 1, 1, :, 0].mean(0) + A[:, 1, 2, :, 0].mean(0)) / 2                          # 725 USD, halvdelen af handlerne, snit af normal og hård
    for j in np.argsort(-s)[:12]:
        print("M3 bedst", {k: G[j][k] for k in ("hmin", "c1", "kv", "c2")}, "| " + " | ".join("%s %+.2f%%/%+.2f%%" % (navn, 100 * A[:, 0, c, j, 0].mean(), 100 * A[:, 1, c, j, 0].mean()) for c, navn in enumerate(konti)), "| dage 725 (halvdelen):", " ".join("%+.2f" % (100 * q) for q in A[:, 1, 1, j, 0]), "| hård:", " ".join("%+.2f" % (100 * q) for q in A[:, 1, 2, j, 0]))
    for k in ("c1", "c2"):
        print("M3 efter", k, {v: "%+.2f%%" % (100 * s[[i for i, g in enumerate(G) if g[k] == v]].mean()) for v in sorted({g[k] for g in G})})


if __name__ == "__main__":
    main()
