"""Tallene til hjemmesiden: de fire regler for glemte bud på alle 48 dage, nu uden mønter med stort spread på Binance (GROV). Kun samlede tal."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from .revx_grov import REGLER
from .revx_streng import SAG
from .revx_uden import periode
from .revx_udgang import klar, kol, konto3

MAPPE = "revxdata"; GROV = float(os.environ.get("GROV", ".005"))


def en(dag):
    r, q, X, M, bs, sp, kt, moent = klar(dag); fr = int(dag.replace("-", "")); ud = {}; H = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")); B = pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb"))
    navne = [s for s, x in {**H2, **H}.items() if s.split("/")[0] in {**B2, **B} and len(x) >= 20]; assert [s.split("/")[0] for s in navne] == [*moent]; er_top = np.array([s in H for s in navne]); j = r[:, 3].astype(int); init = moent[j] == "INIT"
    for sag, (andre, lat, hv, maker, glid) in SAG.items():
        D = []
        for k in range(4 if andre else 1): g = np.random.default_rng(fr * 10 + k); D.append((X[g.random(len(X)) >= andre], q[g.random(len(q)) >= andre]))
        for navn, (x, c2, T, y, vild) in REGLER.items():
            for K in (145., 725.):
                for u in (False, True):
                    if u and not init.any(): ud[navn, sag, K, u] = ud[navn, sag, K, False]; continue
                    R = kol(r[(bs[j] <= GROV) & (er_top[j] | vild) & ~(init & u)]); w = [konto3(*R, *kol(a), a[:, 3].copy(), *kol(b), M, sp, kt, K, x, hv, c2, T, y, .25, lat, maker, glid) for a, b in D]; ud[navn, sag, K, u] = 100 * (np.mean([z[0] for z in w]) / K - 1)
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set(alle[::2]); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(en, dage))
    P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); print("TB", len(dage), "dage, spread højst %.2f%% | sek." % (100 * GROV), round(time.time() - t0), flush=True); f = lambda v: ("%+.2f" % v).replace(".", ",").replace("-", "−")
    for navn in REGLER:
        for p in (*P, "uden INIT"):
            D = [d for d in dage if periode(d) == (P[-1] if p == "uden INIT" else p)]; m = lambda s, K: np.mean([R[d][navn, s, K, p == "uden INIT"] for d in D]); print("TB %-6s %-11s %d dage | 1.000 som regnet %s hårdt %s | 5.000 som regnet %s hårdt %s | mellem 1.000 %s, 5.000 %s" % (navn, p, len(D), f(m("som regnet", 145.)), f(m("hårdt", 145.)), f(m("som regnet", 725.)), f(m("hårdt", 725.)), f(m("mellem", 145.)), f(m("mellem", 725.))))
        L = [d for d in dage if d not in set_]
        for K in (145., 725.): print("TB %-6s LÅST %3.0f USD | %s" % (navn, K, " | ".join("%s %s (%d af %d i plus, værste %s)" % (s, f(a.mean()), (a > 0).sum(), len(a), f(a.min())) for s in SAG for a in [np.array([R[d][navn, s, K, False] for d in L])])))
        D = [d for d in dage if periode(d) == P[-1]]; print("TB %-6s 12 nye dage: %s" % (navn, " | ".join("%d kr %s%s -> %.0f" % (kr, s, ", uden INIT" * u, kr * np.prod([1 + R[d][navn, s, K, u] / 100 for d in D])) for K, kr in ((145., 1000), (725., 5000)) for s in SAG for u in (False, True))), flush=True)


if __name__ == "__main__":
    main()
