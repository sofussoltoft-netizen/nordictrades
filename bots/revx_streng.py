"""Runde 15, rettelse: glemte salgsbud regnet strengt. Der sælges kun til folk, der faktisk købte dyrere på Revolut X, ellers til markedspris efter to timer.
Før regnede vi med, at nogen altid snuppede vores salgsbud, når det blev for billigt i forhold til Binance. Alle 48 dage, de 56 største par."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_snup3 import trin_af
from .revx_uden import NYE, REGLER, periode
from .revx_vild2 import konto2

MAPPE = "revxdata"
SAG = {"som regnet": rx.NORMAL, "mellem": (.5, 10, 20, 0., 0.), "hårdt": rx.HAARDT}      # mellem: 1 sekund langsom, andre når halvdelen af køberne


def en(a):
    dag, trin = a; H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); navne, X, M, bs, sp, ur = rx.klargoer(H, B); kt = np.array([trin.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); init = np.array([s.split("/")[0] == "INIT" for s in navne])
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; jr = r[:, 3].astype(np.int64); ud = {}
    for navn, (x, c2) in REGLER.items():
        for sag, (andre, lat, hv, maker, glid) in SAG.items():
            Y = [X[np.random.default_rng(fr * 10 + k).random(len(X)) >= andre] for k in range(4 if andre else 1)]
            for K in (145., 725.):
                for arb in (0, 1):
                    for u, m in (("", np.ones(len(jr), bool)), ("uden INIT", ~init[jr])):
                        if u and not init.any(): ud[navn, sag, K, arb, u] = ud[navn, sag, K, arb, ""]; continue
                        w = [konto2(r[m, 0].copy(), jr[m].copy(), r[m, 1].copy(), r[m, 2].copy(), y[:, 0].copy(), y[:, 4].astype(np.int64), y[:, 1].copy(), y[:, 2].copy(), y[:, 3].copy(), M, bs, sp, kt, K, x, 0., hv, c2, 7200, .25, lat, maker, glid, arb) for y in Y]
                        b = np.mean([q[1] for q in w], 0) / K; ud[navn, sag, K, arb, u] = (100 * (np.mean([q[0][0] for q in w]) / K - 1), np.mean([q[0][1] for q in w]), 100 * b.max())
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); trin = trin_af(); t0 = time.time(); en((dage[0], trin))
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(en, [(d, trin) for d in dage]))
    P = [p for p in ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec") if any(periode(d) == p for d in dage)]; print("S14", len(dage), "dage | sek.", round(time.time() - t0), flush=True)
    for navn in REGLER:
        for sag in SAG:
            for K in (145., 725.):
                for arb in (0, 1):
                    f = lambda p, u: np.array([R[d][navn, sag, K, arb, u][0] for d in dage if periode(d) == p]); g = lambda p, i: np.array([R[d][navn, sag, K, arb, ""][i] for d in dage if periode(d) == p])
                    print("S14 %-6s %-10s %3.0f USD %-9s" % (navn, sag, K, "som før" if arb else "strengt"), " | ".join("%s %+.2f (%d af %d), %.0f køb, median %+.2f, uden INIT %+.2f, uden dagens bedste par %+.2f" % (p, f(p, "").mean(), (f(p, "") > 0).sum(), len(f(p, "")), g(p, 1).mean(), np.median(f(p, "")), f(p, "uden INIT").mean(), (g(p, 0) - g(p, 2)).mean()) for p in P), flush=True)
                n = [R[d][navn, sag, K, 0, ""][0] for d in dage if d in NYE]; m = [R[d][navn, sag, K, 0, "uden INIT"][0] for d in dage if d in NYE]
                if n: print("S14 kr", navn, sag, "%.0f USD" % K, "12 nye dage strengt: %d kr -> %.0f, uden INIT %.0f | dag for dag" % ((k := 1000 if K < 200 else 5000), k * np.prod([1 + x / 100 for x in n]), k * np.prod([1 + x / 100 for x in m])), " ".join("%+.1f" % x for x in n), "| uden INIT", " ".join("%+.1f" % x for x in m), flush=True)


if __name__ == "__main__":
    main()
