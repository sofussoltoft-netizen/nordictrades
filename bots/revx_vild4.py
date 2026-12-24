"""Runde 30, del 2: udgaven, der også må sælge til andres glemte købsbud, på dage, valget ikke har set. Valgt på januar-juni (12 af de 24 kendte dage lå der ikke, kun 6) hårdt regnet:
køb 0,4 % under Binance, salg 0,8 x halvt spread over midten i to timer, så midten, markedet efter fire timer, og salg til et købsbud, så snart det er højst 0,1 % under Binance. Åbnes én gang."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from .revx_streng import SAG
from .revx_uden import NYE, periode
from .revx_udgang import klar, kol, konto3

MAPPE = "revxdata"; REGLER = {"vild (nu)": (.004, 0., 7200, 9.), "vild med købsbud": (.004, .8, 14400, -.001)}


def en(dag):
    r, q, X, M, bs, sp, kt, moent = klar(dag); fr = int(dag.replace("-", "")); ud = {}; ri = moent[r[:, 3].astype(int)] == "INIT"
    for sag, (andre, lat, hv, maker, glid) in SAG.items():
        rng = [np.random.default_rng(fr * 10 + k) for k in range(4 if andre else 1)]; Y = [X[g.random(len(X)) >= andre] for g in rng]; Q = [q[g.random(len(q)) >= andre] for g in rng]
        for navn, (x, c2, T, y) in REGLER.items():
            for K in (145., 725.):
                for u in ("", "uden INIT"):
                    if u and not ri.any(): ud[navn, sag, K, u] = ud[navn, sag, K, ""]; continue
                    rr = r[~ri] if u else r; w = [konto3(*kol(rr), *kol(a), a[:, 3].copy(), *kol(b), M, sp, kt, K, x, hv, c2, T, y, .25, lat, maker, glid) for a, b in zip(Y, Q)]; bm = {}
                    for j, v in enumerate(np.mean([z[3] for z in w], 0) / K): bm[moent[j]] = bm.get(moent[j], 0.) + v
                    ud[navn, sag, K, u] = (100 * (np.mean([z[0] for z in w]) / K - 1), np.mean([z[1] for z in w]), 100 * max(bm.values()), max(bm, key=bm.get))
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set() if os.environ.get("SET") == "ingen" else set(alle[::2]); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(en, dage))
    P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); print("V4", len(dage), "dage | sek.", round(time.time() - t0), flush=True)
    for del_, D in (("LÅST", [d for d in dage if d not in set_]), ("set", [d for d in dage if d in set_]), ("alle", dage if set_ else [])):
        for navn in REGLER if D else ():
            for sag in SAG:
                for K in (145., 725.):
                    k = (navn, sag, K); ud = []
                    for p in P:
                        d = [x for x in D if periode(x) == p]
                        if d: a = np.array([R[x][(*k, "")][0] for x in d]); ud.append("%s %+.2f (%d af %d), %.0f køb, uden INIT %+.2f, uden dagens bedste %+.2f" % (p, a.mean(), (a > 0).sum(), len(a), np.mean([R[x][(*k, "")][1] for x in d]), np.mean([R[x][(*k, "uden INIT")][0] for x in d]), np.mean([R[x][(*k, "")][0] - R[x][(*k, "")][2] for x in d])))
                    a = np.array([R[x][(*k, "")][0] for x in D]); print("V4 %-4s %-16s %-10s %3.0f USD i alt %+.2f median %+.2f (%d af %d), værste dag %+.2f |" % (del_, navn, sag, K, a.mean(), np.median(a), (a > 0).sum(), len(a), a.min()), " | ".join(ud), flush=True)
    for navn in REGLER:
        for sag in SAG:
            for K, kr in ((145., 1000), (725., 5000)):
                d = [x for x in dage if x in NYE]; a, b = ([R[x][navn, sag, K, u][0] for x in d] for u in ("", "uden INIT")); print("V4 kr", navn, sag, "%d nye dage: %d kr -> %.0f, uden INIT %.0f | dag for dag" % (len(d), kr, kr * np.prod(1 + np.array(a) / 100), kr * np.prod(1 + np.array(b) / 100)), " ".join("%+.1f" % x for x in a), "| uden INIT", " ".join("%+.1f" % x for x in b), "| bedste mønt", " ".join(R[x][navn, sag, K, ""][3] for x in d), flush=True)


if __name__ == "__main__":
    main()
