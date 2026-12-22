"""Runde 20, sidste del: de vilde mønter på dage, valget ikke har set. Regnet strengt: der sælges kun til folk, der faktisk købte dyrere på Revolut X, ellers til markedspris efter to timer.
Valgt på hver anden dag (januar-juni, hårdt regnet): hurtigt salg, top 56 + mønter, der har svinget mindst 15 %. De andre 24 dage åbnes her én gang. Med og uden INIT, 1.000 og 5.000 kr."""
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_streng import SAG
from .revx_uden import NYE, REGLER, periode
from .revx_vild2 import konto2

MAPPE = "revxdata"


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb")); H2, V, B2, par = pickle.load(open(f"{MAPPE}/v{dag}.pkl", "rb")); top = set(H)
    navne, X, M, bs, sp, ur = rx.klargoer({**H2, **H}, {**B2, **B}); kt = np.array([par.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); moent = np.array([s.split("/")[0] for s in navne]); er_top = np.array([s in top for s in navne]); init = moent == "INIT"
    r = np.concatenate([np.c_[(x := H.get(s, H2.get(s)))[x[:, 3] > 0][:, :3], np.full((x[:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; jr = r[:, 3].astype(np.int64)
    W = np.array([V.get(m, np.zeros(1440, np.float32)) for m in moent]); vild = W[jr, np.maximum(r[:, 0].astype(int) // 60 - 1, 0)] >= .15; maa = {"top 56": er_top[jr], "top 56 + vilde": vild | er_top[jr]}; ud = {}
    for navn, (x, c2) in REGLER.items():
        for sag, (andre, lat, hv, maker, glid) in SAG.items():
            Y = [X[np.random.default_rng(fr * 10 + k).random(len(X)) >= andre] for k in range(4 if andre else 1)]
            for K in (145., 725.):
                for n, k in maa.items():
                    for u in ("", "uden INIT"):
                        if u and not init.any(): ud[navn, sag, K, n, u] = ud[navn, sag, K, n, ""]; continue
                        m = k & ~init[jr] if u else k; w = [konto2(r[m, 0].copy(), jr[m].copy(), r[m, 1].copy(), r[m, 2].copy(), y[:, 0].copy(), y[:, 4].astype(np.int64), y[:, 1].copy(), y[:, 2].copy(), y[:, 3].copy(), M, bs, sp, kt, K, x, 0., hv, c2, 7200, .25, lat, maker, glid, 0) for y in Y]
                        b = np.mean([q[1] for q in w], 0) / K; bm = {}
                        for j, v in enumerate(b): bm[moent[j]] = bm.get(moent[j], 0.) + v
                        ud[navn, sag, K, n, u] = (100 * (np.mean([q[0][0] for q in w]) / K - 1), np.mean([q[0][1] for q in w]), 100 * max(bm.values()), max(bm, key=bm.get))
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("v2") and os.path.exists(f"{MAPPE}/m{x[1:-4]}.pkl")); alle = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); set_ = set() if os.environ.get("SET") == "ingen" else set(alle[::2]); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex: R = dict(ex.map(en, dage))
    P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec"); print("S15", len(dage), "dage, heraf låste", len([d for d in dage if d not in set_]), "| sek.", round(time.time() - t0), flush=True)
    for del_, D in (("LÅST", [d for d in dage if d not in set_]), ("set", [d for d in dage if d in set_]), ("alle", dage if set_ else [])):
        if not D: continue
        for navn in REGLER:
            for n in ("top 56 + vilde", "top 56"):
                for sag in SAG:
                    for K in (145., 725.):
                        k = (navn, sag, K, n); ud = []
                        for p in P:
                            d = [x for x in D if periode(x) == p]
                            if d: a = np.array([R[x][(*k, "")][0] for x in d]); ud.append("%s %+.2f (%d af %d), %.0f køb, uden INIT %+.2f, uden dagens bedste %+.2f" % (p, a.mean(), (a > 0).sum(), len(a), np.mean([R[x][(*k, "")][1] for x in d]), np.mean([R[x][(*k, "uden INIT")][0] for x in d]), np.mean([R[x][(*k, "")][0] - R[x][(*k, "")][2] for x in d])))
                        a = np.array([R[x][(*k, "")][0] for x in D]); print("S15 %-4s %-6s %-14s %-10s %3.0f USD i alt %+.2f median %+.2f (%d af %d) |" % (del_, navn, n, sag, K, a.mean(), np.median(a), (a > 0).sum(), len(a)), " | ".join(ud), flush=True)
    for navn in REGLER:
        for n in ("top 56 + vilde", "top 56"):
            for sag in SAG:
                for K, kr in ((145., 1000), (725., 5000)):
                    d = [x for x in dage if x in NYE]; a, b = ([R[x][navn, sag, K, n, u][0] for x in d] for u in ("", "uden INIT")); print("S15 kr", navn, n, sag, "%d nye dage: %d kr -> %.0f, uden INIT %.0f | dag for dag" % (len(d), kr, kr * np.prod(1 + np.array(a) / 100), kr * np.prod(1 + np.array(b) / 100)), " ".join("%+.1f" % x for x in a), "| uden INIT", " ".join("%+.1f" % x for x in b), "| bedste mønt", " ".join(R[x][navn, sag, K, n, ""][3] for x in d), flush=True)


if __name__ == "__main__":
    main()
