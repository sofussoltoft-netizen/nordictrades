"""Runde 15, del 12: hvem flyttede sig? Et salgsbud kan ligge for lavt, fordi Binance lige er steget (så er det glemt), eller fordi kursen på Revolut X er faldet for sig selv (så er det måske rigtigt). Er det bedre kun at købe i det første tilfælde?
Filteret bruger kun det, der var kendt, da ordren skulle sendes: hvor meget Binances kurs er steget de seneste L sekunder. Valgt efter den hårde regning på januar-juni, begge udgaver af reglen; resten er kontrol. Alt vises også uden INIT, som i december levede sit eget liv."""
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_snup3 import konto
from .revx_uden import NYE, REGLER, periode

MAPPE = "revxdata"
FILTRE = [("alle", 0, None, None), *[(f"steget {100 * y:.1f} % på {L} s", L, y, None) for L in (10, 60, 300, 900) for y in (.001, .002, .003, .005)], *[(f"IKKE steget {100 * y:.1f} % på {L} s", L, None, y) for L, y in ((60, .001), (300, .001), (300, .002), (900, .002))]]
P = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec")


def en(dag):
    H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
    navne, X, M, bs, sp, ur = rx.klargoer(H, B); q = pickle.load(open(f"{MAPPE}/kurstrin.pkl", "rb")); kt = np.array([q.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); moent = np.array([s.split("/")[0] for s in navne])
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; jr = r[:, 3].astype(np.int64); g = (r[:, 0] * 10).astype(int); ej_init = moent[jr] != "INIT"
    ud = {}
    for sag, (andre, lat, hv, maker, glid) in (("som regnet", rx.NORMAL), ("hårdt", rx.HAARDT)):
        G = 4 if andre else 1; Y = [X[np.random.default_rng(fr * 10 + k).random(len(X)) >= andre] for k in range(G)]; nu = M[jr, np.maximum(g - lat, 0)]; st = {L: nu / M[jr, np.maximum(g - lat - 10 * L, 0)] - 1 for L in (10, 60, 300, 900)}
        for navn, (x, c2) in REGLER.items():
            for n, L, mi, ma in FILTRE:
                med = np.ones(len(r), bool) if not L else st[L] >= mi if mi is not None else st[L] < ma
                for K in (145., 725.):
                    for ui, k in ((0, med), (1, med & ej_init)):
                        u = [konto(r[k, 0].copy(), jr[k].copy(), r[k, 1].copy(), r[k, 2].copy(), y[:, 0].copy(), y[:, 4].astype(np.int64), y[:, 1].copy(), y[:, 2].copy(), y[:, 3].copy(), M, bs, sp, kt, K, x, 0., hv, c2, 7200, .25, lat, maker, glid)[0] for y in Y]
                        ud[(navn, sag, n, K, ui)] = (np.mean([w[0] for w in u]) / K - 1, np.mean([w[1] for w in u]))
    return dag, ud


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2")); t0 = time.time(); en(dage[0])
    with ProcessPoolExecutor(4) as ex:
        R = dict(ex.map(en, dage))
    print("S12", len(dage), "dage,", len(FILTRE), "filtre x", len(REGLER), "regler | sek.", round(time.time() - t0), flush=True)
    a = lambda navn, sag, n, K, ui, p, i=0: np.array([R[d][(navn, sag, n, K, ui)][i] for d in dage if periode(d) == p])
    for navn in REGLER:
        for sag in ("hårdt", "som regnet"):
            for n, *_ in FILTRE:
                print("S12 %-6s %-10s %-27s" % (navn, sag, n), " | ".join("%s %+.2f/%+.2f (%d), uden INIT %+.2f/%+.2f (%d), %.0f handler" % (p, 100 * a(navn, sag, n, 145., 0, p).mean(), 100 * a(navn, sag, n, 725., 0, p).mean(), (a(navn, sag, n, 145., 0, p) > 0).sum(), 100 * a(navn, sag, n, 145., 1, p).mean(), 100 * a(navn, sag, n, 725., 1, p).mean(), (a(navn, sag, n, 145., 1, p) > 0).sum(), a(navn, sag, n, 145., 1, p, 1).mean()) for p in P), flush=True)
    v = {(navn, n): np.mean([a(navn, "hårdt", n, K, 1, "jan-jun").mean() for K in (145., 725.)]) for navn in REGLER for n, *_ in FILTRE}
    for k in sorted(v, key=lambda k: -v[k])[:5]: print("S12 bedst på jan-jun, hårdt:", k, "%+.2f" % (100 * v[k]), "| efter juni uden INIT, dag for dag:", " ".join("%+.1f" % (100 * R[d][(k[0], "hårdt", k[1], 145., 1)][0]) for d in dage if periode(d) != "jan-jun"), flush=True)


if __name__ == "__main__":
    main()
