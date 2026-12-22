"""Runde 23, del 2: par mod digitale dollar (USDC) på Revolut X.
A) Hvad tjener dem, der stiller faste bud, tilsammen? Hver handel måles mod Binances kurs i øjeblikket og 10 s, 1 min og 10 min efter.
B) Glemte salgsbud (strengt: kun solgt til rigtige købere) og faste bud som én lille konto, normalt og hårdt regnet. Valgt på januar-juni, prøvet på resten."""
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from . import revolutx as rx
from .revx_vild2 import konto2 as konto
from .revx_uden import NYE, periode

MAPPE = "revxdata"
GLEMTE = list(itertools.product((.001, .0015, .002, .003, .004), (0., .4, .8), (1800, 7200), (.25, .5, 1.)))        # grænse, salg over midten x halvt spread, sekunder, andel af kontoen
FASTE = list(itertools.product((.0002, .0005, .001), (.5, .9), (.0005, .001, .0015, .0025), (0., 1.), (.4, .8)))   # mindste halve spread, bud x halvt spread, mindst under, x uro, salg x halvt spread
PERIODER = ("jan-jun", "jul-sep", "okt-dec", "8.-21. dec")


def klar(H, B):
    navne, M, bs, sp, ur, X = [], [], [], [], [], []
    for s, x in H.items():
        m = s.split("/")[0]
        if not s.endswith("/USDC") or len(x) < 20 or m not in B: continue
        k = B[m][0].astype(float) / B["USDC"][0]; F = k[9::10]; skaevt, spread = rx.skaevt_og_spread(x, F)
        M.append((k * (1 + np.repeat(skaevt, 10))).astype(np.float32)); bs.append(B[m][1]); sp.append(spread); ur.append(rx.uro(F)); y = rx.samlet(x); X.append(np.c_[y, np.full(len(y), len(navne))]); navne.append(s)
    X = np.concatenate(X); return navne, X[np.argsort(X[:, 0], kind="stable")], np.array(M), np.array(bs), np.array(sp), np.array(ur)


def en(dag):
    H, B, par = pickle.load(open(f"{MAPPE}/u{dag}.pkl", "rb")); navne, X, M, bs, sp, ur = klar(H, B); kt = np.array([par.get(s, 0.) for s in navne]); fr = int(dag.replace("-", "")); A = {}
    for j, s in enumerate(navne):
        x = H[s]; g = np.minimum((x[:, 0] * 10).astype(int), rx.TRIN - 1); ok = g > 108000; usd = x[:, 1] * x[:, 2]
        A[s] = (len(x), usd.sum(), 100 * np.median(sp[j][sp[j] > 0]) if (sp[j] > 0).any() else np.nan, *[(x[:, 3] * (x[:, 1] / M[j, np.minimum(g + d, rx.TRIN - 1)] - 1) * usd)[ok].sum() for d in (0, 100, 600, 6000)])
    r = np.concatenate([np.c_[H[s][H[s][:, 3] > 0][:, :3], np.full((H[s][:, 3] > 0).sum(), j)] for j, s in enumerate(navne)]); r = r[np.argsort(r[:, 0], kind="stable")]; k = (r[:, 0].copy(), r[:, 3].astype(np.int64), r[:, 1].copy(), r[:, 2].copy())
    G, F = np.zeros((len(GLEMTE), 2, 2)), np.zeros((len(FASTE), 2, 2)); y = lambda Y: (Y[:, 0].copy(), Y[:, 4].astype(np.int64), Y[:, 1].copy(), Y[:, 2].copy(), Y[:, 3].copy())
    for sag, (andre, lat, hv, maker, glid) in enumerate((rx.NORMAL, rx.HAARDT)):
        n = 3 if andre else 1
        for z in range(n):
            Y = y(X[np.random.default_rng(fr * 10 + z).random(len(X)) >= andre]); Y2 = y(X[np.random.default_rng(fr * 10 + z).random(len(X)) >= (.5 if andre else 0)])
            for l, K in enumerate((145., 725.)):
                for i, (g, c2, T, andel) in enumerate(GLEMTE): G[i, sag, l] += (konto(*k, *Y, M, bs, sp, kt, K, g, 0., hv, c2, T, andel, lat, maker, glid, 0)[0][0] / K - 1) / n
                for i, q in enumerate(FASTE):
                    F[i, sag, l] += (rx.faste(*Y2, M, bs, sp, ur, kt, K, sag, q)[0] / K - 1) / n
    return dag, A, G, F


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("u2")); t0 = time.time(); en(dage[0]); print("U1 første dag", round(time.time() - t0), "sek.", flush=True)
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(en, dage))
    print("U1", len(dage), "dage | sek.", round(time.time() - t0), flush=True); d = [r[0] for r in R]; Z = {p: np.array([periode(x) == p for x in d]) for p in PERIODER}
    for s in sorted({s for r in R for s in r[1]}, key=lambda s: -sum(r[1].get(s, (0, 0))[1] for r in R)):
        a = np.array([r[1][s] for r in R if s in r[1]]); print("U1 %-10s dage %2d, handler %5.0f, omsat %8.0f USD, halvt spread %.3f%%, buddene tjener pr. dag i USD: straks %+.1f, efter 10 s %+.1f, 1 min %+.1f, 10 min %+.1f" % (s, len(a), *np.nanmean(a, 0)), flush=True)
    for p in PERIODER:
        if Z[p].any(): t = np.array([[sum(v[i] for v in r[1].values()) for i in (1, 3, 4, 5, 6)] for r in R])[Z[p]].mean(0); print("U1 i alt pr. dag", p, "omsat %.0f USD, buddene tjener: straks %+.0f, 10 s %+.0f, 1 min %+.0f, 10 min %+.0f USD" % tuple(t), flush=True)
    for navn, V, ix in (("glemte", GLEMTE, 2), ("faste", FASTE, 3)):
        A = 100 * np.array([r[ix] for r in R]); f = lambda i, s: " | ".join("%s %+.2f/%+.2f (%d af %d)" % (p, *A[Z[p], i, s].mean(0), (A[Z[p], i, s, 0] > 0).sum(), Z[p].sum()) for p in PERIODER if Z[p].any())
        for s, sag in ((1, "hårdt"), (0, "som regnet")):
            v = A[Z["jan-jun"]].mean(0)[:, s].mean(1); o = np.argsort(-v); print("U1", navn, len(V), "udgaver, plus på jan-jun", sag + ":", (v > 0).sum(), flush=True)
            for i in o[:4]: print("U1", navn, "valgt", sag, V[i], "|| hårdt:", f(i, 1), "|| som regnet:", f(i, 0), flush=True)


if __name__ == "__main__":
    main()
