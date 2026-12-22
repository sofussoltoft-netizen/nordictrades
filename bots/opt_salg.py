"""Runde 24, del 1: sælg (eller køb) optioner på S&P 500, der udløber samme dag, med begrænset tab.
Regner hver dags gevinst for alle udgaver én gang og gemmer dem i cachen: side (put-spread, call-spread), tidspunkt, afstand i forhold til det forventede udsving (prisen på en straddle), bredde og måden at lukke på.
Beslutning på minut e, handel på minut e+1. Alt i S&P-point, uden omkostninger; antal ben, der lukkes, gemmes, så omkostninger kan lægges på bagefter."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import opt

E = (1, 5, 15, 30, 45, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 345, 360)
DD = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)
W = (10, 20, 30, 50)
UD = ("udløb", "30 min", "60 min", "120 min", "stop 1x", "stop 2x", "gevinst 50%", "gevinst 50% + stop 1x", "gevinst 25%")
MAKS = 1e6


def r10(x): return np.round(x / 10) * 10


def luk(V, c0, e, T, S):
    """V: værdien af spreadet pr. minut (det, det koster at købe tilbage), S: værdien ved udløb. Giver (gevinst, lukkede ben) pr. måde."""
    ud = np.full((len(UD), 2), np.nan); ud[0] = c0 - S, 0
    for i, n in ((1, 30), (2, 60), (3, 120)):
        m = e + 1 + n
        ud[i] = (c0 - V[m], 2) if m < T and np.isfinite(V[m]) else ud[0]
    v = V[e + 2:T - 1]; naeste = V[e + 3:T]
    def foerste(b):
        i = np.flatnonzero(b & np.isfinite(v) & np.isfinite(naeste)); return i[0] if len(i) else 10 ** 6
    a = {k: foerste(v >= k * c0) for k in (2., 3.)}; b = {k: foerste(v <= k * c0) for k in (.5, .75)}
    for i, (s, g) in ((4, (2., None)), (5, (3., None)), (6, (None, .5)), (7, (2., .5)), (8, (None, .75))):
        j = min(a[s] if s else 10 ** 6, b[g] if g else 10 ** 6); ud[i] = (c0 - naeste[j], 2) if j < 10 ** 6 else ud[0]
    return ud


def en(d):
    try: r = opt.dag(d)
    except Exception as x: return d, repr(x)[:80]
    if r is None: return d, "tynd"
    K, C, P, F, T = r; ix = {k: i for i, k in enumerate(K)}; ST = F[T - 1]
    G = np.full((2, len(E), len(DD), len(W), len(UD), 2), np.nan, np.float32); KR = np.full((2, len(E), len(DD), len(W)), np.nan, np.float32); EM = np.full((len(E), 5), np.nan, np.float32)
    for a, e in enumerate(E):
        if e + 20 > T or not np.isfinite(F[e]): continue
        k0 = K[np.argmin(np.abs(K - F[e]))]; em = C[e, ix[k0]] + P[e, ix[k0]]; EM[a] = em, F[e], np.nanmin(F[:e + 1]), np.nanmax(F[:e + 1]), F[e + 1]
        if not np.isfinite(em): continue
        for s, (X, tegn) in enumerate(((P, -1), (C, 1))):
            for b, dd in enumerate(DD):
                ks = r10(F[e] + tegn * dd * em)
                for w_, w in enumerate(W):
                    kl = ks + tegn * w
                    if ks not in ix or kl not in ix: continue
                    V = X[:, ix[ks]] - X[:, ix[kl]]; c0 = V[e + 1]
                    if not np.isfinite(c0) or c0 < .3 or c0 > w - .3: continue
                    G[s, a, b, w_] = luk(np.clip(V, 0, w), c0, e, T, min(max(tegn * (ST - ks), 0.), w)); KR[s, a, b, w_] = c0
    return d, G, KR, EM, np.array([F[0] if np.isfinite(F[0]) else np.nan, ST, np.nanmin(F), np.nanmax(F), T])


def main():
    t0 = time.time(); D = opt.dage(); R, tomme = [], []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(en, D, chunksize=4): (R if len(r) == 5 else tomme).append(r)
    print("OS", opt.U, len(D), "dage,", len(R), "brugt | uden:", tomme[:6], len(tomme), "| sek.", round(time.time() - t0), flush=True)
    np.savez_compressed(f"{opt.MAPPE}/ops_{opt.U}.npz", d=np.array([r[0] for r in R]), G=np.array([r[1] for r in R]), KR=np.array([r[2] for r in R]), EM=np.array([r[3] for r in R]), M=np.array([r[4] for r in R]))
    print("OS gemt", round(os.path.getsize(f"{opt.MAPPE}/ops_{opt.U}.npz") / 1e6), "MB | sek.", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
