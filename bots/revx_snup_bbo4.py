"""Runde 33: de optagne bud igen, nu uden mønter med over 0,5 % spread på Binance. Hvor meget lavere er resultatet på de rigtige bud end i regnestykket på handler, og hvorfor?
Regnestykket kender kun de glemte bud, andre købte. De bud, ingen ville have, kan være dårligere: derfor deles alle glemte bud op efter, om andre købte af dem. Kun samlede tal."""
import glob
import os
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
from . import revolutx as rx
from . import revolutx_ny as ny
from .revx_snup_bbo2 import laes
from .revx_snup_bbo3 import REGLER, konto, sving

warnings.filterwarnings("ignore"); MAPPE = "revxdata"


def main():
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        par, tid, bid, ask, M, h, skaev, H = laes(fil)
        if len(tid) < 1500: continue
        z = np.load(fil, allow_pickle=False); bv = z["bv"][:: 20]; sp = dict(zip([b[:-4] for b in z["bi"]], np.nanmedian(bv[:, :, 1] / bv[:, :, 0] - 1, 0))); moent = [p.split("/")[0] for p in par]; fin = np.array([sp.get(m, 9.) <= ny.GROV for m in moent])
        timer = (tid[-1] - tid[600]) / 3600; paa = np.isfinite(M[-1]); T = [H[p][H[p][:, 3] > 0][:, :3] if p in H else np.zeros((0, 3)) for p in par]; P = len(par); top = paa & np.isin(par, list(pickle.load(open(f"{MAPPE}/2026-12-21.pkl", "rb")))); ms = sorted({m for m, a in zip(moent, paa) if a})
        with ThreadPoolExecutor(8) as ex: S = dict(zip(ms, ex.map(lambda m: sving(m, tid[0], tid[-1]), ms)))
        mi = np.clip(((tid - tid[0]) // 60).astype(int) - 1, 0, None); vild = np.array([S[m][np.minimum(mi, len(S[m]) - 1)] if a else np.zeros(len(tid)) for m, a in zip(moent, paa)]).T >= .15
        grund = (np.abs(skaev) < .01) & (h > .0003) & (h < .04) & (ask > bid); print("B4", os.path.basename(fil), "%.1f timer | taget ud:" % timer, " ".join(sorted({m for m, f, a in zip(moent, fin, paa) if a and not f})), flush=True)
        # hvert glemt bud for sig: købte andre af det, og hvad skete der bagefter?
        for x in (.003, .004):
            for navn, m in (("top 56", top & fin), ("vilde uden for", paa & ~top & fin)):
                ok = grund & (ask * (1 + x) < M) & m & (vild | top); kk = ok[601:] & ok[600:-1]; st = kk & ~np.vstack([np.zeros((1, P), bool), kk[:-1]]); k, j = np.nonzero(st); k += 601; U = []
                for a, b in zip(k, j):
                    pris = ask[a, b]; e = a
                    while e < len(tid) - 1 and ask[e, b] <= pris * (1 + 1e-6): e += 1
                    t = T[b]; koebt = ((t[:, 0] > tid[a] - .5) & (t[:, 0] < tid[e] + 1.5) & (t[:, 1] <= pris * (1 + 2e-6))).any() if len(t) else False
                    i1, i15, i60 = (min(np.searchsorted(tid, tid[a] + s), len(tid) - 1) for s in (60, 900, 3600)); U.append((koebt, tid[e] - tid[a], *(100 * (v / pris - 1) for v in (bid[i1, b], bid[i15, b], M[i1, b], M[i15, b], M[i60, b]))))
                if U:
                    u = np.array(U, float)
                    for n2, w in (("andre købte", u[:, 0] > 0), ("ingen købte", u[:, 0] == 0)):
                        if w.any(): print("B4 over %.1f%% %-15s %-12s %3d bud, lå der median %.0f s | bud efter 1/15 min %+.2f/%+.2f%% | Binance efter 1/15/60 min %+.2f/%+.2f/%+.2f%%" % (100 * x, navn, n2, w.sum(), np.median(u[w, 1]), *np.nanmean(u[w, 2:], 0)), flush=True)
        js = np.flatnonzero((top | (vild.any(0) & paa)) & fin); t0 = tid[0]; N = int((tid[-1] - t0) * 10); ix = np.maximum(np.searchsorted(tid - t0, np.arange(N) / 10, side="right") - 1, 0); sek = np.maximum(np.searchsorted(tid - t0, np.arange(N // 10 + 1), side="right") - 1, 0); MM = M[ix][:, js].T.astype(np.float32); MM[~np.isfinite(MM)] = 1e-9; hh = np.where(np.isfinite(h[sek][:, js]) & grund[sek][:, js], h[sek][:, js], 0.).T
        side = lambda s: (lambda a: a[np.argsort(a[:, 0], kind="stable")])(np.concatenate([np.c_[H[par[j]][H[par[j]][:, 3] * s > 0][:, :3] - [t0, 0, 0], np.full((H[par[j]][:, 3] * s > 0).sum(), i)] for i, j in enumerate(js) if par[j] in H]))
        koeb, saelg = side(1), side(-1); jk = js[koeb[:, 3].astype(int)]; k_ = np.clip(np.searchsorted(tid - t0, koeb[:, 0] - .3, side="right") - 1, 0, None); Y = np.concatenate([np.c_[(s := rx.samlet(H[par[j]] - [t0, 0, 0, 0])), np.full(len(s), i)] for i, j in enumerate(js) if par[j] in H]); Y = Y[np.argsort(Y[:, 0], kind="stable")]; kol = lambda x: (x[:, 0].copy(), x[:, -1].astype(np.int64), x[:, 1].copy(), x[:, 2].copy())
        for navn, (x, c2, w, frist, y0) in REGLER.items():
            ok = grund & (ask * (1 + x) < M) & (top | (vild if w else False)) & paa & fin; m = top[jk] | (vild[k_, jk] if w else False)
            for K in (145., 725.):
                for sag, (slip, andre, gebyr) in {"som regnet": (1, 0., 0.), "mellem": (2, .5, 0.), "hårdt": (3, .8, .0009)}.items():
                    r = [konto(tid, bid, ask, M, h, ok, T, K, c2, slip, andre, gebyr, s, frist, y0) for s in range(5 if andre else 1)]; g = np.concatenate([v[2] for v in r]); a2 = {"som regnet": rx.NORMAL, "mellem": (.5, 10, 20, 0., 0.), "hårdt": rx.HAARDT}[sag]
                    q = [ny.glemte(*kol(koeb[m]), *kol(saelg[gg.random(len(saelg)) >= andre]), *kol(y), y[:, 3].copy(), MM, hh, np.zeros(len(js)), K, *a2[1:], x, c2, frist, y0, start=6100, slut=N - 20) for gg, y in ((gg, Y[gg.random(len(Y)) >= andre]) for gg in map(np.random.default_rng, range(5 if andre else 1)))]
                    print("B4 %-6s %3.0f USD %-10s rigtige bud %+.2f%% (%.0f køb, pr. handel %+.2f%%, plus %.0f%%, værst %+.2f%%) | regnestykket %+.2f%% (%.0f handler)" % (navn, K, sag, 100 * np.mean([v[0] for v in r]), np.mean([v[1] for v in r]), 100 * g.mean() if len(g) else 0, 100 * (g > 0).mean() if len(g) else 0, 100 * g.min() if len(g) else 0, 100 * (np.mean([v[0] for v in q]) / K - 1), np.mean([v[1] for v in q])), flush=True)


if __name__ == "__main__":
    main()
