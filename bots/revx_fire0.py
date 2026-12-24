"""Runde 27, del 0: glemte salgsbud i BTC, ETH, SOL og XRP på de 5,4 timers optagne bud. Spreadet er smalt og mange handler dem, så grænsen prøves helt ned til 0,1 % (gebyret er 0,09 %). Kun samlede tal."""
import glob
import os
import pickle

import numpy as np
from . import revolutx as rx, revx_snup_bbo2 as s2
from .revx_snup_bbo3 import konto

MAPPE, STORE = "revxdata", ("BTC", "ETH", "SOL", "XRP")
s2.STABIL = tuple(x for x in s2.STABIL if x not in STORE)
SAG = {"som regnet": (1, 0., 0.), "mellem": (2, .5, 0.), "hårdt": (3, .8, .0009)}
for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
    par, tid, bid, ask, M, h, skaev, H = s2.laes(fil)
    if len(tid) < 1500: continue
    timer = (tid[-1] - tid[600]) / 3600; P = len(par); mine = np.array([p.split("/")[0] in STORE for p in par]) & np.isfinite(M[-1]); T = [H[p][H[p][:, 3] > 0][:, :3] if p in H else np.zeros((0, 3)) for p in par]
    print("F0", os.path.basename(fil), "%.1f timer |" % timer, " ".join("%s spread %.3f%%" % (par[j], 200 * np.nanmedian(h[:, j])) for j in np.flatnonzero(mine)), flush=True)
    grund = (np.abs(skaev) < .01) & (h < .01) & (ask > bid)
    for x in (.0008, .001, .0015, .002, .003):
        ok = grund & (ask * (1 + x) < M) & mine; kk = ok[601:] & ok[600:-1]; st = kk & ~np.vstack([np.zeros((1, P), bool), kk[:-1]]); k, j = np.nonzero(st); k += 601
        if len(k):
            ig = lambda s: np.minimum(np.searchsorted(tid, tid[k] + s), len(tid) - 1); pris = ask[k, j]
            koebt = np.array([(T[b][(T[b][:, 0] > tid[a] - .5) & (T[b][:, 0] < tid[a] + 5) & (T[b][:, 1] <= pr * (1 + 2e-6))][:, 1:].prod(1)).sum() for a, b, pr in zip(k, j, pris)])
            print("F0 over %.2f%%: %d bud | bedste købsbud mod vores pris efter 10 s %+.3f%%, 1 min %+.3f%%, 15 min %+.3f%% | kursen (Binance) efter 10 s %+.3f%%, 1 min %+.3f%%, 15 min %+.3f%% | andre købte for median %.0f USD de næste 5 s, intet i %.0f%%" % (100 * x, len(k), *(100 * np.nanmean(bid[ig(s), j] / pris - 1) for s in (10, 60, 900)), *(100 * np.nanmean(M[ig(s), j] / pris - 1) for s in (10, 60, 900)), np.median(koebt), 100 * (koebt == 0).mean()), flush=True)
        for c2 in (0., .8):
            for K in (145., 725.):
                ud = []
                for sag, (slip, andre, geb) in SAG.items():
                    r = [konto(tid, bid, ask, M, h, ok, T, K, c2, slip, andre, geb, s, 7200, 9.) for s in range(4 if andre else 1)]; g = np.concatenate([v[2] for v in r]); ud.append("%s %+.2f%% (%.0f køb, pr. handel %+.3f%%)" % (sag, 100 * np.mean([v[0] for v in r]), np.mean([v[1] for v in r]), 100 * g.mean() if len(g) else 0))
                print("F0 køb %.2f%% under, salg %s, %.0f USD: %s" % (100 * x, "midt" if c2 == 0 else "over midten", K, " | ".join(ud)), flush=True)
