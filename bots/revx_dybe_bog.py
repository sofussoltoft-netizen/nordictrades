"""Runde 36, del 4: er de dybe salg rigtige handler i ordrebogen? Hvis en handel står på en kurs under det bedste købsbud, uden at det bedste bud selv blev ramt, er den måske lavet uden om ordrebogen, og så havde vores bud ikke fået den.
For hver gang nogen solgte over 0,5 % under Binances kurs i de 5,4 optagne timer: hvor lå det bedste købsbud lige før og lige efter? Kun samlede tal."""
import glob
import os
import warnings

import numpy as np
from .revx_snup_bbo2 import laes

warnings.filterwarnings("ignore"); MAPPE = "revxdata"
for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
    par, tid, bid, ask, M, h, skaev, H = laes(fil)
    if len(tid) < 1500: continue
    z = np.load(fil, allow_pickle=False); bv = z["bv"][:: 20]; sp = dict(zip([b[:-4] for b in z["bi"]], np.nanmedian(bv[:, :, 1] / bv[:, :, 0] - 1, 0)))
    for navn, D in (("over 0,5 %", .005), ("over 1 %", .01), ("over 2 %", .02)):
        U = []
        for j, p in enumerate(par):
            if p not in H or not np.isfinite(M[-1, j]) or sp.get(p.split("/")[0], 9.) > .005: continue
            s = H[p][H[p][:, 3] < 0]; s = s[(s[:, 0] > tid[600]) & (s[:, 0] < tid[-5])]
            if not len(s): continue
            ny = np.r_[True, np.diff(s[:, 0]) > .3]; nr = np.cumsum(ny) - 1
            for g in range(nr[-1] + 1):
                e = s[nr == g]; k = np.searchsorted(tid, e[0, 0]) - 1; k2 = min(np.searchsorted(tid, e[-1, 0]), len(tid) - 3); m = M[k, j]
                if not e[:, 1].min() < m * (1 - D) or not abs(skaev[k, j]) < .01: continue
                foer, efter = bid[k, j], bid[k2:k2 + 2, j].max(); U.append((p, e[:, 1].max() / m - 1, e[:, 1].min() / m - 1, foer / m - 1, efter / m - 1, (e[:, 1] * e[:, 2])[e[:, 1] < m * (1 - D)].sum(), len(e), h[k, j], e[-1, 0] - e[0, 0]))
        if not U: print("BG", navn, "ingen"); continue
        A = np.array([u[1:] for u in U], float); hoej, lav, foer, efter, usd = A[:, :5].T
        a = lav >= foer - 2e-4; c = (hoej < foer - 3e-4) & ~a; b = ~a & ~c; c2 = c & (efter >= foer - 1e-3)
        print("BG %s: %d gange i %d par, i alt %.0f USD, pr. gang median %.0f USD | A) bedste bud lå selv så lavt: %d (%.0f USD) | B) ordren åd sig ned fra det bedste bud: %d (%.0f USD) | C) det bedste bud blev ikke ramt: %d (%.0f USD), og heraf lå buddet der stadig bagefter: %d (%.0f USD)" % (
            navn, len(U), len({u[0] for u in U}), usd.sum(), np.median(usd), a.sum(), usd[a].sum(), b.sum(), usd[b].sum(), c.sum(), usd[c].sum(), c2.sum(), usd[c2].sum()), flush=True)
        t = {}
        for u in U: t.setdefault(u[0], []).append(u)
        print("BG mest:", " | ".join("%s %d gange, %.0f USD, bud før %+.2f%%, dybest %+.2f%%, halvt spread %.2f%%" % (p, len(v), sum(x[5] for x in v), 100 * np.median([x[3] for x in v]), 100 * min(x[2] for x in v), 100 * np.median([x[7] for x in v])) for p, v in sorted(t.items(), key=lambda x: -sum(y[5] for y in x[1]))[:14]), flush=True)
