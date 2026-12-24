"""Runde 36, del 0: de store fejlpriser på Revolut X. I 5 timers optagelse lå et salgsbud syv gange ca. 5 % under kursen i nogle sekunder, selv i bitcoin.
1) Hvad sker der i de øjeblikke (optagelsen, alle par)? Er det en stor markedsordre, der æder alle bud ned til Revolut X' grænse på 5 %?
2) Hvor tit har nogen solgt 1-5 % under Binances kurs i de historiske dage, og for hvor meget? Det er de penge, dybe købsbud kunne have fanget (0 % i gebyr)."""
import glob
import os
import pickle
import sys

import numpy as np

MAPPE = "revxdata"
if "optaget" in sys.argv:
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        z = np.load(fil, allow_pickle=False); par, rv, tid = list(z["par"]), z["rv"], z["rt"][:, 1]
        if len(tid) < 1500: continue
        T = len(tid); H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}; ud = []; print("DY", os.path.basename(fil), T, "billeder", len(par), "par", flush=True)
        for j, p in enumerate(par):
            b, a = rv[:, j, 0], rv[:, j, 1]
            with np.errstate(all="ignore"): m = (a + b) / 2
            if not np.isfinite(m).mean() > .9: continue
            # normal kurs: medianen af midten de seneste 60 billeder
            from numpy.lib.stride_tricks import sliding_window_view as sv
            r = np.full(T, np.nan); r[60:] = np.nanmedian(sv(m, 60), 1)[:T - 60]
            with np.errstate(all="ignore"): spr = np.nanmedian((a - b) / m); da, db = a / r - 1, b / r - 1
            lav = np.nan_to_num(da, nan=0.) < -.02; hoej = np.nan_to_num(db, nan=0.) > .02
            for navn, x in (("salgsbud lavt", lav), ("købsbud højt", hoej)):
                k = 0
                while k < T:
                    if x[k]:
                        n = k
                        while n < T - 1 and x[n]: n += 1
                        h = H.get(p, np.zeros((0, 4))); q = h[(h[:, 0] > tid[max(k - 3, 0)]) & (h[:, 0] < tid[n] + 1)]
                        s, kk = q[q[:, 3] < 0], q[q[:, 3] > 0]
                        f = lambda y: "ingen" if not len(y) else "%.0f USD til %+.1f..%+.1f%%" % ((y[:, 1] * y[:, 2]).sum(), 100 * (y[:, 1].min() / r[k] - 1), 100 * (y[:, 1].max() / r[k] - 1))
                        ud.append((p, navn, 100 * da[k], 100 * db[k], 100 * spr, tid[n] - tid[k], f(s), f(kk), 100 * (m[min(n + 60, T - 1)] / r[k] - 1)))
                        k = n
                    k += 1
        print("DY hændelser over 2 %%: %d i %d par" % (len(ud), len({u[0] for u in ud})))
        smal = [u for u in ud if u[4] < 1.]; print("DY i par med normalt spread under 1 %%: %d" % len(smal))
        for u in sorted(smal, key=lambda u: u[2] if u[1][0] == "s" else -u[3])[:60]: print("DY %-10s %-13s salgsbud %+.1f%% købsbud %+.1f%% (spread normalt %.2f%%) i %.0f s | andre solgte %s | andre købte %s | midten et minut efter %+.1f%%" % u)
