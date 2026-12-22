"""Runde 15, del 5: er Revolut X' tal friske? Hvis handlerne fik et for sent klokkeslæt, ville det ligne forældede salgsbud. Her måles, hvilken forsinkelse mod Binance der passer bedst på handlerne og på bud og udbud."""
import glob
import os
import pickle

import numpy as np
from . import fastebud as fb

MAPPE = "revxdata"


def main():
    dage = sorted(x[1:-4] for x in os.listdir(MAPPE) if x.startswith("m2"))
    D = np.array([-20, -10, -5, -2, 0, 2, 5, 10, 20, 30, 50, 100, 200, 600])
    for dag in dage[-2:]:
        H, B = pickle.load(open(f"{MAPPE}/{dag}.pkl", "rb")), pickle.load(open(f"{MAPPE}/m{dag}.pkl", "rb"))
        navne, X, M, bs, sp, ur = fb.klargoer(H, B); R = []
        for j, s in enumerate(navne):
            x = H[s]; x = x[(x[:, 0] > 10800) & (x[:, 0] < 86000)]
            if len(x) < 300 or not (sp[j] > 0).any():
                continue
            g = (x[:, 0] * 10).astype(int); lp = np.log(x[:, 1]) - x[:, 3] * sp[j][g // 10]; m = np.log(M[j])
            f = [np.median(np.abs(lp - m[g - d])) * 1e4 for d in D]
            R.append((np.median(sp[j][sp[j] > 0]) * 100, s, len(x), D[int(np.argmin(f))] / 10, f))
        R.sort()
        print("LA handler", dag, "bedste forsinkelse i sekunder (positiv = handlen ligner Binance så længe før), median afstand i hundrededele procent ved", (D / 10).tolist())
        for r in R[:14] + R[-14:]:
            print("LA %-10s spread %.2f%% %5d handler bedst %+.1f s | %s" % (r[1], r[0], r[2], r[3], " ".join("%.1f" % y for y in r[4])))
        print("LA alle par: median bedste forsinkelse %.1f s, smalle par %.1f s" % (np.median([r[3] for r in R]), np.median([r[3] for r in R[:10]])), flush=True)
    for fil in sorted(glob.glob(f"{MAPPE}/bbo*.npz")):
        z = np.load(fil, allow_pickle=False); par, rv, tid = list(z["par"]), z["rv"].mean(2), z["rt"][:, 1]
        if len(tid) < 1500:
            continue
        ib = {b: i for i, b in enumerate(z["bi"])}; bt, bv = z["bt"], z["bv"].mean(2)
        print("LA bud og udbud", os.path.basename(fil), "svar minus tidsstempel (median) %.3f s, svartid %.3f s" % (np.median(z["rt"][:, 1] - z["rt"][:, 2]), np.median(z["rt"][:, 1] - z["rt"][:, 0])))
        for p in ("BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "DOGE/USD", "ADA/USD", "LINK/USD", "SUI/USD", "ATOM/USD", "ALGO/USD", "STRK/USD", "GTC/USD", "NEAR/EUR", "ATOM/EUR"):
            if p not in par or p.split("/")[0] + "USDT" not in ib:
                continue
            a = np.log(rv[:, par.index(p)]); b = np.log(bv[:, ib[p.split("/")[0] + "USDT"]]); ud = []
            for d in (-2, -1, 0, 1, 2, 3, 5, 10, 20, 30):
                y = b[np.maximum(np.searchsorted(bt, tid - d, side="right") - 1, 0)]; e = a - y; e = e[600:] - np.array([np.median(e[max(0, k - 300):k]) for k in range(600, len(e))])
                ud.append(np.nanmean(np.abs(e)) * 1e4)
            print("LA %-9s snitafstand i hundrededele procent ved -2,-1,0,1,2,3,5,10,20,30 s: %s" % (p, " ".join("%.2f" % u for u in ud)), flush=True)


if __name__ == "__main__":
    main()
