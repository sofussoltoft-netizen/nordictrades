"""Runde 48: faste ordrer langt fra kursen på Krakens futures (0,02 % i gebyr), både køb og salg. Bliver de ramt, når nogen handler skødesløst, og kommer kursen tilbage?
Ordren lægges hvert minut x % fra Binances kurs i minuttet før. Den er ramt, hvis Kraken-handler i minuttet gik forbi den, også når det er Binance selv, der falder. Lukkes til den rigtige pris for 1.000 dollar efter h minutter. Kun samlede tal."""
import glob
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

from .fjern_boers import hent
from .kraken_rente6 import fil

A = "https://futures.kraken.com/api/charts/v1/trade/"; X_, H_ = (.005, .01, .015, .02, .03), (1, 5, 15, 60, 240)


def lys(s, dag):
    t0 = int(time.mktime(date.fromisoformat(dag).timetuple())); ud = np.full((1440, 5), np.nan); fra = t0
    for _ in range(6):
        d = hent(f"{A}{s}/1m?from={fra}&to={t0 + 86400}"); c = d.get("candles") or []
        for x in c:
            i = (x["time"] // 1000 - t0) // 60
            if 0 <= i < 1440: ud[i] = [float(x[k]) for k in ("open", "high", "low", "close", "volume")]
        if not d.get("more_candles") or not c: break
        fra = max(x["time"] for x in c) // 1000 + 60
    return ud


def bin1(m, dag):
    for s in (m + "USDT", "1000" + m + "USDT"):
        K = fil(f"daily/klines/{s}/1m/{s}-1m-{dag}.zip")
        if K:
            ud = np.full((1440, 4), np.nan); t0 = int(time.mktime(date.fromisoformat(dag).timetuple()))
            for x in K:
                i = (int(x[0]) // 1000 - t0) // 60
                if 0 <= i < 1440: ud[i] = [float(q) for q in x[1:5]]
            return ud
    return None


def main():
    t0 = time.time(); R = []; dage = []
    for f in sorted(glob.glob("revxdata/minut_*.pkl")):
        dag = f[-14:-4]; dage.append(dag); D = pickle.load(open(f, "rb")); S = sorted(D)
        with ThreadPoolExecutor(6) as ex: L = dict(zip(S, ex.map(lambda m: lys(f"PF_{m}USD", dag), S)))
        with ThreadPoolExecutor(16) as ex: B = dict(zip(S, ex.map(lambda m: bin1(m, dag), S)))
        for m in S:
            K, b, bog = L[m], B[m], D[m][0]
            if b is None or not np.isfinite(K[:, 4]).any(): continue
            sk = np.nanmedian((bog[:, 0] + bog[:, 1]) / 2 / b[:, 3])
            if not sk > 0: continue
            b = b * 10. ** round(np.log10(sk))
            skaev = np.nanmedian(((bog[:, 0] + bog[:, 1]) / 2 / b[:, 3])[max(0, 0):])
            if not .95 < skaev < 1.05: continue
            omsat = np.nansum(K[:, 4] * K[:, 3])
            for x in X_:
                for sd in (1, -1):                         # 1: køb under kursen, -1: salg over
                    sidst = -999
                    for t in range(5, 1430):
                        if t <= sidst: continue
                        o = b[t - 1, 3] * (1 - sd * x); lo = K[t, 2] if sd > 0 else K[t, 1]
                        if not (o > 0 and K[t, 4] > 0) or not (lo < o * .9998 if sd > 0 else lo > o * 1.0002): continue
                        v = min(500., .5 * K[t, 4] * o)
                        if v < 20: continue
                        g = []
                        for h in H_:
                            u = min(t + h + 3, 1438); p = bog[u, 2] if sd > 0 else bog[u, 3]; g.append(sd * (p / o - 1) * 100 - .07 if p > 0 else np.nan)
                        bf = sd * ((b[t, 2] if sd > 0 else b[t, 1]) / b[t - 1, 3] - 1) * 100; R.append((len(dage) - 1, hash(m) % 10**9, x, sd, v, *g, bf, omsat)); sidst = t + 15
        print("KDY", dag, len(S), "sek", round(time.time() - t0), flush=True)
    R = np.array(R); pickle.dump(R, open("revxdata/kraken_dyb.pkl", "wb")); n = len(dage)
    for x in X_:
        for sd, navn in ((1, "køb"), (-1, "salg")):
            r = R[(R[:, 2] == x) & (R[:, 3] == sd)]
            if len(r) < 10: continue
            for hvad, q in (("alle", r), ("kun når Binance næsten står stille", r[r[:, 10] > -100 * x * .5])):
                if len(q) < 10: continue
                print("KDY %s %.1f%% fra kursen, %s: %.1f ramte om dagen, %d mønter, i snit %d dollar | gevinst efter gebyr" % (navn, 100 * x, hvad, len(q) / n, len(np.unique(q[:, 1])), q[:, 4].mean()), " ".join("%d min %+.2f%% (median %+.2f, plus %.0f%%)" % (h, np.nanmean(q[:, 5 + i]), np.nanmedian(q[:, 5 + i]), 100 * np.nanmean(q[:, 5 + i] > 0)) for i, h in enumerate(H_)), "| dollar i alt pr. dag ved 15 min %+.1f" % (np.nansum(q[:, 4] * q[:, 7] / 100) / n), flush=True)
    print("KDY færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
