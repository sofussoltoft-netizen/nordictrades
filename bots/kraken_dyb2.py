"""Runde 48, del 2: samme faste ordrer på Krakens futures, men kun i mønter, hvor ordrebogen lige før var tæt, og hvor Krakens kurs normalt følger Binance. Filtrene bruger kun det, man ved i forvejen. Kun samlede tal."""
import glob
import itertools
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .kraken_dyb import bin1, lys

X_, H_ = (.003, .005, .0075, .01, .015, .02, .03), (1, 5, 15, 60, 240)


def main():
    t0 = time.time(); R = []; n = 0; navne = {}
    for f in sorted(glob.glob("revxdata/minut_*.pkl")):
        dag = f[-14:-4]; D = pickle.load(open(f, "rb")); S = sorted(D); n += 1
        with ThreadPoolExecutor(6) as ex: L = dict(zip(S, ex.map(lambda m: lys(f"PF_{m}USD", dag), S)))
        with ThreadPoolExecutor(16) as ex: B = dict(zip(S, ex.map(lambda m: bin1(m, dag), S)))
        for m in S:
            K, b, bog = L[m], B[m], D[m][0]
            if b is None or not np.isfinite(K[:, 4]).any(): continue
            mid = (bog[:, 0] + bog[:, 1]) / 2; sk = np.nanmedian(mid / b[:, 3])
            if not sk > 0: continue
            b = b * 10. ** round(np.log10(sk)); bl = np.roll(b[:, 3], 2); bl[:2] = np.nan; q = mid / bl; sp1 = 100 * (bog[:, 3] / bog[:, 2] - 1); no = navne.setdefault(m, len(navne))
            for t in range(65, 1430):
                if not K[t, 4] > 0: continue
                w = q[t - 62:t - 2]; w = w[np.isfinite(w)]
                if len(w) < 40: continue
                sv = np.median(w); uro = 100 * np.std(w); s60 = np.nanmedian(sp1[t - 62:t - 2]); r = b[t - 1, 3] * sv
                if not r > 0 or not .97 < sv < 1.03: continue
                for sd in (1, -1):
                    lo = K[t, 2] if sd > 0 else K[t, 1]; dybt = sd * (1 - lo / r)
                    if dybt < X_[0]: continue
                    for x in X_:
                        o = r * (1 - sd * x)
                        if dybt < x + 2e-4: break
                        v = min(500., .5 * K[t, 4] * o)
                        if v < 20: continue
                        g = []
                        for h in H_:
                            u = min(t + h + 3, 1438); p = bog[u, 2] if sd > 0 else bog[u, 3]; g.append(sd * (p / o - 1) * 100 - .07 if p > 0 else np.nan)
                        R.append((n - 1, no, t, x, sd, v, *g, sd * (b[t, 3] / b[t - 1, 3] - 1) * 100, s60, uro, 100 * (sv - 1)))
        print("KD2", dag, "sek", round(time.time() - t0), flush=True)
    R = np.array(R); pickle.dump((R, navne), open("revxdata/kraken_dyb2.pkl", "wb"))
    for smax, umax in itertools.product((.2, .4, .7, 1.5), (.15, .4, 9.)):
        for x in X_:
            q = R[(R[:, 3] == x) & (R[:, 12] <= smax) & (R[:, 13] <= umax)]
            if len(q) < 24: continue
            d = np.array([np.nansum((q[q[:, 0] == k][:, 5] / 500) * q[q[:, 0] == k][:, 8]) for k in range(n)])
            print("KD2 spread<=%.1f%% uro<=%.2f, %.2f%% fra kursen: %.1f ramte om dagen, %d mønter, %d dollar |" % (smax, umax, 100 * x, len(q) / n, len(np.unique(q[:, 1])), q[:, 5].mean()), " ".join("%d min %+.2f%% (med %+.2f, plus %.0f%%)" % (h, np.nanmean(q[:, 6 + i]), np.nanmedian(q[:, 6 + i]), 100 * np.nanmean(q[:, 6 + i] > 0)) for i, h in enumerate(H_)), "| køb %+.2f salg %+.2f ved 15 min | sum pr. dag i %% af 500 dollar %+.1f, dage i plus %d af %d, værst %+.1f" % (np.nanmean(q[q[:, 4] > 0][:, 8]), np.nanmean(q[q[:, 4] < 0][:, 8]), d.mean(), (d > 0).sum(), n, d.min()), flush=True)
    print("KD2 færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
