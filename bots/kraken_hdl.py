"""Runde 48, del 4: de samme faste ordrer 0,5-3 % fra kursen, men med hver enkelt handel på Kraken i millisekunder og Binances kurs sekund for sekund, så urene passer.
En ordre er kun ramt, hvis én og samme hurtige ordre handlede forbi den, og kun for det beløb, der blev handlet forbi. Kun samlede tal skrives ud."""
import glob
import itertools
import pickle
import time

import numpy as np

X_, L_, H_ = (.005, .0075, .01, .015, .02, .03), (1, 3, 10, 30), (1, 5, 15, 60, 240)


def forhold(b, bog):
    """Krakens kurs i forhold til Binances (median af den sidste time), 1.000-dollarspread og uro, alt kendt i forvejen; pr. minut"""
    bm = b[59::60].astype(float); mid = (bog[:, 0] + bog[:, 1]) / 2; bl = np.roll(bm, 2); bl[:2] = np.nan; q = mid / bl; sp = 100 * (bog[:, 3] / bog[:, 2] - 1)
    r, s, u = (np.full(1440, np.nan) for _ in range(3))
    for t in range(32, 1440):
        w = q[max(0, t - 60):t + 1]; ok = np.isfinite(w)
        if ok.sum() >= 25: r[t] = np.median(w[ok]); s[t] = np.nanmedian(sp[max(0, t - 60):t + 1]); u[t] = 100 * np.std(w[ok] / r[t])
    return r, s, u


def ordrer(K):
    """pr. hurtig ordre: start og slut i K"""
    i = np.r_[0, np.flatnonzero(np.diff(K[:, 5]) != 0) + 1, len(K)]; return list(zip(i[:-1], i[1:]))


def main():
    t0 = time.time(); R = []; ur = {L: [] for L in range(-6, 7)}; n = 0; navne = {}; urmark = []
    for f in sorted(glob.glob("revxdata/handler_*.pkl")):
        dag = f[-14:-4]; D = pickle.load(open(f, "rb")); BO = pickle.load(open(f"revxdata/minut_{dag}.pkl", "rb"))
        for m in sorted(D):
            K, b = D[m]; bog = BO[m][0]; r, s60, uro = forhold(b, bog); no = navne.setdefault(m, len(navne)); mark = K[:, 3]
            if len(K) > 400:                                       # går urene ens? markprisen i handlen mod Binance forskudt L sekunder
                s = np.clip((K[:, 0] // 1000).astype(int), 8, 86390)
                for L in ur: q = np.log(mark / b[s + L]); q = np.diff(q); ur[L].append(np.nanmedian(np.abs(q)))
            for a, z in ordrer(K):
                s = int(K[a, 0] // 1000); t = s // 60
                if s < 3600 or s > 86400 - 120 or not np.isfinite(r[t]) or not .9 < r[t] / 10. ** round(np.log10(r[t])) < 1.1: continue
                sd = -K[a, 4]; p, q = K[a:z, 1], K[a:z, 2]; yd = p.min() if sd > 0 else p.max()          # sd=1: nogen solgte, så vores købsordre kan være ramt
                for iL, L in enumerate(L_):
                    ref = b[s - L - 1] * r[(s - L) // 60]; dyb = sd * (1 - yd / ref)
                    if not dyb > X_[0] + 2e-4: continue
                    for x in X_:
                        o = ref * (1 - sd * x)
                        if dyb < x + 2e-4: break
                        v = min(500., (q * p)[sd * (o - p) > 0].sum())
                        if v < 5: continue
                        fair = [100 * sd * (b[min(s + 60 * h, 86399)] * r[t] / o - 1) for h in H_]; bg = []
                        for h in H_:
                            u = min(t + h + 3, 1438); e = bog[u, 2] if sd > 0 else bog[u, 3]; bg.append(100 * sd * (e / o - 1) - .07 if e > 0 else np.nan)
                        R.append((n, no, s, x, iL, sd, v, *fair, *bg, s60[t], uro[t], 100 * sd * (mark[a] / o - 1), K[a, 6], K[a, 7]))
        n += 1; print("KA", dag, len(D), "sek", round(time.time() - t0), flush=True)
    print("KA ur: forskel mellem markprisens og Binances bevægelser, når Binance forskydes L sekunder:", " ".join("%+d: %.4f%%" % (L, 100 * np.mean(v)) for L, v in ur.items() if v))
    R = np.array(R); pickle.dump((R, navne), open("revxdata/kraken_hdl.pkl", "wb")); nh = len(H_)
    vis = lambda q, k: " ".join("%+.2f/%+.2f" % (np.nanmean(q[:, k + i]), np.nanmedian(q[:, k + i])) for i in range(nh))
    for (smax, umax), iL in itertools.product(((99., 99.), (1.5, .4), (.7, .4), (.4, .4), (.2, .15)), range(len(L_))):
        for x in X_:
            q = R[(R[:, 3] == x) & (R[:, 4] == iL) & (R[:, 7 + 2 * nh] <= smax) & (R[:, 8 + 2 * nh] <= umax)]
            if len(q) < 15: continue
            d = np.array([np.nansum((q[q[:, 0] == k][:, 6] / 500) * q[q[:, 0] == k][:, 7 + nh + 2]) for k in range(n)])
            print("KA spread<=%.1f uro<=%.2f lag %2d s, %.2f%%: %.1f/dag, %d mønter, $%d | mod Binance (snit/median) 1,5,15,60,240 min: %s | rigtig udgang: %s | i plus %.0f%% | køb %+.2f salg %+.2f | mod markpris straks %+.2f | sum/dag %+.1f, %d af %d dage, værst %+.1f" % (smax, umax, L_[iL], 100 * x, len(q) / n, len(np.unique(q[:, 1])), q[:, 6].mean(), vis(q, 7), vis(q, 7 + nh), 100 * np.nanmean(q[:, 7 + nh + 2] > 0), np.nanmean(q[q[:, 5] > 0][:, 7 + nh + 2]), np.nanmean(q[q[:, 5] < 0][:, 7 + nh + 2]), np.nanmedian(q[:, 9 + 2 * nh]), d.mean(), (d > 0).sum(), n, d.min()), flush=True)
    q = R[(R[:, 3] == .01) & (R[:, 4] == 1)]
    for navn, k in (("den hurtige ordres type (0 marked, 1 IoC, 2 limit, 3 post, 9 andet)", 10 + 2 * nh),): print("KA", navn, {int(v): int((q[:, k] == v).sum()) for v in np.unique(q[:, k])})
    print("KA færdig", round(time.time() - t0))


if __name__ == "__main__":
    main()
