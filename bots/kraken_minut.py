"""Runde 46: skævheder på Krakens futures minut for minut, 12 tilfældige dage. Hvor længe varer de, og kan man nå dem, hvis ordren kommer 0, 1, 2 eller 5 minutter efter, at man ser dem? Kun samlede tal."""
import glob
import itertools
import pickle

import numpy as np
from numba import njit

GEB = .05


@njit(cache=True)
def handler(X, p, side, p0, p1, L, lag, maks, spmax):
    """[ind, ud, Krakens afkast %, modpartens %, tvunget]"""
    ud = []; t = 5; r0 = 0
    while t < 1380:
        b, a, i0 = X[t, 2], X[t, 3], p[t]
        ok = b > 0 and a > 0 and i0 > 0
        if ok: ok = 100 * (a / b - 1) <= spmax and side * ((b if side > 0 else a) / i0 - 1) * 100 >= p0
        r0 = r0 + 1 if ok else 0
        if r0 < L: t += 1; continue
        e = t + lag; pin = X[e, 2] if side > 0 else X[e, 3]; r0 = 0
        if not (pin > 0 and p[e] > 0): t += 1; continue
        u = e + 1; w = -1; tv = 1.; slut = min(e + maks, 1435 - lag)
        while u <= slut:
            po = X[u, 3] if side > 0 else X[u, 2]; q = X[u + lag, 3] if side > 0 else X[u + lag, 2]
            if po > 0 and p[u] > 0 and q > 0 and p[u + lag] > 0:
                w = u
                if side * (po / p[u] - 1) * 100 <= p1: tv = 0.; break
            u += 1
        if w < 0: t = e + 1; continue
        u = w + lag; q = X[u, 3] if side > 0 else X[u, 2]; ud.append((float(e), float(u), side * (1 - q / pin) * 100, side * (p[u] / p[e] - 1) * 100, tv)); t = u + 1
    return ud


def main():
    D = []
    for f in sorted(glob.glob("revxdata/minut_*.pkl")):
        for m, (X, B) in pickle.load(open(f, "rb")).items():
            p = B[:, 1].copy(); mid = (X[:, 0] + X[:, 1]) / 2; sk = np.nanmedian(mid / p)
            if not sk > 0: continue
            p *= 10. ** round(np.log10(sk))
            if .9 < np.nanmedian(mid / p) < 1.1: D.append((f[-14:-4], m, X, p))
    dage = len({d[0] for d in D}); print("KY", len(D), "future-dage,", dage, "dage")
    for navn, U in (("alle", D), ("de 40 mest livlige", sorted(D, key=lambda d: -np.nanstd(np.diff(np.log(d[3]))))[:40 * dage // 1])):
        s = {k: np.nanmedian([np.nanstd(np.log((X[5:-5, 0] + X[5:-5, 1]) / 2 / np.roll(p, k)[5:-5])) * 100 for _, _, X, p in U]) for k in range(-3, 4)}; print("KY", navn, "spredning mellem Krakens midte og Binance, når Binance er k minutter ældre:", {k: round(float(v), 4) for k, v in s.items()})
    for g in (.5, 1., 2.):
        v = []; n = 0; L = []
        for d, m, X, p in D:
            for sd in (1, -1):
                o = np.nan_to_num(sd * ((X[:, 2] if sd > 0 else X[:, 3]) / p - 1) * 100 >= g).astype(bool) & (100 * (X[:, 3] / X[:, 2] - 1) <= 3); n += o.sum(); k = 0
                for x in list(o) + [False]:
                    if x: k += 1
                    elif k: L.append(k); k = 0
        L = np.array(L); print("KY mindst %.1f%% skævt (1.000 dollar): %.2f futures ad gangen, %d gange om dagen; varer 1 minut %.0f%%, 2-4 %.0f%%, 5-14 %.0f%%, 15+ %.0f%%" % (g, n / 1440 / dage, len(L) / dage, 100 * (L == 1).mean(), 100 * ((L > 1) & (L < 5)).mean(), 100 * ((L > 4) & (L < 15)).mean(), 100 * (L > 14).mean()), flush=True)
    for p0, p1, L, maks in itertools.product((.5, 1., 2.), (0., .3), (1, 3, 10), (60, 480)):
        for lag in (0, 1, 2, 5):
            H = np.array([h for d, m, X, p in D for sd in (1, -1) for h in handler(X, p, sd, p0, p1, L, lag, maks, 3.)])
            if len(H) < 15: continue
            uden = H[:, 2] - 2 * GEB; med = H[:, 2] + H[:, 3] - 2 * GEB - .2; print("KY ind>%.1f ud<%.1f stået %2d min, højst %3d min, ordre %d min efter: %5d handler | uden modpart %+.2f%% (median %+.2f, plus %.0f%%) | med %+.2f%% (median %+.2f, plus %.0f%%) | tvunget %.0f%% holdt %.0f min" % (p0, p1, L, maks, lag, len(H), uden.mean(), np.median(uden), 100 * (uden > 0).mean(), med.mean(), np.median(med), 100 * (med > 0).mean(), 100 * H[:, 4].mean(), (H[:, 1] - H[:, 0]).mean()), flush=True)
    print("KY færdig")


if __name__ == "__main__":
    main()
