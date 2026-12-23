"""Runde 45, del 5: er gevinsten i del 4 ægte, eller er indekset og ordrebogen fra hvert sit øjeblik? Regner det samme, men lader modparten handle til indekset et kvarter eller en halv time senere, og måler hvor meget ordrebog og indeks er forskudt."""
import numpy as np

from .kraken_rente3 import GEB, GR, SK, T0, laes
from .kraken_rente4 import handler


def main():
    R = laes(); vende = (1782864000 - T0) // SK
    for X in R.values(): X[:5, vende:] = np.nan
    # hvilken forskydning passer bedst: midtens bevægelse mod indeksets, k kvarterer forskudt
    print("KU forskydning (kvarterer indekset er senere end bogen) -> spredning af forskellen mellem midt og indeks, median over futures")
    for k in range(-3, 4):
        s = []; c = []
        for X in R.values():
            m = (X[0] + X[1]) / 2; i = np.roll(X[4], -k); d = np.diff(np.log(m)); e = np.diff(np.log(i)); o = np.isfinite(d) & np.isfinite(e)
            if o.sum() > 2000: s.append(np.nanstd(np.log(m / i)) * 100); c.append(np.corrcoef(d[o], e[o])[0, 1])
        print("KU   k", k, "spredning %.3f %%" % np.median(s), "samvariation %.3f" % np.median(c), len(s))
    for q in ((-1, .03, 1, .3, 0., 1), (-1, .06, 6, .3, 0., 6), (1, .03, 1, .3, -.2, 1), (1, .06, 6, .3, .2, 1)):
        for k1 in (0, 1):
            for lag in (0, 1, 2, 3):
                A = []
                for X in R.values():
                    for h in handler(X, *q, bool(k1), 2.):
                        t, u = int(h[0]) + lag, int(h[1]) + lag
                        if u < X.shape[1] and X[4, t] > 0 and X[4, u] > 0: A.append((h[0], h[2] + h[4] - 2 * GEB, q[0] * (X[4, u] / X[4, t] - 1) * 100))
                A = np.array(A); v = A[:, 1] + A[:, 2] - .1; print("KU", q, "1.000$" if k1 else "bedste", "modpart %d min senere:" % (15 * lag), len(A), "handler, futuren %+.2f modpart %+.2f i alt %+.2f (median %+.2f, plus %.0f%%)" % (A[:, 1].mean(), A[:, 2].mean(), v.mean(), np.median(v), 100 * (v > 0).mean()), flush=True)
    print("KU færdig")


if __name__ == "__main__":
    main()
