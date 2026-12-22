"""Runde 24: hvor dyrt er det at handle XSP (en tiendedel af S&P 500-optionerne)? Sammenligner hver XSP-handelsminut med SPXW-kursen samme minut. Afvigelsen viser cirka det halve spread."""
import os

import numpy as np

from . import opt

if __name__ == "__main__":
    D = [d for d in opt.dage("XSP") if d in set(opt.dage("SPXW"))]; R = []
    for d in D:
        r = opt.dag(d, "SPXW")
        if r is None: continue
        K, C, P, F, T = r; ix = {k: i for i, k in enumerate(K)}; x = np.load(f"revxdata/o_XSP_{d}.npz")["x"]; x = x[(x[:, 0] >= 0) & (x[:, 0] < T)]; em = C[1, np.argmin(abs(K - F[1]))] + P[1, np.argmin(abs(K - F[1]))]
        for m, k, t, c, vw, n, h, l, v in x:
            j = ix.get(10 * k)
            if j is None: continue
            X = (P if t else C)[:, j]; m = int(m); f = X[m] / 10
            if np.isfinite(f) and f > .02: R.append((d < "2026", m, (k * 10 - F[m]) * (-1 if t else 1) / em, vw - f, h - l, n, f, h - f, f - l))
    R = np.array(R, float); print("OX dage", len(D), "minutter med handel", len(R))
    for navn, b in (("alle", R[:, 0] >= 0), ("før 2026", R[:, 0] == 1), ("2026", R[:, 0] == 0)):
        for a, c in ((-.25, .25), (.25, .75), (.75, 1.25), (1.25, 2.5)):
            z = b & (R[:, 2] >= a) & (R[:, 2] < c); y = R[z]
            if len(y) > 50: print("OX", navn, "afstand %.2f-%.2f" % (a, c), "minutter", len(y), "| XSP minus SPXW/10 i dollar: snit %+.3f, |afvigelse| snit %.3f median %.3f 90%%-fraktil %.3f | kurs median %.2f | høj-lav i minuttet %.3f | kl. 9.31-10: %.3f" % (
                y[:, 3].mean(), abs(y[:, 3]).mean(), np.median(abs(y[:, 3])), np.percentile(abs(y[:, 3]), 90), np.median(y[:, 6]), y[:, 4].mean(), abs(y[y[:, 1] < 30][:, 3]).mean()), flush=True)
