"""Runde 12: slutningen af dagen i de mest urolige store aktier. Gearede fonde på enkeltaktier (fra aug. 2022) skal købe efter stigninger og sælge efter fald lige før luk.
Følg eller vend dagens bevægelse kl. 15.00, 15.30 eller 15.45 New York-tid og luk ved børsens luk. Udvalget er uden bagklogskab (uro_hent.py). 2024-26 kun med LAAST=1."""
import pickle
from datetime import date

import numpy as np
from .uro import LAAST, load
from .billig3 import sh

PER = [("2016-19", 2016, 2019), ("2020-22", 2020, 2022), ("2023", 2023, 2023)] + ([("2024", 2024, 2024), ("2025-26", 2025, 2026)] if LAAST else [])


def main():
    X, U = load()
    om = {(m, q[0]): i for m in U for i, q in enumerate(sorted(U[m], key=lambda q: -q[2]))}
    R = []                                            # (dag, plads efter omsætning, {tid: (bevægelse i dagsudsving, afkast til luk)})
    for s, (ds, a) in X.items():
        C, O = a[:, :, 3], a[:, :, 0]
        dr = np.r_[np.nan, C[1:, -1] / C[:-1, -1] - 1]
        for i in range(15, len(ds)):
            k = om.get((str(date.fromordinal(int(ds[i])))[:7], s))
            if k is None or ds[i] - ds[i - 1] > 6 or a[i, -1, 4] == 0:         # halve dage springes over
                continue
            v = np.std(dr[i - 14:i])
            if v > 0:
                R.append((ds[i], k, v, *[x for t in (66, 72, 75) for x in ((C[i, t - 1] / C[i - 1, -1] - 1) / v, C[i, -1] / O[i, t] - 1)]))
    R = np.array(R)
    y = np.array([date.fromordinal(int(d)).year for d in R[:, 0]])
    days = np.unique(R[:, 0]); yd = np.array([date.fromordinal(int(d)).year for d in days]); ix = np.searchsorted(days, R[:, 0])
    print(len(R), "aktiedage", flush=True)
    for j, tn in enumerate(("15.00", "15.30", "15.45")):
        m, r = R[:, 3 + 2 * j], R[:, 4 + 2 * j]
        for K in (5, 10, 25):
            for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99), (1, 99), (2, 99)):
                q = (R[:, 1] < K) & (np.abs(m) >= lo) & (np.abs(m) < hi)
                g = np.sign(m) * r
                ud = []
                for n, a, b in PER:
                    z = q & (y >= a) & (y <= b)
                    w = np.bincount(ix[z], minlength=len(days)); f = np.bincount(ix[z], g[z], minlength=len(days)) / np.maximum(w, 1); f = f[(yd >= a) & (yd <= b)]
                    ud.append("%s: %+.3f%% (%d) t %.1f" % (n, 100 * f[f != 0].mean() if (f != 0).any() else 0, z.sum(), sh(f) * ((b - a + 1) ** .5)))
                print("LETF følg dagen fra kl. %s, %2d mest handlede, bevægelse %d-%d dagsudsving | %s" % (tn, K, lo, hi, " | ".join(ud)), flush=True)


if __name__ == "__main__":
    main()
