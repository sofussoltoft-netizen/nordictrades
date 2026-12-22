"""Åbner 2024-26 for Nasdaq-systemet. Reglerne er valgt på 2016-23 og må ikke ændres bagefter. Køres én gang.
A: artiklens regel uændret (14 dage, bredde 1,0, tjek hver halve time, ud ved bånd/snitpris). B: gennemsnittet af alle 128 varianter."""
from datetime import date

import numpy as np
from .billig import load
from .billig3 import OMK, dag, familier, flyt, gear, linje, sh

A, B = "original (14 dage, 1,0, 30 min, baand+snitpris)", "støjbånd, alle 128"
PER = ((2016, 2020), (2021, 2023), (2024, 2026), (2016, 2026))


def risiko(r, n=20000, blok=10, dage=252):
    """12 måneder trukket tilfældigt i blokke af 10 handelsdage fra de faktiske dage: hvor tit går det galt?"""
    rng = np.random.default_rng(1)
    st = rng.integers(0, len(r) - blok, (n, dage // blok + 1))
    e = np.cumprod(1 + r[(st[:, :, None] + np.arange(blok)).reshape(n, -1)[:, :dage]], 1)
    fald = (e / np.maximum.accumulate(np.c_[np.ones(n), e], 1)[:, :-1]).min(1) - 1
    s = e[:, -1]
    return "1.000 kr bliver efter 12 mdr. til %d (midten), %d-%d (8 ud af 10 forløb); slutter i minus %.0f%%, halveres undervejs %.0f%%, taber 80%% undervejs %.1f%%, når 5%%/md %.0f%%" % (
        1000 * np.median(s), *(1000 * np.percentile(s, (10, 90))), 100 * (s < 1).mean(), 100 * (e.min(1) < .5).mean(), 100 * (e.min(1) < .2).mean(), 100 * (s >= 1.05 ** 12).mean()) + "; største fald, midten %.0f%%" % (100 * np.median(fald))


def main():
    X = load("etf", range(2016, 2027))
    for s in ("QQQ", "SPY"):
        ds, a = X[s]
        y = np.array([date.fromordinal(int(d)).year for d in ds])
        F, r, s14 = familier(a)
        vt = np.nan_to_num(.02 / s14)
        for n in (A, B):
            for rn, p in (("begge", F[n]), ("køb", np.maximum(F[n], 0)), ("short", np.minimum(F[n], 0))):
                g, t, low = dag(flyt(p), r)
                print("LÅST", s, "%-20s %-5s" % (n[:20], rn), " | ".join("%d-%d: " % q + " ".join("%5.2f" % sh((vt * (g - c * t))[(y >= q[0]) & (y <= q[1])]) for c in OMK.values()) for q in PER),
                      "| %% pr. år ved 2%%-mål, normal", {int(v): round(100 * float((vt * (g - OMK["normal"] * t))[y == v].sum()), 1) for v in np.unique(y)} if rn == "begge" else "", flush=True)
            if s == "QQQ":
                g, t, low = dag(flyt(F[n]), r)
                for m in (.04, .06, .08, .12):
                    for cn in ("lav", "normal", "haard"):
                        print("LÅST gearing", n[:20], "mål %.0f%% %s:" % (100 * m, cn), " || ".join("%d-%d " % q + linje(ds[(y >= q[0]) & (y <= q[1])], *gear(g, t, low, s14, m, 20, OMK[cn], (y >= q[0]) & (y <= q[1]))) for q in PER[2:]), flush=True)
                        if cn != "lav":
                            print("     RISIKO", cn, "%.0f%%" % (100 * m), risiko(gear(g, t, low, s14, m, 20, OMK[cn], y > 0)[0][60:]), flush=True)
                v = vt * (g - OMK["normal"] * t)
                for q in PER:
                    z = v[(y >= q[0]) & (y <= q[1])]
                    print("  uden de 1 %% bedste dage, %d-%d: Sharpe %.2f (med: %.2f), andel dage med handel %.0f%%, plus-dage %.0f%%" % (*q, sh(np.sort(z)[:-max(1, len(z) // 100)]), sh(z), 100 * (z != 0).mean(), 100 * (z[z != 0] > 0).mean()))


if __name__ == "__main__":
    main()
