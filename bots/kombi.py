"""Runde 8: de to indekssystemer på samme konto. Formiddag: køb S&P og Nasdaq kl. 5 dansk tid, sælg kl. 15, kun når de sidste 20 dage svinger mere end de sidste 120.
Eftermiddag/aften: støjbånd på Nasdaq (gennemsnittet af 128 varianter) kl. 16-22. De overlapper ikke. 2024-26 kun med LAAST=1."""
import pickle
from datetime import date

import numpy as np
from .billig import lagm, load
from .billig3 import OMK, dag, familier, flyt, gear, linje, sh
from .cfd import LAAST, NY, session
from .tid import START

PER = ((2016, 2020), (2021, 2023)) + (((2024, 2026),) if LAAST else ())


def morgen():
    ud = {}
    for m in ("spxusd", "nsxusd"):
        ds, a = session(pickle.load(open(f"cfddata/{m}.pkl", "rb")), NY, (START - 24) * 60, 16 * 60 + 50)
        O, C = a[:, :, 0], a[:, :, 3]
        ab = np.abs(np.nan_to_num(np.r_[np.nan, C[1:, -1] / C[:-1, -1] - 1]))[:, None]
        uro = lagm(ab, 20)[:, 0] > lagm(ab, 120)[:, 0]
        en = np.where(uro, C[:, 14 * 12 - 1] / O[:, 4 * 12] - 1, 0)                                    # kl. 5 -> 15 dansk tid
        alle = np.mean([np.where(uro, C[:, e * 12 - 1] / O[:, s * 12] - 1, 0) for s in range(1, 9) for e in range(6, 15) if e - s >= 5], 0)
        lav = np.where(uro, C[:, 4 * 12:14 * 12].min(1) / O[:, 4 * 12] - 1, 0) if a.shape[2] < 4 else np.where(uro, a[:, 4 * 12:14 * 12, 2].min(1) / O[:, 4 * 12] - 1, 0)
        ud[m] = {int(d): (x, z, l, u) for d, x, z, l, u in zip(ds, en, alle, lav, uro)}
    return ud


def main():
    ds, a = load("etf", range(2016, 2027 if LAAST else 2024))["QQQ"]
    F, r, s14 = familier(a)
    g, t, low = dag(flyt(F["støjbånd, alle 128"]), r)
    y = np.array([date.fromordinal(int(d)).year for d in ds])
    M = morgen()
    nul = (0., 0., 0., False)
    S, N = (np.array([M[m].get(int(d), nul) for d in ds], float) for m in ("spxusd", "nsxusd"))
    print("dage uden formiddagskurser:", sum(int(d) not in M["spxusd"] for d in ds), "af", len(ds))
    P = [(y >= A) & (y <= B) for A, B in PER]
    for cn, c in OMK.items():
        nat = {"S&P 5-15": S[:, 0] - 2 * c * S[:, 3], "Nasdaq 5-15": N[:, 0] - 2 * c * N[:, 3], "begge 5-15": (S[:, 0] + N[:, 0]) / 2 - 2 * c * (S[:, 3] + N[:, 3]) / 2, "begge, snit af tidsrum": (S[:, 1] + N[:, 1]) / 2 - 2 * c * (S[:, 3] + N[:, 3]) / 2}
        v = np.nan_to_num(.02 / s14) * (g - c * t)
        for n, x in nat.items():
            print("KOMBI %-6s %-24s" % (cn, n), " | ".join("%d-%d: Sharpe %5.2f, %5.2f%%/md ved 1x, samvariation med støjbånd %5.2f" % (A, B, sh(x[p]), 2100 * x[p].mean(), np.corrcoef(x[p], v[p])[0, 1]) for (A, B), p in zip(PER, P)))
        print("KOMBI %-6s %-24s" % (cn, "støjbånd"), " | ".join("%d-%d: Sharpe %5.2f" % (A, B, sh(v[p])) for (A, B), p in zip(PER, P)))
        x = nat["begge 5-15"]
        for vf in (.5, 1., 2.):
            print("KOMBI %-6s sammen, vægt formiddag %.1f " % (cn, vf), " | ".join("%d-%d: Sharpe %5.2f" % (A, B, sh((v / v.std() + vf * x / x.std())[p])) for (A, B), p in zip(PER, P)))
        for G, m in ((3, .04), (5, .06), (8, .08), (10, .10), (10, .12)):
            rr, e, dd, lo, w = gear(g, t, low, s14, m, 20, c, np.ones(len(ds), bool))
            z = np.maximum((1 + np.maximum(G * x, -.99)) * (1 + rr) - 1, -.99)
            ud = []
            for (A, B), p in zip(PER, P):
                e = np.cumprod(1 + z[p])
                ud.append("%d-%d " % (A, B) + linje(ds[p], z[p], e, (e / np.maximum.accumulate(np.r_[1, e])[:-1] - 1).min(), min((G * (S[p, 2] + N[p, 2]) / 2).min(), lo), w[p]))
            print("KOMBI %-6s gearing formiddag %dx + støjbånd mål %.0f%%: " % (cn, G, 100 * m), " || ".join(ud), flush=True)


if __name__ == "__main__":
    main()
