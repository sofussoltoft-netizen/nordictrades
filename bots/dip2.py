"""Runde 7b: hvor i de tyndt handlede aktier er gevinsten ved faste købsordrer under åbningen, og hvad bliver til overs med få pladser og realistiske omkostninger? 2024-26 vises ikke."""
from datetime import date

import numpy as np
from .dip import load, tstat

PER = ((2016, 2020), (2021, 2023))


def dagsnit(v, d):
    """Snit af dagens gennemsnit (hver dag tæller lige meget) og t-værdi."""
    if len(v) < 50:
        return np.nan, np.nan
    u, i = np.unique(d, return_inverse=True)
    m = np.bincount(i, v) / np.bincount(i)
    return m.mean(), m.mean() / m.std() * len(m) ** .5


def main():
    X, navne = load(3e4, 1.)
    d = X["dag"].astype(int)
    aar = np.array([date.fromordinal(i).year for i in range(d.min(), d.max() + 1)])[d - d.min()]
    P = [(aar >= a) & (aar <= b) for a, b in PER]
    O, L, C, pc, atr, oms = (X[k] for k in ("aab", "lav", "luk", "pc", "atr", "oms"))
    print(len(d), "aktiedage", flush=True)
    OL = [("30-100t", 3e4, 1e5), ("100-300t", 1e5, 3e5), ("0,3-1 mio", 3e5, 1e6), ("1-3 mio", 1e6, 3e6), ("3-10 mio", 3e6, 1e7)]
    AL = [("<4%", 0, .04), ("4-6%", .04, .06), ("6-9%", .06, .09), ("9-14%", .09, .14), (">14%", .14, 9)]
    print("== snit pr. handel i % / snit af dage i % (t), handler pr. dag; 2016-20 | 2021-23. Før omkostninger. Kurs over 1")
    for fam, ref in (("under åbning", O), ("under i går", pc)):
        for k in (.5, 1., 1.5, 2.):
            gr = ref * (1 - k * atr)
            ind = np.minimum(gr, O)
            hit = L < gr * .999
            v = (C / ind - 1).astype(float)
            for ln, a, b in OL:
                for an, a1, b1 in AL:
                    z = hit & (oms >= a) & (oms < b) & (atr >= a1) & (atr < b1)
                    print("  %-12s k %.1f oms %-9s ATR %-5s" % (fam, k, ln, an), " | ".join("%+.2f / %+.2f (%5.1f) %5.1f" % (100 * v[z & p].mean(), *[q * f for q, f in zip(dagsnit(v[z & p], d[z & p]), (100, 1))], (z & p).sum() / len(np.unique(d[p]))) for p in P), flush=True)
    print("== pr. år, under åbning, omsætning 0,1-1 mio: snit af dage i %")
    for k in (.75, 1., 1.25, 1.5):
        gr = O * (1 - k * atr)
        hit = L < gr * .999
        v = (C / gr - 1).astype(float)
        for an, a1, b1 in AL + [("alle", 0, 9)]:
            z = hit & (oms >= 1e5) & (oms < 1e6) & (atr >= a1) & (atr < b1)
            print("  k %.2f ATR %-5s" % (k, an), " ".join("%d:%+.2f" % (y, 100 * dagsnit(v[z & (aar == y)], d[z & (aar == y)])[0]) for y in range(2016, 2024)), "| worst day %.1f%%" % (100 * min(v[z & (d == q)].mean() for q in np.unique(d[z & (aar == 2020)]))), flush=True)
    print("== få pladser: N køb pr. dag trukket tilfældigt blandt dagens handler, hele kontoen delt i N, udsving pr. år og Sharpe efter omkostning pr. handel")
    rng = np.random.default_rng(1)
    for k in (1., 1.5):
        gr = O * (1 - k * atr)
        hit = L < gr * .999
        v = (C / gr - 1).astype(float)
        for an, a1, b1 in (("4-9%", .04, .09), ("6-14%", .06, .14), (">9%", .09, 9), ("alle", 0, 9)):
            for ln, a, b in (("30-300t", 3e4, 3e5), ("0,1-1 mio", 1e5, 1e6)):
                z = hit & (oms >= a) & (oms < b) & (atr >= a1) & (atr < b1)
                for N in (3, 10):
                    T = []
                    for p in P:
                        i = np.flatnonzero(z & p)
                        i = i[np.lexsort((rng.random(len(i)), d[i]))]
                        u, st = np.unique(d[i], return_index=True)
                        nr = np.arange(len(i)) - np.repeat(st, np.diff(np.r_[st, len(i)]))
                        i = i[nr < N]
                        ad = np.unique(d[p])
                        for c in (0, .3, .6, 1.):
                            r = np.bincount(np.searchsorted(ad, d[i]), (v[i] - c / 100) / N, len(ad))
                            T.append("%5.1f%%/md sh %5.2f" % (2100 * r.mean(), r.mean() / r.std() * 252 ** .5))
                    print("  k %.1f ATR %-6s oms %-9s N %2d, omk 0/0,3/0,6/1,0 %%: " % (k, an, ln, N), "; ".join(T[:4]), "|", "; ".join(T[4:]), flush=True)


if __name__ == "__main__":
    main()
