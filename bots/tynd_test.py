"""Runde 7e: fast købsordre k x ATR under åbningen i tyndt handlede aktier, op til N køb om dagen, solgt i lukkeauktionen samme dag. Regnet på minutkurser.
Ordren ligger der tidligst kl. 9.32, købskursen er altid ordrens egen pris (aldrig bedre), og den regnes kun som handlet, når kursen går 0,1 % længere ned.
Valg 2016-20, tjek 2021-23. 2024-26 kun med LAAST=1 og én fastlagt regel."""
import itertools
import os
import pickle
import sys
from datetime import date

import numpy as np

K, START, MAAL = (1., 1.25, 1.5, 2., 2.5), (2, 10, 30), (0., .5, 1.)
KURTAGE = lambda usd, kurs: np.minimum(np.maximum(.35, .0035 * usd / kurs) + .0035 * usd / kurs, .01 * usd)   # pr. ordre: IBKR tiered + børs- og clearinggebyr
FELT = ("dag", "aab", "pc", "atr", "oms", "kurs", "luk", "r1", "r5", "r20", "gap", "trend")


def haendelser(aar):
    """Én række pr. aktiedag med felter, plus købsminut [k x start] og salgskurs/ordre [k x start x mål] og kurs kl. 15.50 / ordre."""
    U = pickle.load(open("tynddata/udvalg.pkl", "rb"))
    F, B, E, T, S, A, skaev = [], [], [], [], [], [], 0
    for y in aar:
        for d, L in pickle.load(open(f"tynddata/minut{y}.pkl", "rb")).items():
            for e, (m, b) in zip(U[d], L):
                n, aab, pc, atr, oms, kurs, luk, lav, r1, r5, r20, gap, trend = e
                if not len(m):
                    continue
                if not .8 < b[0, 0] / aab < 1.25:
                    skaev += 1
                    continue
                af = np.full((len(K), len(START)), np.nan, np.float32); f = np.full((len(K), len(START)), 9999, np.int16); x = np.full((len(K), len(START), len(MAAL)), np.nan, np.float32); t50 = np.full(len(K), np.nan, np.float32)
                i50 = np.searchsorted(m, 380) - 1
                for a, k in enumerate(K):
                    gr = aab * (1 - k * atr)
                    if gr <= 0:
                        continue
                    t50[a] = b[max(i50, 0), 3] / gr
                    ram = b[:, 2] < gr * .999
                    for c, s in enumerate(START):
                        j = np.flatnonzero(ram & (m >= max(s, m[0] + 1)))
                        if not len(j):
                            continue
                        f[a, c] = m[j[0]]; af[a, c] = b[j[0] - 1, 3] / gr - 1            # hvor langt over ordren kursen var lige før
                        for g, mt in enumerate(MAAL):
                            x[a, c, g] = luk / gr
                            if mt:
                                p = np.flatnonzero(b[j[0] + 1:, 1] > gr * (1 + mt * atr) * 1.001)
                                if len(p):
                                    x[a, c, g] = 1 + mt * atr
                F.append((d, aab, pc, atr, oms, kurs, luk, r1, r5, r20, gap, trend)); A.append(af); B.append(f); E.append(x); T.append(t50); S.append(n)
    print("TYND", len(F), "aktiedage med minutkurser, forkastet pga. skæv kurs:", skaev, flush=True)
    F = np.array(F, np.float64)
    F = {k: F[:, i] for i, k in enumerate(FELT)}
    F["afstand"] = np.array(A)
    return F, np.array(B), np.array(E), np.array(T), np.array(S)


def dagsafkast(H, D, dage, k, start, maal, oms, atr, kurs, N, kap, tab, sidst=330, ekstra=None):
    """Afkast pr. handelsdag for hele kontoen. tab: ekstra tab ved salg i % af kursen (spread/auktion)."""
    F, B, E, T, S = H
    a, c, g = K.index(k), START.index(start), MAAL.index(maal)
    m = B[:, a, c]
    z = (m <= sidst) & (F["oms"] >= oms[0]) & (F["oms"] < oms[1]) & (F["atr"] >= atr[0]) & (F["atr"] < atr[1]) & (F["kurs"] >= kurs)
    if ekstra is not None:
        z &= ekstra
    i = np.flatnonzero(z)
    i = i[np.lexsort((S[i], m[i], F["dag"][i]))]
    di = np.searchsorted(dage, F["dag"][i])
    foerste = np.r_[True, di[1:] != di[:-1]]
    rang = np.arange(len(i)) - np.maximum.accumulate(np.where(foerste, np.arange(len(i)), 0))
    i, di = i[rang < N], di[rang < N]
    usd = kap / N
    ved_maal = (maal > 0) & np.isclose(E[i, a, c, g], 1 + maal * F["atr"][i], atol=1e-5)
    v = E[i, a, c, g] * (1 - np.where(ved_maal, 0, tab)) - 1 - 2 * KURTAGE(usd, F["kurs"][i]) / usd
    return np.bincount(di, v, len(dage)) / N, len(i), v


def tal(r, aar, per):
    ud = []
    for a, b in per:
        x = r[(aar >= a) & (aar <= b)]
        md = 100 * (np.exp(21 * np.log1p(np.maximum(x, -.99)).mean()) - 1)
        e = np.cumsum(np.log1p(np.maximum(x, -.99)))
        ud.append((md, x.mean() / (x.std() + 1e-12) * 252 ** .5, 100 * x.min(), 100 * (np.exp((e - np.maximum.accumulate(np.r_[0, e])[1:]).min()) - 1)))
    return ud


def vis(u):
    return " | ".join("%+5.1f %%/md Sharpe %.2f værste dag %.0f%% fald %.0f%%" % x for x in u)


def main():
    laast = bool(os.environ.get("LAAST"))
    H = haendelser(range(2016, 2027 if laast else 2024))
    from .dip import load
    X, navne = load(3e4, 1.)
    dage = np.unique(X["dag"]).astype(int)
    aar = np.array([date.fromordinal(d).year for d in dage])
    F, B, E, T, S = H
    per = [(2016, 2020), (2021, 2023)] + ([(2024, 2026)] if laast else [])
    ea = np.array([date.fromordinal(int(d)).year for d in F["dag"]])
    sidste = np.zeros(len(navne)); np.maximum.at(sidste, X["nr"].astype(int), X["dag"])
    print("TYND serier", len(navne), "| slutter før tid (afnoteret):", int((sidste < dage[-1] - 30).sum()), "| aktier pr. dag i 0,1-1 mio og ATR over 4 %%: %.0f" % (((X["oms"] >= 1e5) & (X["oms"] < 1e6) & (X["atr"] >= .04)).sum() / len(dage)))
    print("TYND == snit pr. handel i % før kurtage, solgt i auktionen (t over dage), alle handler: 2016-20 og 2021-23, og pr. dag")
    from .dip import tstat
    for ln, o in (("30-100t", (3e4, 1e5)), ("100-300t", (1e5, 3e5)), ("0,3-1 mio", (3e5, 1e6)), ("1-3 mio", (1e6, 3e6))):
        for an, at in (("4-6%", (.04, .06)), ("6-9%", (.06, .09)), (">9%", (.09, 9))):
            for k in (1., 1.5, 2.):
                a = K.index(k); z = (B[:, a, 0] <= 330) & (F["oms"] >= o[0]) & (F["oms"] < o[1]) & (F["atr"] >= at[0]) & (F["atr"] < at[1]) & (F["kurs"] >= 1)
                print("TYND  oms %-9s ATR %-4s k %.1f" % (ln, an, k), " | ".join("%+.2f (%.1f) %.1f/dag" % (*[w * f for w, f in zip(tstat(E[z & (ea >= p) & (ea <= q), a, 0, 0].astype(float) - 1, F["dag"][z & (ea >= p) & (ea <= q)]), (100, 1))], (z & (ea >= p) & (ea <= q)).sum() / ((aar >= p) & (aar <= q)).sum()) for p, q in per[:2]), flush=True)
    print("TYND == var kursen tæt på ordren lige før (så en bot med få penge kunne nå at lægge den ind)? k 1,0, omsætning 0,1-1 mio, ATR over 4 %: snit i % (t), andel af handlerne")
    z0 = (B[:, 0, 0] <= 330) & (F["oms"] >= 1e5) & (F["oms"] < 1e6) & (F["kurs"] >= 1)
    af = F["afstand"][:, 0, 0]
    for a, b in ((-9, .0), (0, .005), (.005, .01), (.01, .02), (.02, .03), (.03, .05), (.05, 9)):
        z = z0 & (af >= a) & (af < b)
        print("TYND    afstand %5.1f til %5.1f %%:" % (100 * max(a, -.99), 100 * min(b, 9)), " | ".join("%+.2f (%.1f) %.0f%%" % (*[w * f for w, f in zip(tstat(E[z & (ea >= p) & (ea <= q), 0, 0, 0].astype(float) - 1, F["dag"][z & (ea >= p) & (ea <= q)]), (100, 1))], 100 * (z & (ea >= p) & (ea <= q)).sum() / max((z0 & (ea >= p) & (ea <= q)).sum(), 1)) for p, q in per[:2]))
    print("TYND == opdelt efter det, man ved ved åbningen (k 1,0, 0,1-1 mio, ATR over 4 %), femtedele fra lav til høj:")
    for navn, v in (("dage siden i går (r1/ATR)", F["r1"] / F["atr"]), ("5 dage", F["r5"] / F["atr"]), ("20 dage", F["r20"] / F["atr"]), ("gap", F["gap"] / F["atr"]), ("trend", F["trend"] / F["atr"]), ("kurs", F["kurs"]), ("ATR", F["atr"]), ("omsætning", F["oms"]), ("købsminut", B[:, 0, 0].astype(float))):
        gr = np.nanpercentile(v[z0], (20, 40, 60, 80)); g = np.digitize(v, gr)
        print("TYND    %-26s" % navn, " | ".join(" ".join("%+.2f(%.0f)" % tuple(w * f for w, f in zip(tstat(E[z0 & (g == i) & (ea >= p) & (ea <= q), 0, 0, 0].astype(float) - 1, F["dag"][z0 & (g == i) & (ea >= p) & (ea <= q)]), (100, 1))) for i in range(5)) for p, q in per[:2]), flush=True)
    V = list(itertools.product(K, START, MAAL, ((3e4, 3e5), (1e5, 1e6), (3e5, 3e6), (1e5, 3e6)), ((.04, 9), (.06, 9), (.09, 9), (.04, .09)), (1., 3.), (1, 3, 5), (150, 330)))
    for kn, kap in (("1.000 kr", 145.), ("5.000 kr", 725.)):
        for tn, tab in (("auktionskurs", .002), ("halvt spread", .005)):
            R = np.array([[q[:2] for q in tal(dagsafkast(H, None, dage, k, s, m, o, a, ku, N, kap, tab, si)[0], aar, per[:2])] for k, s, m, o, a, ku, N, si in V])
            print("TYND ==", kn, "salg:", tn, "|", len(V), "varianter, plus i begge: %.0f%%, over 5 %%/md i begge: %.0f%%" % (100 * (R[:, :, 0] > 0).all(1).mean(), 100 * (R[:, :, 0] > 5).all(1).mean()), flush=True)
            for i in np.argsort(-R[:, 0, 1])[:8]:
                k, s, m, o, a, ku, N, si = V[i]
                r, n, v = dagsafkast(H, None, dage, k, s, m, o, a, ku, N, kap, tab, si)
                print("TYND   k %.2f fra 9.%02d mål %.1f oms %.0f-%.0ft ATR %.0f-%.0f%% kurs>%.0f N %d senest %d: " % (k, 30 + s, m, o[0] / 1e3, o[1] / 1e3, 100 * a[0], 100 * min(a[1], .99), ku, N, si), vis(tal(r, aar, per[:2])), "| handler/dag %.1f snit %+.2f%%" % (n / len(dage), 100 * v.mean()))
            for j, navn in enumerate(("k", "start", "mål", "oms", "ATR", "kurs", "N", "senest")):
                print("TYND    efter", navn, {str(w): "%+.1f/%+.1f" % tuple(R[[i for i, q in enumerate(V) if q[j] == w], :, 0].mean(0)) for w in dict.fromkeys(q[j] for q in V)})


if __name__ == "__main__":
    main()
