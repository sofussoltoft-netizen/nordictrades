"""Runde 4c: Nasdaq-100 (QQQ som stedfortræder) i dybden. Regler slås sammen til ét gennemsnit i stedet for at vælge den bedste. 2024-26 indlæses ikke."""
from datetime import date

import numpy as np
from .billig import hold, lagm, load, rules
from .billig2 import grund, stoej

OMK = {"lav": .00003, "normal": .00006, "haard": .00015}


def flyt(p, n=1):
    h = np.zeros_like(p)
    h[:, n:] = np.nan_to_num(p)[:, :-n]
    return h


def dag(h, r):
    """(gevinst før omkostninger, handlet beløb, dybeste punkt i løbet af dagen) pr. dag ved 1x."""
    g = h * r
    return g.sum(1), np.abs(np.diff(h, axis=1, prepend=0)).sum(1) + np.abs(h[:, -1]), np.minimum(np.cumsum(g, 1).min(1), 0)


def familier(a):
    """{navn: gennemsnitlig stilling} for de grupper af regler, der følger dagens bevægelse."""
    O, C, r, pc, vw, s14 = grund(a)
    ab, F = np.abs(C / O[:, :1] - 1), {}
    G = {(n, mu, ev, ud): stoej(C, vw, O[:, 0], pc, lagm(ab, n), mu, ev, ud) for n in (14, 30, 60, 90) for mu in (1., 1.25, 1.5, 2.) for ev in (6, 12) for ud in (0, 1, 2, 3)}
    F["original (14 dage, 1,0, 30 min, baand+snitpris)"] = G[14, 1., 6, 0]
    F["støjbånd, alle 128"] = np.mean(list(G.values()), 0)
    for ud, n in ((0, "baand+snitpris"), (2, "modsat baand"), (3, "snitpris")):
        F["støjbånd, " + n] = np.mean([v for k, v in G.items() if k[3] == ud], 0)
    R = {n: np.nan_to_num(p) for n, p in rules(a)}
    F["formiddag -> eftermiddag"] = np.mean([R[f"bevaegelse til bar {x} -> fra bar {y}"] for x, y in ((6, 66), (6, 72), (12, 72), (66, 72), (72, 75), (24, 48), (36, 60))], 0)
    F["snitpris-trend"] = np.mean([R[f"snitpris-trend {b}"] for b in (0, .1, .25)], 0)
    F["glidende snit"] = np.mean([R[f"glidende snit {x}"] for x in ("3/12", "6/24", "12/48")], 0)
    F["åbningsudbrud"] = np.mean([v for n, v in R.items() if n.startswith("aabningsudbrud")], 0)
    F["udbrud af gårsdagen"] = np.mean([v for n, v in R.items() if n.startswith("udbrud af gaarsdagen")], 0)
    F["følg første minutter"] = np.mean([v for n, v in R.items() if n.startswith("foelg foerste")], 0)
    F["følg gap"] = np.mean([v for n, v in R.items() if n.startswith("foelg gap") and n.endswith("78")], 0)
    F["blanding: støjbånd + formiddag + snitpris-trend"] = (F["støjbånd, alle 128"] + F["formiddag -> eftermiddag"] + F["snitpris-trend"]) / 3
    F["blanding: alle momentumgrupper"] = np.mean([F[k] for k in ("støjbånd, alle 128", "formiddag -> eftermiddag", "snitpris-trend", "glidende snit", "åbningsudbrud", "udbrud af gårsdagen", "følg første minutter")], 0)
    return F, r, s14


def sh(x):
    return x.mean() / max(x.std(), 1e-12) * 252 ** .5


def gear(g, t, low, s14, mål, loft, c, m):
    """Daglig konto ved størrelse = mål / sidste 14 dages udsving, højst loft gange kontoen. Handles aldrig under 5 % af startkontoen."""
    w = np.nan_to_num(np.minimum(loft, mål / s14))[m]
    r = w * (g[m] - c * t[m])
    r = np.maximum(r, -.99)
    e = np.cumprod(1 + r)
    top = np.maximum.accumulate(np.r_[1, e])[:-1]
    return r, e, (e / top - 1).min(), (w * low[m]).min(), w


def linje(d, r, e, dd, lo, w):
    md = np.array([date.fromordinal(int(x)).year * 12 + date.fromordinal(int(x)).month for x in d])
    ms = np.array([np.prod(1 + r[md == u]) - 1 for u in np.unique(md)])
    return "%.1f%%/md, plus-måneder %.0f%%, værste måned %.0f%%, værste dag %.0f%% (undervejs %.0f%%), største fald %.0f%%, gearing snit %.1f maks %.0f" % (
        100 * (e[-1] ** (1 / len(ms)) - 1), 100 * (ms > 0).mean(), 100 * ms.min(), 100 * r.min(), 100 * lo, 100 * dd, w.mean(), w.max())


def vis(X, s, perioder, mål=(.02, .04, .06, .08, .12), kun=None):
    ds, a = X[s]
    y = np.array([date.fromordinal(int(d)).year for d in ds])
    F, r, s14 = familier(a)
    vt = np.nan_to_num(.02 / s14)
    print(f"\n== {s}, {len(ds)} dage")
    for n, p in F.items():
        if kun and n not in kun:
            continue
        for rn, q in (("begge", p), ("køb", np.maximum(p, 0)), ("short", np.minimum(p, 0))):
            g, t, low = dag(flyt(q), r)
            print("  %-48s %-5s" % (n, rn), " | ".join("%d-%d: " % (A, B) + " ".join("%5.2f" % sh((vt * (g - c * t))[(y >= A) & (y <= B)]) for c in OMK.values()) for A, B in perioder),
                  "| for sent (5 min):", " ".join("%5.2f" % sh((vt * (lambda z: z[0] - OMK["normal"] * z[1])(dag(flyt(q, 2), r)))[(y >= A) & (y <= B)]) for A, B in perioder),
                  "| handlet %.1f gange om dagen" % t.mean(), "| pr. år", [round(100 * float((vt * (g - OMK["normal"] * t))[y == v].sum())) for v in np.unique(y)] if rn == "begge" else "", flush=True)
    for n in kun or ("original (14 dage, 1,0, 30 min, baand+snitpris)", "støjbånd, alle 128", "støjbånd, snitpris", "blanding: støjbånd + formiddag + snitpris-trend"):
        g, t, low = dag(flyt(F[n]), r)
        for m in mål:
            for cn in ("normal", "haard"):
                print("  gearing %s, mål %.0f%% %s:" % (n[:32], 100 * m, cn), " || ".join(linje(ds[(y >= A) & (y <= B)], *gear(g, t, low, s14, m, 20, OMK[cn], (y >= A) & (y <= B))) for A, B in perioder), flush=True)


def main():
    X = load("etf", range(2016, 2024))
    vis(X, "QQQ", ((2016, 2020), (2021, 2023)))
    vis({"SPY": X["SPY"]}, "SPY", ((2016, 2020), (2021, 2023)), mål=(.04,))


if __name__ == "__main__":
    main()
