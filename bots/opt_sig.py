"""Runde 24, del 3: hvornår er optionerne for dyre eller for billige? Deler dagene op efter ti ting, man ved i øjeblikket, og ser, om forskellen holder i både valg- og tjekperioden.
Pris pr. ben målt på XSP: halvt spread 0,17 point ved pengene, 0,09, 0,065 og 0,05 længere ude (60 % mere den første halve time) + gebyr 0,07. Hårdt: dobbelt spread og 0,10."""
import os
import warnings

import numpy as np

from .opt_salg import DD, E, UD, W

warnings.simplefilter("ignore"); np.seterr(all="ignore")
U = os.environ.get("UNDER", "SPXW"); z = np.load(f"revxdata/ops_{U}.npz"); d = z["d"]; G, KR, EM, M = (z[k].astype(float) for k in ("G", "KR", "EM", "M"))
TR, VA, LA = d < "2025-07", (d >= "2025-07") & (d < "2026"), d >= "2026"
e_ = np.array(E, float); dd_ = np.array(DD)[None, None, :, None]; w_ = np.array(W, float)[None, None, None]; em = EM[:, :, 0][:, :, None, None]
hs = lambda x: np.select([x < .25, x < .75, x < 1.25], [.17, .09, .065], .05) * np.where(e_ < 30, 1.6, 1.)[None, :, None, None]
OMK = {n: g * (hs(dd_ + 0 * em) + hs(dd_ + w_ / em)) + 2 * f for n, g, f in (("normal", 1, .07), ("hård", 2, .10))}     # pr. side (to ben)


def point(slags, sag):
    """Gevinst i point pr. handel [dag, e, d, w, udgang] og største tab."""
    c = OMK[sag][..., None]; s = {"put": [0], "call": [1], "begge": [0, 1]}[slags]
    p = sum(G[:, i, ..., 0] - c * (1 + G[:, i, ..., 1] / 2) for i in s); kr = sum(KR[:, i] for i in s)
    return p, w_ - kr + OMK[sag] * len(s)


def traek():
    F0, ST = EM[:, 0, 1], M[:, 1]; n = len(d); g = lambda a, k=1: np.r_[[np.nan] * k, a[:-k]]
    mv = np.abs(ST / F0 - 1); rv10 = np.array([np.nanmean(mv[max(0, i - 10):i]) if i >= 5 else np.nan for i in range(n)]); iv = EM[:, 0, 0] / F0
    f, lo, hi, m = EM[:, :, 1], EM[:, :, 2], EM[:, :, 3], EM[:, :, 0]; X = {}
    X["uro nu"] = m / f; X["spænd i dag / forventet"] = (hi - lo) / m; X["bevægelse siden åbning"] = (f - M[:, :1]) / m; X["samme, uden fortegn"] = np.abs(X["bevægelse siden åbning"])
    X["plads i dagens spænd"] = (f - lo) / (hi - lo); dagl = lambda a: np.repeat(a[:, None], len(E), 1)
    X["straddle / 10 dages udsving"] = dagl(iv / rv10); X["gårsdagens afkast"] = dagl(g(ST / F0 - 1) / iv); X["gab"] = dagl((M[:, 0] / g(ST) - 1) / iv); X["uro mod i går"] = dagl(iv / g(iv)); X["ugedag"] = dagl(np.array([np.datetime64(x).astype("datetime64[D]").astype(int) for x in d]) % 7.)
    return X


def sharpe(x): return np.nanmean(x) / np.nanstd(x) * 252 ** .5 if np.isfinite(x).sum() > 20 else np.nan


if __name__ == "__main__":
    X = traek(); BUD = {}
    for slags in ("put", "call", "begge"):
        p, risk = point(slags, "normal"); ph, _ = point(slags, "hård"); q = np.stack([[[ [sharpe(p[z_, a, b, c, u]) for z_ in (TR, VA)] + [sharpe(ph[TR | VA, a, b, c, u])] for u in (0, 5)] for c in range(4)] for a in range(len(E)) for b in range(len(DD))]).reshape(len(E), len(DD), 4, 2, 3)
        for c in (1, 3): print("OG", slags, "bredde", W[c], "Sharpe holdt til udløb, valg/tjek, pr. minut og afstand 0 .25 .5 .75 1 1.25 1.5 2:"); [print("OG  ", slags, W[c], "minut %3d" % E[a], " ".join("%+.1f/%+.1f" % tuple(q[a, b, c, 0, :2]) for b in range(len(DD)))) for a in range(len(E))]
        for a in range(3, len(E)):
            for b in (0, 2, 4):
                for c in (1, 3):
                    for u in (0, 5): BUD[slags, E[a], DD[b], W[c], UD[u]] = (p[:, a, b, c, u] / risk[:, a, b, c], ph[:, a, b, c, u] / risk[:, a, b, c], a)
    R = []
    for navn, (r, h, a) in BUD.items():
        for t, x in X.items():
            v = x[:, a]; k = np.nanpercentile(v[TR], (33.3, 66.7)); g = np.digitize(v, k).astype(float); g[~np.isfinite(v) | ~np.isfinite(r)] = -1; m = [[np.nanmean(r[z_ & (g == i)]) for i in range(3)] for z_ in (TR, VA)]
            t_ = [(np.nanmean(r[z_ & (g == 2)]) - np.nanmean(r[z_ & (g == 0)])) / np.sqrt(np.nanvar(r[z_ & (g == 2)]) / (z_ & (g == 2)).sum() + np.nanvar(r[z_ & (g == 0)]) / (z_ & (g == 0)).sum()) for z_ in (TR, VA)]; R.append((navn, t, m, t_, [np.nanmean(h[(TR | VA) & (g == i)]) for i in range(3)]))
    T = np.array([r[3] for r in R]); print("OG prøver", len(R), "| samme fortegn i begge", (T[:, 0] * T[:, 1] > 0).sum(), "| begge over 1,5:", ((np.abs(T) > 1.5).all(1) & (T[:, 0] * T[:, 1] > 0)).sum(), "| ventet ved ren tilfældighed ca.", round(len(R) * .0089 * 1))
    for t in X:
        i = [j for j, r in enumerate(R) if r[1] == t]; print("OG træk %-28s" % t, " ".join("%s: t %+.2f/%+.2f" % (s, *np.nanmean(T[[j for j in i if R[j][0][0] == s]], 0)) for s in ("put", "call", "begge")))
    for j in np.argsort(-np.where(T[:, 0] * T[:, 1] > 0, np.minimum(abs(T[:, 0]), abs(T[:, 1])), 0))[:40]:
        r = R[j]; print("OG bedst", *r[0], "|", r[1], "| lav/mellem/høj i %% af risiko: valg %s tjek %s hårdt %s | t %+.1f/%+.1f" % (*(" ".join("%+.1f" % (100 * x) for x in m) for m in (*r[2], r[4])), *r[3]))
