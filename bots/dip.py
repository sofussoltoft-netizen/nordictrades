"""Runde 7: faste købsordrer under kursen (og salgsordrer over) på alle amerikanske aktier, lukket ved børsens slutkurs samme dag. Dagskurser er nok, fordi der altid lukkes ved luk.
Valg 2016-20, tjek 2021-23. 2024-26 kun med LAAST=1. En ordre regnes kun som handlet, når kursen går 0,1 % længere end ordren."""
import os
import pickle
from datetime import date

import numpy as np

LAAST = bool(os.environ.get("LAAST"))
KOL = ("dag", "nr", "aab", "hoej", "lav", "luk", "pc", "atr", "oms", "kurs", "r1", "r5", "r20", "trend", "gap", "lavi")


def load(minoms=2e5, minkurs=1.):
    ud, navne = [], []
    for mappe, fra, til in (("smaadata/gl", date(2016, 1, 1), date(2020, 12, 31)), ("smaadata", date(2021, 1, 1), date(2026, 12, 18) if LAAST else date(2023, 12, 31))):
        adj, raa = (pickle.load(open(f"{mappe}/{n}.pkl", "rb")) for n in ("dag_split", "dag_raa"))
        for s, a in adj.items():
            r = raa.get(s)
            if r is None or len(r) != len(a) or len(a) < 60:
                continue
            i0, i1 = np.searchsorted(a[:, 0], (fra.toordinal(), til.toordinal() + 1))
            i0 = max(i0, 22)
            if i1 <= i0:
                continue
            O, H, L, C, V = a[:, 1:].T
            n = len(a)
            pc = np.r_[np.nan, C[:-1]]
            tr = (np.maximum(H, np.nan_to_num(pc, nan=0)) - np.minimum(L, np.nan_to_num(pc, nan=1e18))) / np.where(pc > 0, pc, np.nan)
            cs = np.r_[0, np.cumsum(np.nan_to_num(tr))]
            i = np.arange(i0, i1)
            atr = (cs[i] - cs[i - 14]) / 14
            dv = r[:, 4] * r[:, 5]
            w = np.lib.stride_tricks.sliding_window_view(dv, 20)
            oms = np.median(w[i - 20], 1)
            cc = np.r_[0, np.cumsum(C)]
            m = np.minimum(i, 50)
            ma = (cc[i] - cc[i - m]) / m
            ok = (r[i, 1] >= minkurs) & (oms >= minoms) & (a[i, 0] - a[i - 1, 0] <= 6) & (O[i] > 0) & (L[i] > 0) & (atr > .003) & (pc[i] > 0)
            i, atr, oms, ma = i[ok], atr[ok], oms[ok], ma[ok]
            if not len(i):
                continue
            ud.append(np.column_stack([a[i, 0], np.full(len(i), len(navne)), O[i], H[i], L[i], C[i], pc[i], atr, oms, r[i, 1], pc[i] / C[i - 2] - 1, pc[i] / C[i - 6] - 1, pc[i] / C[i - 21] - 1, pc[i] / ma - 1, O[i] / pc[i] - 1, L[i - 1] / pc[i] - 1]).astype(np.float32))
            navne.append(s)
    x = np.concatenate(ud)
    x = x[np.argsort(x[:, 0], kind="stable")]
    return {k: x[:, i] for i, k in enumerate(KOL)}, navne


def tstat(v, d):
    """Snit pr. handel og t-værdi, hvor hver dag tæller som én observation."""
    if len(v) < 50:
        return np.nan, np.nan
    u, i = np.unique(d, return_inverse=True)
    s, n = np.bincount(i, v), np.bincount(i)
    m = v.mean()
    e = s - n * m
    return m, m * len(v) / (np.sqrt((e ** 2).sum()) + 1e-12)


def main():
    X, navne = load()
    y = np.array([date.fromordinal(int(d)).year for d in np.unique(X["dag"])])
    dage = {(2016, 2020): (y <= 2020).sum(), (2021, 2023): ((y >= 2021) & (y <= 2023)).sum()}
    aar = np.array([date.fromordinal(int(d)).year for d in range(int(X["dag"].min()), int(X["dag"].max()) + 1)])[(X["dag"] - X["dag"].min()).astype(int)]
    P = [(aar >= a) & (aar <= b) for a, b in ((2016, 2020), (2021, 2023))]
    print(len(aar), "aktiedage,", len(navne), "serier", {k: int(v) for k, v in dage.items()}, flush=True)
    O, H, L, C, pc, atr = (X[k] for k in ("aab", "hoej", "lav", "luk", "pc", "atr"))
    lag = [("0,2-1 mio", 2e5, 1e6), ("1-5 mio", 1e6, 5e6), ("5-20 mio", 5e6, 2e7), ("20-100 mio", 2e7, 1e8), ("over 100 mio", 1e8, 1e18)]
    print("== købsordre k x ATR under åbning / under gårsdagens luk, og short over: snit pr. handel i % (t) i 2016-20 og 2021-23, handler pr. dag. Før omkostninger")
    for fam in ("køb under åbning", "køb under i går", "short over åbning", "short over i går"):
        for k in (.25, .5, 1., 1.5, 2., 3.):
            ref = O if "åbning" in fam else pc
            if fam[0] == "k":
                gr = ref * (1 - k * atr)
                ind = np.minimum(gr, O)
                hit = L < gr * .999
                v = C / ind - 1
            else:
                gr = ref * (1 + k * atr)
                ind = np.maximum(gr, O)
                hit = H > gr * 1.001
                v = 1 - C / ind
            for ln, a, b in lag:
                z = hit & (X["oms"] >= a) & (X["oms"] < b) & (X["kurs"] >= 2)
                print("  %-18s k %.2f oms %-12s" % (fam, k, ln), " | ".join("%+.2f (%5.1f) n/dag %6.1f" % (*[q * f for q, f in zip(tstat(v[z & p].astype(float), X["dag"][z & p]), (100, 1))], (z & p).sum() / dn) for p, dn in zip(P, dage.values())), flush=True)
    print("== opdelt: køb 1 ATR og 2 ATR under åbning, omsætning over 1 mio, kurs over 2")
    base = (X["oms"] >= 1e6) & (X["kurs"] >= 2)
    S = {"5-dages afkast": X["r5"] / atr, "gårsdagens afkast": X["r1"] / atr, "20-dages afkast": X["r20"] / atr, "afstand til 50-dages snit": X["trend"] / atr, "gap": X["gap"] / atr, "ATR": atr, "kurs": X["kurs"]}
    for k in (1., 2.):
        for fam in ("køb", "short"):
            gr = O * (1 - k * atr) if fam == "køb" else O * (1 + k * atr)
            hit = (L < gr * .999) if fam == "køb" else (H > gr * 1.001)
            v = (C / gr - 1) if fam == "køb" else (1 - C / gr)
            for sn, q in S.items():
                kv = np.nanpercentile(q[base], (20, 40, 60, 80))
                g = np.digitize(q, kv)
                print("  %s %.0f ATR, femtedele af %-26s" % (fam, k, sn), " | ".join(" ".join("%+.2f(%.0f)" % tuple(w * f for w, f in zip(tstat(v[base & hit & p & (g == i)].astype(float), X["dag"][base & hit & p & (g == i)]), (100, 1))) for i in range(5)) for p in P), flush=True)


if __name__ == "__main__":
    main()
