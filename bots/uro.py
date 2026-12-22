"""Runde 10: støjbånd (de samme 128 varianter slået sammen som på Nasdaq) på de mest urolige af de mest handlede amerikanske aktier, valgt måned for måned uden bagklogskab.
Aktie-CFD'er koster ca. 0,03-0,05 % pr. side (Capital.com Tesla 0,05 %, Fusion Nvidia 0,02 %). Valg 2016-20, tjek 2021-23; 2024-26 kun med LAAST=1."""
import os
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
from .billig import lagm
from .billig2 import grund, stoej
from .billig3 import dag, flyt, sh

LAAST = bool(os.environ.get("LAAST"))
AAR = range(2016, 2027 if LAAST else 2024)
PER = ((2016, 2020), (2021, 2023)) + (((2024, 2026),) if LAAST else ())


def load():
    kal = pickle.load(open("smaadata/b/kalender.pkl", "rb"))
    U = pickle.load(open("urodata/udvalg.pkl", "rb"))
    X = defaultdict(dict)
    for y in AAR:
        for (s, d), a in pickle.load(open(f"urodata/fem{y}.pkl", "rb")).items():
            iso = str(date.fromordinal(d))
            if iso not in kal or np.isnan(a[:3, 3]).all():
                continue
            a = a.astype(float)
            n = (int(kal[iso][:2]) * 60 + int(kal[iso][-2:]) - 570) // 5
            a[n:] = np.nan
            if np.isnan(a[0, 3]):
                k = np.flatnonzero(~np.isnan(a[:, 3]))[0]
                a[:k, :4], a[:k, 4] = a[k, 0], 0
            for k in range(1, 78):
                if np.isnan(a[k, 3]):
                    a[k, :4], a[k, 4] = a[k - 1, 3], 0
            X[s][d] = a
    return {s: (np.array(sorted(x)), np.stack([x[d] for d in sorted(x)])) for s, x in X.items() if len(x) > 40}, U


def en(x):
    s, ds, a = x
    O, C, r, pc, vw, s14 = grund(a)
    pc = np.where(np.r_[True, np.diff(ds) > 6], np.nan, pc)
    ab = np.abs(C / O[:, :1] - 1)
    ud = {}
    for navn, mus in (("smalt 1-2", (1., 1.25, 1.5, 2.)), ("bredt 2-3", (2., 2.5, 3.))):
        h = flyt(np.mean([stoej(C, vw, O[:, 0], pc, lagm(ab, n), mu, ev, u) for n in (14, 30, 60, 90) for mu in mus for ev in (6, 12) for u in (0, 1, 2, 3)], 0))
        for rn, q in (("begge", h), ("køb", np.maximum(h, 0)), ("short", np.minimum(h, 0))):
            g, t, _ = dag(q, r)
            ud[navn, rn] = (g, t)
    return s, ds, ud, s14


def main():
    X, U = load()
    with ProcessPoolExecutor() as ex:
        R = {q[0]: q[1:] for q in ex.map(en, [(s, *v) for s, v in X.items()])}
    days = np.array(sorted({int(d) for q in R.values() for d in q[0]}))
    y = np.array([date.fromordinal(int(d)).year for d in days])
    P = [(y >= a) & (y <= b) for a, b in PER]
    pl = {(m, q[0]): i for m in U for i, q in enumerate(U[m])}                                     # plads efter udsving i måneden
    om = {(m, s): i for m in U for i, s in enumerate(sorted((q[0] for q in U[m]), key=lambda s: -dict((q[0], q[2]) for q in U[m])[s]))}
    rk = defaultdict(list)
    for s, (ds, ud, s14) in R.items():
        for i, d in enumerate(ds):
            m = str(date.fromordinal(int(d)))[:7]
            if (m, s) in pl and s14[i] > 0:
                w = min(3., .02 / s14[i])
                rk[int(d)].append((pl[m, s], om[m, s], *[w * v[i] for k in ud for v in ud[k]]))
    nk = list(next(iter(R.values()))[1])
    print(len(R), "aktier,", len(rk), "dage med udvalg", flush=True)
    for vn, f in (("mest urolige", lambda q: q[0]), ("mest handlede af de 25", lambda q: q[1])):
        for K in (3, 5, 10, 25):
            Z = {d: sorted(L, key=f)[:K] for d, L in rk.items()}
            A = np.zeros((len(days), 2 * len(nk)))
            for i, d in enumerate(days):
                if int(d) in Z:
                    A[i] = np.array([q[2:] for q in Z[int(d)]]).sum(0) / K
            for j, k in enumerate(nk):
                ud = []
                for c in (0, .0002, .0004, .0006):
                    v = A[:, 2 * j] - c * A[:, 2 * j + 1]
                    ud.append("%.2f: %s" % (c * 100, " / ".join("%.2f" % sh(v[p]) for p in P)))
                    if c == .0004:
                        ek = " | %%/md ved 2%%-mål %s | pr. år %s" % (" / ".join("%.2f" % (2100 * v[p].mean()) for p in P), {int(q): round(100 * float(v[y == q].sum()), 1) for q in np.unique(y)})
                print("URO %-22s K %2d %-9s %-5s Sharpe ved omk. i %% pr. side %s%s" % (vn, K, *k, "; ".join(ud), ek), flush=True)


if __name__ == "__main__":
    main()
