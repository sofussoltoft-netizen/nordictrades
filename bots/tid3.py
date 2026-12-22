"""Runde 5d: dollaren hen over døgnet (Breedon & Ranaldo 2013, Krohn m.fl. 2024) og guld i Asiens morgen. 2024-26 vises ikke."""
import pickle
from datetime import date

import numpy as np
from .billig import lagm
from .cfd import NY, OMK, PER, session, sh
from .tid import START

USD = {"eurusd": -1, "gbpusd": -1, "audusd": -1, "nzdusd": -1, "usdjpy": 1, "usdchf": 1, "usdcad": 1}


def main():
    X = {}
    for m in list(USD) + ["xauusd", "xagusd"]:
        X[m] = session(pickle.load(open(f"cfddata/{m}.pkl", "rb")), NY, (START - 24) * 60, 16 * 60 + 50)
    f = sorted(set.intersection(*[set(X[m][0]) for m in USD]))
    y = np.array([date.fromordinal(int(d)).year for d in f])
    P = [(y >= A) & (y <= B) for A, B in PER]
    A = {m: X[m][1][np.searchsorted(X[m][0], f)] for m in USD}
    kl = lambda s: (START + 6 + s) % 24
    timer = np.array([[z * (A[m][:, min(s * 12 + 11, 261), 3] / A[m][:, s * 12, 0] - 1) for s in range(22)] for m, z in USD.items()])   # (par, time, dag)
    print("USD mod 7 valutaer, snit pr. time i 0,01 % før omkostninger (t-værdi)")
    for p, q in zip(P, PER):
        v = timer.mean(0)[:, p]
        print("  ", q, " ".join("%d:%+.1f(%.1f)" % (kl(s), 1e4 * v[s].mean(), v[s].mean() / v[s].std() * v.shape[1] ** .5) for s in range(22)))
    c = np.mean([OMK[m][0] for m in USD])
    dagr = np.mean([z * (np.r_[np.nan, A[m][1:, -1, 3] / A[m][:-1, -1, 3] - 1]) for m, z in USD.items()], 0)
    ab = np.mean([np.abs(np.nan_to_num(np.r_[np.nan, A[m][1:, -1, 3] / A[m][:-1, -1, 3] - 1])) for m in USD], 0)[:, None]
    uro = lagm(ab, 20)[:, 0] > lagm(ab, 120)[:, 0]
    F = {"alle": np.ones(len(f), bool), "urolig": uro, "rolig": ~uro}
    kurve = {"7 par": list(USD), "EURUSD": ["eurusd"], "EUR+GBP": ["eurusd", "gbpusd"], "USDJPY": ["usdjpy"], "AUD+NZD": ["audusd", "nzdusd"], "CHF+CAD": ["usdchf", "usdcad"]}
    for kn, L in kurve.items():
        for fn, z in F.items():
            for tn, S, E, rn in (("køb USD start 3-10, slut 11-17", range(2, 10), range(10, 17), 1), ("sælg USD start 16-18, slut 20-22", range(15, 18), range(19, 22), -1), ("sælg USD start 1-2, slut 4-8", range(0, 2), range(3, 8), -1)):
                T = []
                for s in S:
                    for e in E:
                        if e - s < 3:
                            continue
                        r = np.mean([USD[m] * rn * (A[m][:, min(e * 12 - 1, 261), 3] / A[m][:, s * 12, 0] - 1) for m in L], 0)
                        T.append([sh(np.where(z, r - k * c, 0)[p]) for k in (2, 5) for p in P] + [2100 * np.where(z, r - 2 * c, 0)[p].mean() for p in P])
                T = np.array(T)
                print("  %-8s %-7s %-34s normal %s | hårdt %s | %%/md ved 1x %s | plus i alle tre %.0f%%" % (kn, fn, tn, " ".join("%5.2f" % q for q in T[:, :3].mean(0)), " ".join("%5.2f" % q for q in T[:, 3:6].mean(0)), " ".join("%.2f" % q for q in T[:, 6:].mean(0)), 100 * (T[:, :3] > 0).all(1).mean()))
    for m in ("xauusd", "xagusd"):
        ds, a = X[m]
        y2 = np.array([date.fromordinal(int(d)).year for d in ds])
        P2 = [(y2 >= A0) & (y2 <= B0) for A0, B0 in PER]
        dg = np.abs(np.nan_to_num(np.r_[np.nan, a[1:, -1, 3] / a[:-1, -1, 3] - 1]))[:, None]
        u2 = lagm(dg, 20)[:, 0] > lagm(dg, 120)[:, 0]
        for fn, z in {"alle": np.ones(len(ds), bool), "urolig": u2, "rolig": ~u2}.items():
            for tn, S, E, rn in (("køb start 1-2, slut 4-9", range(0, 2), range(3, 9), 1), ("short start 8-10, slut 13-17", range(7, 10), range(12, 17), -1), ("køb start 18-19, slut 21-22", range(17, 19), range(20, 22), 1)):
                T = []
                for s in S:
                    for e in E:
                        r = rn * (a[:, min(e * 12 - 1, 261), 3] / a[:, s * 12, 0] - 1)
                        T.append([sh(np.where(z, r - k * OMK[m][0], 0)[p]) for k in (2, 5) for p in P2] + [2100 * np.where(z, r - 2 * OMK[m][0], 0)[p].mean() for p in P2])
                T = np.array(T)
                print("  %-8s %-7s %-34s normal %s | hårdt %s | %%/md ved 1x %s | plus i alle tre %.0f%%" % (m, fn, tn, " ".join("%5.2f" % q for q in T[:, :3].mean(0)), " ".join("%5.2f" % q for q in T[:, 3:6].mean(0)), " ".join("%.2f" % q for q in T[:, 6:].mean(0)), 100 * (T[:, :3] > 0).all(1).mean()))


if __name__ == "__main__":
    main()
