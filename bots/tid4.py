"""Runde 11: opsving i S&P/Nasdaq i timerne FØR planlagte store meddelelser (Lucca & Moench 2015; Hu, Pan, Wang & Zhu 2022): rentemøder i USA, jobrapporten og ISM.
Alt åbnes efter midnat dansk tid og lukkes 5 minutter før meddelelsen. 2024-26 kun med LAAST=1."""
import pickle
from datetime import date, timedelta

import numpy as np
from .cfd import LAAST, NY, OMK, PER, session
from .tid import START

FOMC = """2012-01-25 2012-03-13 2012-04-25 2012-06-20 2012-08-01 2012-09-13 2012-10-24 2012-12-12 2013-01-30 2013-03-20 2013-05-01 2013-06-19 2013-07-31 2013-09-18 2013-10-30 2013-12-18
2014-01-29 2014-03-19 2014-04-30 2014-06-18 2014-07-30 2014-09-17 2014-10-29 2014-12-17 2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14 2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19 2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16 2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()


def nfp():
    """Jobrapporten: tredje fredag efter ugen med den 12. i måneden før (rykkes en uge ved nytår)."""
    ud = set()
    for y in range(2012, 2027):
        for m in range(1, 13):
            d12 = date(y - (m == 1), (m - 2) % 12 + 1, 12)
            f = d12 + timedelta(days=(5 - d12.weekday()) % 7 + 20)
            ud.add(f + timedelta(days=7) if f.month == 1 and f.day <= 3 else f)
    return ud


def ism(ds):
    """ISM for industrien: første handelsdag i måneden."""
    ud, sidst = set(), None
    for d in ds:
        q = date.fromordinal(int(d))
        if q.month != sidst:
            ud.add(q); sidst = q.month
    return ud


def t(v):
    return v.mean() / max(v.std(), 1e-12) * len(v) ** .5


def main():
    for m in ("spxusd", "nsxusd", "grxeur", "xauusd", "eurusd", "usdjpy"):
        ds, a = session(pickle.load(open(f"cfddata/{m}.pkl", "rb")), NY, (START - 24) * 60, 16 * 60 + 50)
        O, C = a[:, :, 0], a[:, :, 3]
        q = [date.fromordinal(int(d)) for d in ds]
        y = np.array([d.year for d in q])
        P = [(y >= A) & (y <= B) for A, B in PER]
        E = {"rentemøde": ({date.fromisoformat(s) for s in FOMC}, 14 * 60), "jobrapport": (nfp(), 510), "ISM": (ism(ds), 600)}
        bar = lambda minut: (minut + (24 - START) * 60) // 5                                                  # minut efter midnat i New York -> bar
        print(f"\n== {m}, {len(ds)} dage")
        for en, (dage, tid) in E.items():
            z = np.array([d in dage for d in q])
            andre = ~np.array([any(d in E[k][0] for k in E) for d in q])
            e = bar(tid) - 1                                                                                   # sidste bar slutter ved meddelelsen; ud ved dens åbning (5 min før)
            uro = np.abs(C[:, min(e + 2, C.shape[1] - 1)] / O[:, e + 1] - 1)
            print("  %-10s ryk de første 10 min efter: %.2f%% mod %.2f%% på andre dage" % (en, 100 * uro[z].mean(), 100 * uro[andre].mean()))
            for s0, sn in ((0, "kl. 1"), (24, "kl. 3"), (48, "kl. 5"), (84, "kl. 8"), (120, "kl. 11")):
                r = O[:, e] / O[:, s0] - 1 - 2 * OMK[m][0]
                print("     køb %-6s dansk, ud 5 min før: " % sn, " | ".join("%d-%d: %+.3f%% (t %4.1f, n %d, plus %.0f%%), andre dage %+.3f%%" % (A, B, 100 * r[p & z].mean(), t(r[p & z]), (p & z).sum(), 100 * (r[p & z] > 0).mean(), 100 * r[p & andre].mean()) for (A, B), p in zip(PER, P)), flush=True)
            if en == "rentemøde":
                r = O[:, e] / O[:, bar(570)] - 1 - 2 * OMK[m][0]
                print("     køb 15.30 dansk, ud 5 min før: ", " | ".join("%d-%d: %+.3f%% (t %4.1f)" % (A, B, 100 * r[p & z].mean(), t(r[p & z])) for (A, B), p in zip(PER, P)))


if __name__ == "__main__":
    main()
