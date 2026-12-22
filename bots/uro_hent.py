"""Henter 5-minutters kurser for de mest urolige blandt de mest handlede amerikanske aktier, valgt måned for måned ud fra det, man vidste dengang (også aktier, der siden er afnoteret).
Gemmes kun i Actions' interne cache."""
import os
import pickle
from collections import defaultdict
from datetime import date, datetime

import numpy as np
from . import smaa_hent as H

TOP_OMS, TOP_URO, DAGE, FOER = 150, 25, 40, 5   # de 150 mest handlede, heraf de 25 med størst udsving de seneste 40 dage; kurser hentes fra 5 måneder før


def udvalg():
    kal = pickle.load(open("smaadata/b/kalender.pkl", "rb"))
    foerst, sidst = {}, None
    for iso in sorted(kal):
        if iso[:7] != sidst:
            foerst[iso[:7]] = date.fromisoformat(iso).toordinal(); sidst = iso[:7]
    ud = {}
    for mappe, a, b in (("smaadata/gl", "2016-01", "2020-12"), ("smaadata", "2021-01", "2026-12")):
        adj, raa = (pickle.load(open(f"{mappe}/{n}.pkl", "rb")) for n in ("dag_split", "dag_raa"))
        for m, d in foerst.items():
            if not a <= m <= b:
                continue
            L = []
            for s, x in raa.items():
                i = np.searchsorted(x[:, 0], d)
                if i < 21 or d - x[i - 1, 0] > 6 or s not in adj or len(adj[s]) != len(x):
                    continue
                z = x[max(i - DAGE, 0):i]
                c = adj[s][max(i - DAGE, 0):i, 4]
                if z[-1, 4] >= 5:
                    L.append((np.median(z[:, 4] * z[:, 5]), np.diff(np.log(c)).std(), s, float(z[-1, 4])))
            L = sorted(L, reverse=True)[:TOP_OMS]
            ud[m] = [(s, float(v), float(o), p) for o, v, s, p in sorted(L, key=lambda q: -q[1])[:TOP_URO]]
    return ud


def main():
    os.makedirs("urodata", exist_ok=True)
    H.DIR = "urodata"
    U = H.saved("udvalg", udvalg)
    mdr = sorted(U)
    antal = defaultdict(int)
    for m in mdr:
        for q in U[m][:10]:
            antal[q[0]] += 1
    print(len(mdr), "måneder,", len({q[0] for m in mdr for q in U[m]}), "forskellige aktier. Oftest i top 10 (til og med 2023):", sorted(((n, s) for s, n in antal.items()), reverse=True)[:25], flush=True)
    print("mindste omsætning i udvalget, mio. USD pr. dag:", {m: round(min(q[2] for q in U[m]) / 1e6) for m in mdr[2::12]}, "udsving pr. dag i % (nr. 1, 10, 25):", {m: [round(100 * U[m][i][1], 1) for i in (0, 9, -1)] for m in mdr[2::12]}, flush=True)
    brug = defaultdict(set)
    for i, m in enumerate(mdr):
        for q in U[m]:
            for j in range(max(0, i - FOER), i + 1):
                brug[mdr[j]].add(q[0])

    def one(x):
        m, ss = x
        a, r = date.fromisoformat(m + "-01"), {}
        b = min(date(a.year + (a.month == 12), a.month % 12 + 1, 1), date(2026, 12, 19))
        q = dict(symbols=",".join(ss), timeframe="5Min", limit=10000, adjustment="split", feed="sip", start=f"{a}T09:00:00Z", end=f"{b}T01:00:00Z")
        for bars in H.pages("https://data.alpaca.markets/v2/stocks/bars", q, "bars"):
            for s, rows in bars.items():
                for v in rows:
                    t = datetime.fromisoformat(v["t"].replace("Z", "+00:00")).astimezone(H.NY)
                    k = (t.hour * 60 + t.minute - 570) // 5
                    if 0 <= k < 78:
                        r.setdefault((s, t.date().toordinal()), np.full((78, 5), np.nan, np.float32))[k] = v["o"], v["h"], v["l"], v["c"], v["v"]
        return r

    for y in range(2016, 2027):
        def aar():
            jobs = [(m, sorted(brug[m])[i:i + 8]) for m in mdr if m[:4] == str(y) for i in range(0, len(brug[m]), 8)]
            ud = {}
            with H.ThreadPoolExecutor(8) as ex:
                for r in ex.map(one, jobs):
                    ud.update(r)
            return ud
        print(y, len(H.saved(f"fem{y}", aar)), "aktiedage", flush=True)


if __name__ == "__main__":
    main()
