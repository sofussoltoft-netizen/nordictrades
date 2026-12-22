"""Regler for små aktier med kursspring. Vælger på 2021-24, tjekker på 2025. 2026 røres kun med LAAST=1."""
import itertools
import os
import pickle
import sys
from bisect import bisect_right
from datetime import date, datetime, timedelta

import numpy as np
from .data import NY

CAP = float(os.environ.get("KAPITAL", 725))   # USD, ca. 5.000 kr
OPEN, END = 66, 143                           # 09:30 og sidste bar kl. 15:55 (gitteret starter 04:00)
SLIP = {"normal": 1.0, "haard": 2.0}


def fee(v, px):
    return min(max(.35, .0035 * v / px), .01 * v)


def slip(px, dv):   # halvt spread og glidning (skøn): dyrere for billige og lidt handlede aktier
    return .0015 + .003 * (dv < 2e6) + .005 / px


def kind_of_news(F, d):
    """Meldinger fra lukketid dagen før (eller fredag) til kl. 09:25: udbud af aktier, regnskab, anden melding eller ingen."""
    if F is None:
        return "ukendt"
    D = date.fromordinal(d)
    t1 = datetime(D.year, D.month, D.day, 9, 25, tzinfo=NY)
    t0 = datetime(D.year, D.month, D.day, 16, tzinfo=NY) - timedelta(days=3 if D.weekday() == 0 else 1)
    L = [f for f in F[bisect_right(F, (t0.timestamp(),)):] if f[0] <= t1.timestamp()]
    if not L:
        return "ingen"
    if any(f[1][:4] in ("424B", "S-1", "S-3", "F-1", "F-3", "S-1/", "S-3/", "F-1/", "F-3/") or "3.01" in f[2] or "3.02" in f[2] or "1.03" in f[2] for f in L):
        return "udbud"
    return "regnskab" if any("2.02" in f[2] for f in L) else "anden"


def load():
    g = lambda n: pickle.load(open(f"smaadata/{n}.pkl", "rb"))
    ev, mi, nw = g("spring"), g("minutter"), g("meldinger")
    out = []
    for d in sorted(ev):
        y = date.fromordinal(d).year
        if y >= 2026 and not os.environ.get("LAAST"):
            continue
        for s, gap, px, dv, pc, r5 in ev[d]:
            a = mi.get(d, {}).get(s)
            if a is None or np.isnan(a[OPEN:OPEN + 2, 3]).any():
                continue
            a = a.astype(float)
            pm = float(np.nansum(a[:OPEN, 3] * a[:OPEN, 4]))
            n = kind_of_news(nw.get(s), d)
            for k in range(OPEN + 1, 144):   # bar uden handel
                if np.isnan(a[k, 3]):
                    a[k, :4] = a[k - 1, 3]; a[k, 4] = 0
            out.append((d, y, s, gap, px, dv, pm, n, r5, a, float(np.nanmax(a[:OPEN, 1])) if pm else px))
    return out


def trade(a, k, st, tp, stop_k, cost, sslip):
    """Køber i åbningen af bar k. Stop først, hvis stop og mål rammes i samme bar."""
    p = a[k, 0]
    lo, hi = p * (1 - st), p * (1 + tp)
    for j in range(k, stop_k + 1):
        o, h, l, c = a[j, :4]
        if l <= lo:
            return p, min(o, lo) * (1 - sslip)
        if h >= hi and j > k:
            return p, max(o, hi)
    return p, a[stop_k, 3]


def entry(kind, e):
    """Bar, hvis åbning der købes i (signal på baren før), eller None."""
    a, pm_hi = e[9], e[10]
    c = a[:, 3]
    if kind == "aabning":
        return OPEN
    if kind == "efter 30 min op":
        return OPEN + 6 if c[OPEN + 5] > a[OPEN, 0] * 1.01 else None
    if kind == "udbrud 15 min":
        top = a[OPEN:OPEN + 3, 1].max()
        for k in range(OPEN + 3, OPEN + 30):
            if c[k] > top:
                return k + 1
    if kind == "udbrud formarked":
        for k in range(OPEN, OPEN + 30):
            if c[k] > pm_hi:
                return k + 1
    if kind == "over snitpris":   # falder under dagens snitpris og tager den tilbage
        v = np.cumsum(a[OPEN:, 4] * a[OPEN:, :4].mean(1)) / np.maximum(np.cumsum(a[OPEN:, 4]), 1)
        for k in range(6, 40):
            if c[OPEN + k - 1] < v[k - 1] and c[OPEN + k] > v[k]:
                return OPEN + k + 1
    if kind == "dyk 10 %":
        for k in range(OPEN, OPEN + 40):
            if c[k] < a[OPEN, 0] * .9:
                return k + 1
    return None


KINDS = ["aabning", "efter 30 min op", "udbrud 15 min", "udbrud formarked", "over snitpris", "dyk 10 %"]
GAPS = {"op 8-20": (.08, .2), "op 20-50": (.2, .5), "op 50+": (.5, 99), "ned 8-20": (-.2, -.08), "ned 20+": (-1, -.2)}
NEWS = {"alle": None, "regnskab": {"regnskab"}, "anden": {"anden"}, "ingen": {"ingen"}, "udbud": {"udbud"}}
EXITS = [(.05, .1, END), (.1, .3, END), (.1, 9, END), (.1, 9, OPEN + 12)]


def month(e):
    return date.fromordinal(e[0]).strftime("%Y-%m")


def main():
    E = load()
    ys = sorted({e[1] for e in E})
    ms = sorted({month(e) for e in E})
    print(len(E), "hændelser", {y: sum(e[1] == y for e in E) for y in ys}, {n: sum(e[7] == n for e in E) for n in ("regnskab", "anden", "udbud", "ingen", "ukendt")})
    byday = {}
    for e in E:
        byday.setdefault(e[0], []).append(e)
    ent = {(k, id(e)): entry(k, e) for k in KINDS for e in E}
    res = []
    for kind, gn, nn, (st, tp, sk) in itertools.product(KINDS, GAPS, NEWS, EXITS):
        g = (kind, gn, nn, st, tp, sk)
        lo, hi = GAPS[gn]
        row = {}
        for sc, mult in SLIP.items():
            eq, me, cur, rs, ry = CAP, {}, None, [], []
            for d in sorted(byday):
                m = month(byday[d][0])
                if m != cur:
                    if cur:
                        me[cur] = eq / CAP - 1
                    cur, eq = m, CAP
                # højst 2 køb om dagen med halvdelen af pengene i hver: de første signaler, mest handlede i formarkedet først
                L = [(ent[kind, id(e)], -e[6], e) for e in byday[d] if lo <= e[3] < hi and e[6] >= 1e5 and (NEWS[nn] is None or e[7] in NEWS[nn])
                     and ent[kind, id(e)] is not None and ent[kind, id(e)] < sk]
                base = eq
                for k, _, e in sorted(L, key=lambda x: x[:2])[:2]:
                    v = base / 2
                    if v < 20:
                        break
                    s = slip(e[4], e[5]) * mult
                    p, x = trade(e[9], k, st, tp, sk, s, s + .005 * mult)
                    r = x * (1 - s) / (p * (1 + s)) - 1
                    pnl = v * r - fee(v, p) - fee(v * (1 + r), x)
                    eq += pnl; rs.append(pnl / v); ry.append(e[1])
            me[cur] = eq / CAP - 1
            row[sc] = (me, np.array(rs), np.array(ry))
        res.append((g, row))

    def md(me, f):
        x = [np.log(max(1e-3, 1 + me.get(m, 0))) for m in ms if f(m)]
        return float(np.expm1(np.mean(x))) if x else float("nan")
    A, B, L = (lambda m: m < "2025"), (lambda m: m[:4] == "2025"), (lambda m: m >= "2026")
    T = []
    for g, row in res:
        T.append((md(row["normal"][0], A), md(row["normal"][0], B), md(row["haard"][0], A), md(row["haard"][0], B), md(row["normal"][0], L), md(row["haard"][0], L), g, row))
    print(len(T), "varianter; plus 21-24:", sum(t[0] > 0 for t in T), " plus begge:", sum(t[0] > 0 and t[1] > 0 for t in T),
          " >5% begge:", sum(t[0] > .05 and t[1] > .05 for t in T), " >5% begge haard:", sum(t[2] > .05 and t[3] > .05 for t in T))
    print("uden handler:", sum(len(t[7]["normal"][1]) == 0 for t in T))
    for t in sorted((t for t in T if len(t[7]["normal"][1])), key=lambda t: -t[0])[:25]:
        r, y = t[7]["normal"][1:]
        q = r[y < 2025]
        print("N %+.1f/%+.1f H %+.1f/%+.1f 2026 N %+.1f H %+.1f" % tuple(100 * x for x in t[:6]), "| n", len(q), "snit %+.2f%% t%.1f" % (100 * q.mean(), q.mean() / q.std() * len(q) ** .5) if len(q) > 2 else "", "|", t[6],
              "| pr aar", {int(v): round(100 * md(t[7]["normal"][0], lambda m: m[:4] == str(v)), 1) for v in ys})
    print("Middel pr. handel før omkostninger, køb i åbningen, salg ved luk:")
    for gn, (lo, hi) in GAPS.items():
        for nn in NEWS:
            x = np.array([e[9][END, 3] / e[9][OPEN, 0] - 1 for e in E if lo <= e[3] < hi and e[6] >= 1e5 and e[1] < 2025 and (NEWS[nn] is None or e[7] in NEWS[nn])])
            if len(x) > 30:
                print(f"  {gn:9s} {nn:6s} n{len(x):6d} snit {100 * x.mean():+.2f}% median {100 * np.median(x):+.2f}%")


if __name__ == "__main__":
    sys.exit(main())
