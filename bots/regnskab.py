"""Runde 2: daytrading på regnskabsdage. Vælger på 2021-24, tjekker på 2025. 2026 røres kun med LAAST=1."""
import itertools
import os
import pickle
import sys
from bisect import bisect_left
from collections import defaultdict
from datetime import date, datetime, timedelta

import numba as nb
import numpy as np
from .data import NY
from .smaa_hent import DIR, FROM, assets, daily, filings, intraday, saved

CAP = float(os.environ.get("KAPITAL", 725))   # USD, ca. 5.000 kr
OPEN, END = 66, 143
MULT = {"normal": 1.0, "haard": 2.0}


def stamp(d, h, m=0):
    D = date.fromordinal(d)
    return datetime(D.year, D.month, D.day, h, m, tzinfo=NY).timestamp()


def hent():
    A = saved("aktier", assets)
    syms = sorted(A)
    adj = saved("dag_split", lambda: daily(syms, "split"))
    raw = saved("dag_raa", lambda: daily([s for s in syms if s in adj], "raw"))
    F = saved("meldinger", lambda: {})
    big = {s for s, r in raw.items() if len(r) > 30 and np.nanpercentile(r[:, 4] * r[:, 5], 90) >= 1e6}
    G = saved("meldinger2", lambda: filings(big - set(F)))
    F = {**F, **G}
    ev = saved("regnskabsdage", lambda: dage(adj, raw, F))
    print(sum(map(len, ev.values())), "regnskaber", flush=True)
    # minutter kun hvor kursen åbner mindst 3 % væk
    big = {d: [e for e in L if abs(e[1]) >= .03] for d, L in ev.items()}
    big = {d: L for d, L in big.items() if L}
    print(sum(map(len, big.values())), "med kursspring på mindst 3 %", flush=True)
    return ev, saved("regnskabsminutter", lambda: intraday(big))


def dage(adj, raw, F):
    """(aktie, spring, pris, omsætning, afkast 5 dage før, åbning-luk samme dag og de næste 3 dage, dagens luk i dagens spænd)."""
    ev = defaultdict(list)
    for s, fl in F.items():
        a, r = adj.get(s), raw.get(s)
        if a is None or r is None or len(a) != len(r):
            continue
        days = a[:, 0].astype(int).tolist()
        seen = set()
        for t, form, items in fl:
            if form[:3] != "8-K" or "2.02" not in items:
                continue
            x = datetime.fromtimestamp(t, NY)
            d = x.date().toordinal()
            if x.hour * 60 + x.minute > 9 * 60 + 25:
                if x.hour < 16:
                    continue   # midt på dagen
                d += 1
            i = bisect_left(days, d)
            if i >= len(days) or i < 21 or days[i] - d > 4 or i in seen or days[i] < FROM.toordinal():
                continue
            seen.add(i)
            px = r[i, 1]
            dv = float(np.median(r[i - 20:i, 4] * r[i - 20:i, 5]))
            if px < 2 or dv < 1e6:
                continue
            nx = [(float(a[k, 4] / a[k, 1] - 1), int(a[k, 0]), float(r[k, 1])) if k < len(a) and a[k, 0] - a[k - 1, 0] <= 6 else None for k in range(i + 1, i + 4)]
            pos = float((a[i, 4] - a[i, 3]) / max(a[i, 2] - a[i, 3], 1e-9))
            ev[days[i]].append((s, float(a[i, 1] / a[i - 1, 4] - 1), float(px), dv, float(a[i - 1, 4] / a[i - 6, 4] - 1), float(a[i, 4] / a[i - 1, 4] - 1), pos, nx))
    return dict(ev)


def slip(px, dv):
    return (.0015 if dv < 2e7 else .0007) + .003 * (dv < 2e6) + .005 / px


def fee(v, px):
    return min(max(.35, .0035 * v / px), .01 * v)


@nb.njit(cache=False)
def trade(a, k, st, tp, sslip):
    p = a[k, 0]
    lo, hi = p * (1 - st), p * (1 + tp)
    for j in range(k, 144):
        if a[j, 2] <= lo:
            return min(a[j, 0], lo) * (1 - sslip) / p
        if a[j, 1] >= hi and j > k:
            return max(a[j, 0], hi) / p
    return a[143, 3] / p


def entry(kind, a, pm_hi):
    c = a[:, 3]
    o = a[OPEN, 0]
    if kind == "aabning":
        return OPEN
    if kind[:6] == "op eft":
        k = OPEN + int(kind.split()[2]) // 5
        return k if c[k - 1] > o * 1.005 else 999
    if kind == "udbrud 15":
        w = np.flatnonzero(c[OPEN + 3:OPEN + 36] > a[OPEN:OPEN + 3, 1].max())
        return OPEN + 4 + w[0] if len(w) else 999
    if kind == "udbrud formarked":
        w = np.flatnonzero(c[OPEN:OPEN + 36] > pm_hi)
        return OPEN + 1 + w[0] if len(w) else 999
    v = np.cumsum(a[OPEN:, 4] * a[OPEN:, :4].mean(1)) / np.maximum(np.cumsum(a[OPEN:, 4]), 1)   # snitpris
    x = c[OPEN:] > v
    w = np.flatnonzero(x[6:42] & ~x[5:41])
    return OPEN + 7 + w[0] if len(w) else 999


KINDS = ["aabning", "op efter 15 min", "op efter 30 min", "op efter 60 min", "udbrud 15", "udbrud formarked", "over snitpris"]
GAPS = {"op 4-10": (.04, .1), "op 10-20": (.1, .2), "op 20-50": (.2, .5), "op 10+": (.1, 9), "ned 4-10": (-.1, -.04), "ned 10-20": (-.2, -.1), "ned 20+": (-1, -.2)}
LIQ = {"alle": (0, 1e15), "smaa": (0, 1e7), "store": (1e7, 1e15)}
EXITS = [(.05, .1), (.05, 9.), (.1, .3), (.1, 9.)]
SLOTS = [1, 3]


def maanedsafkast(me, ms):
    """Gennemsnitligt afkast pr. måned (geometrisk). Måneder uden handler tæller som 0."""
    return float(np.expm1(np.mean([np.log(max(1e-3, 1 + me.get(m, 0))) for m in ms])))


def run(day_trades, slots, mult):
    """day_trades: {dag: [(bar, rang, pris, omsætning, brutto)]}. Månedligt afkast, pengene nulstilles hver måned."""
    me, eq, cur, rs = {}, CAP, None, []
    for d in sorted(day_trades):
        m = date.fromordinal(d).strftime("%Y-%m")
        if m != cur:
            cur, eq = m, CAP
        v = eq / slots
        if v < 20:
            continue
        for _, _, px, dv, g in sorted(day_trades[d])[:slots]:
            s = slip(px, dv) * mult
            r = g * (1 - s) / (1 + s) - 1
            x = r - (fee(v, px) + fee(v * (1 + r), px * g)) / v
            eq += v * x
            rs.append((d, x))
        me[m] = eq / CAP - 1
    return me, np.array(rs).reshape(-1, 2)


def main():
    ev, mi = hent()
    lock = bool(os.environ.get("LAAST"))
    ok = lambda d: lock or date.fromordinal(d).year < 2026
    E = []
    for d in sorted(ev):
        if not ok(d):
            continue
        for e in ev[d]:
            a = mi.get(d, {}).get(e[0])
            if abs(e[1]) < .03 or a is None or np.isnan(a[OPEN:OPEN + 2, 3]).any():
                continue
            a = a.astype(float)
            pm = float(np.nansum(a[:OPEN, 3] * a[:OPEN, 4]))
            hi = float(np.nanmax(a[:OPEN, 1])) if pm else a[OPEN, 0]
            for k in range(OPEN + 1, 144):
                if np.isnan(a[k, 3]):
                    a[k, :4] = a[k - 1, 3]; a[k, 4] = 0
            ent = [entry(k, a, hi) for k in KINDS]
            res = {(i, j, sc): trade(a, k, st, tp, .005 * mu) for i, k in enumerate(ent) if k < 138 for j, (st, tp) in enumerate(EXITS) for sc, mu in MULT.items()}
            E.append((d, e, pm, ent, res))
    print(len(E), "regnskabsdage med minutter,", len({e[1][0] for e in E}), "aktier")
    T = []
    for (i, kind), gn, ln, (j, ex), sl in itertools.product(enumerate(KINDS), GAPS, LIQ, enumerate(EXITS), SLOTS):
        L = [e for e in E if GAPS[gn][0] <= e[1][1] < GAPS[gn][1] and LIQ[ln][0] <= e[1][3] < LIQ[ln][1] and e[3][i] < 138]
        row = {}
        for sc, mu in MULT.items():
            D = defaultdict(list)
            for d, e, pm, ent, res in L:
                D[d].append((ent[i], -pm / e[3], e[2], e[3], res[i, j, sc]))   # først signalet, dernæst usædvanligt meget handel før åbning
            row[sc] = run(D, sl, mu)
        T.append(((kind, gn, ln, ex, sl), row))
    # de næste dage: køb i åbningen, salg ved luk
    for (rn, rf), k, st, ln, sl in itertools.product({"op 5-15": (.05, .15), "op 15+": (.15, 9), "ned 5-15": (-.15, -.05), "ned 15+": (-1, -.15)}.items(), (0, 1, 2), ("alle", "staerk", "svag"), LIQ, SLOTS):
        D = defaultdict(list)
        for d in ev:
            for e in ev[d]:
                n = e[7][k]
                if n and ok(n[1]) and rf[0] <= e[5] < rf[1] and LIQ[ln][0] <= e[3] < LIQ[ln][1] and (st == "alle" or (e[6] > .7) == (st == "staerk")):
                    D[n[1]].append((0, -abs(e[5]), n[2], e[3], 1 + n[0]))
        T.append(((f"dag {k + 1} efter", rn, st, ln, sl), {sc: run(D, sl, mu) for sc, mu in MULT.items()}))
    ms = [f"{y}-{m:02d}" for y in range(2021, 2027 if lock else 2026) for m in range(1, 13) if f"{y}-{m:02d}" <= "2026-12"]

    def md(me, f):
        return float(np.expm1(np.mean([np.log(max(1e-3, 1 + me.get(m, 0))) for m in ms if f(m)]))) if any(map(f, ms)) else float("nan")
    P = [lambda m: m < "2025", lambda m: m[:4] == "2025", lambda m: m >= "2026"]
    S = [([md(row[sc][0], p) for p in P for sc in MULT], g, row) for g, row in T]
    print(len(S), "varianter; plus 21-24:", sum(s[0][0] > 0 for s in S), "plus begge:", sum(s[0][0] > 0 and s[0][2] > 0 for s in S),
          ">5% begge:", sum(s[0][0] > .05 and s[0][2] > .05 for s in S), "haard:", sum(s[0][1] > .05 and s[0][3] > .05 for s in S))
    for s in sorted(S, key=lambda s: -min(s[0][0], s[0][2]))[:22]:
        r = s[2]["normal"][1]
        q = r[r[:, 0] < date(2025, 1, 1).toordinal(), 1]
        print("21-24 N%+.1f H%+.1f | 2025 N%+.1f H%+.1f | 2026 N%+.1f H%+.1f" % tuple(100 * x for x in s[0]), "| n %d snit %+.2f%% t%.1f |" % (len(q), 100 * q.mean(), q.mean() / q.std() * len(q) ** .5), s[1],
              [round(100 * md(s[2]["normal"][0], lambda m: m[:4] == str(y)), 1) for y in range(2021, 2025)])
    by = defaultdict(list)
    for s in S:
        by[s[1][0]].append(s[0][0:3:2])
    for k, v in by.items():
        v = np.array(v) * 100
        print("gruppe", k, len(v), "median %+.1f / %+.1f" % tuple(np.median(v, 0)), "plus begge", int((v > 0).all(1).sum()))


if __name__ == "__main__":
    sys.exit(main())
