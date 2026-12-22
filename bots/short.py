"""Runde 3: short på aktier med stort kursspring. Vælger på 2021-24, tjekker på 2025. 2026 er låst (LAAST=1).
Forudsætter, at aktien kan lånes. Det kan den ofte ikke, så resultatet er en øvre grænse."""
import itertools
import os
from collections import defaultdict
from datetime import date

import numba as nb
import numpy as np
from .regnskab import fee, maanedsafkast, slip
from .smaa_hent import saved
from .smaa_test import kind_of_news

CAP = float(os.environ.get("KAPITAL", 725))
OPEN = 66
MULT = {"normal": 1.0, "haard": 2.0}
KINDS = ["aabning", "ned efter 15 min", "ned efter 30 min", "ned efter 60 min", "under snitpris", "vender efter +15 %"]
GAPS = {"8-20": (.08, .2), "20-50": (.2, .5), "50+": (.5, 99), "20+": (.2, 99), "ned 10+": (-1, -.1)}
NEWS = {"alle": None, "ingen": {"ingen"}, "udbud": {"udbud"}, "melding": {"anden", "regnskab"}}
PM = [1e5, 1e6]
EXITS = [(st, k) for st in (.15, .3, .6) for k in (143, 95)]   # stop, sidste bar (luk eller kl. 12)
YEARS = range(2021, 2027 if os.environ.get("LAAST") else 2026)


@nb.njit
def trade(a, k, st, last, sslip):
    """Kursen, der købes tilbage til, i forhold til salgskursen. Handelsstop giver ofte en dårligere pris end stoppet."""
    p = a[k, 0]
    hi = p * (1 + st)
    for j in range(k, last + 1):
        if a[j, 1] >= hi:
            return max(a[j, 0], hi) * (1 + sslip) / p
    return a[last, 3] / p


def entry(kind, a):
    c, o = a[:, 3], a[OPEN, 0]
    if kind == "aabning":
        return OPEN
    if kind[:9] == "ned efter":
        k = OPEN + int(kind.split()[2]) // 5
        return k if c[k - 1] < o * .99 else 999
    v = np.cumsum(a[OPEN:, 4] * a[OPEN:, :4].mean(1)) / np.maximum(np.cumsum(a[OPEN:, 4]), 1)
    under = c[OPEN:] < v
    top = np.maximum.accumulate(a[OPEN:, 1])
    ok = under[3:48] & ~under[2:47]
    if kind != "under snitpris":
        ok = under[3:48] & (top[3:48] > o * 1.15)
    w = np.flatnonzero(ok)
    return OPEN + 4 + w[0] if len(w) else 999


def load(ev, mi, F, years):
    E = []
    for d in sorted(ev):
        if date.fromordinal(d).year not in years:
            continue
        for s, gap, px, dv, pc, r5 in ev[d]:
            a = mi.get(d, {}).get(s)
            if a is None or np.isnan(a[OPEN:OPEN + 2, 3]).any():
                continue
            a = a.astype(float)
            pm = float(np.nansum(a[:OPEN, 3] * a[:OPEN, 4]))
            if pm < PM[0]:
                continue
            for k in range(OPEN + 1, 144):
                if np.isnan(a[k, 3]):
                    a[k, :4] = a[k - 1, 3]; a[k, 4] = 0
            res = {}
            for i, kd in enumerate(KINDS):
                k = entry(kd, a)
                for j, (st, last) in enumerate(EXITS):
                    if k < last - 3:
                        res[i, j] = (k, a[k, 0], {sc: trade(a, k, st, last, .02 * m) for sc, m in MULT.items()})
            E.append((d, gap, dv, pm, kind_of_news(F.get(s), d), res))
    return E


def test(E, g, sc, slots=2):
    kd, gn, nn, pm, ex = g
    i, j, (lo, hi), D = KINDS.index(kd), EXITS.index(ex), GAPS[gn], defaultdict(list)
    for e in E:
        if lo <= e[1] < hi and e[3] >= pm and (NEWS[nn] is None or e[4] in NEWS[nn]) and (i, j) in e[5]:
            k, px, r = e[5][i, j]
            D[e[0]].append((k, -e[3], px, e[2], r[sc]))
    me, eq, cur, rs = {}, CAP, None, []
    for d in sorted(D):
        m = date.fromordinal(d).strftime("%Y-%m")
        if m != cur:
            cur, eq = m, CAP
        v = eq / slots
        if v < 20:
            continue
        for k, _, px, dv, x in sorted(D[d])[:slots]:
            s = slip(px, dv) * MULT[sc]
            r = (1 - s) - x * (1 + s) - (fee(v, px) + fee(v * x, px * x)) / v
            eq += v * r
            rs.append((d, r))
        me[m] = eq / CAP - 1
    return me, np.array(rs).reshape(-1, 2)


def main():
    E = load(saved("spring", dict), saved("minutter", dict), saved("meldinger", dict), YEARS)
    A, B = (lambda y: y < 2025), (lambda y: y == 2025)
    ms = lambda f: [f"{y}-{m:02d}" for y in YEARS if f(y) for m in range(1, 13)]
    S = []
    for g in itertools.product(KINDS, GAPS, NEWS, PM, EXITS):
        r = {sc: test(E, g, sc) for sc in MULT}
        S.append(([maanedsafkast(r[sc][0], ms(f)) for f in (A, B) for sc in MULT], g, r["normal"]))
    print(len(E), "hændelser;", len(S), "varianter; plus begge:", sum(s[0][0] > 0 and s[0][2] > 0 for s in S), ">5% begge:", sum(s[0][0] > .05 and s[0][2] > .05 for s in S),
          "haard >5% begge:", sum(s[0][1] > .05 and s[0][3] > .05 for s in S))
    for s in sorted(S, key=lambda s: -min(s[0][1], s[0][3]))[:20]:
        r = s[2][1]
        print("21-24 N%+.1f H%+.1f | 2025 N%+.1f H%+.1f" % tuple(100 * x for x in s[0]), "| n %d snit %+.2f%% værste handel %.0f%% værste md %.0f%% |" % (len(r), 100 * r[:, 1].mean(), 100 * r[:, 1].min(), 100 * min(s[2][0].values())), s[1],
              [round(100 * maanedsafkast(s[2][0], ms(lambda y: y == q)), 1) for q in range(2021, 2025)])
    for i, dim in enumerate((KINDS, list(GAPS), list(NEWS), PM, EXITS)):
        for x in dim:
            v = np.array([s[0] for s in S if s[1][i] == x]) * 100
            print("gruppe", x, "median N/H 21-24, N/H 2025:", np.round(np.median(v, 0), 1))


if __name__ == "__main__":
    main()
