"""Finpudsning af det bedste spor fra regnskab.py: små aktier, der åbner højt efter regnskab.
Reglen vælges kun på 2021-25. Først når den er valgt og skrevet ud, regnes 2026 én gang."""
import itertools
from collections import defaultdict
from datetime import date

import numpy as np
from .regnskab import MULT, OPEN, entry, hent, run, trade

KINDS = ["aabning", "op efter 30 min", "op efter 60 min", "udbrud formarked"]
EXITS = [(.1, .3), (.1, 9.), (.15, 9.)]
G = list(itertools.product(KINDS, (.1, .15, .2, .25), (.5, 1., 9.), (5e6, 1e7, 2e7), EXITS, (0, .2, 1.)))


def load(ev, mi, years):
    E = []
    for d in sorted(ev):
        if date.fromordinal(d).year not in years:
            continue
        for e in ev[d]:
            a = mi.get(d, {}).get(e[0])
            if e[1] < .1 or e[3] >= 2e7 or a is None or np.isnan(a[OPEN:OPEN + 2, 3]).any():
                continue
            a = a.astype(float)
            pm = float(np.nansum(a[:OPEN, 3] * a[:OPEN, 4]))
            hi = float(np.nanmax(a[:OPEN, 1])) if pm else a[OPEN, 0]
            for k in range(OPEN + 1, 144):
                if np.isnan(a[k, 3]):
                    a[k, :4] = a[k - 1, 3]; a[k, 4] = 0
            res = {}
            for kd in KINDS:
                k = entry(kd, a, hi)
                if k < 138:
                    for x in EXITS:
                        res[kd, x] = (k, {sc: trade(a, k, *x, .005 * m) for sc, m in MULT.items()})
            E.append((d, e, pm / e[3], res))
    return E


def test(E, g, sc):
    kd, lo, hi, dv, x, rel = g
    D = defaultdict(list)
    for d, e, pm, res in E:
        if lo <= e[1] < hi and e[3] < dv and pm >= rel and (kd, x) in res:
            k, r = res[kd, x]
            D[d].append((k, -pm, e[2], e[3], r[sc]))
    return run(D, 1, MULT[sc])


def md(me, ms):
    return float(np.expm1(np.mean([np.log(max(1e-3, 1 + me.get(m, 0))) for m in ms])))


def main():
    ev, mi = hent()
    A = [f"{y}-{m:02d}" for y in range(2021, 2025) for m in range(1, 13)]
    B = [f"2025-{m:02d}" for m in range(1, 13)]
    E = load(ev, mi, range(2021, 2026))
    S = []
    for g in G:
        r = {sc: test(E, g, sc) for sc in MULT}
        S.append((md(r["normal"][0], A), md(r["normal"][0], B), md(r["haard"][0], A), md(r["haard"][0], B), g, r["normal"]))
    c = [s for s in S if s[0] > .05 and s[1] > .05]
    print(len(E), "dage;", len(S), "varianter; plus begge:", sum(s[0] > 0 and s[1] > 0 for s in S), ">5% begge:", len(c), "haard >5% begge:", sum(s[2] > .05 and s[3] > .05 for s in S))
    show = lambda s: ("21-24 N%+.1f 2025 N%+.1f H%+.1f H%+.1f" % tuple(100 * x for x in s[:4]), "n", len(s[5][1]), s[4])
    for s in sorted(S, key=lambda s: -min(s[:2]))[:10]:
        print(*show(s))
    if not c:
        print("INGEN KANDIDAT: 2026 forbliver låst")
        return
    best = max(c, key=lambda s: min(s[2:4]))
    print("VALGT FØR 2026:", *show(best), flush=True)
    L = load(ev, mi, [2026])
    ms = [f"2026-{m:02d}" for m in range(1, 13)]
    for sc in MULT:
        me, rs = test(L, best[4], sc)
        print("2026", sc, "%+.1f%%/md" % (100 * md(me, ms)), "n", len(rs), "snit pr. handel %+.2f%%" % (100 * rs[:, 1].mean() if len(rs) else 0), {m[5:]: round(100 * v) for m, v in me.items()})
        v = np.array([md(test(L, s[4], sc)[0], ms) for s in c])
        print("   alle", len(v), "kandidater: median %+.1f%% bedste %+.1f%% over 5%%: %d plus: %d" % (100 * np.median(v), 100 * v.max(), (v > .05).sum(), (v > 0).sum()))


if __name__ == "__main__":
    main()
