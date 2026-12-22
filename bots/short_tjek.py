"""Ekstra tjek af den låste short-regel: 2016-2020 (aldrig set før), dårligere handler, og om aktierne kan lånes i dag."""
import os
import sys
from collections import defaultdict
from datetime import date

import numpy as np
from . import short as S
from . import smaa_hent as H
from .short_laas import NABOER, VALGT


def hent_gammelt():
    A = H.saved("aktier", H.assets)
    syms = sorted(A)
    adj = H.saved("dag_split", lambda: H.daily(syms, "split"))
    raw = H.saved("dag_raa", lambda: H.daily([s for s in syms if s in adj], "raw"))
    ev = H.saved("spring", lambda: H.events(raw, adj))
    big = {d: [e for e in L if e[1] >= .5] for d, L in ev.items()}   # reglen bruger kun spring over 50 %
    H.saved("minutter", lambda: H.intraday({d: L for d, L in big.items() if L}))
    f = H.api("https://paper-api.alpaca.markets/v2/assets?asset_class=us_equity&status=active")
    H.saved("laan", lambda: {a["symbol"]: (a["shortable"], a["easy_to_borrow"]) for a in f})


def vis(navn, E, years):
    ms = [f"{y}-{m:02d}" for y in years for m in range(1, 13)]
    for g in [VALGT] + ([n for n in NABOER if n[2] == "alle" and n[3] == 1e6] if navn[:4] == "2016" else []):
        for sc in S.MULT:
            me, r = S.test(E, g, sc)
            if not len(r):
                print(navn, g, "ingen handler"); continue
            v = np.array([me.get(m, 0) for m in ms])
            print(navn, g[4] if g != VALGT else "VALGT", sc, "%+.1f%%/md, median-måned %+.1f%%, plus-måneder %.0f%%, værste måned %.0f%%, n%d, snit %+.1f%% t%.1f, værst %.0f%%" % (
                100 * S.maanedsafkast(me, ms), 100 * np.median(v), 100 * (v > 0).mean(), 100 * v.min(), len(r), 100 * r[:, 1].mean(), r[:, 1].mean() / r[:, 1].std() * len(r) ** .5, 100 * r[:, 1].min()),
                [round(100 * S.maanedsafkast(me, [m for m in ms if m[:4] == str(y)]), 1) for y in years])


def main():
    H.DIR = "smaadata/gl"
    g = lambda n: H.saved(n, dict)
    vis("2016-20", S.load(g("spring"), g("minutter"), {}, range(2016, 2021)), range(2016, 2021))
    laan = g("laan")
    H.DIR = "smaadata"
    ev, mi, F = g("spring"), g("minutter"), g("meldinger")
    vis("2021-26", S.load(ev, mi, F, range(2021, 2027)), range(2021, 2027))
    for navn, mult in (("x4 omkostninger", 4.), ("x6 omkostninger", 6.)):
        S.MULT = {navn: mult}
        vis("2021-26", S.load(ev, mi, F, range(2021, 2027)), range(2021, 2027))
    S.MULT = {"normal": 1., "haard": 2.}
    for navn, ok in (("kan let lånes i dag", lambda x: x and x[1]), ("kan IKKE let lånes i dag", lambda x: x and not x[1]), ("findes ikke mere", lambda x: x is None)):
        e2 = {d: [e for e in L if ok(laan.get(e[0]))] for d, L in ev.items() if date.fromordinal(d).year >= 2025}
        vis("2025-26 " + navn, S.load(e2, mi, F, (2025, 2026)), (2025, 2026))


if __name__ == "__main__":
    hent_gammelt() if len(sys.argv) > 1 else main()
