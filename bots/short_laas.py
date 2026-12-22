"""Låst tjek af short-reglen fra short.py. Reglen er valgt på 2021-25 (bedst med hårde handelspriser), før 2026 blev regnet."""
from datetime import date

import numpy as np
from . import short as S
from .smaa_hent import saved

VALGT = ("vender efter +15 %", "50+", "alle", 1e6, (.6, 143))
NABOER = [("vender efter +15 %", "50+", n, p, x) for n in ("alle", "ingen") for p in S.PM for x in S.EXITS]


def main():
    E = S.load(saved("spring", dict), saved("minutter", dict), saved("meldinger", dict), [2026])
    ms = [f"2026-{m:02d}" for m in range(1, 13)]
    print("LÅST 2026,", len(E), "hændelser")
    for g in [VALGT] + NABOER:
        o = []
        for sc in S.MULT:
            me, r = S.test(E, g, sc)
            o.append("%s %+.1f%%/md n%d snit %+.1f%% træf %.0f%% værst %.0f%%" % (sc, 100 * S.maanedsafkast(me, ms), len(r), 100 * r[:, 1].mean(), 100 * (r[:, 1] > 0).mean(), 100 * r[:, 1].min()))
            if g is VALGT:
                o.append(str({m[5:]: round(100 * v) for m, v in me.items()}))
        print("VALGT" if g is VALGT else "nabo", g, *o)


if __name__ == "__main__":
    main()
