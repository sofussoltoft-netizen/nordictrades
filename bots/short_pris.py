"""Hvad må det koste at låne aktierne? Lånegebyr pr. handel i % af beløbet, og hvor mange af aktierne der kan lånes."""
import zlib

import numpy as np
from . import short as S
from .short_laas import VALGT
from .smaa_hent import saved


def main():
    E = S.load(saved("spring", dict), saved("minutter", dict), {}, range(2021, 2027))
    org = S.fee
    i, j = S.KINDS.index(VALGT[0]), S.EXITS.index(VALGT[4])
    ms = [f"{y}-{m:02d}" for y in range(2021, 2027) for m in range(1, 13)]
    for sc in S.MULT:
        for andel in (1., .5):
            for laan in (0, .01, .02, .03, .05):
                S.fee = lambda v, px: org(v, px) + v * laan / 2   # halvdelen ved salg og halvdelen ved tilbagekøb
                o = []
                for fr in range(1 if andel == 1 else 5):
                    e = [x for n, x in enumerate(E) if andel == 1 or zlib.crc32(f"{n}-{fr}".encode()) % 100 < andel * 100]
                    me, r = S.test(e, VALGT, sc)
                    o.append((S.maanedsafkast(me, ms), S.maanedsafkast(me, [m for m in ms if m >= "2025"]), min(me.values())))
                o = 100 * np.mean(o, 0)
                print("PRIS", sc, "andel der kan lånes %.0f%%" % (100 * andel), "lån %.0f%%" % (100 * laan), "2021-26 %+.1f%%/md, 2025-26 %+.1f%%/md, værste måned %.0f%%" % tuple(o))
    S.fee = org
    me, r = S.test(E, VALGT, "normal")
    px = [x[5][i, j][1] for x in E if x[1] >= .5 and x[3] >= 1e6 and (i, j) in x[5]]
    print("PRIS kurser 25/50/75 %:", np.percentile(px, [25, 50, 75]), "træf", (r[:, 1] > 0).mean(), "handler pr. måned", len(r) / 72, "handler under -30 %:", (r[:, 1] < -.3).mean())


if __name__ == "__main__":
    main()
