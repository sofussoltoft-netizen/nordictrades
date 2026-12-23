"""Historiske tal til siden, regnet med præcis den kode, papirforsøget bruger, på de gemte ordrebøger fra Kraken."""
import pickle
import time
from collections import defaultdict

import numpy as np

from . import meldinger as m
from .kort_bog import FIL


def main():
    R = pickle.load(open(FIL, "rb")); M = {}
    for t, c, ty, b, F in R:
        bud = [(int(x[0]), x[3], x[4]) for x in b if np.isfinite(x[3]) and np.isfinite(x[4])]
        M.setdefault(t, dict(tid=t, titel=str(t), type={"mærke": "overvåges"}.get(ty, ty), moenter=[], handler=[]))["handler"].append(dict(moent=c, **m.handel(t, bud, F)))
    M = [M[t] for t in sorted(M)]; grunde = defaultdict(int); [grunde.__setitem__(h.get("grund", "handlet"), grunde[h.get("grund", "handlet")] + 1) for x in M for h in x["handler"]]; print("MH", len(M), "meldinger", dict(grunde), flush=True)
    for bot, k in m.regnskaber(M).items():
        a = np.array([x[2] for x in k]); y = np.array([x[0][:4] for x in k]); eq = np.r_[1, np.cumprod(1 + a)]; md = (1798000000 - 1704067200) / 2629800; fald = (eq / np.maximum.accumulate(eq) - 1).min(); mdr = defaultdict(float); [mdr.__setitem__(x[0][:7], (1 + mdr[x[0][:7]]) * (1 + x[2]) - 1) for x in k]
        print("MH", bot, m.KONTI[bot], len(a), "meldinger, snit %+.2f%%, median %+.2f, plus %d, værste %+.1f, t %.1f | %+.2f%%/md, 1.000 kr -> %.0f, største fald %.0f%% | måneder med handel %d, i plus %d, værste måned %+.1f |" % (100 * a.mean(), 100 * np.median(a), (a > 0).sum(), 100 * a.min(), a.mean() / a.std() * len(a)**.5, 100 * (eq[-1]**(1 / md) - 1), 1000 * eq[-1], 100 * fald, len(mdr), sum(v > 0 for v in mdr.values()), 100 * min(mdr.values())), " ".join("%s: snit %+.1f%% (%d, %d i plus), året %+.0f%%" % (q, 100 * a[y == q].mean(), (y == q).sum(), (a[y == q] > 0).sum(), 100 * (np.prod(1 + a[y == q]) - 1)) for q in np.unique(y)), flush=True)
    for x in M: print("MI", time.strftime("%F %H:%M", time.gmtime(x["tid"])), x["type"], *("%s %s" % (h["moent"], h.get("grund") or "%+.1f%%" % (100 * h["afkast"])) for h in x["handler"]), sep=" | ", flush=True)


if __name__ == "__main__":
    main()
